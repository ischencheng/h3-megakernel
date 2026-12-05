# runs the 50 dit blocks of each denoising step in one launch of the h3 megakernel (megakernel/src/dit_block.py)
# fastvideo still loops over its blocks: the first one launches all 50, the other 49 pass its output through
import functools
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fastvideo.layers.quantization.nvfp4_config import H3_NVFP4_DIT_INPUT_SF_NAME
from fastvideo.models.dits import minimax_h3

sys.path.insert(0, "/root/h3mk/megakernel/src" if Path("/root/h3mk").exists()
                else str(Path(__file__).resolve().parents[1] / "megakernel" / "src"))
from build import build
from dit_block import TILE, DitBlockModel, Nvfp4Linear, build_layers

ARMS = ("fastvideo", "megakernel", "compare")  # compare: each runs the first step's 50 blocks, the rest is fastvideo
_MODEL = minimax_h3.MiniMaxH3Transformer3DModel.forward
_BLOCK = minimax_h3.MiniMaxH3TransformerBlock.forward
bf16 = torch.bfloat16


def linear(l):
    input_gsf = getattr(l, H3_NVFP4_DIT_INPUT_SF_NAME, None)  # only fc_in and fc_out are calibrated
    return Nvfp4Linear(l._nvfp4_weight.view(torch.uint8), l._nvfp4_weight_scale.view(torch.uint8).reshape(-1, 512),
                       1.0 / float(l._nvfp4_alpha), 1.0 if input_gsf is None else float(input_gsf))


def rel_l2(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return ((a - b).norm() / b.norm()).item()


def nudge(x):  # one bf16 ulp up on every element: FastVideo's own sensitivity, the noise floor of the checks
    bits = x.to(bf16).view(torch.int16)
    return (bits + torch.where(bits >= 0, 1, -1).to(torch.int16)).view(bf16).to(x.dtype)


# when each stage of each block started and ended in the last launch, and what the SMs spent on it (per SM), in cycles of
# the kernel's own clock. slots in megakernel/include/util.cuh: storer end 10, consumer warp w 11 + 2w to 12 + 2w, producers done 45
def stage_cycles(g, layers):
    stages = {(3, 0): "norm1", (9, 0): "qkv", (5, 0): "pool", (6, 0): "quant", (7, 0): "select", (8, 0): "sparse",
              (13, 0): "gate", (10, 0): "out", (3, 1): "norm2", (11, 0): "fc1", (12, 0): "fc2"}  # (opcode, 1 for norm2)
    wrap = lambda d: (d + 2**31) % 2**32 - 2**31  # the clock is 32 bits and wraps during a launch
    sms, n = g.instructions.shape[0], g.instructions.shape[1] // layers
    blocks, ends = [], []
    for l in range(layers):
        ins, t = g.instructions[:, l * n:(l + 1) * n].cpu(), g.timings[:, l * n:(l + 1) * n, :46].cpu().long()
        ref = t[..., 11]
        first = wrap(t[..., 11:27:2] - ref[..., None]).amin(-1)
        last = wrap(t[..., 12:28:2] - ref[..., None]).amax(-1)
        ready = torch.maximum(first, torch.where(ins[..., 31] > 0, wrap(t[..., 45] - ref), first))
        stored = torch.maximum(last, wrap(t[..., 10] - ref))
        ends.append(ref + last)
        blocks.append((ins[..., 0], ins[..., 5] == 1, last - ready, ready - first, stored - last))
    ends = torch.cat(ends, dim=1)
    ends = ends[:, :1] + torch.nn.functional.pad(((ends[:, 1:] - ends[:, :-1]) % 2**32).cumsum(1), (1, 0))  # without wraps
    rows = []
    for l, (op, second, work, wait, store) in enumerate(blocks):
        end = ends[:, l * n:(l + 1) * n]
        for (code, norm2), name in stages.items():
            mask = (op == code) & ((op == 3) & second == bool(norm2))
            if not mask.any():  # pool and quant run inside qkv
                continue
            rows.append({"block": l, "stage": name, "ops": int(mask.sum()), "start_cycle": (end - work)[mask].min().item(),
                         "end_cycle": (end + store)[mask].max().item(), "work_cycles": work[mask].sum().item() / sms,
                         "wait_cycles": wait[mask].sum().item() / sms})
    return {"launch_cycles": max(r["end_cycle"] for r in rows), "stages": rows}


class DitSwap:

    def __init__(self, check=True, timings=False):  # compare needs the timings, 6 GB
        self.mk, self.timings = build(verbose=False), timings
        self.blocks = self.g = self.key = None
        self.build_s = 0.0
        self.check_on, self.checked, self.checks, self.check_s = check, set(), [], 0.0
        self.profile_on = os.environ.get("H3MK_PROFILE_BLOCK") == "1"  # fastvideo_capacity.py --profile-block
        self.set_arm("fastvideo")
        swap = self

        @functools.wraps(_MODEL)
        def model(module, *args, **kwargs):
            swap.blocks = module.transformer_blocks
            return _MODEL(module, *args, **kwargs)

        minimax_h3.MiniMaxH3Transformer3DModel.forward = model
        minimax_h3.MiniMaxH3TransformerBlock.forward = lambda module, *args: swap.block(module, *args)

    def set_arm(self, arm):
        assert arm in ARMS, arm
        self.arm, self.events, self.checks, self.check_s, self.compared = arm, [], [], 0.0, None

    # the globals that change every step, in tile order
    def inputs(self, meta, x, temb, adaln_indices, rotary_emb):
        rows = (meta.variable_block_sizes.numel() + 1) // 2 * TILE
        to_tiles = lambda t, pad: t.new_full((rows, *t.shape[1:]), pad).index_copy_(0, meta.untile_combined_index, t)
        # each block's table, plus a zero row for the pad tokens
        table = torch.stack([F.pad(torch.cat(b.adaln_proj(temb), dim=1).to(bf16), (0, 0, 0, 1)) for b in self.blocks])
        return {"x": to_tiles(x[0].to(bf16), 0), "adaln_table": table,
                "adaln_index": to_tiles(adaln_indices, table.shape[1] - 1).to(torch.int32),
                "rope_cos": to_tiles(rotary_emb[0].to(bf16), 0), "rope_sin": to_tiles(rotary_emb[1].to(bf16), 0)}

    # weights, buffers and instructions; kept until the token layout changes
    def build(self, meta, inputs):
        assert meta.exempt and not meta.dense_layers and not meta.pad_tokens
        shared = {k: v for k, v in inputs.items() if k != "adaln_table"}
        self.g = build_layers(timings=self.timings, models=[
            DitBlockModel(linears={**{n: linear(getattr(b.attn, n)) for n in ("to_q", "to_k", "to_v", "to_gate_compress", "to_out")},
                                   "fc_in": linear(b.ff.fc_in), "fc_out": linear(b.ff.fc_out)},
                          norm1=b.norm1.weight.to(bf16), norm2=b.norm2.weight.to(bf16),
                          norm_q=b.attn.norm_q.weight.to(bf16), norm_k=b.attn.norm_k.weight.to(bf16),
                          adaln_table=inputs["adaln_table"][i], tile_sizes=meta.variable_block_sizes,
                          prefix=meta.num_prefix_tiles, video_spans=meta.video_tile_spans,
                          sparsity=float(meta.VSA_sparsity), **shared)
            for i, b in enumerate(self.blocks)])

    @torch.no_grad()
    def block(self, module, x, temb, adaln_indices, rotary_emb, seq_len):
        first = module is self.blocks[0]
        context = minimax_h3.get_forward_context()
        meta = context.attn_metadata
        key = (tuple(meta.variable_block_sizes.tolist()), meta.video_tile_spans, float(meta.VSA_sparsity)) if first else None
        if first and key != self.key:  # in the warmup, so the arms do not time it
            t0 = time.time()
            self.g = None
            self.build(meta, self.inputs(meta, x, temb, adaln_indices, rotary_emb))
            self.key, self.build_s = key, time.time() - t0
            print(f"dit megakernel: {len(self.blocks)} blocks, {self.g.instructions.shape[1]} instructions per SM, "
                  f"built in {self.build_s:.0f} s", flush=True)
        if self.arm == "fastvideo" or (self.arm == "compare" and context.current_timestep > 0):
            return _BLOCK(module, x, temb, adaln_indices, rotary_emb, seq_len)
        if not first:
            return x
        if self.arm == "compare":
            return self.compare(meta, x, temb, adaln_indices, rotary_emb, seq_len)
        if self.profile_on and len(self.events) == 1:  # the second step
            self.profile_on = False
            self.profile(meta, module, x, temb, adaln_indices, rotary_emb, seq_len)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = self.launch(meta, x, temb, adaln_indices, rotary_emb)
        end.record()
        self.events.append((start, end))
        if self.check_on and self.arm not in self.checked and len(self.events) == 2:  # the second step: not pure noise
            self.checked.add(self.arm)
            self.check(meta, out, x, temb, adaln_indices, rotary_emb, seq_len)
        return out

    # fastvideo's 50 blocks, then ours, on the same input; nsys records only this
    def compare(self, meta, x, temb, adaln_indices, rotary_emb, seq_len):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        torch.cuda.synchronize()  # the syncs make each nvtx range as long as its gpu work
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("fastvideo: 50 blocks"):
            events[0].record()
            theirs = x
            for b in self.blocks:
                theirs = _BLOCK(b, theirs, temb, adaln_indices, rotary_emb, seq_len)
            events[1].record()
            torch.cuda.synchronize()
        with torch.cuda.nvtx.range("megakernel: 50 blocks"):
            events[2].record()
            ours = self.launch(meta, x, temb, adaln_indices, rotary_emb)
            events[3].record()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        self.compared = {"fastvideo_ms": events[0].elapsed_time(events[1]), "megakernel_ms": events[2].elapsed_time(events[3]),
                         "update_rel_l2": rel_l2(ours - x, theirs - x)}
        print("dit compare, 50 blocks of step 1:", self.compared, flush=True)
        self.compared["megakernel_cycles"] = stage_cycles(self.g, len(self.blocks))
        return theirs

    def launch(self, meta, x, temb, adaln_indices, rotary_emb, layers=None, timings=None):
        for name, t in self.inputs(meta, x, temb, adaln_indices, rotary_emb).items():
            setattr(self.g, name, t)
        if layers is not None:  # the first layers only: every layer's instructions are the same length per SM
            full = self.g.instructions, self.g.timings
            n = full[0].shape[1] // len(self.blocks) * layers
            self.g.instructions = full[0][:, :n].contiguous()
            self.g.timings = full[1][:, :n].contiguous() if timings is None else timings
        self.mk.h3(*self.g.args(), stream=torch.cuda.current_stream())
        if layers is not None:
            self.g.instructions, self.g.timings = full
        return self.g.x.index_select(0, meta.untile_combined_index)[None].to(x.dtype)  # back to packed order, without the pads

    # block 0 both ways on this step's input, for the bubbles figure (megakernel/src/tests/plot_bubbles.py):
    # FastVideo's kernels inside cudaProfilerStart / Stop for nsys or ncu, and the megakernel's per-SM timings
    @torch.no_grad()
    def profile(self, meta, module, x, temb, adaln_indices, rotary_emb, seq_len):
        fastvideo = lambda: _BLOCK(module, x, temb, adaln_indices, rotary_emb, seq_len)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        fastvideo()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

        sms, per_layer = self.g.instructions.shape[0], self.g.instructions.shape[1] // len(self.blocks)
        timings = torch.zeros(sms, per_layer, self.g.timings.shape[-1], dtype=torch.int32, device=x.device)
        ms = {}
        for name, run in (("fastvideo", fastvideo),
                          ("megakernel", lambda: self.launch(meta, x, temb, adaln_indices, rotary_emb, 1, timings))):
            for _ in range(3):  # the last one is kept
                timings.zero_()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                run()
                end.record()
                torch.cuda.synchronize()
                ms[name] = start.elapsed_time(end)
        # cycles since each SM's start (megakernel/include/util.cuh): consumer warp w 11 + 2w / 12 + 2w, inputs ready 45
        t, ins = timings.cpu(), self.g.instructions[:, :per_layer].cpu()
        out = Path(os.environ.get("OUT_DIR", "out")) / "megakernel_block0.pt"
        torch.save({"opcode": ins[..., 0], "word5": ins[..., 5], "start": t[..., 11:27:2].amin(-1),
                    "end": t[..., 12:28:2].amax(-1), "ready": t[..., 45], "megakernel_ms": ms["megakernel"],
                    "fastvideo_ms": ms["fastvideo"]}, out)
        print(f"profiled block 0: fastvideo {ms['fastvideo']:.2f} ms, megakernel {ms['megakernel']:.2f} ms, {out}", flush=True)

    # ours against FastVideo's blocks on the same input, next to FastVideo against itself on a 1-ulp nudged input
    @torch.no_grad()
    def check(self, meta, out, x, temb, adaln_indices, rotary_emb, seq_len):
        torch.cuda.synchronize()
        t0 = time.time()
        run = lambda inp, n: functools.reduce(
            lambda h, b: _BLOCK(b, h, temb, adaln_indices, rotary_emb, seq_len), self.blocks[:n], inp)
        row = {"step": len(self.events) - 1}
        for n in (1, 2, len(self.blocks)):
            ours = out if n == len(self.blocks) else self.launch(meta, x, temb, adaln_indices, rotary_emb, layers=n)
            ref, floor = run(x, n), run(nudge(x), n)
            row[f"blocks_{n}"] = {"update_rel_l2": rel_l2(ours - x, ref - x), "noise_floor": rel_l2(floor - x, ref - x),
                                  "out_rel_l2": rel_l2(ours, ref), "finite": bool(torch.isfinite(ours).all())}
        self.checks.append(row)
        print("dit check", row, flush=True)
        torch.cuda.synchronize()
        self.check_s += time.time() - t0

    def report(self):
        torch.cuda.synchronize()
        steps = [s.elapsed_time(e) for s, e in self.events]
        return {"arm": self.arm, "dit_launches": len(steps), "dit_blocks_ms": steps, "dit_build_s": self.build_s,
                "check_s": self.check_s, "dit_checks": self.checks, "compared": self.compared}
