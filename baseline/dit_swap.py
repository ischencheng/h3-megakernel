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
from dit_block import TILE, DitBlockModel, Nvfp4Linear, build_layers, first_layers

ARMS = ("fastvideo", "megakernel")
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


class DitSwap:

    def __init__(self, check=True):
        self.mk = build(verbose=False)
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
        self.arm, self.events, self.checks, self.check_s = arm, [], [], 0.0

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
    def build(self, meta, inputs, **layers_kw):
        assert meta.exempt and not meta.dense_layers and not meta.pad_tokens
        shared = {k: v for k, v in inputs.items() if k != "adaln_table"}
        self.g = build_layers(**{"timings": False, "mode": os.environ.get("H3MK_DIT_MODE", "sim"), **layers_kw}, models=[
            DitBlockModel(linears={**{n: linear(getattr(b.attn, n)) for n in ("to_q", "to_k", "to_v", "to_gate_compress", "to_out")},
                                   "fc_in": linear(b.ff.fc_in), "fc_out": linear(b.ff.fc_out)},
                          norm1=b.norm1.weight.to(bf16), norm2=b.norm2.weight.to(bf16),
                          norm_q=b.attn.norm_q.weight.to(bf16), norm_k=b.attn.norm_k.weight.to(bf16),
                          adaln_table=inputs["adaln_table"][i], tile_sizes=meta.variable_block_sizes,
                          prefix=meta.num_prefix_tiles, video_spans=meta.video_tile_spans,
                          sparsity=float(meta.VSA_sparsity), **shared)
            for i, b in enumerate(self.blocks)])

    @torch.no_grad()
    def share_weights(self):
        """after build: FastVideo's NVFP4 weights of the blocks become views of the launch's stacked copies, so the GPU
        holds one; fc_in stays FastVideo's own, the launch keeps it repacked (dit_block.repack_fc1)"""
        g, freed = self.g, 0
        for i, b in enumerate(self.blocks):
            for packed, scales, lins in (("w_packed", "w_scales", [getattr(b.attn, n) for n in
                                                                     ("to_q", "to_k", "to_v", "to_gate_compress")]),
                                         ("w_out_packed", "w_out_scales", [b.attn.to_out]),
                                         ("w_fc2_packed", "w_fc2_scales", [b.ff.fc_out])):
                w, sf, r, q = getattr(g, packed)[i], getattr(g, scales)[i], 0, 0
                for l in lins:  # rows of each linear, in the order block_weights concatenates them
                    ow, osf = l._nvfp4_weight, l._nvfp4_weight_scale
                    nw, ns = ow.shape[0], osf.numel() // 512
                    new_w, new_sf = w[r:r + nw], sf[q:q + ns]
                    assert torch.equal(new_w, ow.view(torch.uint8)) and torch.equal(new_sf.reshape(-1), osf.view(torch.uint8).reshape(-1))
                    l._nvfp4_weight = new_w.view(ow.dtype).view(ow.shape)
                    l._nvfp4_weight_scale = new_sf.view(osf.dtype).view(osf.shape)
                    freed += ow.numel() * ow.element_size() + osf.numel() * osf.element_size()
                    r, q = r + nw, q + ns
                assert r == w.shape[0] and q == sf.shape[0]
        return freed

    @torch.no_grad()
    def block(self, module, x, temb, adaln_indices, rotary_emb, seq_len):
        first = module is self.blocks[0]
        meta = minimax_h3.get_forward_context().attn_metadata
        key = (tuple(meta.variable_block_sizes.tolist()), meta.video_tile_spans, float(meta.VSA_sparsity)) if first else None
        if first and key != self.key:  # in the warmup, so the arms do not time it
            t0 = time.time()
            self.g = None
            self.build(meta, self.inputs(meta, x, temb, adaln_indices, rotary_emb))
            self.key, self.build_s = key, time.time() - t0
            print(f"dit megakernel: {len(self.blocks)} blocks, {self.g.instructions.shape[1]} instructions per SM, "
                  f"built in {self.build_s:.0f} s", flush=True)
        if self.arm == "fastvideo":
            return _BLOCK(module, x, temb, adaln_indices, rotary_emb, seq_len)
        if not first:
            return x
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

    def launch(self, meta, x, temb, adaln_indices, rotary_emb, layers=None, timings=None):
        inputs = self.inputs(meta, x, temb, adaln_indices, rotary_emb)
        pads = {"x": 0, "adaln_index": inputs["adaln_table"].shape[1] - 1, "rope_cos": 0, "rope_sin": 0}
        for name, t in inputs.items():  # the blocks keep x, its table rows and rope on compact rows (no pad rows)
            setattr(self.g, name, self.compact(t, pads[name]) if name in pads else t)
        if layers is not None:  # the first layers only: each SM's queue cut after them
            full = self.g.instructions, self.g.timings
            self.g.instructions = first_layers(self.g, layers)
            self.g.timings = full[1] if timings is None else timings
        self.mk.h3(*self.g.args(), stream=torch.cuda.current_stream())
        if layers is not None:
            self.g.instructions, self.g.timings = full
        packed = self.g.tile_rows.long()[meta.untile_combined_index]  # compact row of each packed row
        return self.g.x.index_select(0, packed)[None].to(x.dtype)

    def compact(self, t, pad):
        """tile-order rows -> the compact rows the blocks run on, padded to whole 128-row tiles"""
        row_map = self.g.row_map.long()
        out = t.new_full((self.g.x.shape[0], *t.shape[1:]), pad)
        out[:row_map.numel()] = t[row_map]
        return out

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

        first = first_layers(self.g, 1)
        sms, per_layer = first.shape[:2]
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
        t, ins = timings.cpu(), first.cpu()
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
                "check_s": self.check_s, "dit_checks": self.checks}
