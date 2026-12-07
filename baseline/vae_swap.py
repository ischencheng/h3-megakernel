# swaps the video decoder's blocks for the eight fused kernels (vae_fused.py) or for its 26 blocks in one launch of the
# h3 megakernel (megakernel/src/decoder.py); fastvideo compiles the decoder forward, so the fused and megakernel arms
# run a copy of it, eagerly, for each _decode_clip call
import functools
import math
import os
import sys
import time
from itertools import groupby
from pathlib import Path

import torch
from fastvideo.models.vaes import minimax_h3_video as vae

import vae_fused

sys.path.insert(0, "/root/h3mk/megakernel/src" if Path("/root/h3mk").exists()
                else str(Path(__file__).resolve().parents[1] / "megakernel" / "src"))
from build import build
from decoder import decoder_rows
from instructions import DEC_BLOCKS, H3Globals
from scheduler import set_queues

ARMS = ("fastvideo", "fused", "megakernel")
_DECODE_CLIP = vae.AutoencoderKLMiniMaxH3._decode_clip
H, F = vae_fused.HIDDEN, 4 * vae_fused.HIDDEN


# rel_l2 = ||y - ref|| / ||ref||, max_over_rms = max|y - ref| / rms(ref)
def error_stats(y, ref):
    diff = y.float() - ref
    rms = ref.pow(2).mean().sqrt().item()
    return {"rel_l2": diff.norm().item() / ref.norm().item(), "max_over_rms": diff.abs().max().item() / rms}


# every stat within factor times the serving path's own error
def passes(stats, bar, factor=2.0):
    for key, value in stats.items():
        if not math.isfinite(value) or value > factor * bar[key]:
            return False
    return True


# tiles and tokens of the blocks' input, for a decoder input of [tiles, channels, frames, height, width]
def decoder_shape(dec, x):
    return x.shape[0], x.shape[2] * x.shape[3] * x.shape[4] + dec.num_register_tokens + 1


@functools.cache
def mk_ext():
    return build(verbose=False)


class Decoder:

    def __init__(self, blocks):
        assert len(blocks) == DEC_BLOCKS
        dev = blocks[0].norm1.weight.device
        packed = [vae_fused.Packed(b) for b in blocks]
        # qkv, out and w1 rows of each block, then every block's w2; scales and biases follow the same order
        self.weights = {
            "dec_w": torch.cat([torch.cat([p.w_qkv, p.w_out, p.w1]) for p in packed]).view(torch.uint8),
            "dec_w_ffn": torch.cat([p.w2 for p in packed]).view(torch.uint8),
            "dec_wscale": torch.cat([torch.cat([p.s_qkv, p.s_out, p.s1]) for p in packed] + [p.s2 for p in packed]),
            "dec_wbias": torch.cat([torch.cat([p.b_qkv, p.b_out, p.b1]) for p in packed] + [p.b2 for p in packed]),
            "dec_norm": torch.stack([w for p in packed for w in (p.norm1, p.norm2)]),
            "dec_gate": torch.stack([w for p in packed for w in (p.gate1, p.gate2)]),
        }
        self.eps = ([(p.eps1, p.eps2) for p in packed], [p.qk_eps for p in packed])
        self.device = dev
        self.runs = {}  # (tiles, tokens) -> globals with the instructions for that shape

    def buffers(self, tiles, tokens):
        rows, dev = tiles * tokens, self.device
        half = lambda *shape: torch.empty(*shape, dtype=torch.half, device=dev)
        return dict(dec_q=half(2 * tiles, tokens, 32, 64), dec_k=half(2 * tiles, tokens, 32, 64),
                    dec_v=half(2 * tiles, tokens, 32, 64), dec_o=half(tiles, tokens, 32, 64), dec_h=half(rows, F),
                    dec_a=torch.empty(rows, H, dtype=torch.uint8, device=dev), dec_s=torch.empty(rows, device=dev),
                    dec_a_ffn=torch.empty(rows, F, dtype=torch.uint8, device=dev),
                    dec_s_ffn=torch.empty(rows, device=dev))

    def build(self, tiles, tokens, blocks=DEC_BLOCKS, timings=False):
        """globals for the first `blocks` blocks; timings: keep every instruction's cycle counts"""
        globs = H3Globals(device=self.device, **self.weights, **self.buffers(tiles, tokens))
        # blocks 0 and 1 round robin, block 1 copied for the later blocks (decoder.decoder_rows)
        set_queues(globs, *decoder_rows(globs, tiles, tokens, blocks, *self.eps), timings=timings)
        return globs

    def prepare(self, tiles, tokens):
        if (tiles, tokens) not in self.runs:
            self.runs[tiles, tokens] = self.build(tiles, tokens)
        return self.runs[tiles, tokens]

    @torch.no_grad()
    def launch(self, globs, x, rotary_emb):
        rows = x.shape[0] * x.shape[1]
        globs.dec_x = x.view(rows, H)
        globs.dec_cos, globs.dec_sin = (t.reshape(rows, vae_fused.ROTARY).float().contiguous() for t in rotary_emb)
        # args() zeroes the barriers; torch's stream, not the legacy default one
        mk_ext().h3(*globs.args(), stream=torch.cuda.current_stream())

    # x is a contiguous fp32 [tiles, tokens, 2048], updated in place
    @torch.no_grad()
    def forward(self, x, rotary_emb):
        self.launch(self.prepare(*x.shape[:2]), x, rotary_emb)
        return x


# MiniMaxH3VideoViTDecoder3d.forward with the fused blocks, or with all blocks in one megakernel launch
def decoder_forward(dec, packed, hidden_states, checker=None, mk=None, profile=None):
    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(batch_size, num_frames * height * width, num_channels)
    hidden_states = dec.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]
    register_tokens = dec.register_tokens.expand(batch_size, -1, -1)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)  # promotes to fp32
    grids = [
        2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=hidden_states.device) / size) - 1.0
        for size in (num_frames, height, width)
    ]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
    suffix_ids = position_ids.new_zeros((batch_size, dec.num_register_tokens + 1, 3))
    rotary_emb = dec.rope(torch.cat([position_ids, suffix_ids], dim=1))
    if profile is not None:
        profile(hidden_states, rotary_emb)
    if mk is not None:
        blocks_in = hidden_states.clone() if checker is not None else None
        hidden_states = mk.forward(hidden_states, rotary_emb)  # in place, like the fused blocks
        if checker is not None:
            checker.check_all(dec, packed, blocks_in, rotary_emb, hidden_states)
    for index, block in enumerate(dec.transformer_blocks if mk is None else ()):
        checked = checker is not None and index in checker.check_blocks
        block_in = hidden_states.clone() if checked else None
        # in place is safe, the concatenation above made a new fp32 tensor
        hidden_states = vae_fused.forward(block, packed[index], hidden_states, rotary_emb, inplace=True)
        if checked:
            checker.check(index, block, block_in, rotary_emb, hidden_states)
    hidden_states = dec.proj_out(dec.norm_out(hidden_states))[:, :num_patches, :]
    patch_size, patch_size_t = dec.patch_size, dec.patch_size_t
    hidden_states = hidden_states.view(batch_size, num_frames, height, width, dec.out_channels, patch_size_t,
                                       patch_size, patch_size)
    hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return hidden_states.reshape(batch_size, dec.out_channels, num_frames * patch_size_t, height * patch_size,
                                 width * patch_size)


# fastvideo's eager block a few tiles at a time: attention stays within a tile, and the whole batch in fp32
# does not fit next to the DiT megakernel's buffers
def _by_tiles(block, x, rotary_emb, tiles=4):
    def rows(t, i):
        return t[i:i + tiles] if torch.is_tensor(t) and t.shape[0] == x.shape[0] else t
    torch.cuda.empty_cache()
    return torch.cat([block(x[i:i + tiles], tuple(rows(t, i) for t in rotary_emb)).float()
                      for i in range(0, x.shape[0], tiles)])


class VaeSwap:

    def __init__(self, check_blocks=(0, 1, 13, 25)):
        # H3MK_VAE_CHECK=0 skips the checks, for memory runs
        self.check_blocks = tuple(check_blocks) if os.environ.get("H3MK_VAE_CHECK", "1") != "0" else ()
        self.packed = None
        self.mk = None
        self.checked = set()  # only the first request of each arm runs the checks
        self.profile_on = os.environ.get("H3MK_PROFILE_BLOCK") == "1"  # fastvideo_capacity.py --profile-block
        self.set_arm("fastvideo")
        swap = self
        vae.AutoencoderKLMiniMaxH3._decode_clip = lambda module, z: swap.decode_clip(module, z)

    def set_arm(self, arm):
        assert arm in ARMS, arm
        self.arm, self.checks, self.check_s, self.calls, self.clip_events = arm, [], 0.0, 0, []

    def decode_clip(self, module, z):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dec = module.decoder
        if self.packed is None:  # during the warmup, so neither the builds nor the packing are timed
            self.packed = [vae_fused.Packed(b) for b in dec.transformer_blocks]
            vae_fused.ext()
            self.mk = Decoder(dec.transformer_blocks)
            mk_ext()
        compiled = dec.__dict__.get("forward")
        profile = None
        if self.profile_on and self.arm == "megakernel" and self.calls == 1:  # a whole clip, after the warmup
            self.profile_on, profile = False, self.profile
            # FastVideo's own decode of this clip, for nsys or ncu
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            _DECODE_CLIP(module, z)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        if self.arm == "fastvideo":
            # the megakernel's instructions for each input shape are built here, outside the timed arm
            forward = compiled or type(dec).forward.__get__(dec)
            dec.forward = lambda x: (self.mk.prepare(*decoder_shape(dec, x)), forward(x))[1]
        else:
            # the first clip is one latent frame, so check on the second
            checked = self.calls == 1 and self.arm not in self.checked and self.check_blocks
            checker = self if checked else None
            mk = self.mk if self.arm == "megakernel" else None
            dec.forward = lambda x: decoder_forward(dec, self.packed, x, checker, mk, profile)
            if checked:
                self.checked.add(self.arm)
        start.record()
        try:
            out = _DECODE_CLIP(module, z)
        finally:
            if compiled is not None:
                dec.forward = compiled
            else:
                del dec.forward
        end.record()
        self.clip_events.append((start, end))
        self.calls += 1
        return out

    # block 0 of the clip above on its blocks' input, for the decoder charts (megakernel/src/tests/dec_charts.py):
    # alone in one launch with every instruction's cycle counts, each of its steps as its own launch, and all blocks
    @torch.no_grad()
    def profile(self, x, rotary_emb):
        from decoder import decoder_schedule, deps
        from instructions import H3Globals, NoOp
        from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

        tiles, tokens = x.shape[:2]
        rows, dev = tiles * tokens, x.device
        x0, work = x.clone(), torch.empty_like(x)
        cos, sin = (t.reshape(rows, vae_fused.ROTARY).float().contiguous() for t in rotary_emb)
        h3 = lambda g: mk_ext().h3(*g.args(), stream=torch.cuda.current_stream())

        def ready(g):
            g.dec_x, g.dec_cos, g.dec_sin = work.view(rows, -1), cos, sin
            return g
        one = ready(self.mk.build(tiles, tokens, 1, timings=True))
        every = ready(self.mk.build(tiles, tokens))
        bufs = self.mk.buffers(tiles, tokens)  # the steps share one set of buffers
        step_of = lambda n: (type(n.instruction).__name__, getattr(n.instruction, "linear", getattr(n.instruction, "source", 0)))
        steps = []
        for _, group in groupby(decoder_schedule(H3Globals(device=dev), tiles, tokens, 1, *self.mk.eps).dag_nodes, key=step_of):
            g = H3Globals(device=dev, **self.mk.weights, **bufs)
            nodes = [DAG_Node(deps(n.instruction), []) for n in group]
            tensorize_instructions(g, assign_to_sms("rr", schedule=Schedule(g, nodes, DAG_Node(NoOp(), []))))
            steps.append(ready(g))

        def timed(run, reps=3):  # ms of each run; the last run's outputs are kept
            out = []
            for _ in range(reps):
                work.copy_(x0)
                one.timings.zero_()
                events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                events[0].record()
                marks = run()
                events[1].record()
                torch.cuda.synchronize()
                out.append([events[0].elapsed_time(events[1])] + [a.elapsed_time(b) for a, b in zip(marks, marks[1:])])
            return out

        def stepped():
            marks = [torch.cuda.Event(enable_timing=True)]
            marks[0].record()
            for g in steps:
                h3(g)
                marks.append(torch.cuda.Event(enable_timing=True))
                marks[-1].record()
            return marks
        step_ms = timed(stepped, 5)
        step_out = work.clone()
        block_ms = timed(lambda: [h3(one)])
        same = torch.equal(work, step_out)
        t, ins = one.timings.cpu(), one.instructions.cpu()  # before timed() zeroes them again
        all_ms = timed(lambda: [h3(every)])
        out = Path(os.environ.get("OUT_DIR", "out")) / "dec_block0.pt"
        # cycles since each SM's start (megakernel/include/util.cuh): consumer warp w 11 + 2w / 12 + 2w, inputs ready 45
        torch.save({"instructions": ins, "start": t[..., 11:27:2].amin(-1), "end": t[..., 12:28:2].amax(-1),
                    "ready": t[..., 45], "tiles": tiles, "tokens": tokens, "block_ms": [r[0] for r in block_ms],
                    "steps_ms": [r[0] for r in step_ms], "step_ms": [r[1:] for r in step_ms],
                    "all_blocks_ms": [r[0] for r in all_ms], "steps_equal_block": same}, out)
        print(f"profiled decoder block 0: {tiles} tiles x {tokens} tokens, one launch {block_ms[-1][0]:.2f} ms, "
              f"one launch per step {step_ms[-1][0]:.2f} ms (same output: {same}), all blocks {all_ms[-1][0]:.2f} ms, "
              f"{out}", flush=True)
        del one, every, steps, bufs, work, x0
        torch.cuda.empty_cache()

    # ours and fastvideo's eager block on the same input, both against fp32
    @torch.no_grad()
    def check(self, index, block, block_in, rotary_emb, ours):
        torch.cuda.synchronize()
        t0 = time.time()
        fastvideo = _by_tiles(block, block_in, rotary_emb)
        ref = vae_fused.reference_fp32(block, block_in, rotary_emb)
        x = block_in.float()
        row = {"block": index, "rows": x.shape[0] * x.shape[1], "input_dtype": str(block_in.dtype),
               "branch_vs_fp32": error_stats(ours.float() - x, ref - x),
               "fastvideo_branch_vs_fp32": error_stats(fastvideo - x, ref - x),
               "branch_vs_fastvideo": error_stats(ours.float() - x, fastvideo - x),
               "out_vs_fp32": error_stats(ours.float(), ref),
               "fastvideo_out_vs_fp32": error_stats(fastvideo, ref)}
        row["passes"] = passes(row["branch_vs_fp32"], row["fastvideo_branch_vs_fp32"])
        self.checks.append(row)
        print("vae check", row, flush=True)
        del fastvideo, ref
        torch.cuda.synchronize()
        self.check_s += time.time() - t0

    # all blocks in one launch against the fused blocks on the same input, both against fastvideo's eager blocks
    @torch.no_grad()
    def check_all(self, dec, packed, blocks_in, rotary_emb, ours):
        torch.cuda.synchronize()
        t0 = time.time()
        fused, fastvideo = blocks_in.clone(), blocks_in.clone()
        for index, block in enumerate(dec.transformer_blocks):
            fused = vae_fused.forward(block, packed[index], fused, rotary_emb, inplace=True)
            fastvideo = _by_tiles(block, fastvideo, rotary_emb)
        x = blocks_in.float()
        row = {"blocks": len(dec.transformer_blocks), "rows": x.shape[0] * x.shape[1],
               "megakernel_vs_fastvideo": error_stats(ours.float() - x, fastvideo - x),
               "fused_vs_fastvideo": error_stats(fused - x, fastvideo - x),
               "megakernel_vs_fused": error_stats(ours.float() - x, fused - x)}
        row["passes"] = passes(row["megakernel_vs_fastvideo"], row["fused_vs_fastvideo"])
        self.checks.append(row)
        print("vae check", row, flush=True)
        del fused, fastvideo
        torch.cuda.synchronize()
        self.check_s += time.time() - t0

    def report(self):
        torch.cuda.synchronize()
        clips = [s.elapsed_time(e) for s, e in self.clip_events]
        return {"arm": self.arm, "decode_clip_calls": len(clips), "decode_clip_ms_total": sum(clips),
                "check_s": self.check_s, "checks": self.checks}
