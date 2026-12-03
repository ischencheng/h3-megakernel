"""Test for one whole DiT block in one launch (dit_block.py), random weights
Runs the block up to each stage (stop_after_op) and compares the stage's output with FastVideo's op on the inputs that
our stage read. An op that did not wait for its producers read zeros or partial data, so it fails its own stage
"""

import sys
from dataclasses import replace

import attn_qat_infer.api as api
import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _pool_tiles
from fastvideo.models.dits.minimax_h3 import _gated_residual
from fastvideo.models.dits.minimax_h3_fusions import fused_rmsnorm_modulate
from fastvideo.models.dits.minimax_h3_fusions.qknorm_rope import fused_qknorm_rope
from fastvideo.models.dits.minimax_h3_fusions.swiglu import minimax_h3_swiglu
from flashinfer import fp4_quantize, mm_fp4

from norm1 import build, gpu_ms  # also puts megakernel/src on sys.path, so keep it before the imports below
from dit_block import D, H, HEADS, DitBlock, build_layers, random_model
from instructions import GemmQkv
from scheduler import assign_to_sms, tensorize_instructions

EPS = 1e-5
ALL_STAGES = ["norm1", "qkv", "pool", "quant", "select", "sparse", "gate", "out", "norm2", "fc1", "fc2"]
OPCODES = dict(zip(ALL_STAGES, [3, 9, 5, 6, 7, 8, 13, 10, 3, 11, 12]))  # h3.cuh; norm1 and norm2 differ in word 5
# with the fused QKV epilogue there are no pool and quant ops; the checks keep its bf16 q, k, v (FUSE_POOL_QUANT only)
STAGES = [st for st in ALL_STAGES if not (DitBlock.FUSED and st in ("pool", "quant"))]


class FastVideoOps:
    """FastVideo's ops of one block, on the weights of a DitBlockModel and tokens in tile order"""

    def __init__(self, model):
        self.m = model
        self.rows, self.tiles = model.x.shape[0], model.tile_sizes.numel()
        self.row_tile = torch.arange(self.rows, device="cuda") // 64
        self.table = model.adaln_table.split(H, dim=1)  # shift, scale, gate of attention, then of the MLP

    def quantize(self, t, linear):  # the input quantize of a linear
        return fp4_quantize(t, torch.tensor([self.m.linears[linear].input_gsf], device="cuda"))

    def linear(self, name, packed, scales):
        l = self.m.linears[name]
        alpha = torch.tensor([1.0 / (l.input_gsf * l.gsf)], device="cuda", dtype=torch.float32)
        return mm_fp4(packed, l.packed.T, scales.reshape(packed.shape[0], -1), l.scales.reshape(l.packed.shape[0], -1).T,
                      alpha, torch.bfloat16, None, backend="cutlass")

    def norm(self, x, which):  # 0 = norm1, 1 = norm2
        shift, scale = self.table[3 * which], self.table[3 * which + 1]
        return fused_rmsnorm_modulate(x, self.m.norm2 if which else self.m.norm1, scale, shift, self.m.adaln_index, EPS)

    def qkv(self, packed, scales):  # q, k, v, gate as [1, rows, heads, 128]
        q, k, v, gate = (self.linear(n, packed, scales).view(1, self.rows, HEADS, D)
                         for n in ("to_q", "to_k", "to_v", "to_gate_compress"))
        cos, sin = self.m.rope_cos, self.m.rope_sin
        return (fused_qknorm_rope(q, self.m.norm_q, cos, sin, EPS), fused_qknorm_rope(k, self.m.norm_k, cos, sin, EPS),
                v, gate)

    def pool(self, t):  # [1, heads, tiles, 128]
        return _pool_tiles(t.view(1, self.rows, HEADS, D)[:, :self.tiles * 64], self.m.tile_sizes, 64)

    def select(self, q_pooled, k_pooled):  # scores and (q2k_idx, q2k_num, kv_valid, q2k_quad)
        m = self.m
        scores = torch.matmul(q_pooled, k_pooled.transpose(-2, -1)) / D ** 0.5
        mask = _build_block_mask(scores, m.prefix, m.sparsity, True, m.video_spans, (m.sparsity,) * len(m.video_spans))
        return scores, api.vsa_tile_mask_to_fp4_blocks(mask, 64, m.tile_sizes)

    def quant(self, q, k, v):
        q, k, v = (t.view(1, self.rows, HEADS, D).transpose(1, 2) for t in (q, k, v))
        return api.scale_and_quant_fp4(q), api.scale_and_quant_fp4_permute(k), api.scale_and_quant_fp4_transpose(v)

    def sparse(self, qkv_fp4, lists):  # [heads, rows, 128]
        idx, num, valid, quad = lists
        delta_s = api._zero_delta_s(1, HEADS, self.rows, idx.device)
        return api.blockscaled_fp4_attn_sparse(*qkv_fp4, delta_s, self.rows, idx, num, valid, quad, False, True, True)[0][0]

    def gate(self, attn_out, gate, scores, v_pooled):  # attn_out + gate * coarse, [rows, 7168]
        coarse = (torch.softmax(scores, dim=-1) @ v_pooled).view(HEADS, self.tiles, D).permute(1, 0, 2)
        coarse = torch.nn.functional.pad(coarse, (0, 0, 0, 0, 0, self.rows // 64 - self.tiles)).to(torch.bfloat16)
        coarse = coarse.index_select(0, self.row_tile).float()
        o = attn_out.transpose(0, 1).float() + coarse * gate.view(self.rows, HEADS, D).float()
        return o.to(torch.bfloat16).reshape(self.rows, HEADS * D)

    def residual(self, x, branch, which):  # 0 = attention, 1 = MLP
        return _gated_residual(x, self.table[3 * which + 2], self.m.adaln_index, branch)

    def block(self):
        x = self.m.x
        q, k, v, gate = self.qkv(*self.quantize(self.norm(x, 0), "to_q"))
        scores, lists = self.select(self.pool(q), self.pool(k))
        attn_out = self.sparse(self.quant(q, k, v), lists)
        o = self.gate(attn_out, gate, scores, self.pool(v))
        x = self.residual(x, self.linear("to_out", *self.quantize(o, "to_out")), 0)
        act = minimax_h3_swiglu(self.linear("fc_in", *self.quantize(self.norm(x, 1), "fc_in")))
        return self.residual(x, self.linear("fc_out", *self.quantize(act, "fc_out")), 1)


def match(a, b):  # fraction of equal bytes
    return (a.reshape(-1).view(torch.uint8) == b.reshape(-1).view(torch.uint8)).float().mean().item()


def rel_l2(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return ((a - b).norm() / b.norm()).item()


def check(stage, g, fv, x_mid):
    """{name: (value, ok)} for the outputs of `stage`. g = our buffers after it, x_mid = x between attention and MLP"""
    m = fv.m
    same = lambda a, b, least=0.999: (match(a, b), match(a, b) >= least)
    near = lambda a, b, most: (rel_l2(a, b), rel_l2(a, b) <= most)
    if stage in ("norm1", "norm2"):
        which = int(stage == "norm2")
        packed, scales = fv.quantize(fv.norm(g.x, which), "fc_in" if which else "to_q")
        return {"packed": same(g.packed, packed), "scales": same(g.scales, scales)}
    if stage == "qkv":
        out = {n: near(getattr(g, n), ref, 1e-2) for n, ref in zip(("q", "k", "v", "gate"), fv.qkv(g.packed, g.scales))}
        if DitBlock.FUSED:
            out.update(check("pool", g, fv, x_mid))
            out.update(check("quant", g, fv, x_mid))
        return out
    if stage == "pool":
        return {n: near(getattr(g, f"{n}_pooled"), fv.pool(getattr(g, n)), 1e-5) for n in "qkv"}
    if stage == "quant":
        refs = fv.quant(g.q, g.k, g.v)
        return {f"{n}_{part}": same(getattr(g, f"{n}_{part}"), t, 1.0)
                for n, ref in zip("qkv", refs) for part, t in zip(("fp4", "sf"), ref)}
    if stage == "select":
        scores, (idx, num, _, quad) = fv.select(g.q_pooled[None], g.k_pooled[None])
        rows = (g.q2k_num == num[0]) & (g.q2k_idx == idx[0]).all(-1) & (g.q2k_quad == quad[0]).all(-1)
        lists = rows.float().mean().item()  # not exactly 1.0: near ties in the top-k
        return {"scores": near(g.vsa_scores, scores, 1e-4), "lists": (lists, lists >= 0.99)}
    if stage == "sparse":
        lists = (g.q2k_idx[None], g.q2k_num[None], g.kv_valid, g.q2k_quad[None])
        valid = torch.arange(fv.rows, device="cuda") % 64 < g.kv_valid[fv.row_tile]  # pad rows are never used
        return {"attn_out": near(g.attn_out[:, valid], fv.sparse(fv.quant(g.q, g.k, g.v), lists)[:, valid], 5e-3)}
    if stage == "gate":
        packed, scales = fv.quantize(fv.gate(g.attn_out, g.gate, g.vsa_scores, g.v_pooled), "to_out")
        return {"o_packed": same(g.o_packed, packed, 0.99), "o_scales": same(g.o_scales, scales, 0.99)}
    if stage == "fc1":
        packed, scales = fv.quantize(minimax_h3_swiglu(fv.linear("fc_in", g.packed, g.scales)), "fc_out")
        return {"ffn_packed": same(g.ffn_packed, packed), "ffn_scales": same(g.ffn_scales, scales)}
    # out and fc2: error of the update, not of x, which would hide it
    before, name, packed, scales = ((m.x, "to_out", g.o_packed, g.o_scales) if stage == "out" else
                                    (x_mid, "fc_out", g.ffn_packed, g.ffn_scales))
    ref = fv.residual(before, fv.linear(name, packed, scales), int(stage == "fc2"))
    return {"update": near(g.x.float() - before.float(), ref.float() - before.float(), 1e-2)}


def print_timeline(g, launch):
    """When each stage ran in one launch and what the SMs spent on it, from the cycle counts in globs.timings
    (slots in megakernel/include/util.cuh: consumer warp w 11 + 2w / 12 + 2w, storer end 10, wait for producers done 45)"""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    launch()
    end.record()
    torch.cuda.synchronize()
    total = start.elapsed_time(end)

    t, ins = g.timings.cpu().double(), g.instructions.cpu()  # [SMs, instructions, slots]
    first, last = t[..., 11:27:2].amin(-1), t[..., 12:28:2].amax(-1)  # consumers pick the instruction up, finish it
    ready = torch.maximum(first, t[..., 45])  # producers done; slot 45 is 0 if the instruction waits on nothing
    done = torch.maximum(last, t[..., 10])
    ms = total / done[ins[..., 0] != 0].max().item()  # per cycle: the last instruction ends when the launch does
    sms = t.shape[0]

    print(f"\n  timeline of one launch, {total:.3f} ms. work / wait = average per SM; wait = consumers idle until the producers finish")
    print(f"  {'stage':>6}  {'ops':>6}  {'first start':>11}  {'last end':>8}  {'work':>7}  {'wait':>7}  {'work %':>6}")
    work_sum = wait_sum = 0.0
    for stage in STAGES:
        mask = ins[..., 0] == OPCODES[stage]
        if stage in ("norm1", "norm2"):
            mask &= ins[..., 5] == int(stage == "norm2")
        work = (last - ready)[mask].sum().item() * ms / sms
        wait = (ready - first)[mask].sum().item() * ms / sms
        work_sum, wait_sum = work_sum + work, wait_sum + wait
        print(f"  {stage:>6}  {int(mask.sum()):>6}  {ready[mask].min().item() * ms:>11.3f}  {done[mask].max().item() * ms:>8.3f}  "
              f"{work:>7.3f}  {wait:>7.3f}  {100 * work / total:>5.1f}%")
    print(f"  {'total':>6}  {'':>6}  {'':>11}  {total:>8.3f}  {work_sum:>7.3f}  {wait_sum:>7.3f}  {100 * work_sum / total:>5.1f}%"
          f"   (rest: {total - work_sum - wait_sum:.3f} ms between instructions and after an SM's last one)", flush=True)


def run(mk, name, sizes):
    model = random_model(**sizes)
    fv = FastVideoOps(model)
    print(f"\n{name}: rows={fv.rows}  tiles={fv.tiles}  prefix={model.prefix}", flush=True)
    ok, x_mid = True, None
    fused = DitBlock.FUSED
    DitBlock.FUSED = fused & GemmQkv.FUSE_POOL_QUANT  # keep the bf16 q, k, v to check them
    for stage in STAGES:
        schedule = g = None  # free the last stage's buffers
        schedule = DitBlock.build(model, stop_after_op=stage)  # fresh zero buffers, so stale data cannot hide a missing wait
        g = schedule.globs
        tensorize_instructions(g, assign_to_sms("rr", schedule=schedule))
        print(f"  {stage:6s} ops={len(schedule.dag_nodes):6d}  ", end="", flush=True)  # before the launch: a hang names its stage
        launch = lambda: mk.h3(*g.args())
        launch()
        torch.cuda.synchronize()
        if stage == "out":
            x_mid = g.x.clone()
        results = check(stage, g, fv, x_mid)
        passed = all(good for _, good in results.values())
        ok &= passed
        print("  ".join(f"{n}={v:.6g}" for n, (v, _) in results.items()), " PASS" if passed else " FAIL", flush=True)

    # whole block test compared to FastVideo's
    ref = fv.block()
    print(f"  end to end: rel_l2 of the block's update = {rel_l2(g.x.float() - model.x.float(), ref.float() - model.x.float()):.2e}")

    DitBlock.FUSED = fused  # time the schedule the model runs
    if fused != fused & GemmQkv.FUSE_POOL_QUANT:
        x_checked = g.x.clone()
        schedule = g = None
        schedule = DitBlock.build(model)
        g = schedule.globs
        tensorize_instructions(g, assign_to_sms("rr", schedule=schedule))
        launch = lambda: mk.h3(*g.args())
        launch()
        torch.cuda.synchronize()
        print(f"  production schedule (no bf16 q, k, v): x equal to the checked run: {torch.equal(g.x, x_checked)}")
        ok &= torch.equal(g.x, x_checked)

    def ours():
        g.x.copy_(model.x)  # x is updated in place, so start every launch from the same input
        launch()
    timing = {"case": name, "ours": gpu_ms(ours), "fastvideo": gpu_ms(fv.block)}
    g.x.copy_(model.x)
    print_timeline(g, launch)
    return ok, timing


def run_layers(mk, layers=3):
    """Several blocks in one launch must give exactly what one launch per block gives"""
    models = [random_model(seed=i) for i in range(layers)]
    x = models[0].x.clone()
    separate = []
    for m in models:
        schedule = DitBlock.build(replace(models[0], linears=m.linears, norm1=m.norm1, norm2=m.norm2, norm_q=m.norm_q,
                                          norm_k=m.norm_k, adaln_table=m.adaln_table))
        schedule.globs.x = x  # every block updates the same x
        tensorize_instructions(schedule.globs, assign_to_sms("rr", schedule=schedule))
        separate.append(schedule.globs)
    g = build_layers(models)
    print(f"\n{layers} layers in one launch, {g.instructions.shape[1]} instructions per SM", flush=True)

    def one_by_one():
        x.copy_(models[0].x)
        for s in separate:
            mk.h3(*s.args())

    def one_launch():
        g.x.copy_(models[0].x)
        mk.h3(*g.args())
    one_by_one()
    one_launch()
    torch.cuda.synchronize()
    ok = torch.equal(g.x, x) and bool(torch.isfinite(x).all())
    print(f"  x differs in {int((g.x != x).sum())} of {x.numel()} values  {'PASS' if ok else 'FAIL'}")
    print(f"  one launch {gpu_ms(one_launch):.3f} ms, {layers} launches {gpu_ms(one_by_one):.3f} ms", flush=True)
    return ok


def main():
    cases = {"small": dict(text=100, audio=50, video=(4, 8, 8)),  # 7 tiles: partial tiles and an odd count
             "1344x768": {}}
    mk = build()
    if sys.argv[1:2] == ["layers"]:  # "layers" or "layers 5"
        raise SystemExit(0 if run_layers(mk, *map(int, sys.argv[2:])) else 1)
    results = [run(mk, name, cases[name]) for name in (sys.argv[1:] or cases)]

    print("\ntime per block (ms), FastVideo = the same ops one by one on the same padded rows (it runs the MLP without padding)")
    print(f"{'case':>10}  {'ours':>8}  {'fastvideo':>9}  {'speedup':>7}")
    for _, t in results:
        print(f"{t['case']:>10}  {t['ours']:>8.3f}  {t['fastvideo']:>9.3f}  {t['fastvideo'] / t['ours']:>6.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
