"""Test for block-sparse FP4 attention: one AttnSparse per (head, 128-row query block)
Reference: SageAttention3's sparse FP4 kernel (attn_qat_infer in fastvideo-kernel), what FastVideo's
VSA-H3 FP4 path calls (fastvideo/models/dits/minimax_h3_vsa_fp4.py:59). Both kernels read the same
quantized Q/K/V, so their outputs differ only in fp32 accumulation order.
"""

import math
import struct
import sys

import torch

from norm1 import build, gpu_ms  # also puts megakernel/src on sys.path, so keep it first
import attn_qat_infer.api as api
from instructions import AttnSparse, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

HEADS, D = 56, 128
TILE, BLOCK = 64, 128
PREFIX_TILES = 7  # dense query and key tiles in front of the video, ceil(414 audio tokens / 64)
TOKENS_PER_TILE = 37710 / 668  # H3 at 768p: 668 VSA tiles for 37710 tokens, edge tiles are partial
SPARSITY = 0.875


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


# Sage3: softmax_scale = (64 * 2) ** -0.5 as a float, times M_LOG2E in double (api.cu:145)
SCALE_LOG2 = f32(f32(D ** -0.5) * 1.44269504088896340736)


def tile_layout(tokens, gen):
    """Valid tokens per 64-token tile, VSA style: every tile non-empty, the shortfall spread over random tiles"""
    n_tiles = max(math.ceil(tokens / TOKENS_PER_TILE), math.ceil(tokens / TILE))
    valid = torch.full((n_tiles,), TILE, dtype=torch.int32)
    deficit = n_tiles * TILE - tokens
    order = (torch.randperm(n_tiles - 1, generator=gen) + 1).tolist() or [0]
    for t in order:
        cut = min(deficit, TILE - 16 if t else TILE - 1)
        valid[t] -= cut
        deficit -= cut
        if deficit == 0:
            break
    return valid


def tile_mask(n_tiles, sparsity, gen):
    """[1, H, T, T] VSA-H3 style selection: prefix query tiles dense, every query keeps the prefix keys,
    the rest keep a random top (1 - sparsity) of key tiles"""
    keep = max(1, round((1 - sparsity) * n_tiles))
    scores = torch.rand(HEADS, n_tiles, n_tiles, generator=gen).cuda()
    mask = torch.zeros(HEADS, n_tiles, n_tiles, dtype=torch.bool, device="cuda")
    mask.scatter_(-1, scores.topk(keep, dim=-1).indices, True)
    prefix = min(PREFIX_TILES, n_tiles)
    mask[:, :, :prefix] = True
    mask[:, :prefix, :] = True
    return mask[None]


def masked_reference(q, k, v, mask, valid, heads):
    """fp32 attention with the token-level mask, first `heads` heads; [heads, rows, D]"""
    rows = q.shape[1]
    tile = torch.arange(rows, device="cuda") // TILE
    key_ok = (torch.arange(rows, device="cuda") % TILE) < valid.cuda()[tile.clamp_max(len(valid) - 1)]
    key_ok &= tile < len(valid)
    out = []
    for h in range(heads):
        allowed = mask[0, h][tile.clamp_max(len(valid) - 1)][:, tile.clamp_max(len(valid) - 1)] & key_ok[None]
        s = (q[0, :, h].float() @ k[0, :, h].float().T) * D ** -0.5
        out.append(torch.softmax(s.masked_fill(~allowed, -torch.inf), dim=-1) @ v[0, :, h].float())
    return torch.stack(out)


def run(mk, tokens, sparsity, seed=0):
    gen = torch.Generator().manual_seed(seed)
    valid = tile_layout(tokens, gen)
    n_tiles = len(valid)
    mask = tile_mask(n_tiles, sparsity, gen)
    q2k_idx, q2k_num, kv_valid, q2k_quad = api.vsa_tile_mask_to_fp4_blocks(mask, TILE, valid.cuda(), validate=True)
    m_blocks = q2k_num.shape[-1]
    rows = m_blocks * BLOCK

    # q/k/v in tile order, [1, rows, H, D] like the projections produce; pad rows stay zero
    token_row = torch.cat([t * TILE + torch.arange(int(n)) for t, n in enumerate(valid.tolist())]).cuda()
    qkv = torch.zeros(3, 1, rows, HEADS, D, device="cuda", dtype=torch.bfloat16)
    qkv[:, :, token_row] = torch.randn(3, 1, tokens, HEADS, D, device="cuda").to(torch.bfloat16)
    q, k, v = qkv

    qf, qs = api.scale_and_quant_fp4(q.transpose(1, 2))
    kf, ks = api.scale_and_quant_fp4_permute(k.transpose(1, 2))
    vf, vs = api.scale_and_quant_fp4_transpose(v.transpose(1, 2))
    delta_s = api._zero_delta_s(1, HEADS, rows, q.device)

    out = torch.zeros(HEADS, rows, D, device="cuda", dtype=torch.bfloat16)
    globs = H3Globals(device=q.device,
                      attn_q=qf[0], attn_q_scales=qs[0].view(torch.uint8).reshape(-1, 512),
                      attn_k=kf[0], attn_k_scales=ks[0].view(torch.uint8).reshape(-1, 512),
                      attn_vt=vf[0], attn_vt_scales=vs[0].view(torch.uint8).reshape(-1, 512),
                      q2k_idx=q2k_idx[0], q2k_num=q2k_num[0], q2k_quad=q2k_quad[0].to(torch.uint8), kv_valid=kv_valid,
                      attn_out=out)

    # one AttnSparse per (head, query block); cost = blocks visited, so "wave" balances SMs by work
    num = q2k_num[0].cpu()
    nodes = [DAG_Node(AttnSparse(h, m, f32_bits(SCALE_LOG2), int(num[h, m])), [])
             for h in range(HEADS) for m in range(m_blocks)]
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    queues = assign_to_sms("wave", schedule=schedule)
    tensorize_instructions(globs, queues)
    sm_cost = torch.tensor([sum(i.cost(globs) for i in qu) for qu in queues])

    run_mk = lambda: mk.h3(*globs.args())
    sage_kernel = lambda: api.blockscaled_fp4_attn_sparse((qf, qs), (kf, ks), (vf, vs), delta_s, rows, q2k_idx, q2k_num,
                                                          kv_valid, q2k_quad, False, True, True)[0]
    sage_full = lambda: api.sageattn_blackwell_sparse_bshd(q, k, v, q2k_idx, q2k_num, kv_valid, q2k_quad,
                                                           validate=False)
    run_mk()
    ref = sage_kernel()[0]
    torch.cuda.synchronize()

    ours, ref = out[:, token_row].float(), ref[:, token_row].float()
    diff = ours - ref
    max_err = (diff.abs().max() / ref.abs().max()).item()
    rel_l2 = (diff.norm() / ref.norm()).item()
    ok = max_err < 2e-2 and rel_l2 < 5e-3 and bool(torch.isfinite(ours).all())
    line = (f"tokens={tokens:6d}  sparsity={sparsity:.3f}  q_blocks={m_blocks:4d}  instructions={len(nodes):6d}  "
            f"blocks/q={q2k_num.float().mean().item():6.1f}  max_err/max_ref={max_err:.2e}  rel_l2={rel_l2:.2e}")
    if rows <= 8192:  # exact attention check on 4 heads: catches errors shared by both FP4 kernels
        exact = masked_reference(q, k, v, mask, valid, 4)[:, token_row]
        cos = lambda a: torch.nn.functional.cosine_similarity(a.flatten(), exact.flatten(), dim=0).item()
        line += f"  cos(ours, fp32)={cos(ours[:4]):.5f}  cos(sage3, fp32)={cos(ref[:4]):.5f}"
    print(line + f"  {'PASS' if ok else 'FAIL'}")
    print(f"    sm load (blocks): max={sm_cost.max().item():.0f}  mean={sm_cost.mean().item():.1f}")

    blocks = q2k_num.sum().item()
    timing = {"tokens": tokens, "sparsity": sparsity, "blocks": blocks, "ours": gpu_ms(run_mk),
              "sage_kernel": gpu_ms(sage_kernel), "sage_full": gpu_ms(sage_full)}
    return ok, timing


def main():
    mk = build()
    # rows sweep at H3's sparsity, then a sparsity sweep at the real H3 sequence (37296 video + 414 audio)
    if len(sys.argv) > 1:  # e.g. `attn_sparse.py 37710 0.875` for ncu
        cases = [(int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else SPARSITY)]
    else:
        cases = [(t, SPARSITY) for t in (300, 4096, 37710, 75420)] + [(37710, s) for s in (0.0, 0.5, 0.95)]
    results = [run(mk, t, s) for t, s in cases]

    print("\ntime per call (ms); sage3 kernel = same quantized inputs, sage3 full = + Q/K/V FP4 quant (FastVideo's call)")
    print(f"{'tokens':>6}  {'sparsity':>8}  {'ours':>8}  {'sage3':>8}  {'full':>8}  {'TFLOPS':>7}  "
          f"{'vs sage3':>8}  {'vs full':>7}")
    for _, t in results:
        tflops = 4 * BLOCK * BLOCK * D * t["blocks"] / (t["ours"] * 1e9)  # QK^T + PV over the visited blocks
        print(f"{t['tokens']:>6}  {t['sparsity']:>8.3f}  {t['ours']:>8.3f}  {t['sage_kernel']:>8.3f}  "
              f"{t['sage_full']:>8.3f}  {tflops:>7.0f}  {t['sage_kernel'] / t['ours']:>7.2f}x  "
              f"{t['sage_full'] / t['ours']:>6.2f}x")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
