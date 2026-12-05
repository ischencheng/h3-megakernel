# test for the sparse tile selection op (VSA_SELECT) against fastvideo's mask and block lists

import sys
from pathlib import Path

import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _h3_segment_tile_geometry
from fastvideo.models.dits.minimax_h3_vsa_fp4 import _api
from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parents[1]  # megakernel/src: h3.cu, instructions.py, scheduler.py
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

from instructions import H3Globals, NoOp, VsaSelect
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions


# must match megakernel/src/h3.cuh
HEADS, HEAD_DIM, TILE = 56, 128, 64
VIDEO = (37, 24, 42)  # 1344x768 5 s video as a token grid
# (name, text rows, audio rows, sparsity, exempt, write scores)
CASES = [
    ("exempt", 214, 200, 0.8, True, False),
    ("odd tiles", 150, 200, 0.8, True, True),  # 667 tiles: the last block pairs a tile with a pad
    ("compete", 214, 200, 0.8, False, False),  # prefix columns compete in one top-k
    ("dense", 214, 200, 0.0, True, False),     # dense steps and layers
]


def build():
    return load(
        name="h3_mk",
        sources=[str(SRC / "h3.cu")],
        extra_include_paths=[
            str(SRC),
            str(ROOT / "megakernel" / "include"),
            str(ROOT / "ThunderKittens" / "include"),
            "/FastVideo/fastvideo-kernel/include/cutlass/include",  # CUTLASS v4.3.0
        ],
        extra_cuda_cflags=[
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-DKITTENS_HOPPER",  # TMA + mbarrier ops; sm_120 has no tcgen05, so no KITTENS_BLACKWELL
            "-gencode=arch=compute_120a,code=sm_120a",
            "--expt-extended-lambda",
            "--expt-relaxed-constexpr",
            "-Xcompiler=-fno-strict-aliasing",
            "-Xcompiler=-Wno-psabi",
        ],
        extra_cflags=["-std=c++20"],
        extra_ldflags=["-lcuda"],
        verbose=True,
    )


def make_schedule(globs, blocks, flags, prefix, spans):
    # one VsaSelect per head and 8 query blocks, no dependencies
    nodes = [DAG_Node(VsaSelect(h, b, flags, prefix, spans), []) for h in range(HEADS) for b in range(0, blocks, 8)]
    end = DAG_Node(NoOp(), nodes)  # sink node; Schedule requires one
    return Schedule(globs, nodes, end)


def lists_to_mask(idx, num, quad, blocks):
    # [H, blocks, blocks] lists -> [H, 2 blocks, 2 blocks] tile mask, to compare selections
    listed = torch.arange(blocks, device="cuda")[None, None, :] < num[..., None]
    mask = torch.zeros(HEADS, blocks, 2, blocks, 2, dtype=torch.bool, device="cuda")
    for bit, (rh, ch) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        on = listed & ((quad.int() >> bit) & 1).bool()
        h, m, p = on.nonzero(as_tuple=True)
        mask[h, m, rh, idx.long()[h, m, p], ch] = True
    return mask.view(HEADS, 2 * blocks, 2 * blocks)


def near_ties(mask, ref_mask, scores, tiles, spans):
    # every tile picked by only one side must score within 1e-5 of its region's k-th best
    h, r, c = (mask[:, :tiles, :tiles] != ref_mask[:, :tiles, :tiles]).nonzero(as_tuple=True)
    worst = 0.0
    for hi, ri, ci in zip(h.tolist(), r.tolist(), c.tolist()):
        lo, end, k = next(((s, e, k) for s, e, k in spans if s <= ci < e), (0, tiles, tiles))
        kth = scores[hi, ri, lo:end].topk(k).values[-1]
        worst = max(worst, ((scores[hi, ri, ci] - kth).abs() / kth.abs().clamp_min(1e-6)).item())
    return h.numel(), worst < 1e-5


def run(mk, api, name, text, audio, sparsity, exempt, write_scores):
    _, sizes, _, prefix, _, video_spans = _h3_segment_tile_geometry((text, audio, VIDEO), torch.device("cuda"), (4, 4, 4))
    tiles = sizes.numel()
    blocks = (tiles + 1) // 2
    flags, spans = VsaSelect.spans_for(tiles, prefix, video_spans, (sparsity,) * len(video_spans), sparsity, exempt)
    flags |= VsaSelect.SCORES if write_scores else 0

    q_pooled = torch.randn(HEADS, tiles, HEAD_DIM, device="cuda")
    k_pooled = torch.randn(HEADS, tiles, HEAD_DIM, device="cuda")
    out = {
        "q2k_idx": torch.full((HEADS, blocks, blocks), -1, dtype=torch.int32, device="cuda"),
        "q2k_num": torch.full((HEADS, blocks), -1, dtype=torch.int32, device="cuda"),
        "q2k_quad": torch.full((HEADS, blocks, blocks), 255, dtype=torch.uint8, device="cuda"),
        "vsa_scores": torch.zeros(HEADS, tiles, tiles, device="cuda"),
        "vsa_coarse": torch.zeros(HEADS, tiles, HEAD_DIM, device="cuda"),  # softmax(scores) @ v_pooled with SCORES
    }
    v_pooled = torch.randn(HEADS, tiles, HEAD_DIM, device="cuda")
    globs = H3Globals(device=q_pooled.device, q_pooled=q_pooled, k_pooled=k_pooled, v_pooled=v_pooled, **out)
    schedule = make_schedule(globs, blocks, flags, prefix, spans)
    queues = assign_to_sms("rr", schedule=schedule)
    tensorize_instructions(globs, queues)

    def ours():
        mk.h3(*globs.args())
    ours()
    torch.cuda.synchronize()

    # reference: fastvideo's fp32 scores, region top-k and block lists, as vsa_fp4_attention runs them
    def fastvideo():
        scores = torch.matmul(q_pooled[None], k_pooled[None].transpose(-2, -1)) / (HEAD_DIM ** 0.5)
        mask = _build_block_mask(scores, prefix, sparsity, exempt, video_spans, (sparsity,) * len(video_spans))
        return scores, mask, api.vsa_tile_mask_to_fp4_blocks(mask, TILE, sizes)
    scores, ref_mask, (ref_idx, ref_num, _, ref_quad) = fastvideo()
    same = ((out["q2k_num"] == ref_num[0]) & (out["q2k_idx"] == ref_idx[0]).all(-1)
            & (out["q2k_quad"] == ref_quad[0]).all(-1))  # [H, blocks]
    rows_match = same.float().mean().item()  # one row = one head and query block

    mask = lists_to_mask(out["q2k_idx"], out["q2k_num"], out["q2k_quad"], blocks)
    ref = torch.zeros_like(mask)
    ref[:, :tiles, :tiles] = ref_mask[0]
    if tiles % 2:
        ref[:, tiles, 0] = True  # the pad row attends tile 0
    triples = [tuple(spans[i:i + 3]) for i in range(0, len(spans), 3)]
    differ, ties = near_ties(mask, ref, scores[0], tiles, triples)
    # a block row with the same tiles must have the same lists
    same_tiles = (mask == ref).view(HEADS, blocks, 2 * 2 * blocks).all(-1)
    ok = bool((same | ~same_tiles).all()) and ties
    score_err = ""
    if write_scores:
        err = ((out["vsa_scores"] - scores[0]).abs().max() / scores.abs().max()).item()
        coarse = torch.softmax(scores[0], dim=-1) @ v_pooled
        coarse_err = ((out["vsa_coarse"] - coarse).abs().max() / coarse.abs().max()).item()
        score_err = f"  scores max_rel_err={err:.2e}  coarse max_rel_err={coarse_err:.2e}"
        ok &= err < 1e-5 and coarse_err < 1e-4
    print(f"{name:10s}  tiles={tiles}  prefix={prefix}  flags={flags}  spans={spans}  rows_match={rows_match:.6f}  "
          f"tiles_differ={differ}{' (near ties)' if differ and ties else ''}{score_err}  {'PASS' if ok else 'FAIL'}")
    return ok, {"case": name, "ours": gpu_ms(ours), "fastvideo": gpu_ms(fastvideo)}


def gpu_ms(fn, warmup=3, iters=20):
    # average milliseconds per call, measured with cuda events
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    mk = build()
    api = _api()
    results = [run(mk, api, *case) for case in CASES]

    print("\ntime per call (ms), fastvideo = matmul + _build_block_mask + vsa_tile_mask_to_fp4_blocks")
    print(f"{'case':>10}  {'ours':>8}  {'fastvideo':>9}")
    for _, t in results:
        print(f"{t['case']:>10}  {t['ours']:>8.3f}  {t['fastvideo']:>9.3f}")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
