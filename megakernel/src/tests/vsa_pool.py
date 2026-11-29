# test for the sparse tile pooling op (VSA_POOL) against fastvideo's _pool_tiles

import sys
from pathlib import Path

import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _h3_segment_tile_geometry, _pool_tiles
from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parents[1]  # megakernel/src: h3.cu, instructions.py, scheduler.py
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

from instructions import VSA_K, VSA_Q, VSA_V, H3Globals, NoOp, VsaPool
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions


# must match megakernel/src/h3.cuh
HEADS, HEAD_DIM, TILE = 56, 128, 64
# text and audio rows, then the 1344x768 5 s video as a 37 x 24 x 42 token grid
SEGMENTS = (214, 200, (37, 24, 42))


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


def tile_sizes():
    # valid tokens per 64-token tile, as fastvideo tiles the sequence
    _, sizes, _, prefix, _, spans = _h3_segment_tile_geometry(SEGMENTS, torch.device("cuda"), (4, 4, 4))
    return sizes.to(torch.int32), prefix, spans


def make_schedule(globs, tiles, heads, tensors):
    # one VsaPool per tile and group of heads, no dependencies
    nodes = [DAG_Node(VsaPool(t, h, heads, tensors), []) for t in range(tiles) for h in range(0, HEADS, heads)]
    end = DAG_Node(NoOp(), nodes)  # sink node; Schedule requires one
    return Schedule(globs, nodes, end)


def run(mk, sizes, heads, tensors, mode):
    tiles = sizes.numel()
    rows = tiles * TILE
    # tile order with pad rows zero, as fastvideo's gather_in leaves them
    valid = (torch.arange(TILE, device="cuda")[None, :] < sizes[:, None]).reshape(rows, 1)
    q, k, v = ((torch.randn(rows, HEADS * HEAD_DIM, device="cuda") * valid).to(torch.bfloat16) for _ in range(3))
    pooled = [torch.zeros(HEADS, tiles, HEAD_DIM, device="cuda") for _ in range(3)]
    globs = H3Globals(device=q.device, q=q, k=k, v=v, q_pooled=pooled[0], k_pooled=pooled[1],
                      v_pooled=pooled[2], tile_sizes=sizes)

    schedule = make_schedule(globs, tiles, heads, tensors)
    queues = assign_to_sms(mode, schedule=schedule)
    tensorize_instructions(globs, queues)

    def ours():
        mk.h3(*globs.args())
    ours()
    torch.cuda.synchronize()

    # reference: fastvideo's fp32 mean over each tile, [1, S, H, D] -> [H, tiles, D]
    ok = True
    errs = []
    for bit, x, out in zip((VSA_Q, VSA_K, VSA_V), (q, k, v), pooled):
        if tensors & bit:
            ref = _pool_tiles(x.view(1, rows, HEADS, HEAD_DIM), sizes.long(), TILE)[0]
            err = ((out - ref).abs().max() / ref.abs().max()).item()  # sums add in a different order
            errs.append(f"{err:.2e}")
            ok &= err < 1e-5
        else:
            ok &= bool((out == 0).all())  # tensors not asked for stay untouched
    print(f"mode={mode:4s}  tiles={tiles}  heads/op={heads:2d}  tensors={tensors}  "
          f"ops={len(schedule.dag_nodes):5d}  per_sm={globs.instructions.shape[1]:3d}  "
          f"max_rel_err={','.join(errs)}  {'PASS' if ok else 'FAIL'}")

    sizes64 = sizes.long()
    picked = [x for bit, x in zip((VSA_Q, VSA_K, VSA_V), (q, k, v)) if tensors & bit]
    fastvideo = lambda: [_pool_tiles(x.view(1, rows, HEADS, HEAD_DIM), sizes64, TILE) for x in picked]
    timing = {"case": f"{len(picked)} tensors, {heads} heads/op", "ours": gpu_ms(ours), "fastvideo": gpu_ms(fastvideo)}
    return ok, timing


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
    sizes, prefix, spans = tile_sizes()
    print(f"tiles={sizes.numel()}  prefix tiles={prefix}  video spans={spans}  tokens={int(sizes.sum())}")
    # q and k feed the tile scores, v only the gate branch
    # 2 heads of one tensor fill 2 of 5 pages, so the unused pages are released at once
    cases = [(8, VSA_Q | VSA_K, "rr"), (4, VSA_Q | VSA_K | VSA_V, "zz"), (2, VSA_Q, "rr"), (56, VSA_K, "rr")]
    results = [run(mk, sizes, heads, tensors, mode) for heads, tensors, mode in cases]

    print("\ntime per call (ms), fastvideo = _pool_tiles per tensor")
    print(f"{'case':>24}  {'ours':>8}  {'fastvideo':>9}")
    for _, t in results:
        print(f"{t['case']:>24}  {t['ours']:>8.3f}  {t['fastvideo']:>9.3f}")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
