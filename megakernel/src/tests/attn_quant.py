# test for the attention fp4 quantization op (ATTN_QUANT) against fastvideo-kernel's quantizers

import sys
from pathlib import Path

import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _h3_segment_tile_geometry
from fastvideo.models.dits.minimax_h3_vsa_fp4 import _api
from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parents[1]  # megakernel/src: h3.cu, instructions.py, scheduler.py
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

from instructions import VSA_K, VSA_Q, VSA_V, AttnQuant, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions


# must match megakernel/src/h3.cuh
HEADS, HEAD_DIM, TILE, BLOCK = 56, 128, 64, 128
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


def make_schedule(globs, blocks, heads, tensors):
    # one AttnQuant per 128-token block and group of heads, no dependencies
    nodes = [DAG_Node(AttnQuant(b, h, heads, tensors), []) for b in range(blocks) for h in range(0, HEADS, heads)]
    end = DAG_Node(NoOp(), nodes)  # sink node; Schedule requires one
    return Schedule(globs, nodes, end)


def run(mk, api, tokens, valid, heads, tensors, mode):
    # q, k, v in tile order with pad rows zero, as the attention gets them
    q, k, v = ((torch.randn(tokens, HEADS * HEAD_DIM, device="cuda") * valid).to(torch.bfloat16) for _ in range(3))
    u8 = dict(device="cuda", dtype=torch.uint8)
    out = {
        "q_fp4": torch.zeros(HEADS, tokens, HEAD_DIM // 2, **u8), "q_sf": torch.zeros(HEADS, tokens, HEAD_DIM // 16, **u8),
        "k_fp4": torch.zeros(HEADS, tokens, HEAD_DIM // 2, **u8), "k_sf": torch.zeros(HEADS, tokens, HEAD_DIM // 16, **u8),
        "v_fp4": torch.zeros(HEADS, HEAD_DIM, tokens // 2, **u8), "v_sf": torch.zeros(HEADS, HEAD_DIM, tokens // 16, **u8),
    }
    globs = H3Globals(device=q.device, q=q, k=k, v=v, **out)
    schedule = make_schedule(globs, tokens // BLOCK, heads, tensors)
    queues = assign_to_sms(mode, schedule=schedule)
    tensorize_instructions(globs, queues)

    def ours():
        mk.h3(*globs.args())
    ours()
    torch.cuda.synchronize()

    # reference: what sageattn_blackwell_sparse_bshd quantizes, on [1, H, S, D] views of [1, S, H, D]
    heads_view = lambda x: x.view(1, tokens, HEADS, HEAD_DIM).transpose(1, 2)
    quantizers = {VSA_Q: ("q", api.scale_and_quant_fp4, q), VSA_K: ("k", api.scale_and_quant_fp4_permute, k),
                  VSA_V: ("v", api.scale_and_quant_fp4_transpose, v)}
    ok = True
    report = []
    for bit, (name, quantize, x) in quantizers.items():
        fp4, sf = out[f"{name}_fp4"], out[f"{name}_sf"]
        if tensors & bit:
            ref_fp4, ref_sf = quantize(heads_view(x))
            fp4_match = (fp4 == ref_fp4[0]).float().mean().item()
            sf_match = (sf == ref_sf[0].view(torch.uint8)).float().mean().item()
            report.append(f"{name}: fp4 {fp4_match:.6f} sf {sf_match:.6f}")
            ok &= fp4_match == 1.0 and sf_match == 1.0  # same rounding, so bitwise
        else:
            ok &= bool((fp4 == 0).all() and (sf == 0).all())  # tensors not asked for stay untouched
    print(f"mode={mode:4s}  tokens={tokens}  heads/op={heads:2d}  ops={len(schedule.dag_nodes):5d}  "
          f"per_sm={globs.instructions.shape[1]:3d}  {'  '.join(report)}  {'PASS' if ok else 'FAIL'}")

    picked = [(quantize, x) for bit, (_, quantize, x) in quantizers.items() if tensors & bit]
    fastvideo = lambda: [quantize(heads_view(x)) for quantize, x in picked]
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
    api = _api()
    _, sizes, _, _, _, _ = _h3_segment_tile_geometry(SEGMENTS, torch.device("cuda"), (4, 4, 4))
    tokens = sizes.numel() * TILE  # 668 tiles is a whole number of 128-token blocks
    valid = (torch.arange(TILE, device="cuda")[None, :] < sizes[:, None]).reshape(tokens, 1)
    print(f"tokens={tokens} ({int(sizes.sum())} valid)")
    # 1 head of one tensor fills 2 of 5 pages, so the unused pages are released at once
    cases = [(8, VSA_Q | VSA_K | VSA_V, "rr"), (4, VSA_Q | VSA_K, "zz"), (1, VSA_V, "rr")]
    results = [run(mk, api, tokens, valid, heads, tensors, mode) for heads, tensors, mode in cases]

    print("\ntime per call (ms), fastvideo = scale_and_quant_fp4 / _permute / _transpose")
    print(f"{'case':>24}  {'ours':>8}  {'fastvideo':>9}")
    for _, t in results:
        print(f"{t['case']:>24}  {t['ours']:>8.3f}  {t['fastvideo']:>9.3f}")

    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
