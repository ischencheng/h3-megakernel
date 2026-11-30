"""Two dependent ops in one launch: NORM1 -> GEMM_QKV, run as layer 1 of two stacked layers
Checks the cross-SM barriers (each QKV tile waits on its row's NORM, words 28-31) and the layer index (word 29):
layer 0's weights, norms and AdaLN table are different random data, so reading the wrong layer fails.
Reference: FastVideo fused_rmsnorm_modulate -> fp4_quantize -> 3 x mm_fp4 -> fused_qknorm_rope
"""

import struct
import sys

import torch
from fastvideo.models.dits.minimax_h3 import MiniMaxH3RotaryPosEmbed
from fastvideo.models.dits.minimax_h3_fusions import fused_rmsnorm_modulate
from fastvideo.models.dits.minimax_h3_fusions.qknorm_rope import fused_qknorm_rope
from flashinfer import fp4_quantize, mm_fp4

from gemm_qkv_epilogue import quantize
from norm1 import build, gpu_ms
from instructions import GemmQkv, H3Globals, NoOp, NormModQuant
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

H, HEADS, D = 5376, 56, 128
N = 3 * HEADS * D
TILE, T, LAYER = 128, 6, 1  # T adaln table rows; the ops run as layer 1
EPS = 1e-5
bits = lambda f: struct.unpack("i", struct.pack("f", f))[0]


def run(mk, rows):
    x = torch.randn(rows, H, device="cuda").to(torch.bfloat16)
    index = torch.randint(0, T, (rows,), device="cuda", dtype=torch.int32)
    pos = torch.randint(0, 64, (rows, 3), device="cuda")
    cos, sin = (t.to(torch.bfloat16) for t in MiniMaxH3RotaryPosEmbed(16, 10000.0)(pos))

    # per-layer data, 2 layers; only layer 1 is used
    norm_w = (1 + 0.1 * torch.randn(4, H, device="cuda")).to(torch.bfloat16)  # row 2 * layer + norm
    table = (0.1 * torch.randn(2, T, 6 * H, device="cuda")).to(torch.bfloat16)  # shift1, scale1, gate1, shift2, ...
    qk_w = [(1 + 0.1 * torch.randn(2, D, device="cuda")).to(torch.bfloat16) for _ in range(2)]  # norm_q, norm_k
    ws = [[(0.02 * torch.randn(HEADS * D, H, device="cuda")).to(torch.bfloat16) for _ in range(3)] for _ in range(2)]
    w_q = [[quantize(w) for w in layer] for layer in ws]  # [layer][q, k, v] -> (packed, scales, gsf)

    # FastVideo, layer 1
    y = fused_rmsnorm_modulate(x, norm_w[2 * LAYER], table[LAYER, :, H:2 * H], table[LAYER, :, 0:H], index, EPS)
    gsf_y = 448.0 * 6.0 / y.float().abs().max().item()  # static scale of the NORM output
    gsf_t = torch.tensor([gsf_y], device="cuda", dtype=torch.float32)
    alphas = [1.0 / (gsf_y * gsf_w) for _, _, gsf_w in w_q[LAYER]]
    alpha_t = [torch.tensor([a], device="cuda", dtype=torch.float32) for a in alphas]

    def fastvideo(backend="cutlass"):
        yy = fused_rmsnorm_modulate(x, norm_w[2 * LAYER], table[LAYER, :, H:2 * H], table[LAYER, :, 0:H], index, EPS)
        a_fp4, a_sf = fp4_quantize(yy, gsf_t)
        out = [mm_fp4(a_fp4, p.T, a_sf, sf.T, al, torch.bfloat16, None, backend=backend).view(1, rows, HEADS, D)
               for (p, sf, _), al in zip(w_q[LAYER], alpha_t)]
        return (fused_qknorm_rope(out[0], qk_w[0][LAYER], cos, sin, EPS),
                fused_qknorm_rope(out[1], qk_w[1][LAYER], cos, sin, EPS), out[2])

    # ours: NORM writes packed / scales, QKV reads them in the same launch
    num_tiles = (rows + TILE - 1) // TILE
    pad = num_tiles * TILE
    cos_p, sin_p = (torch.zeros(pad, 96, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    cos_p[:rows], sin_p[:rows] = cos, sin
    packed = torch.zeros(rows, H // 2, device="cuda", dtype=torch.uint8)
    scales = torch.zeros(num_tiles * (H // 64), 512, device="cuda", dtype=torch.uint8)
    q, k, v = (torch.empty(rows, HEADS * D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    # W_qkv per layer = q, k, v rows stacked, then layers stacked: [2, N, H / 2] and [2, N / 128 * 84, 512]
    w_packed = torch.stack([torch.cat([p.view(torch.uint8) for p, _, _ in w_q[l]]) for l in range(2)])
    w_scales = torch.stack([torch.cat([sf.view(torch.uint8).reshape(-1, 512) for _, sf, _ in w_q[l]]) for l in range(2)])
    globs = H3Globals(device=x.device, x=x, norm_weight_vec=norm_w, adaln_table=table, adaln_index=index,
                      packed=packed, scales=scales, w_packed=w_packed, w_scales=w_scales,
                      q_norm_weight=qk_w[0], k_norm_weight=qk_w[1], rope_cos=cos_p, rope_sin=sin_p, q=q, k=k, v=v)

    norms = [DAG_Node(NormModQuant(r, 0, H, bits(gsf_y), layer=LAYER), []) for r in range(num_tiles)]
    qkvs = [DAG_Node(GemmQkv(r, c, bits(alphas[c // HEADS]), layer=LAYER), [norms[r]])  # waits on its row's NORM
            for r in range(num_tiles) for c in range(N // TILE)]
    nodes = norms + qkvs  # topological order
    schedule = Schedule(globs, nodes, DAG_Node(NoOp(), nodes))
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))

    def run_mk():
        globs.barriers.zero_()  # counts start at 0 every launch
        mk.h3(*globs.args())

    run_mk()
    ref = fastvideo()
    ref_packed, ref_sf = fp4_quantize(y, gsf_t)
    torch.cuda.synchronize()

    packed_match = (packed == ref_packed.view(torch.uint8)).float().mean().item()
    errs = {n: ((o.float() - r.reshape(rows, -1).float()).abs().max() / r.float().abs().max()).item()
            for n, o, r in zip("qkv", (q, k, v), ref)}
    ok = packed_match > 0.999 and all(e < 1e-2 for e in errs.values())
    print(f"rows={rows:5d}  norm_packed_match={packed_match:.6f}  "
          + "  ".join(f"{n}_err={e:.2e}" for n, e in errs.items()) + f"  {'PASS' if ok else 'FAIL'}")

    # the race that broke this test was nondeterministic: a second launch must give identical bytes
    first = [t.clone() for t in (packed, scales, q, k, v)]
    run_mk(); torch.cuda.synchronize()
    repeat = all(torch.equal(a, b) for a, b in zip(first, (packed, scales, q, k, v)))
    print(f"    second launch bit-identical: {repeat}")
    ok = ok and repeat
    return ok, {"rows": rows, "ours": gpu_ms(run_mk), "fastvideo": gpu_ms(fastvideo)}


def main():
    mk = build()
    sizes = [int(r) for r in sys.argv[1:]] or [300, 4096, 37710, 75420]
    results = [run(mk, rows) for rows in sizes]
    print("\ntime per call (ms), NORM1 + GEMM_QKV in one launch vs FastVideo norm + quantize + 3 mm_fp4 + 2 qknorm_rope")
    for _, t in results:
        print(f"{t['rows']:>6}  ours {t['ours']:8.3f}  fastvideo {t['fastvideo']:8.3f}  {t['fastvideo'] / t['ours']:5.2f}x")
    if not all(ok for ok, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
