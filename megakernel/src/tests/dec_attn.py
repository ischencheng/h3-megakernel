# test for the decoder attention op (DEC_ATTN) against pytorch's attention in fp32

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "tests")]

from instructions import DecAttn, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions
from build import build
from vsa_select import gpu_ms

TILES, TOKENS, HEADS, DIM = 28, 1797, 32, 64  # one 1344x768 decoder call


def main():
    mk = build()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    # buffer 1 holds the inputs, buffer 0 stays zero
    q, k, v = (torch.zeros(2 * TILES, TOKENS, HEADS, DIM, dtype=torch.half, device=dev) for _ in range(3))
    for t in (q, k, v):
        t[TILES:] = torch.randn(TILES, TOKENS, HEADS, DIM, device=dev).half()
    o = torch.zeros(TILES, TOKENS, HEADS, DIM, dtype=torch.half, device=dev)
    globs = H3Globals(device=dev, dec_q=q, dec_k=k, dec_v=v, dec_o=o)
    blocks = (TOKENS + 127) // 128
    nodes = [DAG_Node(DecAttn(t, h, b, 1), []) for t in range(TILES) for h in range(HEADS) for b in range(blocks)]
    tensorize_instructions(globs, assign_to_sms("rr", schedule=Schedule(globs, nodes, DAG_Node(NoOp(), nodes))))
    ours = lambda: mk.h3(*globs.args())
    ours()
    torch.cuda.synchronize()

    heads = lambda t: t[TILES:].transpose(1, 2)  # [tiles, heads, tokens, 64]
    ref = torch.cat([F.scaled_dot_product_attention(heads(q)[i:i + 4].float(), heads(k)[i:i + 4].float(),
                                                     heads(v)[i:i + 4].float()) for i in range(0, TILES, 4)])
    got = o.transpose(1, 2).float()
    err = ((got - ref).abs().max() / ref.abs().max()).item()
    rel_l2 = ((got - ref).norm() / ref.norm()).item()
    ok = err < 2e-3 and rel_l2 < 1e-3
    print(f"tiles={TILES}  tokens={TOKENS}  ops={len(nodes)}  max_rel_err={err:.2e}  rel_l2={rel_l2:.2e}  "
          f"{'PASS' if ok else 'FAIL'}")

    sdpa = lambda: F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
    print("\ntime per call (ms), one 1344x768 decoder call")
    print(f"{'ours':>10}  {gpu_ms(ours):.3f}")
    print(f"{'torch sdpa':>10}  {gpu_ms(sdpa):.3f}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
