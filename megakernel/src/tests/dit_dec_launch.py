"""One launch or two: a DiT block and two video decoder blocks, at 832x480 by default (one decoder call there is
12 tiles of 1797 tokens). One launch: the DiT block's instructions, then the decoder's, in one instruction list; the
decoder's first instructions wait until every FC2 instruction of the block has signalled. Two launches: the DiT block,
then the decoder. The two must give the same outputs bit for bit; then we time both
"""

import sys

import torch

from norm1 import build, gpu_ms  # also puts megakernel/src on sys.path, so keep it first
import dec_block as dec  # decoder weights and buffers; it also puts stages/video_decoder on sys.path
from decoder import decoder_schedule
from dit_block import DitBlock, random_model
from instructions import DEC_BLOCKS, GemmFc2, H3Globals, NoOp
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions

CASES = {"832x480": (dict(video=(37, 15, 26)), 12), "1344x768": ({}, 28)}  # DiT sizes, decoder tiles per call
DEC_EPS = ([(dec.NORM_EPS, dec.NORM_EPS)] * DEC_BLOCKS, [dec.QK_EPS] * DEC_BLOCKS)


def decoder_inputs(tiles, dev):
    dec.TILES, dec.ROWS = tiles, tiles * dec.TOKENS  # dec_block's helpers read these
    torch.manual_seed(0)
    w = dec.weights(dev)
    x0 = torch.randn(dec.ROWS, dec.H, device=dev)
    angle = torch.rand(dec.ROWS, 24, device=dev) * 6.28
    return w, x0, angle


def launch(mk, globs, resets):
    def run():
        for buf, init in resets:
            buf.copy_(init)  # x and dec_x are updated in place, so every run starts from the same input
        mk.h3(*globs.args())
    return run


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "832x480"
    sizes, tiles = CASES[name]
    mk, dev = build(), torch.device("cuda")
    model = random_model(**sizes)
    w, x0, angle = decoder_inputs(tiles, dev)

    # one launch: the decoder's first rowquants wait on "dit_done", which every FC2 instruction also signals
    one = DitBlock.build(model)
    g = one.globs
    for key, value in {**w, **dec.buffers(dev, x0, angle)}.items():
        setattr(g, key, value)
    dec_nodes = decoder_schedule(g, tiles, dec.TOKENS, dec.BLOCKS, *DEC_EPS).dag_nodes
    for node in one.dag_nodes:
        if isinstance(node.instruction, GemmFc2):
            node.instruction.signal = [node.instruction.signal, "dit_done"]
    for node in dec_nodes:
        if node.instruction.wait is None:
            node.instruction.wait = "dit_done"
    nodes = one.dag_nodes + dec_nodes
    tensorize_instructions(g, assign_to_sms("rr", schedule=Schedule(g, nodes, DAG_Node(NoOp(), []))))
    x_init = g.x.clone()
    run_one = launch(mk, g, [(g.x, x_init), (g.dec_x, x0)])

    # two launches, on their own buffers
    dit = DitBlock.build(model)
    gd = dit.globs
    tensorize_instructions(gd, assign_to_sms("rr", schedule=dit))
    gv = H3Globals(device=dev, **w, **dec.buffers(dev, x0, angle))
    tensorize_instructions(gv, assign_to_sms("rr", schedule=decoder_schedule(gv, tiles, dec.TOKENS, dec.BLOCKS, *DEC_EPS)))
    run_dit, run_dec = launch(mk, gd, [(gd.x, x_init)]), launch(mk, gv, [(gv.dec_x, x0)])
    run_two = lambda: (run_dit(), run_dec())

    run_one()
    run_two()
    torch.cuda.synchronize()
    same = torch.equal(g.x, gd.x) and torch.equal(g.dec_x, gv.dec_x)
    print(f"{name}: DiT instructions={len(one.dag_nodes)}  decoder instructions={len(dec_nodes)}  "
          f"one launch equals two launches: {same}  {'PASS' if same else 'FAIL'}")

    print(f"\ntime (ms), a DiT block + 2 decoder blocks of one {name} decoder call, each run resets x and dec_x")
    times = {"DiT block alone": gpu_ms(run_dit), "decoder alone": gpu_ms(run_dec),
             "two launches": gpu_ms(run_two), "one launch": gpu_ms(run_one)}
    for key, t in times.items():
        print(f"{key:>16}  {t:8.3f}")
    print(f"{'saved':>16}  {times['two launches'] - times['one launch']:8.3f}")
    if not same:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
