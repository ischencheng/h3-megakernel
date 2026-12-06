"""Plan step 1 (megakernel/results/one-launch-plan.md): several denoising steps' DiT blocks in one launch, each step
reading its own AdaLN and norm_out tables through STEP_WORD, on random weights at 832x480.

Checks, each on the same inputs:
  blocks:  x after a launch of 2 steps equals two launches of 1 step, each with that step's AdaLN tables, bit for bit
  tables:  the same launch with step 0's tables in both steps gives a different x, so step 1 really reads its own
  heads:   every step's head_v and head_a (a head per step, audio_proj_out on the tiles with audio rows) against
           FastVideo's eager norm_out + proj_out / audio_proj_out in PyTorch on that step's x with that step's table;
           the last step's also far from the one with step 0's table, and x unchanged by the heads

usage: python dit_steps.py [dit blocks per step]
"""

import dataclasses
import sys

import torch

from norm1 import build  # also puts megakernel/src on sys.path, so keep it first
import dec_block as dec  # puts stages/video_decoder on sys.path
from dit_block import build_layers, random_model
from instructions import DEC_BLOCKS
from pipeline import (AUDIO, C, DEC_H, H, PATCH, DecoderInput, Head, append_decoder, decoder_index_maps, head_instruction,
                      head_reference)

VIDEO = (37, 15, 26)  # DiT video tokens (frames, height / 2, width / 2) of an 832x480 clip: latents 37 x 30 x 52
STEPS = 2


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def main():
    blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    dev = torch.device("cuda")
    mk = build()
    models = [random_model(seed=i, video=VIDEO) for i in range(blocks)]
    gen = torch.Generator("cuda").manual_seed(7)
    randn = lambda *shape: torch.randn(*shape, device=dev, generator=gen)
    # each step's AdaLN table per block: step 0 keeps random_model's, the others are new; the pad row stays zero
    tables = [[m.adaln_table for m in models]]
    for _ in range(1, STEPS):
        tables.append([torch.cat([(0.1 * randn(*m.adaln_table[:-1].shape)).bfloat16(), m.adaln_table[-1:]]) for m in models])
    def run(g, x):
        g.x.copy_(x)
        mk.h3(*g.args())
        torch.cuda.synchronize()
        return g.x.clone()

    # the reference: one launch per step, each built with that step's tables, on the step before's x
    x0 = x_ref = None
    x_steps = []  # x after each step, what that step's head reads
    for s in range(STEPS):
        g1 = build_layers([dataclasses.replace(m, adaln_table=t) for m, t in zip(models, tables[s])], timings=False)
        if x0 is None:
            x0 = x_ref = g1.x.clone()  # compact rows, as build_layers lays out models[0].x
        x_ref = run(g1, x_ref)
        x_steps.append(x_ref)
        del g1

    # every step in one launch: adaln_table is [steps * blocks, rows, 6 x 5376]
    g = build_layers(models, timings=False, steps=STEPS)
    g.adaln_table = torch.stack([t for step in tables for t in step])
    x = run(g, x0)
    ok_x = torch.equal(x, x_ref) and bool(torch.isfinite(x).all())
    g.adaln_table = torch.stack([t for _ in range(STEPS) for t in tables[0]])
    ok_t = not torch.equal(run(g, x0), x_ref)
    print(f"blocks: {STEPS} steps in one launch equal {STEPS} launches: {ok_x}  {'PASS' if ok_x else 'FAIL'}")
    print(f"tables: step 0's tables in every step change x: {ok_t}  {'PASS' if ok_t else 'FAIL'}", flush=True)
    del g

    # a head after every step, with no decoder blocks: head_table is [steps * timesteps, 2 x 5376], head_v and head_a
    # [steps * rows, ...]; any rows can stand in for the audio tokens: tile-order rows 256-511
    rows = models[0].x.shape[0]
    audio = (torch.arange(rows, device=dev) >= 256) & (torch.arange(rows, device=dev) < 512)
    heads = [Head(norm=(1 + 0.1 * randn(H)).bfloat16(), shift=(0.1 * randn(6, H)).half(), scale=(0.1 * randn(6, H)).half(),
                  index=torch.randint(0, 6, (rows,), device=dev, generator=gen).int(),
                  w=0.02 * randn(PATCH, H), b=0.01 * randn(PATCH), aw=0.02 * randn(AUDIO, H), ab=0.01 * randn(AUDIO),
                  audio=audio) for _ in range(STEPS)]
    heads[1:] = [dataclasses.replace(heads[0], shift=h.shift, scale=h.scale) for h in heads[1:]]  # only the table differs
    latent = (VIDEO[0], 2 * VIDEO[1], 2 * VIDEO[2])
    n_video = VIDEO[0] * VIDEO[1] * VIDEO[2]
    _, tiles, tokens = decoder_index_maps(latent)
    dec.TILES, dec.ROWS, dec.BLOCKS = tiles, tiles * tokens, 1
    torch.manual_seed(0)
    w = dec.weights(dev)
    angle = torch.rand(tiles * tokens, 24, device=dev) * 6.28
    w["dec_cos"], w["dec_sin"] = torch.cat([angle.cos()] * 2, 1), torch.cat([angle.sin()] * 2, 1)
    eps = ([(dec.NORM_EPS, dec.NORM_EPS)] * DEC_BLOCKS, [dec.QK_EPS] * DEC_BLOCKS)
    g = build_layers(models, timings=False, steps=STEPS, head=head_instruction(heads[0]))
    S = g.row_map.numel()
    din = DecoderInput(latents=randn(n_video, PATCH), step=0.6, mean=0.1 * randn(C), std=1 + 0.1 * randn(C).abs(),
                       conv_w=0.2 * randn(C, C), conv_b=0.05 * randn(C), proj_w=0.2 * randn(DEC_H, C),
                       proj_b=0.05 * randn(DEC_H), register=randn(4, DEC_H),
                       video_rows=torch.arange(S - n_video, S, device=dev), latent_shape=latent)
    g = append_decoder(g, heads[0], din, w, eps, 0, timings=False)
    g.adaln_table = torch.stack([t for step in tables for t in step])
    g.head_table = torch.cat([torch.cat([h.shift.float(), (1.0 + h.scale).float()], 1) for h in heads]).contiguous()
    x = run(g, x0)
    R = g.x.shape[0]  # rows per step in head_v and head_a
    a_rows = audio[g.row_map.long()].nonzero().squeeze(1)  # compact rows of the audio tokens
    ok_v = torch.equal(x, x_ref)
    for s, (xs, h) in enumerate(zip(x_steps, heads)):
        v, a = g.head_v[s * R:s * R + S], g.head_a[s * R:s * R + S]
        err_v = rel(v, head_reference(xs, h, g.head_index)[:S])
        err_a = rel(a[a_rows], head_reference(xs, dataclasses.replace(h, w=h.aw, b=h.ab), g.head_index)[:S][a_rows])
        ok = err_v < 1e-4 and err_a < 1e-4
        print(f"heads:  step {s}: head_v rel_l2 against PyTorch {err_v:.2e}, head_a on {a_rows.numel()} audio rows "
              f"{err_a:.2e}  {'PASS' if ok else 'FAIL'}", flush=True)
        ok_v = ok_v and ok
    err_0 = rel(g.head_v[(STEPS - 1) * R:(STEPS - 1) * R + S], head_reference(x, heads[0], g.head_index)[:S])
    ok_0 = err_0 > 1e-2  # the last step's velocity with step 0's table: should be far off
    print(f"heads:  last step against step 0's table {err_0:.2e}, x unchanged by the heads {torch.equal(x, x_ref)}  "
          f"{'PASS' if ok_0 and ok_v else 'FAIL'}", flush=True)
    ok_v = ok_v and ok_0
    if not (ok_x and ok_t and ok_v):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
