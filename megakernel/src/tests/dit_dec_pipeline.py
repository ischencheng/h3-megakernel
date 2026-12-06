"""The last DiT step and the video decoder in one launch (pipeline.py), on random weights at 832x480.

Checks, each on the same inputs:
  blocks:  x after the DiT blocks equals a launch of the blocks alone, bit for bit
  head:    head_v against FastVideo's eager norm_out + proj_out in PyTorch on that x
  input:   with no decoder blocks, dec_x against the same Euler step, denormalize, post_quant_conv and proj_in in
           PyTorch on head_v, with FastVideo's own unpatchify and VAE tiling deciding which latent each row reads
  decoder: dec_x after the decoder blocks equals two launches (the blocks and the hand-off, then the decoder alone)
  waves:   the same launch with the decoder in 2 waves of tiles, reusing one wave's buffers, gives the same dec_x
Then the time of one launch against those two, and the share of SM time not working.

usage: python dit_dec_pipeline.py [dit blocks] [decoder blocks]
"""

import sys

import torch

from norm1 import build, gpu_ms  # also puts megakernel/src on sys.path, so keep it first
import dec_block as dec  # puts stages/video_decoder on sys.path
from decoder import decoder_rows
from dit_block import build_layers, random_model
from instructions import DEC_BLOCKS, H3Globals
from pipeline import (C, DEC_H, H, PATCH, DecoderInput, Head, append_decoder, build_pipeline, decoder_index_maps,
                      decoder_input_reference, head_reference)
from scheduler import set_queues

VIDEO = (37, 15, 26)  # DiT video tokens (frames, height / 2, width / 2) of an 832x480 clip: latents 37 x 30 x 52


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def main():
    layers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    dec_blocks = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    dev = torch.device("cuda")
    mk = build()
    models = [random_model(seed=i, video=VIDEO) for i in range(layers)]
    gen = torch.Generator("cuda").manual_seed(7)
    randn = lambda *shape: torch.randn(*shape, device=dev, generator=gen)
    rows = models[0].x.shape[0]
    # fp16 shift and scale (FastVideo's factorized AdaLN keeps norm_out.linear in fp16), fp32 proj_out
    head = Head(norm=(1 + 0.1 * randn(H)).bfloat16(), shift=(0.1 * randn(6, H)).half(), scale=(0.1 * randn(6, H)).half(),
                index=torch.randint(0, 6, (rows,), device=dev, generator=gen).int(),
                w=0.02 * randn(PATCH, H), b=0.01 * randn(PATCH))
    latent = (VIDEO[0], 2 * VIDEO[1], 2 * VIDEO[2])
    n_video = VIDEO[0] * VIDEO[1] * VIDEO[2]
    vidx, tiles, tokens = decoder_index_maps(latent)
    print(f"decoder: {tiles} tiles of {tokens} tokens, {tiles * tokens} rows", flush=True)
    assert tokens == dec.TOKENS, "the decoder's tests and kernels assume 1797 tokens a tile"

    # the video tokens are the last compact rows (text and audio tiles come first); any order works for the test
    probe = build_layers(models[:1], timings=False)
    S = probe.row_map.numel()
    del probe
    din = DecoderInput(latents=randn(n_video, PATCH), step=0.6, mean=0.1 * randn(C), std=1 + 0.1 * randn(C).abs(),
                       conv_w=0.2 * randn(C, C), conv_b=0.05 * randn(C), proj_w=0.2 * randn(DEC_H, C),
                       proj_b=0.05 * randn(DEC_H), register=randn(4, DEC_H),
                       video_rows=torch.arange(S - n_video, S, device=dev), latent_shape=latent)

    dec.TILES, dec.ROWS, dec.BLOCKS = tiles, tiles * tokens, max(dec_blocks, 1)
    torch.manual_seed(0)
    w = dec.weights(dev)
    angle = torch.rand(tiles * tokens, 24, device=dev) * 6.28
    w["dec_cos"], w["dec_sin"] = torch.cat([angle.cos()] * 2, 1), torch.cat([angle.sin()] * 2, 1)
    eps = ([(dec.NORM_EPS, dec.NORM_EPS)] * DEC_BLOCKS, [dec.QK_EPS] * DEC_BLOCKS)

    def launcher(g):
        x0 = g.x.clone()

        def launch():
            g.x.copy_(x0)
            mk.h3(*g.args())
        return launch

    # the DiT blocks alone
    ga = build_layers(models)
    run_a = launcher(ga)
    run_a()
    torch.cuda.synchronize()
    x_ref = ga.x.clone()

    # blocks + head + decoder input, no decoder blocks
    gi = build_pipeline(models, head, din, w, eps, 0)
    run_i = launcher(gi)
    run_i()
    torch.cuda.synchronize()
    ok_x = torch.equal(gi.x, x_ref)
    v_ref = head_reference(x_ref, head, gi.head_index)
    v = gi.head_v
    same_v = (v == v_ref).float().mean().item()
    err_v = rel(v[:S], v_ref[:S])
    in_ref = decoder_input_reference(v, din, gi.din_vidx, gi.din_lidx)
    err_in = rel(gi.dec_x, in_ref)
    ok_v, ok_in = err_v < 1e-4, err_in < 1e-5
    print(f"blocks: x the same as the blocks alone: {ok_x}  {'PASS' if ok_x else 'FAIL'}")
    print(f"head:   head_v equal to PyTorch's fp32 {same_v:.6f}, rel_l2 {err_v:.2e}  {'PASS' if ok_v else 'FAIL'}")
    print(f"input:  dec_x rel_l2 against PyTorch {err_in:.2e}  {'PASS' if ok_in else 'FAIL'}", flush=True)
    dec_in = gi.dec_x.clone()

    # the whole thing in one launch, against the hand-off launch followed by the decoder alone
    g = build_pipeline(models, head, din, w, eps, dec_blocks)
    run = launcher(g)
    run()
    torch.cuda.synchronize()
    gd = H3Globals(device=dev, **{k: v for k, v in w.items() if k not in ("dec_cos", "dec_sin")},
                   **dec.buffers(dev, dec_in, angle))
    set_queues(gd, *decoder_rows(gd, tiles, dec.TOKENS, dec_blocks, *eps))

    def run_d():
        gd.dec_x.copy_(dec_in)
        mk.h3(*gd.args())
    run_d()
    torch.cuda.synchronize()
    ok_d = torch.equal(g.dec_x, gd.dec_x) and torch.equal(g.x, x_ref) and bool(torch.isfinite(g.dec_x).all())
    print(f"decoder: one launch equals the two launches: {ok_d}  {'PASS' if ok_d else 'FAIL'}", flush=True)
    gw = append_decoder(build_layers(models, timings=False), head, din, w, eps, dec_blocks, timings=False, dec_waves=2)
    launcher(gw)()
    torch.cuda.synchronize()
    ok_w = torch.equal(gw.dec_x, g.dec_x) and torch.equal(gw.x, x_ref)
    print(f"waves:   decoder in 2 waves of {gw.dec_q.shape[0] // 2} tiles equals 1 wave: {ok_w}  "
          f"{'PASS' if ok_w else 'FAIL'}", flush=True)
    del gw

    t_one, t_i, t_d, t_a = (gpu_ms(f, warmup=1, iters=3) for f in (run, run_i, run_d, run_a))
    ins = g.instructions.cpu()
    real = ins[..., 0] != 0
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    run()
    end.record()
    torch.cuda.synchronize()
    total = start.elapsed_time(end)
    t = (g.timings.cpu().long() & 0xffffffff).double()  # cycles wrap past 2^31: read them unsigned
    first, last = t[..., 11:27:2].amin(-1), t[..., 12:28:2].amax(-1)
    ready = torch.maximum(first, t[..., 45])
    ms = total / (last[real].max().item() - first[real].min().item())
    idle = 1 - ((last - ready) * real).sum().item() * ms / (total * ins.shape[0])
    print(f"\n{layers} DiT blocks + head + decoder input + {dec_blocks} decoder blocks ({tiles} tiles), ms:")
    print(f"  DiT blocks alone                       {t_a:9.3f}")
    print(f"  blocks + head + input (launch 1)       {t_i:9.3f}")
    print(f"  decoder blocks alone (launch 2)        {t_d:9.3f}")
    print(f"  two launches                           {t_i + t_d:9.3f}")
    print(f"  one launch                             {t_one:9.3f}   saved {t_i + t_d - t_one:.3f}")
    print(f"  one launch: SM time not working {100 * idle:.1f}%")
    if not (ok_x and ok_v and ok_in and ok_d and ok_w):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
