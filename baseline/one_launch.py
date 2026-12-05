# arm one_launch: the last step's 50 DiT blocks and the video decoder in one megakernel launch (megakernel/src/pipeline.py);
# the steps before run as dit_swap.py's megakernel arm, and the decode calls take their tiles' rows from that launch
import functools
import time

import torch
import torch.nn.functional as F
from fastvideo.forward_context import get_forward_context
from fastvideo.models.dits import minimax_h3
from fastvideo.pipelines.basic.minimax_h3.stages import minimax_h3_denoising as denoising

import dit_swap
import full_swap
import vae_swap
from harness import check
from pipeline import DecoderInput, Head, append_decoder, decoder_index_maps, decoder_input_reference, fake_vae
from stages.video_decoder import fused_block

bf16 = torch.bfloat16
ARMS = {**full_swap.ARMS, "one_launch": ("megakernel", "megakernel")}


class Rows:
    """stands in for vae_swap's decoder megakernel: hands out the launch's rows in decode order; the first call checks
    our decoder input against FastVideo's"""

    def __init__(self, one):
        self.one = one

    def forward(self, x, rotary_emb):
        one, g = self.one, self.one.dit.g
        n = x.shape[0] * x.shape[1]
        rows = slice(one.rows_next, one.rows_next + n)
        if not one.checked_input:
            one.checked_input = True
            torch.cuda.synchronize()
            ref = decoder_input_reference(g.head_v, one.din_now(), g.din_vidx[rows], g.din_lidx[rows])
            row = {"tiles": x.shape[0], "decoder_input_vs_fastvideo": check.error_stats(ref, x.reshape(n, -1).float()),
                   "x0_step_max_err": one.euler_err}
            one.one_checks.append(row)
            print("one launch check", row, flush=True)
        x.view(n, -1).copy_(g.dec_x[rows])
        one.rows_next += n
        return x


class OneLaunch(full_swap.FullSwap):

    def __init__(self):
        super().__init__()
        self.ready, self.steps = False, None  # the decoder part is appended in the warmup's first decode call
        self.sigmas, self.euler_err, self.last, self.rows_next = [], 0.0, {}, 0
        self.checked_input, self.one_checks = False, []
        one = self

        model_forward = minimax_h3.MiniMaxH3Transformer3DModel.forward  # dit_swap's wrapper

        @functools.wraps(model_forward)
        def model(module, *args, **kwargs):
            one.transformer, one.kwargs = module, kwargs
            return model_forward(module, *args, **kwargs)

        minimax_h3.MiniMaxH3Transformer3DModel.forward = model

        stage_forward = denoising.MiniMaxH3DenoisingStage.forward

        @functools.wraps(stage_forward)
        def stage(module, batch, args):  # each step's 1 - t, and whether the last step returns x + (1 - t) v
            sched = module.scheduler
            if not getattr(sched, "_h3mk_step", False):
                step = sched.step

                def wrapped(model_output, timestep, sample, *a, **k):
                    out = step(model_output, timestep, sample, *a, **k)
                    s = 1 - torch.as_tensor(timestep, dtype=torch.float32)  # MiniMaxH3Scheduler's sigma for x0
                    one.sigmas.append((float(s), float(sched.sigmas[sched.step_index])))
                    prev = out[0] if isinstance(out, tuple) else out.prev_sample
                    x0 = sample.float() + s.to(sample.device) * model_output.float()
                    one.euler_err = (prev.float() - x0).abs().max().item()  # the last step's is kept
                    return out
                sched.step, sched._h3mk_step = wrapped, True
            one.sigmas = []
            return stage_forward(module, batch, args)

        denoising.MiniMaxH3DenoisingStage.forward = stage
        self.dit.block = self.block
        self.vae_decode_clip = self.vae.decode_clip
        self.vae.decode_clip = self.decode_clip

    def set_arm(self, arm):
        assert arm in ARMS, arm
        self.arm = arm
        self.dit.set_arm(ARMS[arm][0])
        self.vae.set_arm(ARMS[arm][1])
        self.rows_next = 0

    def report(self):
        return {**super().report(), "arm": self.arm, "one_launch_checks": self.one_checks}

    # the DiT: the last step of a one_launch request launches the whole pipeline
    @torch.no_grad()
    def block(self, module, x, temb, adaln_indices, rotary_emb, seq_len):
        dit = self.dit
        first = dit.blocks is not None and module is dit.blocks[0]
        step = get_forward_context().current_timestep
        if first and self.arm == "fastvideo" and not self.ready:  # the warmup: keep the last step's inputs
            ctx = get_forward_context()
            self.last = dict(temb=temb, meta=ctx.attn_metadata, shape=tuple(ctx.forward_batch.raw_latent_shape))
        if self.arm != "one_launch" or not self.ready or step != self.steps - 1:
            return dit_swap.DitSwap.block(dit, module, x, temb, adaln_indices, rotary_emb, seq_len)
        if not first:
            return x
        meta = get_forward_context().attn_metadata
        g = dit.g
        g.instructions = g.full_instructions
        g.head_table = self.head_table(temb)
        g.din_latents = self.kwargs["hidden_states"][0].float().clone()  # the scheduler overwrites batch.latents in place
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = dit.launch(meta, x, temb, adaln_indices, rotary_emb)
        end.record()
        dit.events.append((start, end))
        g.instructions = g.dit_instructions
        self.rows_next = 0
        return out

    def shift_scale(self, temb):
        """norm_out's shift and scale per timestep, in its linear's dtype"""
        norm_out = self.transformer.norm_out
        t = F.silu(temb) if norm_out.apply_silu else temb
        shift_scale, _ = norm_out.linear(t.to(norm_out.linear.weight.dtype))
        return shift_scale.chunk(2, dim=-1)

    def head_table(self, temb):
        shift, scale = self.shift_scale(temb)
        return torch.cat([shift.float(), (1.0 + scale).float()], 1).contiguous()  # as pipeline.set_head_and_input

    def din_now(self):
        g = self.dit.g
        return DecoderInput(**{**self.din.__dict__, "latents": g.din_latents})

    # the warmup's first decode call: append the head, decoder input and decoder blocks to dit_swap's launch
    @torch.no_grad()
    def prepare(self, module):
        t0 = time.time()
        dit, kw, meta = self.dit, self.kwargs, self.last["meta"]
        g = dit.g
        self.steps = len(self.sigmas)
        x0_step, nxt = self.sigmas[-1]  # the last step: x0 = x + (1 - t) v, and the grid's next sigma (0)
        tr = self.transformer
        tile_rows = (meta.variable_block_sizes.numel() + 1) // 2 * 128
        index = kw["timestep_indices"].to(torch.int32)
        index = index.new_zeros(tile_rows).index_copy_(0, meta.untile_combined_index, index)  # tile order
        shift, scale = self.shift_scale(self.last["temb"])
        assert tr.proj_out.weight.dtype == torch.float32 and tr.norm_out.norm.weight.dtype == bf16, "dtypes moved"
        head = Head(norm=tr.norm_out.norm.weight, shift=shift, scale=scale, index=index, w=tr.proj_out.weight,
                    b=tr.proj_out.bias, eps=float(tr.norm_out.norm.eps))
        video_rows = g.tile_rows.long()[meta.untile_combined_index[kw["video_indices"]].long()]
        assert (video_rows >= 0).all()
        shape = self.last["shape"]  # [batch, 24, frames, height, width]
        dec = module.decoder
        din = DecoderInput(latents=kw["hidden_states"][0].float().clone(), step=x0_step,
                           mean=module.latents_mean.view(-1), std=module.latents_std.view(-1),
                           conv_w=module.post_quant_conv.weight.view(24, 24), conv_b=module.post_quant_conv.bias,
                           proj_w=dec.proj_in.weight, proj_b=dec.proj_in.bias,
                           register=dec.register_tokens.view(-1, 2048), video_rows=video_rows,
                           latent_shape=(int(shape[2]), int(shape[3]), int(shape[4])))
        assert din.latents.shape[0] == shape[2] * shape[3] * shape[4] // 4, "condition rows are not handled"
        fake = fake_vae(like=module)
        _, tiles, tokens = decoder_index_maps(din.latent_shape, fake, vae_swap._DECODE_CLIP)
        cos, sin = self.rope(dec, fake, tokens)
        weights = {**self.vae.mk.weights, "dec_cos": cos.repeat(tiles, 1), "dec_sin": sin.repeat(tiles, 1)}
        append_decoder(g, head, din, weights, self.vae.mk.eps, len(dec.transformer_blocks), timings=False, vae=fake,
                       decode_clip=vae_swap._DECODE_CLIP)
        g.full_instructions = g.instructions
        g.instructions = g.dit_instructions
        self.ready, self.din = True, din
        print(f"one launch: {self.steps} steps, {tiles} decoder tiles, {g.full_instructions.shape[1]} instructions per SM, "
              f"last step x0 = x + {x0_step:.4f} v (next sigma {nxt:.4f}), its max error against the scheduler "
              f"{self.euler_err:.2e}, built in {time.time() - t0:.0f} s",
              flush=True)

    def rope(self, dec, fake, tokens):
        """the decoder's rope tables of one tile, as vae_swap.decoder_forward computes them"""
        f = fake.tokens_chunk_size + fake.token_overlap
        h = fake.tile_sample_min_height // fake.spatial_compression_ratio
        w = fake.tile_sample_min_width // fake.spatial_compression_ratio
        assert f * h * w + dec.num_register_tokens + 1 == tokens, (f, h, w, tokens)
        dev = dec.register_tokens.device
        grids = [2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=dev) / size) - 1.0 for size in (f, h, w)]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)[None]
        pos = torch.cat([pos, pos.new_zeros((1, dec.num_register_tokens + 1, 3))], dim=1)
        cos, sin = dec.rope(pos)
        return tuple(t.reshape(tokens, fused_block.ROTARY).float().contiguous() for t in (cos, sin))

    # decode calls: the warmup builds the launch after its first; a one_launch request reads its rows
    def decode_clip(self, module, z):
        if self.arm == "one_launch" and self.ready:
            mk = self.vae.mk
            self.vae.mk = Rows(self)
            try:
                return self.vae_decode_clip(module, z)
            finally:
                self.vae.mk = mk
        out = self.vae_decode_clip(module, z)  # the first call loads and packs the decoder (vae_swap)
        if self.arm == "fastvideo" and not self.ready and self.last:
            self.prepare(module)
        return out
