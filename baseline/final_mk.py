# module for final combination of all 8 denoising steps and the video decoder into the Hazy framework: arm final runs
# a request's whole DiT (every step's DIT_STEP, 50 blocks and head) and the video decoder in one megakernel launch
# (megakernel/results/one-launch-plan.md). It replaces FastVideo's denoising stage: one launch, then the final latents
# for FastVideo's video and audio decoding stages; the decode calls take the launch's decoder rows
import functools
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from fastvideo.forward_context import get_forward_context, set_forward_context
from fastvideo.models.dits import minimax_h3
from fastvideo.pipelines.basic.minimax_h3.stages import minimax_h3_denoising as denoising

import dit_swap
import full_swap
import one_launch
import vae_swap
from pipeline import (AUDIO, DecoderInput, Head, append_decoder, decoder_index_maps, decoder_reads_step_latents,
                      fake_vae, head_instruction, set_step_inputs, step_instruction, step_scalars)

bf16 = torch.bfloat16
ARMS = {"fastvideo": ("fastvideo", "fastvideo"), "final": ("fastvideo", "megakernel")}


class Rows:
    """stands in for vae_swap's decoder megakernel: hands out the launch's decoder rows in decode order"""

    def __init__(self, final):
        self.final = final

    def forward(self, x, rotary_emb):
        final, n = self.final, x.shape[0] * x.shape[1]
        x.view(n, -1).copy_(final.dit.g.dec_x[final.rows_next:final.rows_next + n])
        final.rows_next += n
        return x


class FinalMk(full_swap.FullSwap):

    def __init__(self):
        super().__init__()
        self.ready, self.transformer = False, None
        self.ref_tables, self.indices = [], []  # per warmup step: FastVideo's (adaln, head) tables, timestep_indices
        self.first = {}  # the warmup's step 0: the model's arguments, block 0's inputs and attention metadata
        self.sched = None  # the warmup's video and audio schedules: (timesteps, sigmas, stochastic)
        self.vae.check_blocks = ()  # vae_swap's block checks would run on Rows
        self.vae_module = None  # the VAE, from the warmup's decode: the launch is built at the first arm final request
        self.timeline = os.environ.get("H3MK_FINAL_TIMELINE") == "1"  # fastvideo_capacity.py --timeline
        self.timeline_saved = False
        final = self
        model_forward = minimax_h3.MiniMaxH3Transformer3DModel.forward  # dit_swap's wrapper

        @functools.wraps(model_forward)
        def model(module, *args, **kwargs):
            final.transformer = module
            step = get_forward_context().current_timestep
            if final.arm == "fastvideo" and not final.ready:
                if step == 0:
                    final.ref_tables, final.first, final.indices = [], {"kwargs": dict(kwargs)}, []
                final.indices.append(kwargs["timestep_indices"].clone())  # which table row each token reads
            return model_forward(module, *args, **kwargs)

        minimax_h3.MiniMaxH3Transformer3DModel.forward = model
        stage_forward = denoising.MiniMaxH3DenoisingStage.forward

        @functools.wraps(stage_forward)
        def stage(module, batch, args):
            if final.arm == "final" and not final.ready and final.vae_module is not None:
                final.prepare(final.vae_module)  # here, not in the warmup's decode: FastVideo's VAE has its memory back
            if final.arm == "final" and final.ready:
                return final.denoise(batch)
            out = stage_forward(module, batch, args)
            if final.arm == "fastvideo" and not final.ready:  # the schedules the warmup's steps ran on
                final.sched = [(s.timesteps.float().clone(), s.sigmas.float().clone(), bool(s._stochastic_sampling))
                               for s in (module.scheduler, module.audio_scheduler)]
            return out

        denoising.MiniMaxH3DenoisingStage.forward = stage
        self.dit.block = self.block
        self.vae_decode_clip = self.vae.decode_clip
        self.vae.decode_clip = self.decode_clip

    def set_arm(self, arm):
        assert arm in ARMS, arm
        self.arm, self.rows_next = arm, 0
        self.dit.set_arm(ARMS[arm][0])
        self.vae.set_arm(ARMS[arm][1])

    def report(self):
        if self.arm == "final" and self.timeline and not self.timeline_saved and self.dit.events:
            self.save_timeline()
        return {**super().report(), "arm": self.arm}

    @torch.no_grad()
    def save_timeline(self):
        """arm final's launch per SM and instruction: opcode, step, consumer start (cycles since the SM's start, 32 bits,
        wrapping), duration and wait for inputs (cycles), for megakernel/src/tests/final_timeline.py"""
        torch.cuda.synchronize()
        g, (start_ev, end_ev) = self.dit.g, self.dit.events[-1]
        ins, t = g.instructions, g.timings
        s0, warps = t[..., 11], min(8, (t.shape[-1] - 11) // 2)  # the consumer warps the record holds (TIMING_SLOTS)
        start = s0 + (t[..., 11:11 + 2 * warps:2] - s0[..., None]).amin(-1)  # their first start and last end; int32
        dur = s0 + (t[..., 12:12 + 2 * warps:2] - s0[..., None]).amax(-1) - start  # differences wrap as the clocks do
        if t.shape[-1] > 45:  # inputs ready (slot 45), if it waited
            wait = torch.where(t[..., 45] != 0, t[..., 45] - start, 0).clamp(min=0)
        else:  # a short record: waiting for inputs counts as busy
            wait = torch.zeros_like(start)
        out = Path(os.environ.get("OUT_DIR", "out")) / "final_timeline.pt"
        torch.save({"opcode": ins[..., 0].to(torch.uint8).cpu(), "step": (ins[..., 9] >> 16).to(torch.uint8).cpu(),
                    "warps": warps, "has_wait": t.shape[-1] > 45,
                    "start": start.cpu(), "dur": dur.cpu(), "wait": wait.cpu(), "lens": list(g.sm_lens),
                    "launch_ms": start_ev.elapsed_time(end_ev), "steps": self.steps}, out)
        self.timeline_saved = True
        print(f"final mk: timeline of {sum(g.sm_lens)} instructions in {out}", flush=True)

    # the warmup runs FastVideo's blocks; block 0 keeps each step's tables, and step 0's inputs for the build
    @torch.no_grad()
    def block(self, module, x, temb, adaln_indices, rotary_emb, seq_len):
        if self.arm == "fastvideo" and not self.ready and module is self.dit.blocks[0]:
            self.ref_tables.append(self.tables(temb))  # inside FastVideo's forward: its temb and cache key
            if "block" not in self.first:
                ctx = get_forward_context()
                self.first.update(block=(x.clone(), temb, adaln_indices, rotary_emb), meta=ctx.attn_metadata,
                                  shape=tuple(ctx.forward_batch.raw_latent_shape))
        return dit_swap._BLOCK(module, x, temb, adaln_indices, rotary_emb, seq_len)

    # arm final: the whole denoising stage as one launch
    @torch.no_grad()
    def denoise(self, batch):
        """this request's starting latents and text rows into the launch, the launch, then the final latents as
        FastVideo's last scheduler step leaves them: sigma_next = 0, so x0 = x + (1 - t) v, from the launch's latents at
        the last step and its last velocity; and the stage's other outputs"""
        g, tr = self.dit.g, self.transformer
        R, last, dev = g.x.shape[0], self.steps - 1, g.x.device
        g.step_lat.zero_()
        g.step_lat[self.video_rows] = batch.latents.to(dev).float()
        g.step_lat[self.audio_rows, :AUDIO] = batch.audio_latents.to(dev).float()
        with set_forward_context(current_timestep=0, attn_metadata=self.first["meta"], forward_batch=batch):
            text = tr._refined_text(batch.prompt_embeds[0].to(dev),
                                    text_attn_metadata=self.first["kwargs"].get("text_attn_metadata"))
        g.step_text.copy_(text[0])
        self.rows_next = 0
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        self.dit.mk.h3(*g.args(), stream=torch.cuda.current_stream())
        end.record()
        self.dit.events.append((start, end))

        (v_t, _, _), (a_t, _, _) = self.sched
        out = slice(last * R, (last + 1) * R)  # the last step's velocities
        x_v, x_a = g.step_lat.index_select(0, self.video_rows), g.step_lat[:, :AUDIO].index_select(0, self.audio_rows)
        v, a = g.head_v[out].index_select(0, self.video_rows), g.head_a[out].index_select(0, self.audio_rows)
        batch.latents = (x_v + (1 - v_t[-1]) * v).to(batch.latents.dtype)
        batch.audio_latents = (x_a + (1 - a_t[-1]) * a).to(batch.audio_latents.dtype)
        batch.timesteps, batch.step_index, batch.timestep = v_t, last, v_t[-1]
        return batch

    # decode calls: the warmup builds the launch after its first; an arm final request reads the launch's rows
    def decode_clip(self, module, z):
        if self.arm == "final" and self.ready:
            mk = self.vae.mk
            self.vae.mk = Rows(self)
            try:
                return self.vae_decode_clip(module, z)
            finally:
                self.vae.mk = mk
        out = self.vae_decode_clip(module, z)  # the first call loads and packs the decoder (vae_swap)
        if self.arm == "fastvideo" and not self.ready and self.ref_tables:
            self.vae_module = module  # the warmup ran every step: the first arm final request builds the launch
        return out

    def shift_scale(self, temb):
        """norm_out's shift and scale per timestep, in its linear's dtype"""
        norm_out = self.transformer.norm_out
        t = F.silu(temb) if norm_out.apply_silu else temb
        shift_scale, _ = norm_out.linear(t.to(norm_out.linear.weight.dtype))
        return shift_scale.chunk(2, dim=-1)

    def head_table(self, temb):
        """norm_out's shift and 1 + scale per timestep"""
        shift, scale = self.shift_scale(temb)
        return torch.cat([shift.float(), (1.0 + scale).float()], 1).contiguous()

    def tables(self, temb):
        """one step's tables"""
        adaln = torch.stack([F.pad(torch.cat(b.adaln_proj(temb), dim=1).to(bf16), (0, 0, 0, 1)) for b in self.dit.blocks])
        return adaln, self.head_table(temb)

    # the warmup's first decode call: every step has run, so build the whole request's launch
    @torch.no_grad()
    def prepare(self, module):
        t0 = time.time()
        gib = lambda b: f"{b / 2**30:.2f} GiB"
        mem = lambda tag: print(f"final mk memory {tag}: allocated {gib(torch.cuda.memory_allocated())}, "
                                f"reserved {gib(torch.cuda.memory_reserved())}", flush=True)
        mem("at prepare")

        def held(tag):  # the launch's tensors by name (a list's summed), each storage counted once
            sizes, seen = {}, set()
            for name, t in vars(self.dit.g).items():
                for u in (t if isinstance(t, list) else [t]):
                    if isinstance(u, torch.Tensor) and u.is_cuda and u.untyped_storage().data_ptr() not in seen:
                        seen.add(u.untyped_storage().data_ptr())
                        sizes[name] = sizes.get(name, 0) + u.untyped_storage().nbytes()
            top = sorted(sizes.items(), key=lambda kv: -kv[1])
            print(f"final mk memory {tag}: launch globals hold {gib(sum(b for _, b in top))}; largest: "
                  + ", ".join(f"{n} {gib(b)}" for n, b in top[:12]), flush=True)
        adaln, head_tab = (torch.stack(t) for t in zip(*self.ref_tables))  # every step's, as FastVideo's forward made them
        self.ref_tables = []
        steps = adaln.shape[0]
        kw, meta, tr = self.first["kwargs"], self.first["meta"], self.transformer
        (v_t, v_sig, v_sto), (a_t, a_sig, a_sto) = self.sched
        assert not v_sto and not a_sto, "the stochastic sampler is not ported"
        assert getattr(tr, "pdd_steps", None) is None, "PDD heads are not ported"
        assert len(v_t) == len(a_t) == steps, (len(v_t), len(a_t), steps)
        assert all(torch.equal(i, self.indices[0]) for i in self.indices), "tokens change table rows between steps"
        assert all(l.weight.dtype == torch.float32 for l in (tr.proj_in, tr.audio_proj_in, tr.proj_out, tr.audio_proj_out))
        assert tr.norm_out.norm.weight.dtype == bf16, "dtypes moved"

        # the layout: compact rows of the video, audio and text tokens (in the model's own order), tile-order masks
        x, temb, adaln_indices, rotary_emb = self.first["block"]
        inputs = self.dit.inputs(meta, x, temb, adaln_indices, rotary_emb)
        untile = meta.untile_combined_index
        tile_rows = (meta.variable_block_sizes.numel() + 1) // 2 * 128
        audio_t = torch.zeros(tile_rows, dtype=torch.bool, device=x.device)
        audio_t[untile[kw["audio_indices"]].long()] = True
        index = kw["timestep_indices"].to(torch.int32)
        index = index.new_zeros(tile_rows).index_copy_(0, untile, index)  # tile order
        shift, scale = self.shift_scale(temb)  # their dtype; the launch reads every step's from head_table
        head = Head(norm=tr.norm_out.norm.weight, shift=shift, scale=scale, index=index, w=tr.proj_out.weight,
                    b=tr.proj_out.bias, eps=float(tr.norm_out.norm.eps), aw=tr.audio_proj_out.weight,
                    ab=tr.audio_proj_out.bias, audio=audio_t)
        # each step's update from the step before, as MiniMaxH3Scheduler.step: video's, then audio's
        scal = [(0,) * 6] + [step_scalars(v_t[s - 1], v_sig[s - 1], v_sig[s]) + step_scalars(a_t[s - 1], a_sig[s - 1], a_sig[s])
                             for s in range(1, steps)]

        self.dit.g = None  # dit_swap's own launch, if any
        torch.cuda.empty_cache()
        mem("before build_layers")
        self.dit.build(meta, inputs, steps=steps, head=head_instruction(head), step=step_instruction(scal, audio_t))
        g = self.dit.g
        freed = self.dit.share_weights()  # FastVideo's block weights become views of the launch's
        torch.cuda.empty_cache()
        print(f"final mk: FastVideo's block weights now share the launch's copy, {gib(freed)} freed", flush=True)
        mem("after build_layers")
        held("after build_layers")
        rows = lambda name: g.tile_rows.long()[untile[kw[name]].long()]
        video_rows, audio_rows, text_rows = rows("video_indices"), rows("audio_indices"), rows("text_indices")
        assert (video_rows >= 0).all() and (audio_rows >= 0).all() and (text_rows >= 0).all()

        # the decoder after the last step's head, on its latents (step_lat) and velocity
        shape = self.first["shape"]  # [batch, 24, frames, height, width]
        dec = module.decoder
        din = DecoderInput(latents=kw["hidden_states"][0].float(), step=float(1 - v_t[-1]),
                           mean=module.latents_mean.view(-1), std=module.latents_std.view(-1),
                           conv_w=module.post_quant_conv.weight.view(24, 24), conv_b=module.post_quant_conv.bias,
                           proj_w=dec.proj_in.weight, proj_b=dec.proj_in.bias,
                           register=dec.register_tokens.view(-1, 2048), video_rows=video_rows,
                           latent_shape=(int(shape[2]), int(shape[3]), int(shape[4])))
        assert din.latents.shape[0] == shape[2] * shape[3] * shape[4] // 4, "condition rows are not handled"
        fake = fake_vae(like=module)
        _, tiles, tokens = decoder_index_maps(din.latent_shape, fake, vae_swap._DECODE_CLIP)
        cos, sin = one_launch.OneLaunch.rope(self, dec, fake, tokens)
        weights = {**self.vae.mk.weights, "dec_cos": cos.repeat(tiles, 1), "dec_sin": sin.repeat(tiles, 1)}
        append_decoder(g, head, din, weights, self.vae.mk.eps, len(dec.transformer_blocks), vae=fake,
                       decode_clip=vae_swap._DECODE_CLIP, keep_blocks=False, timings=self.timeline,
                       dec_waves=int(os.environ.get("H3MK_DEC_WAVES", "2")))  # fastvideo_capacity.py --dec-waves
        mem("after append_decoder")

        # DIT_STEP's inputs (the latents are this request's, set again by each request), every step's tables
        text = x[0].index_select(0, kw["text_indices"])  # block 0's input: _refined_text's rows
        set_step_inputs(g, kw["hidden_states"][0], kw["audio_hidden_states"][0], video_rows, audio_rows, text, text_rows,
                        tr.proj_in.weight, tr.proj_in.bias, tr.audio_proj_in.weight, tr.audio_proj_in.bias)
        decoder_reads_step_latents(g)
        # what the final arm never uses again: vae_swap's decoder buffers per clip shape (its weights stay, g holds
        # them), and with no FastVideo arm after the warmup, FastVideo's own FC1 weights (the launch's are repacked)
        self.vae.mk.runs.clear()
        if os.environ.get("H3MK_FINAL_ONLY") == "1":
            for b in self.dit.blocks:
                for name in ("_nvfp4_weight", "_nvfp4_weight_scale"):
                    setattr(b.ff.fc_in, name, getattr(b.ff.fc_in, name).new_empty(0))
        torch.cuda.empty_cache()
        g.adaln_table = adaln.flatten(0, 1).contiguous()  # [steps * blocks, rows, 6 x 5376]
        g.head_table = head_tab.reshape(-1, head_tab.shape[-1]).contiguous()  # [steps * timesteps, 2 x 5376]
        self.video_rows, self.audio_rows, self.steps, self.ready = video_rows, audio_rows, steps, True
        mem("after set_step_inputs")
        held("at the end")
        ins = g.instructions
        print(f"final mk: {steps} steps x {len(self.dit.blocks)} blocks, {tiles} decoder tiles in one launch, "
              f"{ins.shape[1]} instructions per SM ({ins.numel() * 4 / 2**20:.0f} MiB), built in {time.time() - t0:.0f} s, "
              f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
