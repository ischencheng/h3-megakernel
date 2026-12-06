# module for final combination of all 8 denoising steps and the video decoder into the Hazy framework
import functools

import torch
import torch.nn.functional as F
from fastvideo.forward_context import get_forward_context
from fastvideo.models.dits import minimax_h3

import dit_swap
import full_swap

bf16 = torch.bfloat16


class FinalMk(full_swap.FullSwap):

    def __init__(self):
        super().__init__()
        self.ready, self.transformer = False, None
        self.timesteps, self.ref_tables = [], []  # denoising timesteps and (adaln, head) shift/scale values for that step
        final = self
        model_forward = minimax_h3.MiniMaxH3Transformer3DModel.forward  # dit_swap's wrapper

        @functools.wraps(model_forward)
        def model(module, *args, **kwargs):
            final.transformer = module
            if final.arm == "fastvideo" and not final.ready:
                if get_forward_context().current_timestep == 0:
                    final.timesteps, final.ref_tables = [], []
                final.timesteps.append(kwargs["timestep"].clone())
            return model_forward(module, *args, **kwargs)

        minimax_h3.MiniMaxH3Transformer3DModel.forward = model
        self.dit.block = self.block
        self.vae_decode_clip = self.vae.decode_clip
        self.vae.decode_clip = self.decode_clip

    @torch.no_grad()
    def block(self, module, x, temb, adaln_indices, rotary_emb, seq_len):
        if self.arm == "fastvideo" and not self.ready and module is self.dit.blocks[0]:
            self.ref_tables.append(self.tables(temb))  # inside FastVideo's forward: its temb and cache key
        return dit_swap.DitSwap.block(self.dit, module, x, temb, adaln_indices, rotary_emb, seq_len)

    # the warmup's first decode call: every step has run, so its tables can be built and checked
    def decode_clip(self, module, z):
        out = self.vae_decode_clip(module, z)
        if self.arm == "fastvideo" and not self.ready and self.ref_tables:
            self.prepare()
        return out

    def temb(self, timestep):
        """the model's timestep embedding, as minimax_h3.py:1443-1447; sets the blocks' adaLN cache key to match"""
        tr = self.transformer
        temb = tr.time_proj(timestep)
        temb = tr.time_embedder(temb.to(tr.time_embedder.fc_in.weight.dtype))
        if tr.adaln_basis is not None:
            temb, _ = tr.adaln_basis(F.silu(temb).to(tr.adaln_basis.weight.dtype))
        if getattr(tr, "_adaln_host_cache", False):
            key = (tuple(timestep.reshape(-1).tolist()), tuple(temb.shape), str(temb.dtype))
            for b in tr.transformer_blocks:
                b.adaln_proj._cache_key = key
        return temb

    def head_table(self, temb):
        """norm_out's shift and 1 + scale per timestep"""
        norm_out = self.transformer.norm_out
        t = F.silu(temb) if norm_out.apply_silu else temb
        shift_scale, _ = norm_out.linear(t.to(norm_out.linear.weight.dtype))
        shift, scale = shift_scale.chunk(2, dim=-1)
        return torch.cat([shift.float(), (1.0 + scale).float()], 1).contiguous()

    def tables(self, temb):
        """one step's tables"""
        adaln = torch.stack([F.pad(torch.cat(b.adaln_proj(temb), dim=1).to(bf16), (0, 0, 0, 1)) for b in self.dit.blocks])
        return adaln, self.head_table(temb)

    @torch.no_grad()
    def step_tables(self):
        """[steps, blocks, rows + 1, 6 x 5376] adaLN and [steps, rows, 2 x 5376] norm_out tables of every step"""
        adaln, head = zip(*(self.tables(self.temb(t)) for t in self.timesteps))
        return torch.stack(adaln), torch.stack(head)

    @torch.no_grad()
    def prepare(self):
        adaln, head = self.step_tables()
        assert len(self.ref_tables) == adaln.shape[0], (len(self.ref_tables), adaln.shape[0])
        for s, (ref_adaln, ref_head) in enumerate(self.ref_tables):
            assert torch.equal(adaln[s], ref_adaln) and torch.equal(head[s], ref_head), f"step {s}'s tables differ"
        self.adaln_tables, self.head_tables, self.ready = adaln, head, True
        print(f"final mk: {adaln.shape[0]} steps' tables, adaLN {tuple(adaln.shape)}, norm_out {tuple(head.shape)}, "
              f"same as fast video", flush=True)
