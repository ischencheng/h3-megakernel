"""the last denoising step's DiT blocks, its head, the video decoder's input and its blocks in one launch;
which latent each decoder row reads comes from FastVideo's own unpatchify and VAE tiling run on indices"""

import struct
import types
from dataclasses import dataclass

import torch

from decoder import DEC_MODE, ROWS_PER_OP, dec_cost, decoder_rows
from dit_block import DitBlockModel, build_layers
from instructions import DecInput, DitHead, DitStep
from scheduler import set_instructions

H, C, PATCH, AUDIO, DEC_H = 5376, 24, 96, 32, 2048
HEAD_COST, INPUT_COST = 0.3, 0.05  # ms per DIT_HEAD and DEC_INPUT instruction, for simulate_assign


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


@dataclass
class Head:
    """FastVideo's MiniMaxH3AdaLayerNormOut + proj_out"""
    norm: torch.Tensor   # [5376] bf16 RMSNorm weight
    shift: torch.Tensor  # [timesteps, 5376] norm_out.linear(silu(temb)) halves, in that module's dtype
    scale: torch.Tensor
    index: torch.Tensor  # [rows] int32 table row of each token (tile order, like DitBlockModel.adaln_index)
    w: torch.Tensor      # [96, 5376] fp32 proj_out weight
    b: torch.Tensor      # [96] fp32 proj_out bias
    eps: float = 1e-5
    twice: int = 0       # 1 if torch's rms_norm here rounds to bf16 before the weight too (DitHead.twice)
    aw: torch.Tensor | None = None  # [32, 5376] fp32 audio_proj_out weight, None: no audio head
    ab: torch.Tensor | None = None  # [32] fp32 audio_proj_out bias
    audio: torch.Tensor | None = None  # [rows] bool, tile order: the audio tokens, whose tiles also run audio_proj_out


def head_instruction(head: Head):
    """(g, c) -> DIT_HEAD of compact row tile c, with audio set on the tiles that hold audio tokens"""
    def make(g, c):
        audio = head.audio is not None and bool(head.audio[g.row_map.long()][128 * c:128 * (c + 1)].any())
        return DitHead(c, f32_bits(head.eps), head.twice, int(head.scale.dtype != torch.bfloat16), int(audio))
    return make


@dataclass
class DecoderInput:
    """the VAE side: the last step's x0, denormalize, post_quant_conv, proj_in, register and cls tokens"""
    latents: torch.Tensor   # [video tokens, 96] fp32: x_t, the latents the last step starts from
    step: float             # x0 = latents + step * velocity: 1 - t of the last step for MiniMaxH3Scheduler
    mean: torch.Tensor      # [24] latents_mean
    std: torch.Tensor       # [24] latents_std
    conv_w: torch.Tensor    # [24, 24] post_quant_conv weight (1x1x1)
    conv_b: torch.Tensor    # [24]
    proj_w: torch.Tensor    # [2048, 24] decoder proj_in weight
    proj_b: torch.Tensor    # [2048]
    register: torch.Tensor  # [4, 2048] decoder register tokens
    video_rows: torch.Tensor  # [video tokens] int: compact DiT row of each video token, in latent row order
    latent_shape: tuple     # (frames, height, width) of the latent video


def fake_vae(like=None):
    """FastVideo's AutoencoderKLMiniMaxH3 on the meta device, its decode code without weights; like: a loaded VAE
    whose config and tiling to copy"""
    from fastvideo.configs.models.vaes.minimax_h3_video import MiniMaxH3VideoVAEConfig
    from fastvideo.models.vaes.minimax_h3_video import AutoencoderKLMiniMaxH3
    with torch.device("meta"):
        vae = AutoencoderKLMiniMaxH3(like.model_config if like is not None else MiniMaxH3VideoVAEConfig())
    vae.use_tiling = True
    if like is not None:  # the running VAE's tiling, which the pipeline may have changed
        for name in ("use_tiling", "tile_sample_min_height", "tile_sample_min_width", "tile_sample_min_overlap_height",
                     "tile_sample_min_overlap_width"):
            setattr(vae, name, getattr(like, name))
    return vae


def decoder_index_maps(latent_shape, vae=None, decode_clip=None):
    """per decoder row (all clips' tiles in decode order) and channel: the flat index into the [video tokens, 96]
    latent rows, or -1 - k for register token k (4: cls); returns ([rows, 24] int32, tiles, tokens per tile)"""
    from fastvideo.pipelines.basic.minimax_h3.packing import unpatchify_video_tokens
    vae = vae or fake_vae()
    frames, height, width = latent_shape
    n = frames * (height // 2) * (width // 2)
    idx = torch.arange(n * PATCH, dtype=torch.float32).view(1, n, PATCH)  # exact up to 2**24
    assert n * PATCH < 2 ** 24
    z = unpatchify_video_tokens(idx, frames, height, width, C, (1, 2, 2))
    seen = []

    class Record(torch.nn.Module):  # stands in for the decoder: keeps its input [tiles, 24, frames, h, w]
        def forward(self, x):
            seen.append(x.detach().clone())
            b, _, f, h, w = x.shape
            p, pt = vae.spatial_compression_ratio, vae.temporal_compression_ratio
            return torch.zeros(b, 3, f * pt, h * p, w * p)

    vae._project_decoder_tile = types.MethodType(lambda self, tile: tile, vae)  # post_quant_conv runs in DEC_INPUT
    vae.decoder = Record()
    if decode_clip is not None:  # FastVideo's own _decode_clip, when a swap has replaced the class's
        vae._decode_clip = types.MethodType(decode_clip, vae)
    for _ in vae._decode_chunks(z):
        pass
    rows = []
    for x in seen:
        b, c, f, h, w = x.shape
        lat = x.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c).long()  # the decoder's token order
        regs = -1 - torch.arange(5).view(1, 5, 1).expand(b, 5, c)  # 4 register tokens, then cls
        rows.append(torch.cat([lat, regs], 1))
    tokens = rows[0].shape[1]
    out = torch.cat(rows).reshape(-1, c).to(torch.int32)
    return out, out.shape[0] // tokens, tokens


def head_reference(x: torch.Tensor, head: Head, index: torch.Tensor) -> torch.Tensor:
    """FastVideo's eager norm_out + proj_out on compact rows x [S, 5376] bf16, in its dtypes"""
    h = torch.nn.functional.rms_norm(x, (H,), head.norm, head.eps)
    i = index.long()
    h = h * (1.0 + head.scale[i]) + head.shift[i]
    return torch.nn.functional.linear(h.float(), head.w, head.b)


def decoder_input_reference(v: torch.Tensor, din: DecoderInput, vidx: torch.Tensor, lidx: torch.Tensor):
    """the decoder's input rows from velocity rows v [S, 96] as FastVideo computes them, all in fp32"""
    vel = v.float().reshape(-1)[vidx.clamp(min=0).long()]
    x = din.latents.reshape(-1)[lidx.clamp(min=0).long()]
    z = (x + din.step * vel) * din.std + din.mean
    y = z @ din.conv_w.T + din.conv_b
    out = y @ din.proj_w.T + din.proj_b
    kind = vidx[:, 0]
    reg = torch.cat([din.register, torch.zeros_like(din.register[:1])])
    return torch.where(kind[:, None] < 0, reg[(-1 - kind).clamp(min=0).long()], out)


def step_scalars(t: float, sigma: float, sigma_next: float) -> tuple[int, int, int]:
    """DitStep's 1 - t, ratio and 1 - ratio of one modality as float32 bits, as MiniMaxH3Scheduler.step computes them:
    t from scheduler.timesteps, sigma and sigma_next from scheduler.sigmas, all float32"""
    t, sigma, sigma_next = (torch.as_tensor(v, dtype=torch.float32) for v in (t, sigma, sigma_next))
    ratio = sigma_next / sigma
    return f32_bits(float(1 - t)), f32_bits(float(ratio)), f32_bits(float(1.0 - ratio))


def step_reference(lat: torch.Tensor, vel: torch.Tensor, t: float, sigma: float, sigma_next: float) -> torch.Tensor:
    """MiniMaxH3Scheduler.step's deterministic update of fp32 latents with fp32 velocity, in its order of operations"""
    f32 = lambda v: torch.as_tensor(v, dtype=torch.float32, device=lat.device)
    denoised = lat + (1 - f32(t)) * vel
    ratio = f32(sigma_next) / f32(sigma)
    return ratio * lat + (1.0 - ratio) * denoised


def embed_reference(lat, text, src, w, b, aw, ab) -> torch.Tensor:
    """x [rows, 5376] bf16 as FastVideo builds it from the latents: proj_in on video rows, audio_proj_in on audio rows,
    the text rows as they are, zeros on pad rows; lat and src as DitStep's step_lat and step_src"""
    x = torch.zeros(lat.shape[0], H, dtype=torch.bfloat16, device=lat.device)
    src = src.long()
    v, a, t = (src == -2).nonzero().squeeze(1), (src == -3).nonzero().squeeze(1), (src >= 0).nonzero().squeeze(1)
    x[v] = torch.nn.functional.linear(lat[v], w, b).to(torch.bfloat16)
    x[a] = torch.nn.functional.linear(lat[a, :AUDIO], aw, ab).to(torch.bfloat16)
    x[t] = text[src[t]]
    return x


def step_instruction(scalars: list, audio: torch.Tensor | None = None):
    """(g, step, c) -> DIT_STEP of compact row tile c; scalars[step]: step_scalars(...) of video then audio (6 ints)
    for the update into that step (step 0's are not read); audio as Head.audio, so the same tiles as the heads"""
    def make(g, st, c):
        flag = audio is not None and bool(audio[g.row_map.long()][128 * c:128 * (c + 1)].any())
        return DitStep(c, *scalars[st], int(flag))
    return make


def set_step_inputs(g, lat_v, lat_a, video_rows, audio_rows, text, text_rows, w, b, aw, ab):
    """DIT_STEP's globals: the starting latents lat_v [n_video, 96] and lat_a [n_audio, 32] fp32 on their compact
    rows video_rows and audio_rows, the _refined_text rows text [n_text, 5376] on text_rows, and proj_in and
    audio_proj_in: w [5376, 96], aw [5376, 32] fp32 weights, b, ab biases"""
    dev, R = g.x.device, g.x.shape[0]
    g.step_lat = torch.zeros(R, PATCH, device=dev)
    g.step_lat[video_rows.long()] = lat_v.float()
    g.step_lat[audio_rows.long(), :AUDIO] = lat_a.float()
    src = torch.full((R,), -1, dtype=torch.int32, device=dev)  # pad
    src[video_rows.long()], src[audio_rows.long()] = -2, -3
    src[text_rows.long()] = torch.arange(text_rows.numel(), dtype=torch.int32, device=dev)
    g.step_src = src
    g.step_text = text.to(torch.bfloat16).contiguous()

    def split(m):  # fp32 as bf16 high halves, then low halves
        m = m.detach().float()
        hi = m.bfloat16()
        return torch.cat([hi, (m - hi.float()).bfloat16()]).contiguous()
    g.step_w, g.step_aw = split(w), split(aw)
    g.step_b, g.step_ab = b.detach().float().contiguous(), ab.detach().float().contiguous()


def decoder_reads_step_latents(g):
    """after append_decoder and set_step_inputs: DEC_INPUT takes the last step's latents from step_lat, by compact
    row, as head_v (din_vidx without its step offset)"""
    steps = g.num_layers // (g.norm_weight_vec.shape[0] // 2)
    last = (steps - 1) * g.x.shape[0] * PATCH
    g.din_lidx = torch.where(g.din_vidx >= 0, g.din_vidx - last, g.din_lidx).to(torch.int32).contiguous()
    g.din_latents = g.step_lat


def set_head_and_input(g, head: Head, din: DecoderInput, vidx: torch.Tensor):
    """DIT_HEAD's and DEC_INPUT's globals; head.index is in tile order, the head runs on compact rows"""
    dev = g.x.device
    row_map = g.row_map.long()
    rows = g.x.shape[0]
    index = torch.zeros(rows, dtype=torch.int32, device=dev)
    index[:row_map.numel()] = head.index[row_map].to(torch.int32)
    g.head_norm, g.head_index = head.norm.detach().reshape(1, H).contiguous(), index  # plain tensors, not parameters
    g.head_table = torch.cat([head.shift.float(), (1.0 + head.scale).float()], 1).contiguous()  # 1 + scale in its dtype
    w = head.w.detach().float()
    w_hi = w.bfloat16()
    g.head_w = torch.cat([w_hi, (w - w_hi.float()).bfloat16()]).contiguous()
    g.head_b = head.b.detach().float().clone()
    steps = g.num_layers // (g.norm_weight_vec.shape[0] // 2)
    g.head_v = torch.zeros(steps * rows, PATCH, device=dev)  # every step's velocity, step s at rows s * rows ...
    if head.aw is not None:  # audio_proj_out split the same way, for the tiles with audio rows
        aw = head.aw.detach().float()
        aw_hi = aw.bfloat16()
        g.head_aw = torch.cat([aw_hi, (aw - aw_hi.float()).bfloat16()]).contiguous()
        g.head_ab = head.ab.detach().float().clone()
    g.head_a = torch.zeros(steps * rows, AUDIO, device=dev)
    # the latent row index (token n, element k) -> compact row of token n, element k
    lidx = vidx.clamp(min=0)
    token, elem = lidx // PATCH, lidx % PATCH
    g.din_lidx = lidx.to(torch.int32).contiguous()
    last = (steps - 1) * rows * PATCH  # DEC_INPUT reads the last step's velocity
    g.din_vidx = torch.where(vidx < 0, vidx, last + din.video_rows.to(dev)[token.long()] * PATCH + elem).to(torch.int32).contiguous()
    g.din_latents = din.latents.detach().float().contiguous()
    g.din_params = torch.cat([torch.tensor([din.step], device=dev), din.mean.detach(), din.std.detach()]).float()
    g.din_conv = torch.cat([din.conv_w, din.conv_b[:, None]], 1).float().contiguous()
    g.din_proj = torch.cat([din.proj_w, din.proj_b[:, None]], 1).float().contiguous()
    g.din_reg = torch.cat([din.register, torch.zeros_like(din.register[:1])]).float().contiguous()


def build_pipeline(models: list[DitBlockModel], head: Head, din: DecoderInput, dec_weights: dict, dec_eps,
                   dec_blocks: int, mode: str = "sim", rq_rows: int = 128, timings: bool = True, vae=None, steps: int = 1,
                   step=None, dec_mode: str = DEC_MODE):
    """one launch of the DiT blocks, DIT_HEAD, DEC_INPUT and dec_blocks decoder blocks; dec_weights: the decoder's
    weight globals and rope tables for all its rows, dec_eps: (norm eps, qk eps) per block; mode: the DiT's queues,
    dec_mode: the decoder's"""
    g = build_layers(models, timings=timings, mode=mode, steps=steps, head=head_instruction(head), step=step)
    return append_decoder(g, head, din, dec_weights, dec_eps, dec_blocks, dec_mode, rq_rows, timings, vae)


def append_decoder(g, head: Head, din: DecoderInput, dec_weights: dict, dec_eps, dec_blocks: int, mode: str = DEC_MODE,
                   rq_rows: int = 128, timings: bool = True, vae=None, decode_clip=None, keep_blocks: bool = True,
                   dec_waves: int = 1):
    """build_layers' launch g with DIT_HEAD, DEC_INPUT and the decoder blocks after its blocks; with keep_blocks,
    g.dit_instructions keeps the blocks-only launch, for the steps before (one_launch.py). dec_waves > 1: the decoder
    runs on that many waves of tiles, one after another, its buffers but dec_x holding one wave and reused; a wave's
    row block m starts once the wave before is done with the same rows (its last block's w2 of m)"""
    dev = g.x.device
    if keep_blocks:
        g.dit_instructions = g.instructions
    vidx, tiles, tokens = decoder_index_maps(din.latent_shape, vae, decode_clip)
    vidx = vidx.to(dev)
    set_head_and_input(g, head, din, vidx)
    rows = tiles * tokens
    wave = -(-tiles // dec_waves)  # tiles a wave
    wrows = wave * tokens
    half = lambda *shape: torch.zeros(*shape, dtype=torch.half, device=dev)
    for name, t in dec_weights.items():
        setattr(g, name, t)
    g.dec_x = torch.zeros(rows, DEC_H, device=dev)  # every tile's: the decoder's output, read after the launch
    g.dec_q, g.dec_k, g.dec_v = (half(2 * wave, tokens, 32, 64) for _ in range(3))
    g.dec_o, g.dec_h = half(wave, tokens, 32, 64), half(wrows, 4 * DEC_H)
    g.dec_a, g.dec_s = torch.zeros(wrows, DEC_H, dtype=torch.uint8, device=dev), torch.zeros(wrows, device=dev)
    g.dec_a_ffn, g.dec_s_ffn = torch.zeros(wrows, 4 * DEC_H, dtype=torch.uint8, device=dev), torch.zeros(wrows, device=dev)

    # a row tile's head waits on its FC2, the decoder input on every head, decoder row block m on its input
    ctiles = g.x.shape[0] // 128
    before = []
    for c in range(ctiles):
        ins = head_instruction(head)(g, c)
        ins.wait, ins.signal = ("prev_fc2", c), ("head_all",)
        ins.step = g.num_layers // (g.norm_weight_vec.shape[0] // 2) - 1  # the last step's head table
        before.append(ins)
    for m in range((rows + 127) // 128):  # 128 rows each, so two signal each 256-row decoder block
        ins = DecInput(128 * m)
        # the first wave's row block, then the later waves
        ins.wait, ins.signal = ("head_all",), [("din", 128 * m // ROWS_PER_OP), ("din_all",)]
        before.append(ins)
    nslots, L = g.layer_nslots, g.num_layers
    base = g.slot_end  # the blocks' and heads' slots come first
    ext = {("prev_fc2", c): ((L - 1) * nslots + g.layer_slots[("fc2", c)], g.layer_counts[("fc2", c)]) for c in range(ctiles)}
    end, ready = None, None
    if mode != "rr":
        end = g.layer_end
        ready = {("prev_fc2", name[1]): t for name, t in end.slot_time.items() if name[0] == "fc2"}
    dcost = dec_cost()
    cost = lambda ins: HEAD_COST if isinstance(ins, DitHead) else INPUT_COST if isinstance(ins, DecInput) else dcost(ins)
    tail_rows, ntail, prev = [[] for _ in g.sm_lens], 0, None
    for t0 in range(0, tiles, wave):
        out = {}
        if prev is None:  # the first wave, after the heads and decoder input
            rows_w, n = decoder_rows(g, min(wave, tiles - t0), tokens, dec_blocks, *dec_eps, rq_rows=rq_rows,
                                     before=before, first_wait=lambda m: ("din", m), mode=mode, cost=cost, start=end,
                                     slot_ready=ready, slot_base=base + ntail, ext_slots=ext, out_slots=out)
        else:  # row block m once the wave before is done with its rows, and all of dec_x is written
            last = (dec_blocks - 1) * prev["per_block"]
            wait_ext = {("prev_wave", m): (prev[("dec_w2", 0, m)][0] + last, prev[("dec_w2", 0, m)][1])
                        for m in range((wrows + ROWS_PER_OP - 1) // ROWS_PER_OP) if ("dec_w2", 0, m) in prev}
            rows_w, n = decoder_rows(g, min(wave, tiles - t0), tokens, dec_blocks, *dec_eps, rq_rows=rq_rows,
                                     first_wait=lambda m: ("prev_wave", m), first_wait2=("din_all",), mode=mode,
                                     cost=dcost, slot_ready={name: 0.0 for name in [*wait_ext, ("din_all",)]},
                                     slot_base=base + ntail, ext_slots={**wait_ext, ("din_all",): din_all},
                                     x_row0=t0 * tokens, out_slots=out)
        if prev is None:
            din_all = out[("din_all",)]
        for s, r in enumerate(rows_w):
            tail_rows[s].append(r)
        ntail, prev = ntail + n, out
    tail_rows = [torch.cat(parts) for parts in tail_rows]
    # one new table: each SM's block rows, then its decoder rows; the old table is freed unless kept
    old, lens = g.instructions, g.sm_lens
    new_lens = [a + t.shape[0] for a, t in zip(lens, tail_rows)]
    table = old.new_zeros(old.shape[0], max(new_lens), old.shape[2])
    for s, (a, t) in enumerate(zip(lens, tail_rows)):
        table[s, :a] = old[s, :a]
        table[s, a:a + t.shape[0]] = t
    del old
    g.instructions = None
    set_instructions(g, table, new_lens, base + ntail, timings)
    g.dec_tiles, g.dec_tokens = tiles, tokens
    return g
