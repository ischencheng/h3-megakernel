# the h3 video decoder's 26 blocks in one launch of the h3 megakernel (megakernel/src/decoder.py)
import functools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "megakernel" / "src"))

from build import build
from decoder import decoder_rows
from instructions import DEC_BLOCKS, H3Globals
from scheduler import set_queues

from . import fused_block

H, F = fused_block.HIDDEN, 4 * fused_block.HIDDEN


# tiles and tokens of the blocks' input, for a decoder input of [tiles, channels, frames, height, width]
def shape(dec, x):
    return x.shape[0], x.shape[2] * x.shape[3] * x.shape[4] + dec.num_register_tokens + 1


@functools.cache
def ext():
    return build(verbose=False)


class Decoder:

    def __init__(self, blocks):
        assert len(blocks) == DEC_BLOCKS
        dev = blocks[0].norm1.weight.device
        packed = [fused_block.Packed(b) for b in blocks]
        # qkv, out and w1 rows of each block, then every block's w2; scales and biases follow the same order
        self.weights = {
            "dec_w": torch.cat([torch.cat([p.w_qkv, p.w_out, p.w1]) for p in packed]).view(torch.uint8),
            "dec_w_ffn": torch.cat([p.w2 for p in packed]).view(torch.uint8),
            "dec_wscale": torch.cat([torch.cat([p.s_qkv, p.s_out, p.s1]) for p in packed] + [p.s2 for p in packed]),
            "dec_wbias": torch.cat([torch.cat([p.b_qkv, p.b_out, p.b1]) for p in packed] + [p.b2 for p in packed]),
            "dec_norm": torch.stack([w for p in packed for w in (p.norm1, p.norm2)]),
            "dec_gate": torch.stack([w for p in packed for w in (p.gate1, p.gate2)]),
        }
        self.eps = ([(p.eps1, p.eps2) for p in packed], [p.qk_eps for p in packed])
        self.device = dev
        self.runs = {}  # (tiles, tokens) -> globals with the instructions for that shape

    def buffers(self, tiles, tokens):
        rows, dev = tiles * tokens, self.device
        half = lambda *shape: torch.empty(*shape, dtype=torch.half, device=dev)
        return dict(dec_q=half(2 * tiles, tokens, 32, 64), dec_k=half(2 * tiles, tokens, 32, 64),
                    dec_v=half(2 * tiles, tokens, 32, 64), dec_o=half(tiles, tokens, 32, 64), dec_h=half(rows, F),
                    dec_a=torch.empty(rows, H, dtype=torch.uint8, device=dev), dec_s=torch.empty(rows, device=dev),
                    dec_a_ffn=torch.empty(rows, F, dtype=torch.uint8, device=dev),
                    dec_s_ffn=torch.empty(rows, device=dev))

    def build(self, tiles, tokens, blocks=DEC_BLOCKS, timings=False):
        """globals for the first `blocks` blocks; timings: keep every instruction's cycle counts"""
        globs = H3Globals(device=self.device, **self.weights, **self.buffers(tiles, tokens))
        # blocks 0 and 1 round robin, block 1 copied for the later blocks (decoder.decoder_rows)
        set_queues(globs, *decoder_rows(globs, tiles, tokens, blocks, *self.eps), timings=timings)
        return globs

    def prepare(self, tiles, tokens):
        if (tiles, tokens) not in self.runs:
            self.runs[tiles, tokens] = self.build(tiles, tokens)
        return self.runs[tiles, tokens]

    @torch.no_grad()
    def launch(self, globs, x, rotary_emb):
        rows = x.shape[0] * x.shape[1]
        globs.dec_x = x.view(rows, H)
        globs.dec_cos, globs.dec_sin = (t.reshape(rows, fused_block.ROTARY).float().contiguous() for t in rotary_emb)
        ext().h3(*globs.args(), stream=torch.cuda.current_stream())  # args() zeroes the barriers  # torch's stream, not the legacy default one

    # x is a contiguous fp32 [tiles, tokens, 2048], updated in place
    @torch.no_grad()
    def forward(self, x, rotary_emb):
        self.launch(self.prepare(*x.shape[:2]), x, rotary_emb)
        return x
