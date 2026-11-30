# h3 video decoder blocks in one launch: 9 steps per block, each instruction waits on one counter of the step before
# the list is in dependency order, so assign it with an order-keeping mode such as "rr"

import struct

from instructions import (DEC_H, DEC_O, DEC_OUT, DEC_QKV, DEC_W1, DEC_W2, DEC_X_NORM1, DEC_X_NORM2, DecAttn, DecGemm,
                          DecRowquant, NoOp)
from scheduler import DAG_Node, Schedule

ROWS_PER_OP, QROWS, H, F = 128, 128, 2048, 8192


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def decoder_schedule(globs, tiles, tokens, blocks, norm_eps, qk_eps, first_block=0):
    # blocks first_block .. first_block + blocks - 1 on tiles x tokens rows; returns the schedule and its counter count
    rows = tiles * tokens
    nrb = (rows + ROWS_PER_OP - 1) // ROWS_PER_OP  # row blocks
    qblocks = (tokens + QROWS - 1) // QROWS
    row_tiles = [range((m * ROWS_PER_OP) // tokens, (min(m * ROWS_PER_OP + ROWS_PER_OP, rows) - 1) // tokens + 1)
                 for m in range(nrb)]
    tile_rbs = [range((b * tokens) // ROWS_PER_OP, ((b + 1) * tokens - 1) // ROWS_PER_OP + 1) for b in range(tiles)]
    attn_rbs = {}  # (tile, query block) -> row blocks its rows fall in
    attn_count = [0] * nrb
    for b in range(tiles):
        for qb in range(qblocks):
            lo, hi = b * tokens + qb * QROWS, min(b * tokens + (qb + 1) * QROWS, (b + 1) * tokens)
            attn_rbs[b, qb] = range(lo // ROWS_PER_OP, (hi - 1) // ROWS_PER_OP + 1)
            for m in attn_rbs[b, qb]:
                attn_count[m] += 32

    per_block = 8 * nrb + tiles
    nodes = []
    for i in range(blocks):
        blk, base, buf = first_block + i, i * per_block, i % 2  # q, k, v alternate between two buffers
        rq1, qkv, attn = base, base + nrb, base + nrb + tiles
        rq2, out, rq3, w1, rq4, w2 = (base + nrb + tiles + k * nrb for k in range(1, 7))
        prev_w2 = base - nrb  # w2 counters of the block before
        e1, e2, eq = f32_bits(norm_eps[blk][0]), f32_bits(norm_eps[blk][1]), f32_bits(qk_eps[blk])
        node = lambda ins: nodes.append(DAG_Node(ins, []))
        for m in range(nrb):
            node(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_X_NORM1, blk, e1)
                 .deps(wait=(prev_w2 + m, H // 128) if i else (0, 0), signal=(rq1 + m,)))
        for m in range(nrb):
            for n in range(3 * H // 128):
                node(DecGemm(DEC_QKV, m, n, blk, eq, buf).deps(wait=(rq1 + m, 1), signal=[qkv + b for b in row_tiles[m]]))
        for b in range(tiles):
            for h in range(32):
                for qb in range(qblocks):
                    node(DecAttn(b, h, qb, buf).deps(wait=(qkv + b, 3 * H // 128 * len(tile_rbs[b])),
                                                     signal=[attn + m for m in attn_rbs[b, qb]]))
        for m in range(nrb):
            node(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_O, blk, 0).deps(wait=(attn + m, attn_count[m]), signal=(rq2 + m,)))
        for m in range(nrb):
            for n in range(H // 128):
                node(DecGemm(DEC_OUT, m, n, blk, 0, buf).deps(wait=(rq2 + m, 1), signal=(out + m,)))
        for m in range(nrb):
            node(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_X_NORM2, blk, e2).deps(wait=(out + m, H // 128), signal=(rq3 + m,)))
        for m in range(nrb):
            for n in range(2 * F // 128):
                node(DecGemm(DEC_W1, m, n, blk, 0, buf).deps(wait=(rq3 + m, 1), signal=(w1 + m,)))
        for m in range(nrb):
            node(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_H, blk, 0).deps(wait=(w1 + m, 2 * F // 128), signal=(rq4 + m,)))
        for m in range(nrb):
            for n in range(H // 128):
                node(DecGemm(DEC_W2, m, n, blk, 0, buf).deps(wait=(rq4 + m, 1), signal=(w2 + m,)))
    return Schedule(globs, nodes, DAG_Node(NoOp(), [])), blocks * per_block
