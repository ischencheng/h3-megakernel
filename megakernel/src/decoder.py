# h3 video decoder blocks in one launch: 9 steps per block, each instruction waits on one barrier slot of the step before
# the list is in dependency order, so assign it with an order-keeping mode such as "rr"

import struct

from instructions import (DEC_H, DEC_O, DEC_OUT, DEC_QKV, DEC_W1, DEC_W2, DEC_X_NORM1, DEC_X_NORM2, DecAttn, DecGemm,
                          DecRowquant, NoOp)
from scheduler import DAG_Node, Schedule

ROWS_PER_OP, QROWS, H, F = 128, 128, 2048, 8192


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def deps(ins, wait=None, signal=None):
    ins.wait, ins.signal = wait, signal
    return ins


def decoder_schedule(globs, tiles, tokens, blocks, norm_eps, qk_eps, first_block=0):
    # blocks first_block .. first_block + blocks - 1 on tiles x tokens rows
    # slot names are (step, block, row block) or (step, block, tile); a wait is for every instruction that signals the slot
    rows = tiles * tokens
    nrb = (rows + ROWS_PER_OP - 1) // ROWS_PER_OP  # row blocks
    qblocks = (tokens + QROWS - 1) // QROWS
    row_tiles = [range((m * ROWS_PER_OP) // tokens, (min(m * ROWS_PER_OP + ROWS_PER_OP, rows) - 1) // tokens + 1)
                 for m in range(nrb)]
    attn_rbs = {}  # (tile, query block) -> row blocks its rows fall in
    for b in range(tiles):
        for qb in range(qblocks):
            lo, hi = b * tokens + qb * QROWS, min(b * tokens + (qb + 1) * QROWS, (b + 1) * tokens)
            attn_rbs[b, qb] = range(lo // ROWS_PER_OP, (hi - 1) // ROWS_PER_OP + 1)

    nodes = []
    node = lambda ins: nodes.append(DAG_Node(ins, []))
    for i in range(blocks):
        blk, buf = first_block + i, i % 2  # q, k, v alternate between two buffers
        e1, e2, eq = f32_bits(norm_eps[blk][0]), f32_bits(norm_eps[blk][1]), f32_bits(qk_eps[blk])
        for m in range(nrb):
            node(deps(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_X_NORM1, blk, e1),
                      ("w2", blk - 1, m) if i else None, ("rq1", blk, m)))
        for m in range(nrb):
            for n in range(3 * H // 128):  # a row block spans one or two tiles
                node(deps(DecGemm(DEC_QKV, m, n, blk, eq, buf), ("rq1", blk, m), [("qkv", blk, b) for b in row_tiles[m]]))
        for b in range(tiles):
            for h in range(32):
                for qb in range(qblocks):  # 128 query rows span one or two row blocks
                    node(deps(DecAttn(b, h, qb, buf), ("qkv", blk, b), [("attn", blk, m) for m in attn_rbs[b, qb]]))
        for m in range(nrb):
            node(deps(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_O, blk, 0), ("attn", blk, m), ("rq2", blk, m)))
        for m in range(nrb):
            for n in range(H // 128):
                node(deps(DecGemm(DEC_OUT, m, n, blk, 0, buf), ("rq2", blk, m), ("out", blk, m)))
        for m in range(nrb):
            node(deps(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_X_NORM2, blk, e2), ("out", blk, m), ("rq3", blk, m)))
        for m in range(nrb):
            for n in range(2 * F // 128):
                node(deps(DecGemm(DEC_W1, m, n, blk, 0, buf), ("rq3", blk, m), ("w1", blk, m)))
        for m in range(nrb):
            node(deps(DecRowquant(m * ROWS_PER_OP, ROWS_PER_OP, DEC_H, blk, 0), ("w1", blk, m), ("rq4", blk, m)))
        for m in range(nrb):
            for n in range(H // 128):
                node(deps(DecGemm(DEC_W2, m, n, blk, 0, buf), ("rq4", blk, m), ("w2", blk, m)))
    return Schedule(globs, nodes, DAG_Node(NoOp(), []))
