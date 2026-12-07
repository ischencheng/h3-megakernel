# h3 video decoder blocks in one launch: 9 steps per block, each instruction waits on one barrier slot of the step before
# the list is in dependency order, so assign it with an order-keeping mode: "rr", or "sim" (assign below)

import struct

import torch

from instructions import (DEC_H, DEC_O, DEC_OUT, DEC_QKV, DEC_W1, DEC_W2, DEC_X_NORM1, DEC_X_NORM2, DecAttn, DecGemm,
                          DecRowquant, NoOp)
from scheduler import (INTS_PER_INSTRUCTION, SIGNAL_SLOT2_WORD, SIGNAL_SLOT_WORD, WAIT2_SLOT_WORD, DAG_Node, Schedule,
                       serialize_and_pad, signal_names, simulate_assign)

ROWS_PER_OP, RQ_ROWS, QROWS, H, F = 256, 128, 128, 2048, 8192  # gemm row tile (a row block), rows per rowquant

# the decoder's queues: round robin puts the 16 w2 tiles of a row block on neighboring SMs at the same depth, so they
# run together and share their 2 MB of int8 rows in L2; at 84 tiles the simulated queues made w2 40% slower
DEC_MODE = "rr"

# ms of work per instruction, measured on the 26 blocks of a 12-tile call in one launch: rowquants per 128 rows by
# source, gemms per 256 x 128 tile by linear, attention per 128 query rows of a head; only the ratios matter to
# simulate_assign
DEC_COSTS = {("rowquant", DEC_X_NORM1): 0.132, ("rowquant", DEC_O): 0.083, ("rowquant", DEC_X_NORM2): 0.139,
             ("rowquant", DEC_H): 0.308, ("gemm", DEC_QKV): 0.0416, ("gemm", DEC_OUT): 0.0444,
             ("gemm", DEC_W1): 0.0420, ("gemm", DEC_W2): 0.1441, ("attn", None): 0.0364}


def cost_key(ins):
    if isinstance(ins, DecRowquant):
        return ("rowquant", ins.source)
    if isinstance(ins, DecGemm):
        return ("gemm", ins.linear)
    if isinstance(ins, DecAttn):
        return ("attn", None)
    return None


def dec_cost(costs: dict | None = None):
    """a rowquant on fewer than RQ_ROWS rows costs its share"""
    table = costs or DEC_COSTS
    return lambda ins: table.get(cost_key(ins), 0.0) * (ins.rows / RQ_ROWS if isinstance(ins, DecRowquant) else 1)


def assign(schedule: Schedule, mode: str = "sim", costs: dict | None = None):
    """SM queues for decoder_schedule's list: "sim" (simulate_assign) or "rr" """
    instructions = schedule.get_linear_instructions()
    sms = schedule.globs.sm_count()
    if mode == "rr":
        return [instructions[s::sms] for s in range(sms)]
    return simulate_assign(instructions, sms, dec_cost(costs))[0]


def f32_bits(x):
    return struct.unpack("i", struct.pack("f", x))[0]


def deps(ins, wait=None, signal=None):
    ins.wait, ins.signal = wait, signal
    return ins


def decoder_schedule(globs, tiles, tokens, blocks, norm_eps, qk_eps, first_block=0, rq_rows=RQ_ROWS, first_wait=None,
                     first_wait2=None, x_row0=0):
    # blocks first_block.. on tiles x tokens rows; a wait is for every instruction that signals the slot
    # rq_rows: rows per rowquant; first_wait(m) and first_wait2: what block 0's row block m waits on; a later first_block
    # waits on w2; x_row0: dec_x row of row 0 (a wave of tiles: every other buffer holds just these rows)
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
    parts = lambda m: [(r, min(rq_rows, min(m * ROWS_PER_OP + ROWS_PER_OP, rows) - r))
                       for r in range(m * ROWS_PER_OP, min(m * ROWS_PER_OP + ROWS_PER_OP, rows), rq_rows)]
    for i in range(blocks):
        blk, buf = first_block + i, (first_block + i) % 2  # q, k, v alternate between two buffers
        e1, e2, eq = f32_bits(norm_eps[blk][0]), f32_bits(norm_eps[blk][1]), f32_bits(qk_eps[blk])
        for m in range(nrb):
            for r, n in parts(m):
                ins = deps(DecRowquant(r, n, DEC_X_NORM1, blk, e1, x_row0),
                           ("dec_w2", blk - 1, m) if blk else first_wait(m) if first_wait else None, ("dec_rq1", blk, m))
                if not blk:
                    ins.wait2 = first_wait2
                node(ins)
        for m in range(nrb):
            for n in range(3 * H // 128):  # a row block spans one or two tiles
                node(deps(DecGemm(DEC_QKV, m, n, blk, eq, buf, x_row0), ("dec_rq1", blk, m), [("dec_qkv", blk, b) for b in row_tiles[m]]))
        for b in range(tiles):
            for h in range(32):
                for qb in range(qblocks):  # 128 query rows span one or two row blocks
                    node(deps(DecAttn(b, h, qb, buf), ("dec_qkv", blk, b), [("dec_attn", blk, m) for m in attn_rbs[b, qb]]))
        for m in range(nrb):
            for r, n in parts(m):
                node(deps(DecRowquant(r, n, DEC_O, blk, 0, x_row0), ("dec_attn", blk, m), ("dec_rq2", blk, m)))
        for m in range(nrb):
            for n in range(H // 128):
                node(deps(DecGemm(DEC_OUT, m, n, blk, 0, buf, x_row0), ("dec_rq2", blk, m), ("dec_out", blk, m)))
        for m in range(nrb):
            for r, n in parts(m):
                node(deps(DecRowquant(r, n, DEC_X_NORM2, blk, e2, x_row0), ("dec_out", blk, m), ("dec_rq3", blk, m)))
        for m in range(nrb):
            for n in range(2 * F // 128):
                node(deps(DecGemm(DEC_W1, m, n, blk, 0, buf, x_row0), ("dec_rq3", blk, m), ("dec_w1", blk, m)))
        for m in range(nrb):
            for r, n in parts(m):
                node(deps(DecRowquant(r, n, DEC_H, blk, 0, x_row0), ("dec_w1", blk, m), ("dec_rq4", blk, m)))
        for m in range(nrb):
            for n in range(H // 128):
                node(deps(DecGemm(DEC_W2, m, n, blk, 0, buf, x_row0), ("dec_rq4", blk, m), ("dec_w2", blk, m)))
    return Schedule(globs, nodes, DAG_Node(NoOp(), []))


def decoder_rows(globs, tiles, tokens, blocks, norm_eps, qk_eps, rq_rows=RQ_ROWS, before=(), first_wait=None,
                 mode=DEC_MODE, costs=None, cost=None, start=None, slot_ready=None, slot_base=0, ext_slots=None,
                 first_wait2=None, x_row0=0, out_slots=None):
    """each SM's [n, 16] rows for `before` and the decoder blocks: blocks 0 and 1 scheduled, block 1 copied for the
    rest; ext_slots {name: (id, count)} outside these instructions; returns the rows and the slots used. With
    out_slots, fills it with each name's (id, count): block b's from block 0's plus b x out_slots["per_block"]"""
    sms = globs.sm_count()
    cost = cost or dec_cost(costs)
    sched = lambda first, n: decoder_schedule(globs, tiles, tokens, n, norm_eps, qk_eps, first_block=first,
                                              rq_rows=rq_rows, first_wait=first_wait, first_wait2=first_wait2,
                                              x_row0=x_row0).get_linear_instructions()
    part0 = list(before) + (sched(0, 1) if blocks else [])
    part1 = sched(1, 1) if blocks > 1 else []
    if mode == "rr":
        q0 = [part0[s::sms] for s in range(sms)]
        q1 = [part1[s::sms] for s in range(sms)]
    else:
        q0, end0 = simulate_assign(part0, sms, cost, start=start, slot_ready=slot_ready)
        if part1:
            w2 = {name: t for name, t in end0.slot_time.items() if name[0] == "dec_w2"}
            q1, _ = simulate_assign(part1, sms, cost, start=end0, slot_ready=w2)
        else:
            q1 = [[] for _ in range(sms)]
    # slot ids: `before`'s, then block b's at nb * b + its place in block 0
    head = []
    for ins in before:
        for name in signal_names(ins):
            if name not in head:
                head.append(name)
    local = {}
    for ins in part0[len(before):]:
        for name in signal_names(ins):
            local.setdefault((name[0],) + name[2:], len(local))
    nb = len(local)
    slots = {name: slot_base + 1 + i for i, name in enumerate(head)}
    for b in (0, 1):
        for key, i in local.items():
            slots[(key[0], b) + key[1:]] = slot_base + 1 + len(head) + nb * b + i
    counts = {}
    for ins in part0 + part1:
        for name in signal_names(ins):
            counts[name] = counts.get(name, 0) + 1
    for name, (i, n) in (ext_slots or {}).items():
        slots[name], counts[name] = i, n
    if out_slots is not None:
        out_slots.update({name: (i, counts.get(name, 0)) for name, i in slots.items()}, per_block=nb)
    dev = globs.device
    ser = lambda q: torch.tensor([serialize_and_pad(i, slots, counts) for i in q] or [[0] * INTS_PER_INSTRUCTION], dtype=torch.int32,
                                 device=dev)[:len(q)]
    rows0, rows1 = [ser(q) for q in q0], [ser(q) for q in q1]
    per_sm = []
    for s in range(sms):
        parts = [rows0[s]]
        for b in range(1, blocks):
            # round robin: block b starts on the SM after block b - 1's last, as one round robin over all blocks would
            src = (s - len(part0) - (b - 1) * len(part1)) % sms if mode == "rr" else s
            parts.append(rows1[src] if b == 1 else _patch_block(rows1[src], b, nb, norm_eps, qk_eps))
        per_sm.append(torch.cat(parts))
    return per_sm, len(head) + nb * blocks


def _patch_block(rows, b, nb, norm_eps, qk_eps):
    """block 1's rows for block b: its slots (and block b - 1's w2), weights, eps and q, k, v buffer"""
    out = rows.clone()
    shift = (b - 1) * nb
    sig, sig2, wait, wait2 = SIGNAL_SLOT_WORD, SIGNAL_SLOT2_WORD, SIGNAL_SLOT_WORD + 1, WAIT2_SLOT_WORD
    for word, present in ((sig, rows[:, sig] > 0), (sig2, rows[:, sig2] > 0), (wait, rows[:, wait + 1] > 0),
                          (wait2, rows[:, wait2 + 1] > 0)):
        out[:, word] += present * shift
    rq, gemm, attn = rows[:, 0] == DecRowquant.opcode(), rows[:, 0] == DecGemm.opcode(), rows[:, 0] == DecAttn.opcode()
    out[rq, 4] = b
    out[rq & (rows[:, 3] == DEC_X_NORM1), 5] = f32_bits(norm_eps[b][0])
    out[rq & (rows[:, 3] == DEC_X_NORM2), 5] = f32_bits(norm_eps[b][1])
    out[gemm, 4] = b
    out[gemm & (rows[:, 1] == DEC_QKV), 5] = f32_bits(qk_eps[b])
    out[gemm, 6] = b % 2
    out[attn, 4] = b % 2
    return out
