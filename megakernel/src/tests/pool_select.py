# test for VSA_POOL and VSA_SELECT in one launch, select waiting on the pool of its heads

import sys
from pathlib import Path

import torch
from fastvideo.attention.backends.video_sparse_attn_h3 import _build_block_mask, _h3_segment_tile_geometry, _pool_tiles
from fastvideo.models.dits.minimax_h3_vsa_fp4 import _api

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "tests"))

from instructions import VSA_K, VSA_Q, H3Globals, NoOp, VsaPool, VsaSelect
from scheduler import DAG_Node, Schedule, assign_to_sms, tensorize_instructions
from vsa_select import HEAD_DIM, HEADS, TILE, VIDEO, build, gpu_ms, lists_to_mask, near_ties

GROUP = 8  # heads per pool instruction, one counter per group


def make_schedule(globs, tiles, blocks, flags, prefix, spans, chained):
    # pools signal their head group's counter; a select waits for every tile of its group when chained
    pools = [[DAG_Node(VsaPool(t, h, GROUP, VSA_Q | VSA_K).deps(signal=(h // GROUP,) if chained else ()), [])
              for t in range(tiles)] for h in range(0, HEADS, GROUP)]
    selects = [DAG_Node(VsaSelect(h, b, flags, prefix, spans).deps(wait=(h // GROUP, tiles) if chained else (0, 0)),
                        pools[h // GROUP] if chained else [])
               for h in range(HEADS) for b in range(0, blocks, 8)]
    nodes = [n for group in pools for n in group] + selects
    return Schedule(globs, nodes, DAG_Node(NoOp(), nodes))


def launcher(mk, globs):
    def launch():
        globs.counters.zero_()
        mk.h3(*globs.args())
    return launch


def main():
    mk = build()
    api = _api()
    _, sizes, _, prefix, _, video_spans = _h3_segment_tile_geometry((214, 200, VIDEO), torch.device("cuda"), (4, 4, 4))
    sizes = sizes.to(torch.int32)
    tiles, rows = sizes.numel(), sizes.numel() * TILE
    blocks = (tiles + 1) // 2
    sparsity = 0.8
    flags, spans = VsaSelect.spans_for(tiles, prefix, video_spans, (sparsity,) * len(video_spans), sparsity, True)

    valid = (torch.arange(TILE, device="cuda")[None, :] < sizes[:, None]).reshape(rows, 1)
    q, k = ((torch.randn(rows, HEADS * HEAD_DIM, device="cuda") * valid).to(torch.bfloat16) for _ in range(2))

    def buffers():
        return {
            "q_pooled": torch.zeros(HEADS, tiles, HEAD_DIM, device="cuda"),
            "k_pooled": torch.zeros(HEADS, tiles, HEAD_DIM, device="cuda"),
            "q2k_idx": torch.full((HEADS, blocks, blocks), -1, dtype=torch.int32, device="cuda"),
            "q2k_num": torch.full((HEADS, blocks), -1, dtype=torch.int32, device="cuda"),
            "q2k_quad": torch.full((HEADS, blocks, blocks), 255, dtype=torch.uint8, device="cuda"),
            "counters": torch.zeros(HEADS // GROUP, dtype=torch.int32, device="cuda"),
        }

    # one launch: pools then selects, each sm runs its share in that order
    one = buffers()
    globs = H3Globals(device=q.device, q=q, k=k, tile_sizes=sizes, **one)
    schedule = make_schedule(globs, tiles, blocks, flags, prefix, spans, True)
    tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))
    chained = launcher(mk, globs)
    chained()
    torch.cuda.synchronize()

    # two launches of the same instructions without counters
    two = buffers()
    launches = []
    for part in ("pool", "select"):
        g = H3Globals(device=q.device, q=q, k=k, tile_sizes=sizes, **two)
        nodes = make_schedule(g, tiles, blocks, flags, prefix, spans, False).dag_nodes
        nodes = [n for n in nodes if isinstance(n.instruction, VsaPool) == (part == "pool")]
        tensorize_instructions(g, assign_to_sms("rr", schedule=Schedule(g, nodes, DAG_Node(NoOp(), nodes))))
        launches.append(launcher(mk, g))
    split = lambda: [launch() for launch in launches]
    split()
    torch.cuda.synchronize()

    # pooled against fastvideo, lists against fastvideo's on the pooled rows our select read
    sizes64 = sizes.long()
    ok = True
    for name, x in (("q_pooled", q), ("k_pooled", k)):
        ref = _pool_tiles(x.view(1, rows, HEADS, HEAD_DIM), sizes64, TILE)[0]
        err = ((one[name] - ref).abs().max() / ref.abs().max()).item()
        ok &= err < 1e-5
        print(f"{name}  max_rel_err={err:.2e}")
    scores = torch.matmul(one["q_pooled"][None], one["k_pooled"][None].transpose(-2, -1)) / (HEAD_DIM ** 0.5)
    ref_mask = _build_block_mask(scores, prefix, sparsity, True, video_spans, (sparsity,) * len(video_spans))
    ref_idx, ref_num, _, ref_quad = api.vsa_tile_mask_to_fp4_blocks(ref_mask, TILE, sizes)
    same = ((one["q2k_num"] == ref_num[0]) & (one["q2k_idx"] == ref_idx[0]).all(-1)
            & (one["q2k_quad"] == ref_quad[0]).all(-1))
    mask = lists_to_mask(one["q2k_idx"], one["q2k_num"], one["q2k_quad"], blocks)
    ref = torch.zeros_like(mask)
    ref[:, :tiles, :tiles] = ref_mask[0]
    if tiles % 2:
        ref[:, tiles, 0] = True
    differ, ties = near_ties(mask, ref, scores[0], tiles, [tuple(spans[i:i + 3]) for i in range(0, len(spans), 3)])
    same_tiles = (mask == ref).view(HEADS, blocks, 4 * blocks).all(-1)
    ok &= bool((same | ~same_tiles).all()) and ties
    match = all(torch.equal(one[n], two[n]) for n in ("q_pooled", "k_pooled", "q2k_idx", "q2k_num", "q2k_quad"))
    ok &= match
    print(f"tiles={tiles}  instructions={len(schedule.dag_nodes)}  rows_match={same.float().mean().item():.6f}  "
          f"tiles_differ={differ}{' (near ties)' if differ and ties else ''}  same_as_two_launches={match}  "
          f"{'PASS' if ok else 'FAIL'}")

    print("\ntime per call (ms), both include zeroing the counters")
    print(f"{'one launch':>12}  {gpu_ms(chained):.3f}")
    print(f"{'two launches':>12}  {gpu_ms(split):.3f}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
