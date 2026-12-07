### Toward real time at 832x480

We tried to generate one 832x480, 5 s clip (124 frames) in 5 s or less on one RTX PRO 6000, with the DiT in our megakernel. This page has what we changed, what we measured and how far it gets.

All numbers come from one RTX PRO 6000 Blackwell Server Edition on Modal, with random weights at the model's shapes, from the drivers in `megakernel/src/tests`. In the A/B run, main is `main` at `59cdc09` and ours is this branch before we merged main at `7c64deb`; the sections on bubbles and on one launch run this branch with that merge. Modal gives us a different machine on each run, and the SM clock differed by up to 5% between runs (2.32 to 2.43 GHz), so we only compare numbers from the same run. The A/B run runs main and ours one after the other in one container on one GPU, at 2.43 GHz.

At 832x480 a DiT block has 14,844 tokens. Sparse attention works on 64-token tiles, so main pads them to 288 tiles, 18,432 rows. A forward runs 50 blocks and a request runs 8 forwards, so a request runs 400 blocks.

### Verdict

Real time at 832x480 is out of reach on one RTX PRO 6000 with 8 forwards. Our DiT block takes 15.4 ms against 32.8 ms on main, 2.1x faster. At 400 blocks that is 6.2 s for the DiT, and the request comes to about 7.7 s, against 10.0 to 10.8 s for FastVideo's own pipeline. Over our other runs the block took 15.1 to 16.3 ms, which gives 7.5 to 8.0 s. Measured in FastVideo's own request (the last section), our DiT and decoder take an 832x480 request from 11.1 s to 8.1 s: the 400 blocks take 6.3 to 6.4 s there, about 16 ms each, and our decoder 1.3 s, against 1.9 s for FastVideo's decoder and the 1.12 s of kernels.cu that the estimate uses. Real time needs another 1.5x to 1.6x.

The GEMMs set the bound. The four NVFP4 GEMMs of one block do 12.58 TFLOP on the 14,844 tokens. The tensor pipe peaks at 1.86 PFLOPS (measured below), so they need at least 6.76 ms, and 400 blocks need 2.70 s of GEMMs alone. The other stages take 1.5 s (text encoder 0.08 s, video decoder 1.12 s, audio decoder 0.05 s, writing the mp4 0.24 s). That leaves 3.5 s for 400 blocks, 8.75 ms each. Even with every GEMM at peak, attention and the small ops would have to fit in 2.0 ms; our attention alone takes 3.0 ms and the small ops 1.5 ms. At the 83% of peak that cutlass reaches, the GEMMs alone take 8.1 ms.

So 5 s needs fewer blocks, not only faster ones. At our block time, 4 forwards would take 4.6 s and 5 forwards 5.3 s. A shorter sequence or a second GPU would also do it. Changing the number of forwards changes the model, and we have not tested it.

### Per op

This table shows one DiT block at 832x480 in one launch, split by stage, from the A/B run. Work is the average time an SM spends on a stage. Stages overlap, so the work does not add up to the launch exactly.

| Stage | Main | Ours |
|---|---:|---:|
| norm1 | 0.26 ms | 0.16 ms |
| QKV GEMM | 8.84 ms | 3.84 ms |
| VSA pool | 0.53 ms | in quant |
| Attention quantize | 0.57 ms | 0.52 ms |
| VSA select | 0.19 ms | 0.18 ms |
| Sparse attention | 5.82 ms | 2.96 ms |
| Attention gate | 0.68 ms | 0.52 ms |
| Out GEMM | 2.78 ms | 0.89 ms |
| norm2 | 0.23 ms | 0.16 ms |
| FC1 GEMM | 8.79 ms | 3.43 ms |
| FC2 GEMM | 4.37 ms | 1.69 ms |
| Launch | 32.80 ms | 15.06 ms |

From the table, the GEMMs went from 24.8 ms to 9.8 ms of work and attention from 5.8 ms to 3.0 ms. Main runs the GEMMs on 18,432 padded rows; ours runs them on the 14,848 rows that hold tokens (14,844 rounded up to 64).

This table shows each GEMM alone, with its epilogue, against FastVideo's path for the same op: FlashInfer's cutlass NVFP4 GEMM plus FastVideo's epilogue kernels. Main is from one run and ours from another, each against FastVideo in the same run.

| GEMM | Rows | Main | FastVideo | Ours | FastVideo |
|---|---:|---:|---:|---:|---:|
| QKV + RMSNorm + RoPE | 14,844 | 6.71 ms | 4.35 ms | 3.95 ms | 4.66 ms |
| | 18,432 | 8.26 ms | 5.43 ms | 4.88 ms | 5.84 ms |
| Out + residual | 14,844 | 2.10 ms | 1.20 ms | 1.03 ms | 1.20 ms |
| | 18,432 | 2.63 ms | 1.41 ms | 1.33 ms | 1.49 ms |
| FC1 + SwiGLU + NVFP4 quantize | 14,844 | 7.01 ms | 4.33 ms | 3.65 ms | 4.58 ms |
| | 18,432 | 8.55 ms | 5.40 ms | 4.49 ms | 5.75 ms |
| FC2 + residual | 14,844 | 3.56 ms | 1.98 ms | 1.94 ms | 2.04 ms |
| | 18,432 | 4.32 ms | 2.40 ms | 2.50 ms | 2.62 ms |

From the table, main's GEMMs were 1.5x to 1.9x slower than FastVideo's, and ours are 1.05x to 1.28x faster. FC1 at 18,432 rows runs at 1.27 PFLOPS, 68% of the measured peak. FC2 gains the least.

This table shows sparse attention alone at 14,844 tokens with 87.5% of key tiles skipped, against SageAttention3's FP4 kernel on the same quantized inputs, from the A/B run.

| | Main | Ours |
|---|---:|---:|
| Our attention | 4.41 ms | 2.38 ms |
| SageAttention3 | 4.17 ms | 4.17 ms |

### Per DiT block

This table shows one DiT block in one launch, from the A/B run. FastVideo is the same ops run one by one in the same process, on the same padded rows (it runs the MLP without padding).

| Size | Main | Ours | FastVideo ops in our test |
|---|---:|---:|---:|
| 832x480 | 32.77 ms | 15.40 ms | 28.93 ms |
| 1344x768 | 93.15 ms | 47.46 ms | 83.30 ms |

From the table, our block is 2.1x faster than main at 832x480 and 2.0x at 1344x768. The block's output is as close to FastVideo's as main's: the relative L2 error of the block's update is 5.22e-2 at 832x480 on both, and 5.47e-2 at 1344x768 against main's 5.46e-2. Every per-stage check in `dit_block_chain.py` passes at small, 832x480 and 1344x768.

FastVideo's own pipeline runs the 400 blocks of an 832x480 request in 8.75 s, 21.9 ms per block. That is faster than its ops one by one in our test, so the request estimate below compares our block with the 21.9 ms.

### Video decoder per call

This table shows the 2 blocks of one 1344x768 decoder call (28 tiles of 1,797 tokens). Before is the decoder at `ccb578a`, now is this branch. Both ran one after the other in one container, twice, with kernels.cu and PyTorch's attention in the same process.

| | Before, run 1 | Before, run 2 | Now, run 1 | Now, run 2 |
|---|---:|---:|---:|---:|
| One megakernel launch | 37.28 ms | 37.08 ms | 32.38 ms | 32.35 ms |
| The same instructions, one launch per step | 38.48 ms | 38.44 ms | 33.41 ms | 33.67 ms |
| kernels.cu and PyTorch attention | 27.47 ms | 27.44 ms | 27.52 ms | 27.54 ms |

From the table, one launch got 13% faster, from 1.35x to 1.18x the time of kernels.cu and PyTorch's attention. The output is as close to theirs as before: relative L2 error 4.67e-4 in both. This table shows each op of one 1344x768 decoder call alone. Each op test also times kernels.cu (PyTorch's attention for attention) in the same run; the column on the right is from the runs of now, and in the runs before kernels.cu was within 2% of it.

| Op | Before | Now | kernels.cu / PyTorch |
|---|---:|---:|---:|
| Row quantize, x and norm1 | 0.55 ms | 0.49 ms | 0.36 ms |
| Row quantize, attention output | 0.40 ms | 0.30 ms | 0.21 ms |
| Row quantize, x and norm2 | 0.54 ms | 0.49 ms | 0.36 ms |
| Row quantize, SwiGLU output | 1.38 ms | 1.12 ms | 1.05 ms |
| GEMM qkv | 2.37 ms | 2.24 ms | 1.84 ms |
| GEMM out | 1.45 ms | 0.89 ms | 0.75 ms |
| GEMM w1 | 6.45 ms | 5.72 ms | 4.75 ms |
| GEMM w2 | 3.18 ms | 2.66 ms | 2.25 ms |
| Attention | 3.47 ms | 2.76 ms | 2.41 ms |

The ops together went from 19.8 ms to 16.7 ms, against 14.0 ms for kernels.cu and PyTorch. What changed:

- The INT8 GEMMs (`ops/dec_gemm.cuh`) use a 256x128 tile instead of 128x128. It does 171 INT8 ops per byte it loads instead of 128, so it needs a quarter less L2 bandwidth.
- Out and w2 add the residual into x, which is fp32 and comes from DRAM: 412 MB read and written per call. The loader now prefetches each tile's residual rows into L2 over the first half of its K steps, and QKV's RoPE tables before its first K step, so the epilogue finds them in L2. Out went from 1.45 ms to 0.89 ms. The epilogue also loads its weight scales, biases and gates into registers once per tile, where it read them again for every row.
- The row quantize divides each value by its row's fp16 scale, and SwiGLU in the w1 epilogue divides by 1 + exp(-g). `__fdiv_rn` branches on every call to catch special cases. `ops/dec_div.cuh` takes the reciprocal with `rcp.approx` and one Newton step, then one more step on the quotient. For the quantize, that gives the int8 of `__fdiv_rn` for every fp16 value and every positive fp16 scale, which `tests/dec_div.py` checks on all 2.0 billion pairs. For SiLU it gives the bits of `__fdiv_rn` on all 2^32 floats except below -87, at -0 and at +inf, where the epilogue falls back to `__fdiv_rn`.
- The faster quantize showed a race in the row quantize. Its two warpgroups take turns filling a ring of 5 pages. Since the ring is odd, a warpgroup two fills ahead could pass the full barrier on the parity of a fill still in flight and read the page before it landed. Now each warpgroup waits for the other's release of the slot before it waits for the fill.
- Attention (`ops/dec_attn.cuh`) updates its softmax once per page of 64 keys instead of once per 16 keys, so it takes one max and one rescale per page. It also issues the next page's q k^t before this page's softmax, so the tensor cores have work while the softmax runs. Its relative L2 error against PyTorch stays 2.80e-4.

The GEMMs are still 1.18x to 1.22x slower than kernels.cu. We think most of that is the epilogue. kernels.cu runs two 128x128 CTAs per SM, so one CTA's epilogue overlaps the other's K loop. Our 8 consumer warps all stop for the epilogue, and the tensor cores wait.

### One decoder block against FastVideo's

These charts compare one 1344x768 decoder block, 28 tiles of 1,797 tokens, with FastVideo's, the way the charts in `img/final_chart/` do for the DiT block. FastVideo's block is from an nsys trace of its own decode of one clip in its pipeline, which runs all 28 tiles in one forward from CUDA graphs: 36 kernels, 24.16 ms for the median of its 23 full blocks (24.11 to 24.21 ms). Ours is block 0 alone in one megakernel launch on that clip's input, with each instruction's start and end in SM cycles: 16.04 ms, the median of three launches.

![dec_attr_chart_singleblock](../img/final_chart/dec_attr_chart_singleblock.png)

Each bar is measured, and together they give our 16.04 ms.

- Launch gaps, 0.01 ms: FastVideo's block minus its kernels' times. Its CUDA graphs run the kernels back to back.
- Fusion, 9.79 ms: FastVideo's kernels other than the int8 GEMMs and attention take 12.29 ms. Before each int8 GEMM it rotates the input with an fp16 GEMM and quantizes it per row in two more kernels, and the norms, q/k norm, RoPE and SwiGLU are kernels of their own. Our four row quantizes take 2.50 ms and also do the norms and the rotation. The rest runs in the GEMM epilogues.
- GEMMs and attention, 2.25 ms slower: FastVideo's int8 GEMMs and attention take 11.86 ms, ours 14.11 ms with each step in its own launch. Our GEMMs carry the fused epilogues, and our attention takes 3.06 ms against 2.30 ms for FastVideo's flash attention.
- Overlap between ops, 0.58 ms: the block's 9 steps take 16.61 ms in launches of their own and 16.04 ms in one launch.

![dec_bubbles_final_768](../img/final_chart/dec_bubbles_final_768.png)

Each row of the timeline is an SM. Ours shows each instruction's own cycle counts. FastVideo's per-SM spans are estimated from ncu's minimum, mean and maximum of each kernel's active SM cycles, as `bubbles_plot.py` does without nvbit. By that estimate 1.2% of FastVideo's SM time is idle, against 5.3% of ours: our block leaves more bubbles, but fusion removes 9.8 ms of kernels. Three quarters of ours is at the end, where SMs that finished their last w2 tile wait for the slowest one. Most of the rest is at the start of w2, where its row blocks wait for the row quantize of the SwiGLU output.

![dec_cumulative_block_final](../img/final_chart/dec_cumulative_block_final.png)

The lines are each stage's finish time in the block, and the bars are what each stage saves. QKV saves the most, 3.6 ms: FastVideo runs q, k and v as three linears, each with its rotation and quantize, then q/k norm and RoPE, 5.75 ms in all, where ours is one GEMM with q/k norm and RoPE in its epilogue. w1 saves 2.3 ms: FastVideo runs SwiGLU as a kernel of its own, 2.75 ms, where ours is in the GEMM epilogue. Attention is 0.7 ms slower, and the out projection 0.1 ms.

### Hiding the bubbles

A megakernel has no gaps between launches, but an SM still sits idle when its next instruction waits for inputs, or when it has no instructions left. The megakernel records cycle counts for every instruction: when it started, when its inputs were ready and when its consumers finished. We call the SM time outside that work "not working". All tables in this section give the same outputs bit for bit in every arm, since only the order of the instructions changes.

In the DiT we changed three things.

1. Waits per head group and per row (`dit_block.py`, `make_dag(overlap=True)`). Main runs QKV row by row, so a head group's q, k and v are complete only when the last row is, and the attention quantize, select and attention of every head wait until all of QKV is done. Now QKV runs one head group of 8 heads at a time, so the attention of the first groups can start while QKV runs the later ones. Attention runs a head group's query blocks in row order, and the gate of a query block waits for its own head group only, not for all 56 heads.
2. Blocks hand over row tile by row tile. In main the next block's first norm waits for every FC2 instruction of the block before. Now norm1 of a 128-row tile waits for that tile's FC2 only. The next block's attention quantize overwrites the fp4 q, k and v that the block before's attention may still read, so it also waits for all of that attention, on a second wait slot that every instruction now has.
3. Each SM's queue comes from a simulation (`scheduler.simulate_assign`). An SM runs its queue in order and waits at each instruction until its inputs are ready, so with round robin an SM can sit behind an instruction whose inputs come late while later ones are ready. The simulation models the 188 SMs with a cost per instruction; whenever an SM is free it takes the ready instruction with the longest path to the end of the launch. The queues follow the simulated order, which is one topological order, so they cannot deadlock. A later block is simulated from where the block before ended, and its queues are copied for every later block.

This table shows four 832x480 blocks in one launch, in ms per block, in two runs, with the share of SM time not working in brackets.

| Schedule | Run 1 | Run 2 |
|---|---:|---:|
| Main: waits on whole rows of the stage before and on the whole block before, round robin | 15.20 (4.1%) | 15.46 (3.4%) |
| Waits per head group and per row, round robin | 15.03 (3.6%) | 15.30 (3.9%) |
| The same, queues from the simulation | 14.87 (2.5%) | 15.19 (2.2%) |
| The same, with costs measured on this shape | 14.87 (2.0%) | 15.30 (2.1%) |

From the table, the bubbles went from 3.4% to 4.1% of SM time down to 2.0% to 2.5%, and the block got 1.8% to 2.2% faster with the simulation. Costs measured on this shape did not help further, even in run 2, where attention also had one cost per query block (the first query blocks take 0.24 ms, the fastest 0.07 ms). What is left sits in three places. The out projection of a row needs the attention of all 56 heads of that row, so it waits for the last head group. Each norm is one instruction of 0.29 ms per 128 rows, so the 112 QKV tiles of a row wait for it at the start of the launch. And the launch ends when its slowest SM does. At 1344x768 three blocks take about 46 ms each, the same in one launch and in three.

![dit_bubbles](../img/dit_bubbles.png)

The decoder already waited per row block and kept two q, k, v buffers, so a block's QKV never overwrites what the block before's attention reads. Its queues are round robin: the launch's instruction i goes to SM i mod 188. Blocks 0 and 1 are built and block 1's queues are copied for blocks 2 to 25 (`decoder.decoder_rows`), each copy starting on the SM after the block before's last instruction, which gives the queues of one round robin over all 26 blocks. Building the 26 blocks of 84 tiles takes seconds, which the one launch below needs. This table shows the 26 blocks of one 832x480 decoder call (12 tiles) in one launch, from one run, with the share of SM time not working in brackets.

| Schedule | Time |
|---|---:|
| Round robin | 172.47 ms (3.4%) |
| Round robin, blocks 2 to 25 copied | 173.70 ms (3.7%) |
| Simulation | 173.46 ms (4.0%) |
| Simulation, row quantize on 64 rows | 172.98 ms (3.4%) |
| Simulation, row quantize on 32 rows | 173.62 ms (3.6%) |
| Simulation, blocks 2 to 25 copied | 174.46 ms (4.7%) |
| Simulation, costs measured in this run | 173.75 ms (3.8%) |

From the table, the decoder has little to hide at 12 tiles: 3.4% to 4.7% of SM time, and every arm is within 1.2% of round robin. All 84 tiles in one launch are another matter. In a separate run of two DiT blocks and the decoder on 84 tiles in one launch, the launch took 1,471.6 ms with every queue simulated and 1,391.9 ms with every queue round robin, and nearly all of the difference was w2: 401 ms of work per SM against 284 ms. Round robin puts the 16 column tiles of a w2 row block on neighboring SMs at the same depth of their queues, so they run together and share the row block's 2 MB of int8 rows in L2. We think the simulation spreads them out in time, so they read those rows from DRAM more often. So the decoder keeps round robin (`decoder.DEC_MODE`), and the DiT keeps its simulated queues. Row quantizes of 64 and 32 rows were no faster, so they stay at 128 rows.

![dec_bubbles](../img/dec_bubbles.png)

### The DiT and the decoder in one launch

`megakernel/src/pipeline.py` puts the last denoising step's DiT blocks and the whole video decoder in one launch. After the 50 blocks, two new ops connect them.

- `DIT_HEAD` (`ops/dit_head.cuh`) runs FastVideo's `norm_out` and `proj_out` on each 128-row tile as soon as that tile's FC2 is done: RMSNorm, the per-token shift and scale, then the 5376 to 96 projection with its bias. FastVideo keeps `proj_out` in fp32, so we run it on bf16 tensor cores with each operand split into a high and a low bf16 (high times high, high times low, low times high), accumulating in fp32.
- `DEC_INPUT` (`ops/dec_input.cuh`) builds the decoder's input rows: the scheduler's last step, which for H3's scheduler returns the clean latents x + (1 - t) v, then the VAE's denormalize, `post_quant_conv` and the decoder's `proj_in`, plus the register and cls tokens.

The decoder then runs all clips at once: at 832x480 that is 7 clips of 12 tiles, 84 tiles, where FastVideo decodes one clip per call. Its first rows wait only for their own decoder input. Which latent each decoder row and channel reads depends on FastVideo's unpatchify, its clips with their overlap and its spatial tiles. We do not rewrite that logic: `decoder_index_maps` runs FastVideo's own decode code on a tensor that holds each element's index, with the decoder replaced by a recorder, and reads the indices back.

`megakernel/src/tests/dit_dec_pipeline.py` checks the pieces at 832x480 on random weights, with all 84 tiles.

This table shows the checks, with 2 DiT blocks and all 26 decoder blocks.

| Check | Result |
|---|---|
| x after the DiT blocks, against the blocks alone | the same bit for bit |
| The head's velocity, against FastVideo's `norm_out` and `proj_out` in PyTorch, in its dtypes | relative L2 error 2.7e-5 |
| The decoder input, against the same steps in PyTorch on that velocity | the same bit for bit |
| The decoder's output, against two launches (the DiT, head and input, then the decoder alone) | the same bit for bit |

We think the head's error comes from the RMSNorm: its sum of squares adds up in a different order than PyTorch's, which moves a few bf16 roundings of its output.

This table shows the time of the same run.

| Launch | Time |
|---|---:|
| The 2 DiT blocks alone | 30.18 ms |
| The 2 DiT blocks, head and decoder input | 33.06 ms |
| The decoder alone, 26 blocks of 84 tiles | 1,348.00 ms |
| Two launches | 1,381.06 ms |
| One launch | 1,363.91 ms |

From the table, one launch is 17.1 ms faster than two, 1.2%, and its SMs are not working 3.3% of the time. The head and the decoder input add 2.9 ms. The decoder on all 84 tiles at once takes 1.35 s, against 7 calls of 12 tiles at 172.5 ms each in the bubbles run above, 1.21 s, so it is about 12% slower. We think this is because the intermediates of 84 tiles no longer fit in the 128 MB L2: the int8 rows of 12 tiles are 44 MB and of 84 tiles 309 MB.

`baseline/one_launch.py` runs this inside FastVideo's own 832x480 request with the real weights (`fastvideo_capacity.py --swap one`). In arm `one_launch` the first 7 steps run their 50 blocks in one launch each, as `dit_swap.py` does, and the last step runs its 50 blocks, the head, the decoder input and the 26 decoder blocks of all 84 tiles in one launch. Each decode call then takes its tiles' rows from that launch. FastVideo still runs its own head and scheduler step, which the audio needs. Arm `megakernel` launches the DiT per step and our decoder per call. This table shows two runs, each request after a warmup in the same process. `megakernel`'s times leave out its 2.5 to 2.7 s of checks against FastVideo's blocks.

| Arm | Request, run 1 | Request, run 2 | Denoising, run 2 | Video decoding, run 2 |
|---|---:|---:|---:|---:|
| FastVideo | 11.22 s | 11.08 s | 8.79 s | 1.88 s |
| `megakernel`: the DiT per step, the decoder per call | 8.23 s | 8.08 s | 6.38 s | 1.30 s |
| `one_launch`: the last step and the decoder in one launch | 8.46 s | 8.32 s | 7.89 s | 0.03 s |

From the table, `megakernel` is 1.37x faster than FastVideo in run 2, and `one_launch` 1.33x. Each DiT launch takes 0.79 to 0.81 s for 50 blocks, about 16 ms a block inside FastVideo's process. Our decoder's 7 calls of 12 tiles take 1.30 s there, against 1.88 s for FastVideo's decoder, and against 1.21 s for the same 7 calls in our test (172.5 ms each, in the bubbles run). Before the decoder changes the same calls took 2.23 s in FastVideo's process and 1.45 s in our test; we have not checked which change closed most of that gap.

`one_launch` is now 0.24 s slower than `megakernel`. Its last launch takes 2.27 s, so the decoder's 84 tiles take about 1.48 s in it, against 1.30 s for 7 calls of 12 tiles. That is close to the 12% the 84 tiles lose in our test above.

The checks in that run, all on its real inputs:

- Our DiT against FastVideo's blocks on the second step's input: the relative L2 error of the update is 1.5e-2 after one block and 3.5e-2 after two, under FastVideo's own error on an input nudged by one bf16 step (3.7e-2 and 4.5e-2). After all 50 blocks both are 0.59.
- FastVideo's scheduler returns exactly x + (1 - t) v at the last step, the clean latents `DEC_INPUT` computes.
- The decoder input from our launch against the one FastVideo computes for the first call: relative L2 error 1.3e-3. FastVideo's decode runs under fp16 autocast, which we think is most of it.
- Both arms' videos have a PSNR of 15.84 dB against FastVideo's, the same to 5e-4 dB. The 8-step model turns small differences in the DiT into a different sample, as we saw in Milestone 1.

### Stage and request estimate

This table shows an 832x480 request. FastVideo is measured in its pipeline (`results/video-decoder-832x480.json`). Ours is the A/B block time times 400, with the other stages as measured.

| Stage | FastVideo | Ours (estimate) |
|---|---:|---:|
| Text encoder | 0.08 s | 0.08 s |
| DiT, 400 blocks | 8.75 s | 6.16 s |
| Video decoder | 1.88 s (1.12 s with kernels.cu) | 1.12 s |
| Audio decoder | 0.05 s | 0.05 s |
| Writing the mp4 | 0.24 s | 0.24 s |
| Request | 10.8 s (10.0 s with kernels.cu) | 7.7 s |

The estimate leaves out the DiT's work outside the 50 blocks of each forward, such as the embeddings and the final layer. FastVideo's 21.9 ms per block includes it, so our estimate is a little low. With our own decoder at the 1.30 s it takes in FastVideo's process, the estimate is 7.8 s. FastVideo's own request with our DiT and decoder took 8.1 s (the section above).

### Ceilings

`ceiling.cu` measures the GPU with nothing else running. This table is from the A/B run, at 2,428 MHz.

| | Measured |
|---|---:|
| NVFP4 `mma.sync` m16n8k64 | 4,079 of 4,096 FLOP per clock per SM, 1.86 PFLOPS |
| INT8 `mma.sync` m16n8k32 | 1.86 POPS |
| L2 read, 34 MB | 7.0 TB/s |
| L2 read, 67 MB | 5.9 TB/s |
| DRAM read, 2.1 GB | 1.5 TB/s |

A 128x128 NVFP4 tile does 228 FLOP per byte it loads, so at 5.9 to 7.0 TB/s of L2 it cannot pass 1.3 to 1.6 PFLOPS. A 128x256 tile does 311 FLOP per byte, so L2 allows it 1.8 to 2.2 PFLOPS, at or above the tensor pipe's peak.

### What we changed

1. The register split works. Main asked for 216 registers for consumers and 64 for producers, but ptxas ignored `setmaxnreg` (warning C7506) because the decoder ops called ThunderKittens' `shared::cluster` TMA load, which compiles to an extern call. So every warp had 168. `megakernel/include/tma.cuh` now has a `shared::cta` load for any axis, and the decoder ops use it. The 8 consumer warps get 224 registers and the 4 producer warps 56. `SETMAXNREG` in `config.cuh` turns it off.
2. The DiT GEMMs (`megakernel/src/ops/gemm.cuh`) use a 128x256 tile with 5 stages of one 64-wide K-step each. Eight consumer warps of 32x128 load fragments with `ldmatrix` from 32-byte swizzled pages and load the next K-step's B while the MMAs run. Every thread arrives on the empty barrier, so there is no lane-0 handshake. The epilogues run from registers straight to global memory: RMSNorm and RoPE for QKV, the residual for out and FC2, SwiGLU and the NVFP4 quantize for FC1. In Nsight Compute, FC1's tensor pipe was busy 35.8% of the time on main, 70.8% on an earlier build of this tile, and 83.1% in cutlass.
3. The linears skip the pad rows, 19.5% of main's rows at 832x480. `dit_block.py` keeps x and the MLP buffers in token order, `row_map` maps each token to its tile row, and the QKV epilogue writes into tile order for attention. The attention gate writes back in token order through `tile_rows`.
4. Sparse attention (`megakernel/src/ops/attn_sparse.cuh`) runs the two 64-row halves of a query block as two streams. Each stream walks only the 64-key halves of the listed key blocks that its quarter mask selects, so a key half that selects none of its rows is never loaded or computed. Each stream keeps K and V in rings of 3 slots. The fourth producer warp loads the second stream, and the consumers write `attn_out` from registers.
5. The attention quantize computes the pooled q, k and v that VSA pool did, on the same chunks in the same order, so the pool stage is gone.
6. The decoder's row quantize does its 4-lane transform with 3 shuffles instead of 4, with the same sums bit for bit.
7. This branch has main at `7c64deb` merged in: the 50 blocks of a step in one launch (`build_layers`), the select that computes the gate's coarse attention, and running our DiT inside FastVideo (`baseline/dit_swap.py`). Our GEMM loads each block's weights by layer.
8. The bubbles are hidden as described above: waits per head group and per row, blocks handed over row tile by row tile, a second wait slot per instruction, and queues from `simulate_assign` for the DiT. The decoder's queues are round robin, built for two blocks and copied for the rest.
9. The last step's DiT blocks and the video decoder run in one launch, with the two new ops `DIT_HEAD` and `DEC_INPUT` between them.
10. The video decoder's ops are faster, as described in the decoder section above. Its INT8 GEMMs (`ops/dec_gemm.cuh`) use a 256x128 tile, the loader prefetches what the epilogue reads into L2, and the epilogue loads its scales and gates once per tile. SiLU and the int8 quantize divide without the branch of `__fdiv_rn` (`ops/dec_div.cuh`). Attention (`ops/dec_attn.cuh`) updates its softmax once per 64 keys and overlaps it with the next page's q k^t. The row quantize waits for a ring slot's release before its fill.

### What did not help

- Loading the RoPE tables into registers before the QKV mainloop ends was slower, because it spilled.

### Correctness

Every test in `megakernel/src/tests` passed on this branch before the decoder changes. Attention is no longer bit-exact with main, because we changed a division to `rcp.approx`. Its relative L2 error against FastVideo's attention at 832x480 went from 2.69e-5 to 2.73e-5, against the test's limit of 5e-3.

After the decoder changes we ran the decoder's tests and the two tests of the DiT and the decoder in one launch: `dec_gemm`, `dec_rowquant`, `dec_attn`, `dec_div`, `dec_block`, `dec_bubbles`, `dit_dec_launch` and `dit_dec_pipeline`. All pass. The GEMMs still match kernels.cu bit for bit, and the row quantize's int8 rows and scales still match. Decoder attention is within 2.80e-4 relative L2 error of PyTorch's, against the test's limit of 1e-3, the same as before. The DiT's ops did not change, and we did not run their tests again.

### Reproduce

Each test has a Modal runner next to it. For the block, the launch comparison, the decoder, the bubbles and the DiT and decoder in one launch:

```bash
modal run megakernel/src/tests/dit_block_chain_modal.py --args "small 832x480 1344x768"
```

```bash
modal run megakernel/src/tests/dit_dec_launch_modal.py --size 832x480
```

```bash
modal run megakernel/src/tests/dec_block_modal.py
```

```bash
modal run megakernel/src/tests/dit_bubbles_modal.py --args "832x480 4"
```

```bash
modal run megakernel/src/tests/dec_bubbles_modal.py --args "12 26"
```

```bash
modal run megakernel/src/tests/dit_dec_pipeline_modal.py --args "2 26"
```

The decoder's ops, each against kernels.cu, and the decoder's two divisions over all their inputs:

```bash
modal run megakernel/src/tests/dec_gemm_modal.py
```

```bash
modal run megakernel/src/tests/dec_rowquant_modal.py
```

```bash
modal run megakernel/src/tests/dec_attn_modal.py
```

```bash
modal run megakernel/src/tests/dec_div_modal.py
```

`dec_gemm_modal.py --ncu w1` profiles one linear's launch with Nsight Compute and saves the report next to the output.

The decoder block charts take two runs of FastVideo's 1344x768 request, one under nsys and one under ncu, each tracing only FastVideo's decode of one clip. `--profile-block` also saves our block 0's cycle counts and step times to the nsys run. Then `megakernel/src/tests/dec_charts.py` draws the charts from the two runs' folders, `runs/<id>` on the `h3-megakernel-cache` volume:

```bash
H3MK_FV_SRC=<checkout> modal run baseline/fastvideo_modal.py::go --run-id <nsys id> --nsys --args "--shapes 1344x768 --swap vae --arms megakernel --no-checks --profile-block"
```

```bash
H3MK_FV_SRC=<checkout> modal run baseline/fastvideo_modal.py::go --run-id <ncu id> --ncu "--metrics sm__cycles_active.avg,sm__cycles_active.min,sm__cycles_active.max,sm__cycles_elapsed.avg" --args "--shapes 1344x768 --swap vae --arms megakernel --no-checks --profile-block"
```

```bash
python megakernel/src/tests/dec_charts.py <nsys run folder> img/final_chart <ncu run folder>
```

For FastVideo's request with every arm, from a FastVideo checkout at `ce970eb`:

```bash
H3MK_FV_SRC=<checkout> modal run baseline/fastvideo_modal.py::go --run-id <id> --args "--shapes 832x480 --swap one --arms fastvideo megakernel one_launch --no-checks"
```
