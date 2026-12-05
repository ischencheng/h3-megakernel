### Toward real time at 832x480

We tried to generate one 832x480, 5 s clip (124 frames) in 5 s or less on one RTX PRO 6000, with the DiT in our megakernel. This page has what we changed, what we measured and how far it gets.

All numbers come from one RTX PRO 6000 Blackwell Server Edition on Modal, with random weights at the model's shapes, from the drivers in `megakernel/src/tests`. In the A/B run, main is `main` at `59cdc09` and ours is this branch before we merged main at `7c64deb`; the sections on bubbles and on one launch run this branch with that merge. Modal gives us a different machine on each run, and the SM clock differed by up to 5% between runs (2.32 to 2.43 GHz), so we only compare numbers from the same run. The A/B run runs main and ours one after the other in one container on one GPU, at 2.43 GHz.

At 832x480 a DiT block has 14,844 tokens. Sparse attention works on 64-token tiles, so main pads them to 288 tiles, 18,432 rows. A forward runs 50 blocks and a request runs 8 forwards, so a request runs 400 blocks.

### Verdict

Real time at 832x480 is out of reach on one RTX PRO 6000 with 8 forwards. Our DiT block takes 15.4 ms against 32.8 ms on main, 2.1x faster. At 400 blocks that is 6.2 s for the DiT, and the request comes to about 7.7 s, against 10.0 to 10.8 s for FastVideo's own pipeline. Over our other runs the block took 15.1 to 16.3 ms, which gives 7.5 to 8.0 s. Measured in FastVideo's own request (the last section), our DiT and decoder take an 832x480 request from 11.1 s to 9.1 s: the 400 blocks take 6.4 s there, 16.0 ms each, and our decoder 2.2 s against the 1.12 s of kernels.cu that the estimate uses. Real time needs another 1.5x to 1.8x.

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

This table shows the 2 blocks of one 832x480 decoder call (12 tiles of 1,797 tokens), from the A/B run.

| | Main | Ours |
|---|---:|---:|
| One megakernel launch | 17.90 ms | 16.22 ms |
| The same instructions, one launch per step | 18.27 ms | 16.43 ms |
| kernels.cu and PyTorch attention | 11.74 ms | 11.94 ms |

From the table, our decoder blocks got 10% faster and are still 1.36x slower than kernels.cu and PyTorch's attention. This table shows each op of one 1344x768 decoder call (28 tiles), from one run of this branch.

| Op | Ours | kernels.cu / PyTorch |
|---|---:|---:|
| Row quantize, x and norm1 | 0.61 ms | 0.36 ms |
| Row quantize, attention output | 0.41 ms | 0.21 ms |
| Row quantize, SwiGLU output | 1.44 ms | 1.03 ms |
| GEMM qkv | 2.33 ms | 1.85 ms |
| GEMM out | 1.36 ms | 0.75 ms |
| GEMM w1 | 6.51 ms | 4.85 ms |
| GEMM w2 | 3.08 ms | 2.25 ms |
| Attention | 3.35 ms | 2.43 ms |

In an earlier run, main's three row quantizes took 1.00 ms, 0.88 ms and 3.34 ms, so they are 1.6x to 2.3x faster now. The INT8 GEMMs are still 1.3x to 1.8x slower than kernels.cu, so the request estimate keeps the decoder on kernels.cu.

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

The decoder already waited per row block and kept two q, k, v buffers, so a block's QKV never overwrites what the block before's attention reads. Its queues now come from the same simulation. Blocks 0 and 1 are simulated and block 1's queues are copied for blocks 2 to 25 (`decoder.decoder_rows`), so building 26 blocks takes seconds instead of minutes. This table shows the 26 blocks of one 832x480 decoder call (12 tiles) in one launch, in three runs, with the share of SM time not working in brackets.

| Schedule | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Round robin | 203.76 ms (1.6%) | 207.05 ms (1.9%) | 214.42 ms (1.3%) |
| Simulation | 202.83 ms (1.1%) | 206.97 ms (1.6%) | 214.73 ms (1.4%) |
| Simulation, row quantize on 64 rows | | 207.96 ms (2.1%) | 214.97 ms (1.0%) |
| Simulation, row quantize on 32 rows | | 208.93 ms (2.2%) | 215.98 ms (1.5%) |
| Simulation, blocks 2 to 25 copied | | | 217.07 ms (2.1%) |

From the table, the decoder had little to hide: 1% to 2% of SM time in every arm. The arms differ by less than the same arm moves between runs (203.76 ms to 214.42 ms for round robin), so no schedule is measurably faster. A row quantize of 128 rows of the SwiGLU output takes 0.45 ms and all 16 w2 tiles of those rows wait for it, so we also ran it on 64 and 32 rows; 32 rows was slower in both runs, so it stays at 128. We keep the simulated, copied queues, since they build the 26 blocks of 84 tiles in seconds, which the one launch below needs.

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
| The 2 DiT blocks alone | 30.53 ms |
| The 2 DiT blocks, head and decoder input | 33.80 ms |
| The decoder alone, 26 blocks of 84 tiles | 1,523.03 ms |
| Two launches | 1,556.83 ms |
| One launch | 1,560.97 ms |

From the table, one launch takes the same time as two: it is 4.1 ms slower here, 0.3%, within what the decoder varies between runs, and its SMs are not working 2.8% of the time. The head and the decoder input add 3.3 ms. The decoder on all 84 tiles at once takes 1.52 s, against 7 calls of 12 tiles at about 207 ms each in the runs above, 1.45 s, so it is about 5% slower. We think this is because the intermediates of 84 tiles no longer fit in the 128 MB L2: the int8 rows of 12 tiles are 44 MB and of 84 tiles 309 MB.

`baseline/one_launch.py` runs this inside FastVideo's own 832x480 request with the real weights (`fastvideo_capacity.py --swap one`). In arm `one_launch` the first 7 steps run their 50 blocks in one launch each, as `dit_swap.py` does, and the last step runs its 50 blocks, the head, the decoder input and the 26 decoder blocks of all 84 tiles in one launch. Each decode call then takes its tiles' rows from that launch. FastVideo still runs its own head and scheduler step, which the audio needs. Arm `megakernel` launches the DiT per step and our decoder per call. This table shows two runs, each request after a warmup in the same process. `megakernel`'s times leave out its 2.5 s of checks against FastVideo's blocks.

| Arm | Request, run 1 | Request, run 2 | Denoising, run 2 | Video decoding, run 2 |
|---|---:|---:|---:|---:|
| FastVideo | 11.10 s | 11.12 s | 8.84 s | 1.89 s |
| `megakernel`: the DiT per step, the decoder per call | 9.05 s | 9.07 s | 6.44 s | 2.23 s |
| `one_launch`: the last step and the decoder in one launch | 9.11 s | 9.10 s | 8.68 s | 0.03 s |

From the table, one launch takes the same time as separate launches, 9.10 s against 9.07 s, and both are 1.2x faster than FastVideo. Each DiT launch takes 0.80 s for 50 blocks, 16.0 ms a block inside FastVideo's process, and the last launch of `one_launch` takes 3.0 s. The decoder's 84 tiles take about 2.2 s in FastVideo's process against 1.52 s in our test, as Milestone 3 found for the decoder in that process.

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

The estimate leaves out the DiT's work outside the 50 blocks of each forward, such as the embeddings and the final layer. FastVideo's 21.9 ms per block includes it, so our estimate is a little low. We have not run our DiT inside FastVideo. In Milestone 3 our decoder kernels ran up to 1.7x slower inside the FastVideo process than in a fresh one, and we have not found why, so the real request may be slower than this.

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
8. The bubbles are hidden as described above: waits per head group and per row, blocks handed over row tile by row tile, a second wait slot per instruction, and queues from `simulate_assign` for both the DiT and the decoder.
9. The last step's DiT blocks and the video decoder run in one launch, with the two new ops `DIT_HEAD` and `DEC_INPUT` between them.

### What did not help

- A 128x256 tile for the decoder's INT8 GEMMs was no faster, so they keep 128x128.
- Loading the RoPE tables before the QKV mainloop ends was slower, because it spilled.

### Correctness

Every test in `megakernel/src/tests` passes on this branch. Attention is no longer bit-exact with main, because we changed a division to `rcp.approx`. Its relative L2 error against FastVideo's attention at 832x480 went from 2.69e-5 to 2.73e-5, against the test's limit of 5e-3.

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

For FastVideo's request with every arm, from a FastVideo checkout at `ce970eb`:

```bash
H3MK_FV_SRC=<checkout> modal run baseline/fastvideo_modal.py::go --run-id <id> --args "--shapes 832x480 --swap one --arms fastvideo megakernel one_launch --no-checks"
```
