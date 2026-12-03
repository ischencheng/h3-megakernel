### Toward real time at 832x480

We tried to generate one 832x480, 5 s clip (124 frames) in 5 s or less on one RTX PRO 6000, with the DiT in our megakernel. This page has what we changed, what we measured and how far it gets.

All numbers come from one RTX PRO 6000 Blackwell Server Edition on Modal, with random weights at the model's shapes, from the drivers in `megakernel/src/tests`. Main is `main` at `59cdc09`; ours is this branch. Modal gives us a different machine on each run, and the SM clock differed by up to 5% between runs (2.32 to 2.43 GHz), so we only compare numbers from the same run. The A/B run runs main and ours one after the other in one container on one GPU, at 2.43 GHz.

At 832x480 a DiT block has 14,844 tokens. Sparse attention works on 64-token tiles, so main pads them to 288 tiles, 18,432 rows. A forward runs 50 blocks and a request runs 8 forwards, so a request runs 400 blocks.

### Verdict

Real time at 832x480 is out of reach on one RTX PRO 6000 with 8 forwards. Our DiT block takes 15.4 ms against 32.8 ms on main, 2.1x faster. At 400 blocks that is 6.2 s for the DiT, and the request comes to about 7.7 s, against 10.0 to 10.8 s for FastVideo's own pipeline. Over our other runs the block took 15.1 to 16.3 ms, which gives 7.5 to 8.0 s. Real time needs another 1.5x.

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

### One launch or two

`megakernel/src/tests/dit_dec_launch.py` runs a DiT block and the 2 blocks of one decoder call either in one launch, where the decoder's first instructions wait until every FC2 instruction of the DiT block has signalled, or as two launches. Both give the same outputs bit for bit. This table shows five runs at 832x480.

| Run | Two launches | One launch | Saved |
|---|---:|---:|---:|
| Earlier build, run 1 | 35.18 ms | 35.34 ms | -0.16 ms |
| Earlier build, run 2 | 31.51 ms | 31.67 ms | -0.16 ms |
| This branch, run 1 | 32.47 ms | 32.03 ms | 0.44 ms |
| This branch, A/B run | 31.98 ms | 32.11 ms | -0.13 ms |
| This branch, run 3 | 31.12 ms | 31.24 ms | -0.12 ms |

From the table, one launch saves nothing we can measure: the difference changes sign between runs and stays under 0.5 ms. Each launch already covers tens of thousands of instructions, so the gap between two launches is small. We keep two launches, which lets the DiT and the decoder change on their own.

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

### What did not help

- A 128x256 tile for the decoder's INT8 GEMMs was no faster, so they keep 128x128.
- Loading the RoPE tables before the QKV mainloop ends was slower, because it spilled.
- One launch for the DiT and the decoder, above.

### Correctness

Every test in `megakernel/src/tests` passes on this branch. Attention is no longer bit-exact with main, because we changed a division to `rcp.approx`. Its relative L2 error against FastVideo's attention at 832x480 went from 2.69e-5 to 2.73e-5, against the test's limit of 5e-3.

### Reproduce

Each test has a Modal runner next to it. For the block, the launch comparison and the decoder:

```bash
modal run megakernel/src/tests/dit_block_chain_modal.py --args "small 832x480 1344x768"
```

```bash
modal run megakernel/src/tests/dit_dec_launch_modal.py --size 832x480
```

```bash
modal run megakernel/src/tests/dec_block_modal.py
```
