University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Final Project - Megakernel for Minimax H3

* Chen Cheng, Ryan Morris, Neel Shejwalkar
* Tested on: NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB (on Modal)
* For model: FastVideo-FastH3-8-Step-V2-NVFP4-Consumer ([Hugging Face](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer))

For information on how to run the project, please see [QUICKSTART.md](QUICKSTART.md).

See more detailed explanation and motivations below the following graphs

### Our megakernel serves FastH3 8-Step NVFP4 34% faster than [FastVideo](https://github.com/hao-ai-lab/FastVideo)
![](img/final_chart/request_1344x768.png)



See a video generated from our megakernel side-by-side with one generated from FastVideo 

Prompt: *A night train sliding past on an elevated track, sparts from the rails, neon city behind, static shot. The subject moves; the Camera does not.*
https://github.com/user-attachments/assets/128ab2a3-eb40-4bc4-ab69-7a5b30be7b09

Note that our kernels round intermediate results differently from FastVideo's, and the 8 denoising steps amplify those tiny differences.


# Motivation
Fast inference on large AI models is difficult, and yet extremely valuable - massive economic and convenience benefits arise from running large AI models efficiently in datacenters or on personal computers. A vast depth of techniques exist to accelerate the speed of these models, many of them involving lower level GPU programming. AI models are defined by their architecture, a blueprint of neural network layers and processing steps to turn an input, like a prompt, into an output, like an answer.

Calculating the output of these layers, concretely, boils down to executing a strict sequence of GPU-friendly operations, like matrix multiplication for example. It makes sense, then, that the faster you can run each individual operation, usually executed as a separate GPU kernel, the faster the inference of your overall AI model will be! A large amount of GPU engineering effort has historically been poured into speeding up these highly performant kernels.

Running the calculations for a capable AI model can easily result in several thousand to millions of kernel launches depending on various factors, even for optimized libraries. Recently, emerging research has looked into reducing the time spent *between* operations. The pinnacle of this idea is the **megakernel**, a technique pioneered by Stanford lab [Hazy Research](https://hazyresearch.stanford.edu/) where the entire sequence of operations within an AI model's architecture is explicitly written into a single kernel. Megakernels expose far more opportunities for fine-grained scheduling and synchronization between operations across the SMs and warps of a GPU, eliminating pockets of idle time called bubbles.

![alt text](img/cmu_bubbles.png)
Diagram from CMU 15-779 slides, Lecture 7 

Hazy Research did a promising initial proof-of-concept on Llama-3.2-1b, a relatively small large language model, using their own custom megakernel compiler and runtime framework. Our goal was to extend their work to a generative video model instead of an LLM, specifically Minimax H3. The operations that make up the architecture of video models have significantly different properties than those of language models, and so we were interested to what extent this idea remains successful under this new type of workload.

# Background
Below, we'll explain the background of several important concepts to set up our project.

## Minimax H3
The particular model we are interested in building our megakernel for is [Minimax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), a video generation model developed by AI lab MiniMax that, as of October 2026, is state of the art. The architecture of H3 looks like this at a very high level: 

![alt text](img/h3_architecture1.png)

A user types in a prompt in English, which gets encoded into a context-aware representation suitable for the model to process. This encoding gets passed into the Diffusion Transformer (DiT), the main block of the model that iteratively performs the video generation process. This is where most of the compute and time is spent. Finally, the output of this block is passed through the decoder, which translates back from the model's internal (latent) representation of this now completely generated video into an actual sequence of images and audio that the user can watch.

Neural networks in general can be thought of as massive functions that are parameterized by many (several billion in the case of H3) weights (also called parameters) that are learned during the training process. Passing the input through this sequence of blocks, then, is equivalent to applying the learned weights of H3 on the input via various operations, like GEMM, attention, adaptive layer normalization, and more. To do so, the entirety of these learned weights need to be resident on RAM during inference. For the original H3 specifically, this came out to be somewhere around 70 billion parameters, which, at a precision of 16 bits per weight, comes out to 144 GB needed to simply load the model in.

We chose FastVideo's smaller version of H3, [FastH3](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4), instead, which features a much smaller DiT and stores quantized weights in NVFP4, which specifies 4 bits per parameter (as opposed to the 16 bits of standard H3). Additionally, it reduces the number of denoising steps significantly from 50 to 8, resulting in an acceptable quality/speed tradeoff which is perfect for our experimentation. 

Let's take a close look at each of these of these blocks. The encoder here is a trivially small part of the entire runtime, and so we didn't focus on it in this project.

![DiT](img/dit.png)

DiT, or Diffusion Transformer, is the bulk of the inference time when serving Minimax H3, and thus was a significant point of focus for our project. At its core, a diffusion transformer begins with noise representing video and audio latents. These latent representations of the final video and audio are mapped into embeddings in the hidden dimension (in our case, 5376 16-bit (bf16) values). Hidden rows for audio values, and the text prompt (which is encoded by a Qwen language model) are added together in one big matrix (stored as `x` in the GPU's global memory). 50 [transformer blocks](https://en.wikipedia.org/wiki/Transformer_(deep_learning)) then update these values based on attention between the text, video and audio tokens. Thus, at the start, the text will drive the pure noise video/audio tokens in a certain direction to more closely map the representation that the text embedded. After 50 rounds of this, the latents are formally updated based on the velocity of the change in the hidden dimension. This represents one "denoising step". Our model has 8 sequential denoising steps, after which the latents represent the videos which we have produced in this repo.

![decoder](img/decoder.png)

Once we have video and audio latents, what remains is converting them into an actual `.mp4` file which can be consumed by humans. That is the job of the decoder portion. The decoder portion also uses a similar transformer architecture and runs 26 times. You can think of it as analgous to one of the 8 denoising steps described above, but with the job of ultimately mapping our denoised latents until a pixel tile which is an actual portion of the frame of our video.


# Hazy Megakernel Framework

This is the meat of our optimization and engineering effort. In measuring our performance, we benchmarked against [FastVideo](https://github.com/hao-ai-lab/FastVideo), which offers the architecture specifically for the NVFP4 quantized checkpoint we are interested in. Due to the quality tradeoffs of this model, there has been very little work at further optimizing for this size, but we believe at this size there is significant room to make further improvement gains via overlapping and cutting down on kernel overhead, and thus this is a new contribution to the field.

Hazy research provides us with a runtime and framework which launches a single CUDA kernel with the same number of blocks as SMs on the GPU. Before launching this kernel, Hazy provides some Python scripts which allow for divvying up a set of instructions onto each of these SMs and putting them in a spot in global memory reserved for each SM to use. Then, once the kernel has launched, no further launches are required as the individual SMs run their block which simply runs each instruction in order. The Hazy runtime specifies that two instructions are loaded into shared memory at once, so that overlapping between consecutive instructions is seemless (globals can be loaded into shared memory for the following instruction while GPU computation for the previous instruction is still occuring, this is key to overlapping speedup gains we observe in the performance section).

That gives us two core engineering challenges: writing each operation required for the diffusion transformer and video transformer decoder (think normalization, matrix multiplication, sparse attention, etc.) into operations that Hazy accepts as instructions, and then a way to schedule these instructions onto SMs and enforce dependencies between them (e.g., cant project out the softmax / results of attention, which rely on the sum of the entire column, until all of the attention scores have been computed).

## Our Work

### Part 1. Operations

As discribed above, operations complete the work. One SM runs one block, which runs one operation at a time. However, that operation has 4 predefined roles for a total of 12 warps. 8 of the warps are designated as `consumer` warps and each take 1/8 of the computing work to complete the instruction. Below is an overview of the rest of the roles which have to be written (each as its own struct with a `run` function overload).

Each operation is given an integer opcode, and each operation has a specific signature of arguments that are provided in the instruction which is loaded into globals (this instruction is an array of 16 32-bit integers). For example, if the Hazy runtime reads that the next operation to execute carries the opcode `NORM_MOD_QUANT`, it will launch 12 warps for the implementations of each role as defined in the `NORM_MOD_QUANT` CUDA header (`megakernel/src/ops/norm_mod_quant.cuh`). Below explains each role and the execution function written for it.

Role:
* **Controller**: This is the warp responsible for intra-instruction synchronization. It creates semaphores for use to signal when the remaining warps are able to access the shared memory pages that globals (such as model weights or hidden tensors) are loaded into. It also specifies a function used by the runtime to determine which order the shared memory pages will be released in. Each block has 5 shared memory pages allocated which are initially acquired in the controller warp for use for the instruction.
* **Loader**: This warp loads chunks of the input into the shared memory pages once the semaphore is in the empty state, and then signals that the semaphore is in the full state, allowing the worker warps (consumers) to use the shared memory pages to perform computation. This allows for some overlap as the following instruction can begin to load from memory while consumers on the previous instruction are finishing up.
* **Consumer**: Consumers loop over the 1/8 of the work which is assigned to them and read respective data from the shared pages to put in their thread's registers for computation. Each thread of each consumer signals the semaphore when it is done with the shared page, so that the page can then be reloaded with the next chunk. Computation itself is then done on registers on each thread, which then writes the output back to globals
* **Storer**: Instead of writing the output to globals, the storer can have an additional shared memory page allocated to it and the consumers can write to this shared memory page, which is then effectively a batched write from shared memory to globals for better memory locality. We did not find this to improve performance however, and amended our implementation to write directly to globals from the consumer. 

### Part 2. Scheduling onto the SMs

With the operations written, we still have to tell each SM what to run and when. All of this happens in Python on the host, before the single launch.

![](img/scheduling.png)
How one block becomes work for the SMs: ops are cut into instructions, instructions wait on counters, and each SM runs its own queue.

First, each operation is cut into many small instructions, each covering one tile of its output: a 128x256 tile of a DiT GEMM, one head group and query block of attention, or 128 rows of a norm. A whole 1344x768 request, 8 denoising steps of 50 DiT blocks plus the video decoder, comes out to about 59.1 million instructions, 314,559 per SM.

Second, instructions wait on each other through counters in global memory. When an instruction finishes, it adds one to its counter, and an instruction that needs that output waits until the counter is full. We keep the counters fine-grained so work starts as soon as its own inputs are ready: attention for one head group starts once that group's q, k and v are done, and the next block's norm on 128 rows starts once those rows' FC2 is done, without waiting for the whole block.

# Final Performance Analysis

For more detailed performance analysis, we find it easiest to restrict focus to one piece of our broader megakernel launch. For the example below, we will talk about a single transformer block within the DiT. This piece is quite significant and contains several distinct operations equivalent to 106 individual kernel launches in FastVideo.

In the below chart, you can see profiling on the timing of these individual kernels which was taken from nsys for FastVideo. They often wait for the previous kernel to finish, and there are a lot of dependencies in the operation (not fine-grained control for individual tiles or pieces of the input). Below that, you can see the result of the heavy work that we put into our Megakernel. On the left hand side, the individual SMs are listed. As they have a specific set of operations assigned to them which are only potentially dependent on specific previous tiles for their input, they can begin executing immediately even when previous instructions haven't finished across all individual SMs. We also found lots of timing improvement for reducing the number of operations we have compared to FastVideo's number of kernel launches, as new operations are only really needed for things with dependencies to previous calculations which span a large portion of the input. For example, a normalization, modulation, and quantization can all easily be in one operation, as they are applying multiple changes to the same values. This is our `NORM_MOD_QUANT` operation.

![](img/final_chart/bubbles_final_768.png)

In the below chart, we also broke out where this speedup truly comes from. In some cases, we used more efficient implementations of our operations than FastVideo. A notable example was that FastVideo was not optimizated for 188 SMs and had hardcoded 170 in sparse attention, which cost them some performance. These type of speedups are labeled under faster kernels and are not direct speedups from our megakernel thesis. However, fused kernels represents a significant performance improvement. Running multiple kernels together as one operation is a core benefit of using our megakernel framework, as we were encouraged to think about reducing the number of times we need to load data into the shared pages from globals using our framework. Lastly, the coolest improvement, which was the megakernel scheduler allowing us to have more overlaps between separate unfused operations, was a relatively smaller portion of the speed up. This is largely due to SM throughput already being quite high on FastVideo, which reduces the total potential for these kind of speedups. Nonetheless, one block saw 0.2ms speedup from avoiding kernel launches, 1.2ms speedup from overlap between ops, and also an additional 1.5ms speedup in other, which includes removing the need for a specific block organization kernel, as that is handled by how the blocks are scheduled on the SMs.

![](img/final_chart/attr_chart_singleblock.png)

Similar performance improvements were also found in a decoder step, which is also a transformer architecture. It just uses slightly different operations than the diffusion transformer denoising steps, but the core thesis and areas of speedup are similar as shown below.

![](img/final_chart/dec_bubbles_final_768.png)

The project on aggregate consists of many pieces of the above two components together. In total, 400 DiT blocks and 23 video decoder blocks, all with the gains as shown above.

![](img/final_chart/stacked_total.png)

One diffusion transformer (DiT) block at 1344x768, one row per SM. FastVideo runs 106 kernels one after another, while our block runs as instructions inside a single launch.

A key result was that running operations together as a megakernel allowed for more fine grained control, with many benefits realized from fusing multiple operations and from overlap between operations, which is shown clearly in the below chart


One video decoder block at 1344x768, one row per SM. Most of our idle time is at the very end, where SMs that finished early wait for the slowest one.


![](img/final_chart/cumulative_block_final.png)
The final DiT block takes 41.4 ms against FastVideo's 64.7 ms, and every stage except the out projection is faster.


# Iterations and Improvements

### Diffusion transformer block

![](img/cumulative_per_stage.png)
Before our new GEMM, the DiT block took 89.7 ms, slower than FastVideo's 64.7 ms, and lost the most time in the GEMMs.

![](img/cumulative_per_stage_ldmatrix.png)
With the new GEMM the block dropped to 57.4 ms, now behind FastVideo only in FC1, FC2 and the out projection.

Getting from there to the final 41.4 ms took these changes:
* **GEMMs**: a 128x256 tile that loads its fragments with `ldmatrix`, with the norm, RoPE, residual, SwiGLU and NVFP4 quantize done in the epilogue. We also found ptxas was ignoring our register split, so the consumer warps now really get 224 registers.
* **No padding rows**: the linears only run on rows that hold tokens, 19.5% fewer rows at 832x480.
* **Sparse attention**: the two halves of a query block run as separate streams, and each stream skips the keys that none of its rows select.
* **Fewer ops**: the attention quantize also does the pooling for sparse attention, so the pool op is gone.
* **Fewer bubbles and launches**: the finer waits from Part 2, then all 50 blocks of a step in one launch, and finally the whole request in one launch.

### Video decoder

![](img/dec_ops_before_after.png)
Each decoder op of one 1344x768 call, timed alone, before and after our last round of decoder changes. Together they went from 19.8 ms to 16.7 ms.

* **INT8 GEMMs**: a 256x128 tile instead of 128x128, so each tile does more math per byte it loads.
* **Prefetching**: the loader pulls the residual rows and RoPE tables that the epilogue needs into L2 ahead of time, which took the out projection from 1.45 ms to 0.89 ms.
* **Division**: SiLU and the int8 quantize divide with a fast reciprocal instead of `__fdiv_rn`, with the same results as `__fdiv_rn`.
* **Attention**: the softmax is updated once per 64 keys instead of every 16, and overlaps with the next page's matrix multiply.

# Our Work

Each of the 8 denoising steps runs DIT_STEP, then 50 DiT blocks, then DIT_HEAD:
- DIT_STEP: from the second step on, the scheduler update of the latents from the step before's velocity; then proj_in on the video and audio latents
- DIT_HEAD: the DiT's norm_out and proj_out, 5376 → 96

DiT, per block (9 op types, 10 steps):
- NORM_MOD_QUANT (x, norm1): adaLN norm and modulation, NVFP4 quantize
- GEMM_QKV: epilogue does QK-norm and RoPE
- ATTN_QUANT: NVFP4 quantize of q, k and v, plus the mean of each tile for VSA
- VSA_SELECT: scores the pooled tiles, picks the top-k key tiles, and computes the coarse attention output
- ATTN_SPARSE: FP4 attention over the selected key tiles only
- ATTN_GATE: adds the gated coarse output, NVFP4 quantize
- GEMM_OUT: epilogue does the gated residual
- NORM_MOD_QUANT (x, norm2)
- GEMM_FC1: epilogue does SwiGLU and NVFP4 quantize
- GEMM_FC2: epilogue does the gated residual

Between the last DiT block and the first decoder block:
- DEC_INPUT: the final update to clean latents, VAE denormalize, post_quant_conv and proj_in, plus the register and cls tokens

Decoder, per block (3 op types, 9 steps):
- DEC_ROWQUANT (x, norm1): RMSNorm, Hadamard rotation, int8 quantize
- DEC_GEMM (QKV): epilogue does QK-norm and RoPE
- DEC_ATTN: full attention within a tile
- DEC_ROWQUANT (attention output)
- DEC_GEMM (out): epilogue does the gated residual
- DEC_ROWQUANT (x, norm2)
- DEC_GEMM (W1): epilogue does SwiGLU
- DEC_ROWQUANT (SwiGLU output)
- DEC_GEMM (W2): epilogue does the gated residual

## Code

The megakernel directory is an extension of Hazy Research megakernels [repository](https://github.com/HazyResearch/Megakernels/tree/main)
([blog post](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles))

Here is a brief guide for understanding the code, what comes from the Hazy runtime, and what ops we have implemented

- The `include/` directory is the Hazy runtime (MIT, `include/LICENSE`). Every file copied from Hazy starts with a comment that says so and lists our changes. We changed `config.cuh`, `megakernel.cuh`, `util.cuh`, `controller/controller.cuh` and `controller/timings_store.cuh`, and added `tma.cuh`; the rest is unchanged.
- From Hazy's Python code, `src/scheduler.py` keeps its DAG and SM assignment functions, and `src/instructions.py` its `BaseGlobals`, `Instruction` and `NoOp` base classes. The header of each file lists which parts are Hazy's.
    - `include/megakernel.cuh` contains the only `__global__` kernel function - this is the megakernel aspect! 
    - `include/noop.cuh` defines the class structure for an operation. Think of what would typically be its own kernel launch as an operation instead, which SMs execute in turn as part of the megakernel.
    - See repo root `README` for explanation of each role within an operation. There are 12 roles / warps defined in an operation

- `src/ops` contains a derived class for each operation which is required to serve the Minimax H3 model. They are scheduled in the order which they are required to execute a single block. 
    - `add_one.cuh`: This was a test to learn how to write an operation in this format. It uses the kittens (add repo here) 

| Header | Opcode(s) |
|---|---|
| `add_one.cuh` | `OPCODE_ADD_ONE` |
| `norm_mod_quant.cuh` | `OPCODE_NORM_MOD_QUANT` |
| `gemm.cuh` | `OPCODE_GEMM`, `OPCODE_GEMM_QKV`, `OPCODE_GEMM_OUT`, `OPCODE_GEMM_FC1`, `OPCODE_GEMM_FC2` |
| `vsa_pool.cuh` | `OPCODE_VSA_POOL` |
| `attn_quant.cuh` | `OPCODE_ATTN_QUANT` |
| `vsa_select.cuh` | `OPCODE_VSA_SELECT` |
| `attn_sparse.cuh` | `OPCODE_ATTN_SPARSE` |
| `attn_gate.cuh` | `OPCODE_ATTN_GATE` |
| `dec_rowquant.cuh` | `OPCODE_DEC_ROWQUANT` |
| `dec_gemm.cuh` | `OPCODE_DEC_GEMM` |
| `dec_attn.cuh` | `OPCODE_DEC_ATTN` |
| `dit_head.cuh` | `OPCODE_DIT_HEAD` |
| `dec_input.cuh` | `OPCODE_DEC_INPUT` |
| `dit_step.cuh` | `OPCODE_DIT_STEP` |

# Glossary


# References

* [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [FastH3](https://huggingface.co/collections/FastVideo/fastvideo-fasth3) for the model weights
* [FastVideo](https://github.com/hao-ai-lab/FastVideo) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) for the baseline
* [LynnReal lightweight VAE](https://github.com/LynnReal-AI/LynnReal-Omni) and [Kijai's INT8 weights](https://huggingface.co/Kijai/MiniMax-H3-experimental) for the video decoder