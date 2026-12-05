University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Final Project - Megakernel for Minimax H3

* Chen Cheng, Ryan Morris, Neel Shejwalkar
* Tested on: NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB

### Performance Results
![](img/cumulative_per_stage_ldmatrix.png)
![](img/bubbles_with_nvbit.png)
*Small variance between the two charts due to different testing runs*


### Correctness Comparison
https://github.com/user-attachments/assets/128ab2a3-eb40-4bc4-ab69-7a5b30be7b09



# Motivation
Fast inference on large AI models is difficult, and yet extremely valuable - massive economic and convenience benefits arise from running large AI models efficiently in datacenters or on personal computers. A vast depth of techniques exist to accelerate the speed of these models, many of them involving lower level GPU programming. AI models are defined by their architecture, a blueprint of neural network layers and processing steps to turn an input, like a prompt, into an output, like an answer. Calculating the output of these layers, concretely, boils down to executing a strict sequence of GPU-friendly operations, like matrix multiplication for example. It makes sense, then, that the faster you can run each individual operation, usually executed as a separate GPU kernel, the faster the inference of your overall AI model will be! A large amount of GPU engineering effort has historically been poured into speeding up these highly performant kernels.

Running the calculations for a capable AI model can easily result in several thousand to millions of kernel launches depending on various factors, even for optimized libraries. Recently, emerging research has looked into reducing the time spent *between* operations. The pinnacle of this idea is the **megakernel**, a technique pioneered by Stanford lab [Hazy Research](https://hazyresearch.stanford.edu/) where the entire sequence of operations within an AI model's architecture is explicitly written into a single kernel. Megakernels expose far more opportunities for fine-grained scheduling and synchronization between operations across the SMs and warps of a GPU, eliminating pockets of idle time called bubbles.

![alt text](image.png)
Diagram from CMU 15-779 slides, Lecture 7 

Hazy Research did a promising initial proof-of-concept on Llama-3.2-1b, a relatively small large language model, using their own custom megakernel compiler and runtime framework. Our goal was to extend their work to a generative video model instead of an LLM, specifically Minimax H3. The operations that make up the architecture of video models have significantly different properties than those of language models, and so we were interested to what extent this idea remains successful under this new type of workload.

# Background
Below, we'll explain the background of several important concepts to set up our project.

## Minimax H3
The particular model we are building our megakernel for is [Minimax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), a video generation model developed by AI lab MiniMax. 

## Hazy Megakernel Framework

# Code

The megakernel directory is an extension of Hazy Research megakernels [repository](https://github.com/HazyResearch/Megakernels/tree/main)
([blog post](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles))

Here is a brief guide for understanding the code, what comes from the Hazy runtime, and what ops we have implemented

- The `include/`directory includes the main Hazy runtime which is largely unchanged from their demo.
    - `include/megakernel.cuh` contains the only `__global__` kernel function - this is the megakernel aspect! 
    - `include/noop.cuh` defines the class structure for an operation. Think of what would typically be its own kernel launch as an operation instead, which SMs execute in turn as part of the megakernel.
    - See repo root `README` for explanation of each role within an operation. There are 12 roles / warps defined in an operation
    - 

- `src/ops` contains a derived class for each operation which is required to serve the Minimax H3 model. They are scheduled in the order which they are required to execute a single block. 
    - `add_one.cuh`: This was a test to learn how to write an operation in this format. It uses the kittens (add repo here) 
    - `norm_mod_quant.cuh`
    - `gemm.cuh`
        - Contains multiple OPCODES: 
    - `vsa_pool`
    - `vsa_select`
    - `attn_quant`
    - 

## How to Run

Our project is setup to be run on modal GPUs, but other GPU providers could be used if you follow their framework.

To run, in a Python virtual environment with modal installed, run
```bash
modal run --detach baseline/fastvideo_modal.py::go
```
with the following flags

| Flag  | Default Value | Description |
|:-------------|:--------------:|--------------:|
| `--run-id`    | Required         | Assign an id for a run to indicate the directory to save results under           |
| `--script`    | Pending        | 250           |
| `--args`    | Complete       | 500           |
| `--args`    | Complete       | 500           |
| `--args`    | Complete       | 500           |

| Option | Type | Default | Description |
|---|---|---|---|
| `--shapes` | `WxH` list | `1344x768` | Size of video output (in pixels) |
| `--frames` | int | `124` | Frames per video, 17n + 5. 124 is 5 s at 24 fps. |
| `--reps` | int | `3` | Requests per size when `--arms` is not given. The first is a warmup. Ignored with `--arms`. |
| `--swap` | choice | `mlp` | Which part of FastVideo `--arms` replaces: `mlp`, `vae`, `dit` or `full`. See [Swaps and arms](#swaps-and-arms). |
| `--arms` | name list | none | One request per arm, after one warmup request that uses FastVideo. Without `--arms`, every request is plain FastVideo and `--swap` does nothing. |
| `--profile-rep` | int | none | Records request number N (0 is the first) for a profiler. With `--arms`, any value records every request after the warmup. Also turns on FastVideo's NVTX ranges for stages, steps and blocks. |
| `--profile-block` | flag | off | `--swap dit` only. Records block 0 of the second denoising step for a profiler, and saves the megakernel's per-SM timings of the same block to `megakernel_block0.pt`. |
| `--empty-cache` | flag | off | Frees PyTorch's cached memory before each request, so each request's peak memory is its own. |
| `--no-checks` | flag | off | `--swap vae` and `full`: skips the video decoder's checks against FP32. Saves memory and time. |
| `--check-calls` | int | `3` | `--swap mlp`: MLP calls per arm checked against FP32. |


# Results

### Before
![](img/cumulative_per_stage.png)

### After
![](img/cumulative_per_stage_ldmatrix.png)


# Glossary
