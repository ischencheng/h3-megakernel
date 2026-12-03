University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Final Project - Megakernel for Minimax H3

* Chen Cheng, Ryan Morris, Neel Shejwalkar
* Tested on: NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB

### Demo
--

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

# Results

# Glossary
