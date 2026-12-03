# Megakernel Code Directory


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