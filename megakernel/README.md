# Megakernel Code Directory


The megakernel directory is an extension of Hazy Research megakernels [repository](https://github.com/HazyResearch/Megakernels/tree/main)
([blog post](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles))

Here is a brief guide for understanding the code, what comes from the Hazy runtime, and what ops we have implemented

- The `include/` directory is the Hazy runtime (MIT, `include/LICENSE`). Every file copied from Hazy starts with a comment that says so and lists our changes. We changed `config.cuh`, `megakernel.cuh`, `util.cuh`, `controller/controller.cuh` and `controller/timings_store.cuh`, and added `tma.cuh`; the rest is unchanged.
- From Hazy's Python code, `src/scheduler.py` keeps its DAG and SM assignment functions, and `src/instructions.py` its `BaseGlobals`, `Instruction` and `NoOp` base classes. The header of each file lists which parts are Hazy's.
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