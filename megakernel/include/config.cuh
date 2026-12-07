// From Hazy Research's Megakernels (include/config.cuh, MIT, see LICENSE); we changed the instruction width, warp
// counts, register split, shared memory and page count for the RTX PRO 6000, turned timing records on, made
// GMEM_SPIN_LOOP_SLEEP_NANOS an int, and added TIMING_STORE_WIDTH for the stored timings.
#pragma once

#include "kittens.cuh"

namespace megakernel {

struct default_config {
    // Instruction pipeline
    static constexpr int INSTRUCTION_PIPELINE_STAGES = 2;

    // num bits required to represent num pipeline stages
    static constexpr int INSTRUCTION_PIPELINE_STAGES_BITS = 1;

    static constexpr int INSTRUCTION_WIDTH = 16; // 64 bytes per instruction.
    using instruction_t = int[INSTRUCTION_WIDTH];

    // Timing info
    static constexpr int TIMING_WIDTH = 128;
#ifndef H3MK_TIMING_STORE_WIDTH
#define H3MK_TIMING_STORE_WIDTH 48
#endif
    // slots that reach g.timings: 48 has what the bubble charts read (11-26 consumer warps, 45 inputs ready); 16 (build.py,
    // H3MK_TIMING_STORE_WIDTH) keeps consumer warps 0 and 1 only, for a whole long launch's timeline
    static constexpr int TIMING_STORE_WIDTH = H3MK_TIMING_STORE_WIDTH;
    using timing_t = int[TIMING_WIDTH];

    // How many semaphores are available for dynamic use?
    static constexpr int DYNAMIC_SEMAPHORES = 32;

    // Registers: the launch bounds split 64K registers evenly over the block's threads (168 each for 12 warps). With
    // SETMAXNREG the 4 producer warps (load, store, launch, control) give registers to the 8 consumer warps (224 each);
    // without it there is no launcher warp (sm_120 has no tcgen05, so it has nothing to launch) and 11 warps get 184.
    // ptxas ignores setmaxnreg if the kernel makes an extern call (C7506), see tma.cuh
#ifdef MK_NO_SETMAXNREG
    static constexpr bool SETMAXNREG = false;
#else
    static constexpr bool SETMAXNREG = true;
#endif
    static constexpr int NUM_CONSUMER_WARPS = 8;
    static constexpr int NUM_WARPS = (SETMAXNREG ? 4 : 3) + NUM_CONSUMER_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * ::kittens::WARP_THREADS;
    static constexpr int NUM_BLOCKS = 1;
    static constexpr int CLUSTER_BLOCKS = 1;
    static constexpr int MAX_SHARED_MEMORY = 100000; // RTX PRO 6000

    // Shared memory declared statically
    static constexpr int SCRATCH_BYTES = 4096;
    static constexpr int STATIC_SHARED_MEMORY =
        512 + INSTRUCTION_PIPELINE_STAGES *
                  (SCRATCH_BYTES + (INSTRUCTION_WIDTH + TIMING_WIDTH) * 4 +
                   DYNAMIC_SEMAPHORES * 8);
    static constexpr int DYNAMIC_SHARED_MEMORY =
        MAX_SHARED_MEMORY - STATIC_SHARED_MEMORY;

    // Shared memory declared dynamically
    static constexpr int PAGE_SIZE = 16384; // 16 KiB
    static constexpr int NUM_PAGES = DYNAMIC_SHARED_MEMORY / PAGE_SIZE;
    static_assert(NUM_PAGES == 5, "NUM_PAGES should be 5");

    static constexpr bool TIMING_RECORD_ENABLED = true;

    static constexpr int GMEM_SPIN_LOOP_SLEEP_NANOS = 20;

    static constexpr int CONSUMER_REGISTERS = 224; // 8 x 224 + 4 x 56 = 12 x 168, the launch-bounds share
    static constexpr int NON_CONSUMER_REGISTERS = 56;
};
template <typename config>
using instruction_layout = kittens::gl<int, 1, -1, -1, config::INSTRUCTION_WIDTH>;
template <typename config>
using timing_layout = kittens::gl<int, 1, -1, -1, config::TIMING_STORE_WIDTH>;

template <typename config> void print_config() {
    std::cout << "---------------- CONFIG INFO ----------------" << std::endl;
    std::cout << "INSTRUCTION_PIPELINE_STAGES: "
              << config::INSTRUCTION_PIPELINE_STAGES << std::endl;
    std::cout << "INSTRUCTION_WIDTH: " << config::INSTRUCTION_WIDTH
              << std::endl;
    std::cout << "TIMING_WIDTH: " << config::TIMING_WIDTH << std::endl;
    std::cout << "NUM_CONSUMER_WARPS: " << config::NUM_CONSUMER_WARPS
              << std::endl;
    std::cout << "NUM_WARPS: " << config::NUM_WARPS << std::endl;
    std::cout << "NUM_THREADS: " << config::NUM_THREADS << std::endl;
    std::cout << "NUM_BLOCKS: " << config::NUM_BLOCKS << std::endl;
    std::cout << "CLUSTER_BLOCKS: " << config::CLUSTER_BLOCKS << std::endl;
    std::cout << "MAX_SHARED_MEMORY: " << config::MAX_SHARED_MEMORY
              << std::endl;
    std::cout << "STATIC_SHARED_MEMORY: " << config::STATIC_SHARED_MEMORY
              << std::endl;
    std::cout << "PAGE_SIZE: " << config::PAGE_SIZE << std::endl;
    std::cout << "NUM_PAGES: " << config::NUM_PAGES << std::endl;
    std::cout << "SCRATCH_BYTES: " << config::SCRATCH_BYTES << std::endl;
    std::cout << "DYNAMIC_SEMAPHORES: " << config::DYNAMIC_SEMAPHORES
              << std::endl;
    std::cout << "---------------------------------------------" << std::endl;
}

} // namespace megakernel