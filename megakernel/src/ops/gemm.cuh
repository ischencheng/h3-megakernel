/*
NVFP4 GEMM: one 128x128 tile of C = A @ B.T, A = packed/scales, B = w_packed/w_scales
*/

#pragma once
#include "../h3.cuh"

struct GemmOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_GEMM;
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1; // last logical page is for storer
    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            constexpr int FIRST_OF_LAST = NUM_CHUNKS - INPUT_PAGES; // first of the last 4 K-steps
            if (query == INPUT_PAGES) return INPUT_PAGES; // staging page is released last
            return (FIRST_OF_LAST + query) % INPUT_PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < INPUT_PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // tile is ready, full of data for gemm
                kittens::init_semaphore(s.semaphores()[INPUT_PAGES + i], config::NUM_CONSUMER_WARPS); // tile released computation complete in consumer
            }
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES], config::NUM_CONSUMER_WARPS); // out_full: a 64-row half is staged
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES + 1], 1); // out_empty: storer done reading
            return 2 * INPUT_PAGES + 2;
        }
    };
};
