// cross-sm dependencies: an instruction waits for a counter to reach a count, and adds one to its own counters when done

#pragma once
#include "h3.cuh"

// one thread spins until the counter reaches the count, then later tma loads see the producers' writes
template <typename globals>
__device__ inline void dep_wait(const globals &g, const int *ins) {
    if (ins[DEP_COUNT] == 0) return;
    const int *counter = g.counters.raw_ptr + ins[DEP_WAIT];
    int seen;
    while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(seen) : "l"(counter) : "memory");
        if (seen >= ins[DEP_COUNT]) break;
        __nanosleep(config::GMEM_SPIN_LOOP_SLEEP_NANOS);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

// every consumer thread calls this after its last global write
template <typename globals>
__device__ inline void dep_signal(const globals &g, const int *ins) {
    __threadfence();
    kittens::group<config::NUM_CONSUMER_WARPS>::sync(2);
    if (threadIdx.x != 0) return;
    #pragma unroll
    for (int i = 0; i < DEP_SIGNALS; ++i) {
        const int c = ins[DEP_SIGNAL + i];
        if (c) asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(g.counters.raw_ptr + c - 1), "r"(1) : "memory");
    }
}
