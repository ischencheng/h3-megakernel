// device side of cta_time.cu: each warp's first active lane stamps its CTA's start (first instruction) and end (EXIT)
#include <stdint.h>

#include "utils/utils.h"

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t cta_index() {
    int4 c = get_ctaid(), n = get_nctaid();
    return c.x + (uint64_t)n.x * (c.y + (uint64_t)n.y * c.z);
}

extern "C" __device__ __noinline__ void cta_enter(uint64_t starts, uint64_t sms, uint64_t cap) {
    if (get_laneid() != __ffs(__activemask()) - 1) return;
    uint64_t i = cta_index();
    if (i >= cap) return;
    atomicMin((unsigned long long *)starts + i, global_ns());
    ((unsigned int *)sms)[i] = get_smid();
}

extern "C" __device__ __noinline__ void cta_exit(uint64_t ends, uint64_t cap) {
    if (get_laneid() != __ffs(__activemask()) - 1) return;
    uint64_t i = cta_index();
    if (i >= cap) return;
    atomicMax((unsigned long long *)ends + i, global_ns());
}
