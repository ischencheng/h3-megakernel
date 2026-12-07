# test for the decoder's divisions (ops/dec_div.cuh) against __fdiv_rn, bit for bit: silu on all 2^32 floats, and
# the row quantize's int8 on every fp16 value over every positive fp16 scale

import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

SRC = Path(__file__).resolve().parents[1]

CUDA = r"""
#include "ops/dec_div.cuh"

// what the w1 epilogue computes for each fp32 input g, against silu_exact (any nan counts as the same)
__global__ void silu_scan(unsigned long long *out) {
    unsigned long long bad = 0, fast = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < (1ull << 32);
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float g = __uint_as_float((unsigned)i);
        const bool ok = silu_fast_ok(g);
        const float got = ok ? silu_fast(g) : silu_exact(g), want = silu_exact(g);
        bad += __float_as_uint(got) != __float_as_uint(want) && !(isnan(got) && isnan(want));
        fast += ok;
    }
    atomicAdd(out, bad);
    atomicAdd(out + 1, fast);
}

// block s16 - 1 takes the positive finite fp16 scale with bits s16, its threads every finite fp16 value
__global__ void quant_scan(unsigned long long *out) {
    const float s16 = __half2float(__ushort_as_half((unsigned short)(blockIdx.x + 1))), r = recip(s16);
    unsigned long long bad = 0, pairs = 0;
    for (unsigned v_bits = threadIdx.x; v_bits < 65536; v_bits += blockDim.x) {
        const float v = __half2float(__ushort_as_half((unsigned short)v_bits));
        if (isnan(v) || isinf(v)) continue;
        bad += quantize(v, s16, r) != quantize_exact(v, s16);
        ++pairs;
    }
    atomicAdd(out + 2, bad);
    atomicAdd(out + 3, pairs);
}

torch::Tensor run() {
    auto out = torch::zeros({4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
    auto *p = reinterpret_cast<unsigned long long *>(out.data_ptr<int64_t>());
    silu_scan<<<188 * 8, 256>>>(p);
    quant_scan<<<0x7bff, 256>>>(p);
    return out;
}
"""

if __name__ == "__main__":
    mod = load_inline("dec_div", cpp_sources="torch::Tensor run();", cuda_sources=CUDA, functions=["run"],
                      extra_include_paths=[str(SRC)], extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"])
    silu_bad, fast, quant_bad, pairs = mod.run().tolist()
    print(f"silu      inputs=2^32  fast_path={fast}  mismatches={silu_bad}  {'PASS' if silu_bad == 0 else 'FAIL'}")
    print(f"quantize  pairs={pairs}  int8_mismatches={quant_bad}  {'PASS' if quant_bad == 0 else 'FAIL'}")
    sys.exit(silu_bad != 0 or quant_bad != 0)
