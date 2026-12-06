# builds h3.cu, the h3 megakernel, as a torch extension

import os
from pathlib import Path

from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
CUTLASS = os.environ.get("H3MK_CUTLASS", "/FastVideo/fastvideo-kernel/include/cutlass")  # CUTLASS v4.3.0


def build(verbose=True):
    width = os.environ.get("H3MK_TIMING_STORE_WIDTH", "48")  # timing slots stored per instruction (config.cuh)
    return load(
        name="h3_mk" if width == "48" else f"h3_mk_t{width}",
        sources=[str(SRC / "h3.cu")],
        extra_include_paths=[str(SRC), str(ROOT / "megakernel" / "include"), str(ROOT / "ThunderKittens" / "include"),
                             f"{CUTLASS}/include"],
        extra_cuda_cflags=[
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-DKITTENS_HOPPER",  # TMA + mbarrier ops; sm_120 has no tcgen05, so no KITTENS_BLACKWELL
            "-gencode=arch=compute_120a,code=sm_120a",
            "--expt-extended-lambda",
            "--expt-relaxed-constexpr",
            "-Xcompiler=-fno-strict-aliasing",
            "-Xcompiler=-Wno-psabi",
            f"-DH3MK_TIMING_STORE_WIDTH={width}",
            *os.environ.get("H3MK_NVCC_FLAGS", "").split(),  # e.g. -Xptxas=-v, -DMK_NO_SETMAXNREG
        ],
        extra_cflags=["-std=c++20"],
        extra_ldflags=["-lcuda"],
        verbose=verbose,
    )
