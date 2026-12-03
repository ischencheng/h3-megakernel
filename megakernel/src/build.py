# builds h3.cu, the h3 megakernel, as a torch extension

import os
from pathlib import Path

from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
CUTLASS = os.environ.get("H3MK_CUTLASS", "/FastVideo/fastvideo-kernel/include/cutlass")  # CUTLASS v4.3.0


def build(verbose=True):
    return load(
        name="h3_mk",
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
            *os.environ.get("H3MK_NVCC_FLAGS", "").split(),  # e.g. -Xptxas=-v, -DMK_NO_SETMAXNREG
        ],
        extra_cflags=["-std=c++20"],
        extra_ldflags=["-lcuda"],
        verbose=verbose,
    )
