import modal
from datetime import datetime
from pathlib import Path


# Modal location from .add_local_dir
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root/h3mk")
FV_COMMIT = "ce970eb71"  # FastVideo version the README pins

# FastVideo + FlashInfer install copied from baseline/fastvideo_modal.py; fastvideo-kernel's build.sh
# installs attn_qat_infer (SageAttention3 FP4) for 12.0a, the reference here
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-cudnn-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .env({"UV_SYSTEM_PYTHON": "1", "UV_TORCH_BACKEND": "cu130", "CUDA_HOME": "/usr/local/cuda",
          "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"})
    .run_commands(  # cloned in the image (cached by Modal), so nothing is uploaded per run
        f"git clone https://github.com/hao-ai-lab/FastVideo.git /FastVideo && cd /FastVideo && git checkout {FV_COMMIT}"
        " && git submodule update --init fastvideo-kernel/include/cutlass fastvideo-kernel/include/tk",
        "cd /FastVideo && uv pip install -e .",
        "cd /FastVideo/fastvideo-kernel && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=12.0a CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS= "
        "./build.sh --wheel-dir /opt/fastvideo-kernel-wheel",
    )
    # flashinfer needs nvidia-ml-py, and pynvml shadows it
    .run_commands("uv pip uninstall pynvml || true", "uv pip install --reinstall nvidia-ml-py")
    .run_commands("uv pip install ninja")  # torch.utils.cpp_extension.load
    .add_local_dir(ROOT / "megakernel", "/root/h3mk/megakernel", ignore=["**/__pycache__/**", "results/**"])
    .add_local_dir(ROOT / "ThunderKittens" / "include", "/root/h3mk/ThunderKittens/include")
)
app = modal.App("attn_sparse_test")

TEST = "/root/h3mk/megakernel/src/tests/attn_sparse.py"

# build only, no GPU: norm1 imports fastvideo and flashinfer at the top, which need a GPU, so stub them
COMPILE = """
import sys, types
for name in ("fastvideo.models.dits.minimax_h3_fusions", "flashinfer"):
    mod = types.ModuleType(name); mod.fused_rmsnorm_modulate = mod.fp4_quantize = None; sys.modules[name] = mod
sys.path.insert(0, "/root/h3mk/megakernel/src/tests")
import norm1; norm1.build()
"""


@app.function(image=image, cpu=8, memory=16384, timeout=1200)
def compile_check():
    import os, subprocess, sys
    os.makedirs("/tmp/keep", exist_ok=True)
    env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "12.0a", "H3MK_NVCC_FLAGS": "-Xptxas=-v -lineinfo -keep -keep-dir=/tmp/keep"}
    r = subprocess.run([sys.executable, "-c", COMPILE], capture_output=True, text=True, env=env)
    # any CALL in the SASS (printf, assert, slow-path division, ...) makes ptxas ignore setmaxnreg
    calls = subprocess.run(r"cuobjdump -sass /tmp/keep/*.cubin | grep -n -B4 -A1 'CALL' | head -200", shell=True,
                           capture_output=True, text=True).stdout
    keep = {f: Path("/tmp/keep", f).read_bytes() for f in os.listdir("/tmp/keep") if f.endswith((".ptx", ".cubin"))}
    return r.stdout + r.stderr + "\n==== CALL in SASS ====\n" + calls, r.returncode, keep


@app.function(image=image, gpu="RTX-PRO-6000", timeout=1800)
def test(ncu: bool = False, args: str = ""):
    import os, subprocess, sys
    env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "12.0a"}
    cmd = [sys.executable, TEST, *args.split()]
    if ncu:  # profile the first megakernel launch (kernel "mk") at one size
        cmd = ["ncu", "--set", "full", "--clock-control", "none", "-k", "regex:^mk", "-c", "1", "-f", "-o",
               "/tmp/attn_sparse", sys.executable, TEST, *(args.split() or ["37710", "0.875"])]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(r.stdout)
    print(r.stderr, file=sys.stderr)
    report = Path("/tmp/attn_sparse.ncu-rep").read_bytes() if os.path.exists("/tmp/attn_sparse.ncu-rep") else None
    return r.stdout + r.stderr, r.returncode, report


@app.local_entrypoint()
def main(ncu: bool = False, compile_only: bool = False, args: str = ""):
    results = ROOT / "megakernel" / "results"
    results.mkdir(exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    if compile_only:
        output, code, keep = compile_check.remote()
        out_file = results / f"attn_sparse_compile_{stamp}.txt"
        out_file.write_text(output)
        for name, data in keep.items():
            (results / f"attn_sparse_compile_{stamp}_{name}").write_bytes(data)
        print(f"attn_sparse compile {'ok' if code == 0 else 'FAILED'}, output in {out_file}")
        return
    output, code, report = test.remote(ncu, args)
    out_file = results / f"attn_sparse_{stamp}.txt"
    out_file.write_text(output)
    if report:
        out_file.with_suffix(".ncu-rep").write_bytes(report)  # open with Nsight Compute (ncu-ui)
    print(f"opcode 8 ATTN_SPARSE test {'complete' if code == 0 else 'FAILED'}, output in {out_file}")
