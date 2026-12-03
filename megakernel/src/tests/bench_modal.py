import modal
from datetime import datetime
from pathlib import Path

# runs several test scripts in one GPU container: --cmds "dit_block_chain.py 1344x768;dec_block.py"
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/root/h3mk")
FV_COMMIT = "ce970eb71"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-cudnn-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .env({"UV_SYSTEM_PYTHON": "1", "UV_TORCH_BACKEND": "cu130", "CUDA_HOME": "/usr/local/cuda",
          "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"})
    .run_commands(
        f"git clone https://github.com/hao-ai-lab/FastVideo.git /FastVideo && cd /FastVideo && git checkout {FV_COMMIT}"
        " && git submodule update --init fastvideo-kernel/include/cutlass fastvideo-kernel/include/tk",
        "cd /FastVideo && uv pip install -e .",
        "cd /FastVideo/fastvideo-kernel && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=12.0a CMAKE_BUILD_PARALLEL_LEVEL=4 CMAKE_ARGS= "
        "./build.sh --wheel-dir /opt/fastvideo-kernel-wheel",
    )
    .run_commands("uv pip uninstall pynvml || true", "uv pip install --reinstall nvidia-ml-py")
    .run_commands("uv pip install ninja")
    .add_local_dir(ROOT / "megakernel", "/root/h3mk/megakernel", ignore=["**/__pycache__/**", "results/**"])
    .add_local_dir(ROOT / "ThunderKittens" / "include", "/root/h3mk/ThunderKittens/include")
    .add_local_dir(ROOT / "stages" / "video_decoder", "/root/h3mk/stages/video_decoder", ignore=["**/__pycache__/**"])
)
app = modal.App("h3mk_bench")
TESTS = "/root/h3mk/megakernel/src/tests"


@app.function(image=image, gpu="RTX-PRO-6000", cpu=4, memory=65536, timeout=2400)
def bench(cmds: str, limit: int = 2100, ncu: str = ""):
    import os, subprocess, sys, threading, time
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TORCH_EXTENSIONS_DIR": "/tmp/torch_ext"}
    if ncu:  # source lines in the report
        env["H3MK_NVCC_FLAGS"] = "-lineinfo"
    out, code, t0 = [], 0, time.time()
    for cmd in [c.strip() for c in cmds.split(";") if c.strip()]:
        script, *args = cmd.split()
        banner = f"\n===== {cmd} =====\n"
        print(banner, end="", flush=True)
        out.append(banner)
        argv = [sys.executable, "-u", f"{TESTS}/{script}", *args]
        if ncu and script.startswith("ncu:"):  # "ncu:gemm_qkv.py 42752" profiles that command
            argv = ["ncu", "--clock-control", "none", "-f", "-o", "/tmp/prof", *ncu.split(), sys.executable, "-u",
                    f"{TESTS}/{script[4:]}", *args]
        p = subprocess.Popen(argv, cwd=TESTS, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        timer = threading.Timer(max(30, limit - (time.time() - t0)), p.kill)
        timer.start()
        for line in p.stdout:
            print(line, end="", flush=True)
            out.append(line)
        rc = p.wait()
        timer.cancel()
        code = code or rc
        out.append(f"[exit {rc}, {time.time() - t0:.0f} s]\n")
    report = open("/tmp/prof.ncu-rep", "rb").read() if os.path.exists("/tmp/prof.ncu-rep") else None
    return "".join(out), code, report


@app.function(image=image, cpu=8, memory=16384, timeout=1200)
def compile_check():
    import os, subprocess, sys
    env = {**os.environ, "TORCH_CUDA_ARCH_LIST": "12.0a", "TORCH_EXTENSIONS_DIR": "/tmp/torch_ext",
           "H3MK_NVCC_FLAGS": "-Xptxas=-v -lineinfo"}
    code = ["import sys", "sys.path.insert(0, '/root/h3mk/megakernel/src')", "from build import build",
            "try: build(verbose=True)", "except ImportError as e: print('BUILT, no gpu to load it on:', e)"]
    r = subprocess.run([sys.executable, "-c", chr(10).join(code)], capture_output=True, text=True, env=env)
    return r.stdout + r.stderr + spills(), r.returncode


def spills():
    # local memory loads / stores (register spills) per source line, from the -lineinfo build's SASS
    import collections, glob, os, re, subprocess
    so = sorted(glob.glob("/tmp/torch_ext/**/*.so", recursive=True), key=os.path.getmtime)
    if not so:
        return "\nno .so to disassemble\n"
    subprocess.run(["cuobjdump", "-xelf", "all", so[-1]], cwd="/tmp", capture_output=True)
    cubins = glob.glob("/tmp/*.cubin")
    if not cubins:
        return "\nno cubin\n"
    sass = subprocess.run(["nvdisasm", "-g", "-c", cubins[0]], capture_output=True, text=True).stdout
    where, count = "?", collections.Counter()
    for line in sass.splitlines():
        m = re.search(r'//## File "([^"]+)", line (\d+)', line)
        if m:
            where = f"{os.path.basename(m.group(1))}:{m.group(2)}"
        elif re.search(r"\b(STL|LDL)(\.\w+)*\b", line):
            count[(where, "STL" if "STL" in line else "LDL")] += 1
    rows = [f"  spill {op} x{n:<3} {w}" for (w, op), n in count.most_common(40)]
    return "\nspills by source line (spill = local memory):\n" + "\n".join(rows) + "\n"


@app.local_entrypoint()
def main(cmds: str = "", tag: str = "bench", ncu: str = "", compile_only: bool = False):
    if compile_only:
        output, code = compile_check.remote()
        keep = [l for l in output.splitlines() if "error" in l.lower() or "spill" in l.lower() or "registers" in l.lower()
                or "warning" in l.lower()]
        for line in keep[-60:]:
            print(line)
        print("COMPILE", "OK" if code == 0 else "FAILED")
        return
    output, code, report = bench.remote(cmds, ncu=ncu)
    results = ROOT / "megakernel" / "results"
    results.mkdir(exist_ok=True)
    out_file = results / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    out_file.write_text(output)
    if report:
        out_file.with_suffix(".ncu-rep").write_bytes(report)
    print(f"{'complete' if code == 0 else 'FAILED'}, output in {out_file}")
