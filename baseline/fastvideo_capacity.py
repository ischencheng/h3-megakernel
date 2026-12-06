import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

OUT = Path(os.environ.get("OUT_DIR", "out"))
MODEL = "FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer"
REVISION = "9d0d0d3ae69365aded83fab5562f00f9f06c12aa"

PROMPT = "A red fox runs through fresh snow at dawn, with pawsteps, winter wind and distant birds."


class PeakMemory(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.lock = threading.Lock()

    def run(self):
        while True:
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()
            if used:
                with self.lock:
                    self.peak = max(self.peak, int(used[0]))
            time.sleep(0.5)

    # peak since the last call
    def take(self):
        with self.lock:
            peak, self.peak = self.peak, 0
        return peak


ENV = {
    "FASTVIDEO_H3_VSA_FP4": "1",            # sparse fp4 attention
    "FASTVIDEO_MINIMAX_H3_FUSIONS": "all",  # fused norm, modulate, rope and swiglu
    "FASTVIDEO_NVFP4_MM_BACKEND": "cutlass",
    "FASTVIDEO_H3_VAE_TILE_BATCH": "28",    # one decoder call per 1344x768 tile grid
    "FASTVIDEO_STAGE_LOGGING": "1",
}


def psnr(a, b):
    err = subprocess.run(["ffmpeg", "-i", a, "-i", b, "-lavfi", "psnr", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    found = re.findall(r"average:(\S+)", err)
    return found[-1] if found else None


def describe(folder, name, video_path):
    row = {}
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", video_path, "-frames:v", "1",
                    str(folder / f"{name}.png")])
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_name,width,height,nb_frames,sample_rate,channels", "-of", "json", video_path],
                           capture_output=True, text=True)
    row["streams"] = json.loads(probe.stdout or "{}").get("streams")
    return row


def main():
    parser = argparse.ArgumentParser(description="record the peak memory and time of fasth3 v2 on one gpu")
    parser.add_argument("--shapes", nargs="+", default=["1344x768"], help="one per process")
    parser.add_argument("--frames", type=int, default=124, help="17n+5; 124 is 5 s")
    parser.add_argument("--reps", type=int, default=3, help="the first run at each shape is a warmup")
    parser.add_argument("--profile-rep", type=int, default=None,
                        help="only this rep runs inside cudaProfilerStart/Stop, for nsys or ncu; "
                             "with --arms, every arm after the warmup does")
    parser.add_argument("--arms", nargs="+", default=None,
                        help="after one warmup, one request per arm of the --swap script: fastvideo, flashinfer_mlp, "
                             "mlp_one_launch (mlp_swap.py), fastvideo, fused, megakernel (vae_swap.py) "
                             "or fastvideo, megakernel (dit_swap.py)")
    parser.add_argument("--swap", choices=("mlp", "vae", "dit", "full", "one", "final"), default="mlp",
                        help="mlp: the DiT MLP half (mlp_swap.py), vae: the video decoder blocks (vae_swap.py), "
                             "dit: the 50 DiT blocks of a step in one megakernel launch (dit_swap.py), full: both "
                             "(full_swap.py), one: full_swap's arms and one_launch, the last step's DiT blocks and the "
                             "video decoder in one launch (one_launch.py), final: all 8 launches and video decoder")
    parser.add_argument("--check-calls", type=int, default=3, help="MLP calls checked against fp32 per arm")
    parser.add_argument("--empty-cache", action="store_true",
                        help="release PyTorch's cached memory before each request, so each peak is that request's own")
    parser.add_argument("--no-checks", action="store_true", help="skip vae_swap.py's checks against fp32")
    parser.add_argument("--profile-block", action="store_true",
                        help="dit_swap.py: block 0 of the second step inside cudaProfilerStart/Stop, and the megakernel's "
                             "per-SM timings of it")
    parser.add_argument("--timeline", action="store_true",
                        help="final_mk.py: record every instruction's timings in arm final's launch, to final_timeline.pt")
    parser.add_argument("--timing-width", type=int, default=48, choices=(16, 48),
                        help="timing slots the megakernel stores per instruction: 48 for the bubble charts, 16 for a "
                             "whole launch's timeline (--timeline) where 48 would not fit")
    parser.add_argument("--dit-mode", default="sim", choices=("sim", "rr", "serial"),
                        help="dit_swap.py: SM queues by simulated finish times (sim), round robin (rr), or round robin with each "
                             "op waiting for the whole op before it (serial)")
    parser.add_argument("--dec-waves", type=int, default=2,
                        help="final_mk.py: the video decoder runs on this many waves of tiles, reusing one wave's buffers")
    args = parser.parse_args()
    os.environ["H3MK_DEC_WAVES"] = str(args.dec_waves)
    os.environ["H3MK_TIMING_STORE_WIDTH"] = str(args.timing_width)
    os.environ["H3MK_DIT_MODE"] = args.dit_mode
    if args.swap == "final" and args.arms and "fastvideo" not in args.arms:
        os.environ["H3MK_FINAL_ONLY"] = "1"  # final_mk.py frees FastVideo's FC1 weights after the warmup
    if args.timeline:
        os.environ["H3MK_FINAL_TIMELINE"] = "1"
    if args.no_checks:
        os.environ["H3MK_VAE_CHECK"] = "0"
    if args.profile_block:
        os.environ["H3MK_PROFILE_BLOCK"] = "1"

    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(ENV)
    if args.profile_rep is not None:
        os.environ["FASTVIDEO_NVTX_PROFILE"] = "1"  # stage and block ranges
    peak = PeakMemory()
    peak.start()

    import torch
    from fastvideo import VideoGenerator
    from huggingface_hub import snapshot_download

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu, flush=True)
    summary = {"gpu": gpu, "model": MODEL, "revision": REVISION, "env": ENV, "runs": []}
    path = OUT / "summary.json"

    start = time.time()
    generator = VideoGenerator.from_config({
        "model_path": snapshot_download(MODEL, revision=REVISION, local_files_only=True),
        "engine": {
            "num_gpus": 1,
            "quantization": {"transformer_quant": "NVFP4", "layer_profile": "h3_dit_vsa"},
            "compile": {"enabled": False, "vae_enabled": True},
            # a megakernel needs every component on the gpu
            "offload": {"dit": False, "dit_layerwise": False, "text_encoder": False, "image_encoder": False, "vae": False},
        },
        "pipeline": {"experimental": {"attention_backend": "VIDEO_SPARSE_ATTN_H3", "VSA_sparsity": 0.8,
                                      "VSA_tile_size": 64}},
    })
    summary.update(startup_s=time.time() - start, loaded_peak_mib=peak.take())
    time.sleep(5)
    peak.take()
    time.sleep(5)
    summary["resident_mib"] = peak.take()
    print(f"loaded in {summary['startup_s']:.0f}s, peak {summary['loaded_peak_mib']} MiB, "
          f"resident {summary['resident_mib']} MiB", flush=True)
    path.write_text(json.dumps(summary, indent=1))

    swap = None
    if args.arms and args.swap == "vae":
        import vae_swap

        swap = vae_swap.VaeSwap()
    elif args.arms and args.swap == "full":
        import full_swap

        swap = full_swap.FullSwap()
    elif args.arms and args.swap == "one":
        import one_launch

        swap = one_launch.OneLaunch()
    elif args.arms and args.swap == "final":
        import final_mk

        swap = final_mk.FinalMk()
    elif args.arms and args.swap == "dit":
        import dit_swap

        swap = dit_swap.DitSwap()
    elif args.arms:
        import mlp_swap

        swap = mlp_swap.MlpSwap(args.check_calls)
    for shape in args.shapes:
        w, h = map(int, shape.split("x"))
        if args.arms:
            runs = [(f"{shape}-warmup", "fastvideo")] + [(f"{shape}-{arm}", arm) for arm in args.arms]
        else:
            runs = [(f"{shape}-r{rep}", None) for rep in range(args.reps)]
        videos = {}
        for rep, (name, arm) in enumerate(runs):
            if args.arms:
                profile = args.profile_rep is not None and rep > 0
                swap.set_arm(arm)
            else:
                profile = rep == args.profile_rep
            if args.empty_cache:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                time.sleep(1)  # one more nvidia-smi sample after the release
            peak.take()
            if profile and (not args.arms or rep == 1):
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            if arm:
                torch.cuda.nvtx.range_push(f"arm.{arm}")
            start = time.time()
            result = generator.generate({
                "prompt": PROMPT,
                "sampling": {"height": h, "width": w, "num_frames": args.frames, "num_inference_steps": 9,
                             "guidance_scale": 1.0, "seed": 1101, "fps": 24},
                "output": {"output_path": str(OUT), "output_video_name": name, "return_frames": False},
            })
            torch.cuda.synchronize()
            client_s = time.time() - start
            if arm:
                torch.cuda.nvtx.range_pop()
            if profile and (not args.arms or rep == len(runs) - 1):
                torch.cuda.cudart().cudaProfilerStop()
            row = {"shape": shape, "rep": rep, "client_s": client_s, "peak_mib": peak.take(),
                   "generation_s": result.generation_time, "reported_peak_mb": result.peak_memory_mb,
                   "video_path": result.video_path}
            stages = getattr(result.logging_info, "stages", None) or {}
            row["stages"] = {key: value.get("execution_time") for key, value in stages.items()}
            if result.video_path:
                row.update(describe(OUT, name, result.video_path))
            if arm:
                row.update(swap.report())
                row["client_s_without_checks"] = client_s - row["check_s"]
                videos[arm] = result.video_path
                if rep > 0 and "fastvideo" in videos and arm != "fastvideo" and result.video_path:
                    row["psnr_vs_fastvideo"] = psnr(videos["fastvideo"], result.video_path)
            summary["runs"].append(row)
            print(json.dumps(row), flush=True)
            path.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
