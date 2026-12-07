# Quickstart

Everything runs on [Modal](https://modal.com) (RTX PRO 6000). You need a Modal account and Python 3.12.
Modal typically gives $30 in free GPU credits per month. A run of our project will take 5 minutes or so of GPU time, which is charged at $3.39/hr on the RTX PRO 6000.

## Setup

This script creates a FastVideo submodule and downloads the weights into a cache on Modal so we only have to do that once.

```bash
git clone https://github.com/ischencheng/h3-megakernel.git && cd h3-megakernel
python3 -m venv .venv && source .venv/bin/activate
./setup.sh
export H3MK_FV_SRC=$PWD/FastVideo   
```
Note that `export H3MK_FV_SRC=$PWD/FastVideo` is required before every `modal run`

## Generate A Video With Our H3 Megakernel

First, change the prompt to your desired prompt by editing `PROMPT` in this repo's `baseline/fastvideo_capacity.py` [(here)](baseline/fastvideo_capacity.py). We recommend keeping prompts short and being specific, but the largest prompt size supported on ours and our benchmark FastVideo is roughly 1,000 tokens.

Next, run the following to generate a 1344x768 5 second (124 frames) video. `--swap final` hooks into FastVideo to replace the entire diffusion transformer's 8 denoising steps and the video decoder (which are 98% of the total runtime) with our megakernel. `--arms final final` indicates to run two requests on our megakernel (`final`), the second one for timing.

```bash
export H3MK_FV_SRC=$PWD/FastVideo
modal run baseline/fastvideo_modal.py::go --run-id my-video \
  --args "--shapes 1344x768 --frames 124 --swap final --arms final final --no-checks"
modal volume get h3-megakernel-cache runs/my-video .
```

Available options:
- `--shapes`: We currently support `832x480` or `1344x768` as the tested options
- `--frames`: 124 (5 s) to 362 (15 s) work on `832x480`; `1344x768` fits 124 frames only
- To run plain FastVideo for comparison, follow their instructions or run our harness with the following flags `--swap full --arms fastvideo --no-checks`. This makes no swap and runs the same kernels and FastVideo.

## Profile One Diffusion Transformer Block (bubble chart)

Run our profiler with `--profile-block` and use nsys for FastVideo.

```bash
export H3MK_FV_SRC=$PWD/FastVideo
A="--shapes 1344x768 --frames 124 --swap dit --arms fastvideo megakernel --profile-block --no-checks"
modal run baseline/fastvideo_modal.py::go --run-id b0-nsys --nsys --args "$A"
modal run baseline/fastvideo_modal.py::go --run-id b0-ncu --args "$A" \
  --ncu="--metrics sm__cycles_elapsed.avg,sm__cycles_active.avg,sm__cycles_active.min,sm__cycles_active.max"
modal run baseline/fastvideo_modal.py::go --run-id b0-nvbit --nvbit --args "$A"
```

Plotting needs `numpy`, `torch` and `matplotlib`.

Each run writes `megakernel_block0.pt`, which stores per-SM timings. Then do the below to download the pt file to a specific folder and run the plotting script

```bash
mkdir -p bubbles
for r in nsys ncu nvbit; do modal volume get h3-megakernel-cache runs/b0-$r bubbles; done
mv bubbles/b0-nsys bubbles/bubbles-nsys-1222
mv bubbles/b0-ncu bubbles/bubbles-ncu-1222
mv bubbles/b0-nvbit bubbles/bubbles-nvbit
python megakernel/src/tests/bubbles_plot.py bubbles bubbles
```

This writes `bubbles/bubbles.png`. 
