#!/usr/bin/env bash
# one-time setup to create submodules, install modal, and set env variables
set -euo pipefail
cd "$(dirname "$0")"

git submodule update --init FastVideo ThunderKittens
# fastvideo-kernel's build needs its CUTLASS and ThunderKittens sources
git -C FastVideo submodule update --init --recursive fastvideo-kernel/include/cutlass fastvideo-kernel/include/tk
pip install modal
modal token info >/dev/null 2>&1 || modal setup
export H3MK_FV_SRC="$PWD/FastVideo"  # the FastVideo checkout baked into the Modal image
modal run baseline/fastvideo_modal.py::download
