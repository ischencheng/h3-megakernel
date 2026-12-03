# profiles

`fastvideo_dit_block0.ncu-rep.zip`: Nsight Compute report (`--set full`) of FastVideo's DiT block 0 at 1344x768 on
an RTX PRO 6000 Blackwell, 106 kernels. Unzip and open in Nsight Compute, or export with
`ncu --import fastvideo_dit_block0.ncu-rep --page raw --csv`.

Recorded with `baseline/fastvideo_modal.py`'s `go` (`ncu="--set full ..."`, args `--profile-block`)
(`H3MK_PROFILE_BLOCK=1` brackets the block with `cudaProfilerStart` / `cudaProfilerStop`).
