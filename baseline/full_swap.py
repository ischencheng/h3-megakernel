# the DiT (dit_swap.py) and the video decoder (vae_swap.py) in the megakernel together, or one at a time
import dit_swap
import vae_swap

ARMS = {"fastvideo": ("fastvideo", "fastvideo"), "dit": ("megakernel", "fastvideo"),
        "decoder": ("fastvideo", "megakernel"), "megakernel": ("megakernel", "megakernel"),
        "fused_decoder": ("fastvideo", "fused"), "best": ("megakernel", "fused")}  # fused = stages/video_decoder kernels


class FullSwap:

    def __init__(self):
        self.dit, self.vae = dit_swap.DitSwap(), vae_swap.VaeSwap()
        self.set_arm("fastvideo")

    def set_arm(self, arm):
        assert arm in ARMS, arm
        self.arm = arm
        self.dit.set_arm(ARMS[arm][0])
        self.vae.set_arm(ARMS[arm][1])

    def report(self):
        dit, vae = self.dit.report(), self.vae.report()
        return {**vae, **dit, "arm": self.arm, "check_s": dit["check_s"] + vae["check_s"], "vae_checks": vae["checks"],
                "dit_ms_total": sum(dit["dit_blocks_ms"])}
