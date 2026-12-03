# cta_time.so check: a few torch kernels between cudaProfilerStart and Stop, then the recorded kernels
import glob
import os

import torch

a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
b = a @ a  # cublas
c = torch.softmax(b.float(), -1)  # many small ctas
d = c.sum(0)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
for path in glob.glob(os.path.join(os.environ.get("CTA_TIME_DIR", "."), "cta_times.*.txt")):
    lines = open(path).read().splitlines()
    print(path, len(lines), "lines")
    for line in [l for l in lines if l.startswith("K")]:
        print(line[:160])
    print("\n".join(lines[1:6]))
