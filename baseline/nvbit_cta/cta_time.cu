// NVBit tool: which SM ran each CTA, and when, for every kernel launched between cuProfilerStart and cuProfilerStop.
// Writes $CTA_TIME_DIR/cta_times.<pid>.txt, per kernel:
//   K <index> <ctas> <block threads> <first start ns> <name>
//   S <sm> <start ns> <end ns>   (one line per busy span of that SM, CTAs closer than MERGE_NS apart merged; times
//                                  relative to the kernel's first CTA start)
// Each launch is synchronized, so kernels run alone and the absolute times between kernels mean nothing.
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "nvbit.h"
#include "nvbit_tool.h"
#include "utils/utils.h"

static const uint64_t CAP = 8u << 20;   // CTAs per launch we can record
static const uint64_t MERGE_NS = 200;   // gap below which two CTAs on one SM count as back to back
static uint64_t *d_start, *d_end;
static unsigned int *d_sm;
static std::vector<uint64_t> h_start, h_end;
static std::vector<unsigned int> h_sm;
static bool active = false;
static int kernel_index = 0;
static FILE *out = nullptr;
static std::recursive_mutex mutex;
static std::unordered_set<CUfunction> instrumented;

void nvbit_at_init() {
    const char *dir = getenv("CTA_TIME_DIR");
    std::string path = std::string(dir ? dir : ".") + "/cta_times." + std::to_string(getpid()) + ".txt";
    out = fopen(path.c_str(), "w");
    fprintf(stderr, "cta_time: writing %s\n", path.c_str());
}

static void instrument(CUcontext ctx, CUfunction f) {
    if (!instrumented.insert(f).second) return;
    const std::vector<Instr *> &instrs = nvbit_get_instrs(ctx, f);
    if (instrs.empty()) return;
    nvbit_insert_call(instrs[0], "cta_enter", IPOINT_BEFORE);
    nvbit_add_call_arg_const_val64(instrs[0], (uint64_t)d_start);
    nvbit_add_call_arg_const_val64(instrs[0], (uint64_t)d_sm);
    nvbit_add_call_arg_const_val64(instrs[0], CAP);
    for (auto i : instrs) {
        if (std::string(i->getOpcodeShort()) != "EXIT") continue;
        nvbit_insert_call(i, "cta_exit", IPOINT_BEFORE);
        nvbit_add_call_arg_const_val64(i, (uint64_t)d_end);
        nvbit_add_call_arg_const_val64(i, CAP);
    }
}

static void write_kernel(CUcontext ctx, CUfunction f, uint64_t ctas, unsigned threads) {
    uint64_t n = std::min(ctas, CAP);
    cudaMemcpy(h_start.data(), d_start, n * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_end.data(), d_end, n * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sm.data(), d_sm, n * 4, cudaMemcpyDeviceToHost);
    uint64_t t0 = UINT64_MAX;
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> per_sm(256);
    for (uint64_t i = 0; i < n; i++) {
        if (h_start[i] == UINT64_MAX || h_end[i] == 0) continue;
        t0 = std::min(t0, h_start[i]);
        per_sm[h_sm[i] & 255].push_back({h_start[i], h_end[i]});
    }
    fprintf(out, "K %d %lu %u %lu %s\n", kernel_index, (unsigned long)ctas, threads, (unsigned long)t0,
            nvbit_get_func_name(ctx, f, true));
    for (int sm = 0; sm < 256; sm++) {
        auto &v = per_sm[sm];
        std::sort(v.begin(), v.end());
        for (size_t i = 0; i < v.size();) {
            uint64_t s = v[i].first, e = v[i].second;
            for (i++; i < v.size() && v[i].first <= e + MERGE_NS; i++) e = std::max(e, v[i].second);
            fprintf(out, "S %d %lu %lu\n", sm, (unsigned long)(s - t0), (unsigned long)(e - t0));
        }
    }
    fflush(out);  // the run may end with os._exit
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid, const char *name, void *params,
                         CUresult *pStatus) {
    if (cbid == API_CUDA_cuProfilerStart && is_exit) {
        active = true;
        fprintf(stderr, "cta_time: recording\n");
        return;
    }
    if (cbid == API_CUDA_cuProfilerStop && is_exit) {
        active = false;
        fprintf(stderr, "cta_time: stopped after %d kernels\n", kernel_index);
        return;
    }
    bool ex = cbid == API_CUDA_cuLaunchKernelEx || cbid == API_CUDA_cuLaunchKernelEx_ptsz;
    if (!(ex || cbid == API_CUDA_cuLaunchKernel || cbid == API_CUDA_cuLaunchKernel_ptsz ||
          cbid == API_CUDA_cuLaunchCooperativeKernel || cbid == API_CUDA_cuLaunchCooperativeKernel_ptsz))
        return;
    CUfunction f = ex ? ((cuLaunchKernelEx_params *)params)->f : ((cuLaunchKernel_params *)params)->f;
    uint64_t ctas;
    unsigned threads;
    if (ex) {
        const CUlaunchConfig *c = ((cuLaunchKernelEx_params *)params)->config;
        ctas = (uint64_t)c->gridDimX * c->gridDimY * c->gridDimZ;
        threads = c->blockDimX * c->blockDimY * c->blockDimZ;
    } else {
        cuLaunchKernel_params *p = (cuLaunchKernel_params *)params;
        ctas = (uint64_t)p->gridDimX * p->gridDimY * p->gridDimZ;
        threads = p->blockDimX * p->blockDimY * p->blockDimZ;
    }
    if (!is_exit) {
        mutex.lock();
        if (active) {
            if (!d_start) {
                cudaMalloc(&d_start, CAP * 8);
                cudaMalloc(&d_end, CAP * 8);
                cudaMalloc(&d_sm, CAP * 4);
                h_start.resize(CAP);
                h_end.resize(CAP);
                h_sm.resize(CAP);
            }
            instrument(ctx, f);
            uint64_t n = std::min(ctas, CAP);
            cudaMemset(d_start, 0xff, n * 8);
            cudaMemset(d_end, 0, n * 8);
            cudaDeviceSynchronize();
        }
        if (instrumented.count(f)) nvbit_enable_instrumented(ctx, f, active);
    } else {
        if (active) {
            cudaDeviceSynchronize();
            write_kernel(ctx, f, ctas, threads);
            kernel_index++;
        }
        mutex.unlock();
    }
}

void nvbit_at_term() {
    if (out) fclose(out);
}
