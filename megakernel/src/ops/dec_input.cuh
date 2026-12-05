// video decoder input for 128 rows: the last step's x0 from the dit's velocity, denormalize, post_quant_conv, proj_in;
// din_vidx and din_lidx say which head_v and latent element each channel reads (pipeline.py), < 0: register row
#pragma once
#include "../h3.cuh"

struct DecInputOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DEC_INPUT;
    static constexpr int ROWS = 128, C = H3_LATENT_CHANNELS, PATCH = H3_PATCH_DIM;
    static constexpr int THREADS = config::NUM_CONSUMER_WARPS * kittens::WARP_THREADS;

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return query < config::NUM_PAGES - 2 ? query + 2 : query - (config::NUM_PAGES - 2); // pages 0, 1 hold z, y until the end
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) { return 0; }
    };

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {}
    };

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            consumers_wait_for_producers(g, s);
            const int zpid = s.pid(0), ypid = s.pid(1);
            s.wait_page_ready(zpid);
            s.wait_page_ready(ypid);
            float *z = reinterpret_cast<float *>(s.pages[zpid].data); // [128][24], 12 KB of the 16 KB page
            float *y = reinterpret_cast<float *>(s.pages[ypid].data); // [128][24]
            static_assert(ROWS * C * sizeof(float) <= config::PAGE_SIZE);
            const int tid = threadIdx.x % THREADS; // consumer warps come first
            const int row0 = s.instruction()[1], R = g.dec_x.rows();
            const int nrows = min(ROWS, R - row0);
            const float step = g.din_params.raw_ptr[0]; // x0 = x + step * v
            const float *mean = g.din_params.raw_ptr + 1, *std = mean + C;
            const int *vidx = g.din_vidx.raw_ptr, *lidx = g.din_lidx.raw_ptr;

            for (int e = tid; e < nrows * C; e += THREADS) { // Euler step and denormalize, per (row, channel)
                const int r = e / C, c = e % C;
                const long long at = (long long)(row0 + r) * C + c;
                const int vi = vidx[at];
                float v = 0.f;
                if (vi >= 0) {
                    const float x = __ldcg(g.din_latents.raw_ptr + lidx[at]);
                    const float vel = __ldcg(g.head_v.raw_ptr + vi);
                    v = __fadd_rn(__fmul_rn(__fadd_rn(x, __fmul_rn(step, vel)), std[c]), mean[c]); // as torch: each op rounded
                }
                z[e] = v;
            }
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);
            for (int e = tid; e < nrows * C; e += THREADS) { // post_quant_conv: [24 out][24 in | bias]
                const int r = e / C, c = e % C;
                const float *wc = g.din_conv.raw_ptr + c * (C + 1);
                float acc = 0.f;
                #pragma unroll
                for (int k = 0; k < C; ++k) acc = fmaf(wc[k], z[r * C + k], acc);
                y[e] = acc + wc[C];
            }
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);
            for (int col = tid; col < DEC_HIDDEN; col += THREADS) { // proj_in: [2048 out][24 in | bias], a column per thread
                float wp[C + 1];
                #pragma unroll
                for (int k = 0; k <= C; ++k) wp[k] = g.din_proj.raw_ptr[col * (C + 1) + k];
                for (int r = 0; r < nrows; ++r) {
                    const int kind = vidx[(long long)(row0 + r) * C];
                    float out;
                    if (kind < 0) out = g.din_reg.raw_ptr[(long long)(-1 - kind) * DEC_HIDDEN + col];
                    else {
                        float acc = 0.f;
                        #pragma unroll
                        for (int k = 0; k < C; ++k) acc = fmaf(wp[k], y[r * C + k], acc);
                        out = acc + wp[C];
                    }
                    g.dec_x.raw_ptr[(long long)(row0 + r) * DEC_HIDDEN + col] = out;
                }
            }
            __threadfence();
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // every warp done with pages 0 and 1
            s.warp_finish_page(zpid, 1);
            s.warp_finish_page(ypid, 1);
            consumers_signal_done(g, s);
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            for (int p = 2; p < config::NUM_PAGES; ++p) { // not used: hand them on
                const int pid = s.pid(p);
                s.wait_page_ready(pid);
                s.warp_finish_page(pid, config::NUM_CONSUMER_WARPS);
            }
        }
    };
};
