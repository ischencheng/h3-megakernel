// video decoder rows: optional rmsnorm, hadamard rotation in groups of 256 and int8 quantize, as stages/video_decoder/kernels.cu

#pragma once
#include "../h3.cuh"
#include "dec_div.cuh"

struct DecRowquantOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DEC_ROWQUANT;
    static constexpr int THREADS = 128, CHUNK = 16; // one warpgroup per row, 16 consecutive elements per thread
    enum { X_NORM1, O, X_NORM2, H }; // sources: residual with norm1, attention output, residual with norm2, swiglu output

    // y = h4 x, h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
    __device__ static inline void h4(float &x0, float &x1, float &x2, float &x3) {
        float s = (x0 + x1) + (x2 + x3);
        float y0 = s - 2.f * x3, y1 = s - 2.f * x2, y2 = s - 2.f * x1, y3 = s - 2.f * x0;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }

    // the same transform across the 4 lanes that differ in bits shift and shift + 1, with 3 shuffles: lane a gets
    // (v[a] + v[a ^ 1]) + (v[a ^ 2] + v[a ^ 3]), which is (v0 + v1) + (v2 + v3) up to commuting each add, so it is
    // bit-exact with summing in lane order, and the far value v[3 - a] = v[a ^ 3]
    __device__ static inline float h4_lanes(float x, int lane, int shift) {
        const float pair = x + __shfl_xor_sync(0xffffffffu, x, 1 << shift);
        const float s = pair + __shfl_xor_sync(0xffffffffu, pair, 2 << shift);
        const float far = __shfl_xor_sync(0xffffffffu, x, 3 << shift);
        return s - 2.f * far;
    }

    __device__ static inline void load16(const float *p, float *v) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 f = reinterpret_cast<const float4 *>(p)[i];
            v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        }
    }
    __device__ static inline void load16(const __half *p, float *v) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 u = reinterpret_cast<const uint4 *>(p)[i];
            const __half2 *h = reinterpret_cast<const __half2 *>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h[j]);
                v[8 * i + 2 * j] = f.x; v[8 * i + 2 * j + 1] = f.y;
            }
        }
    }

    // sums or maxes of R rows over the warpgroup, each in kernels.cu's order
    template <bool MAX, int R>
    __device__ static inline void reduce(float (&x)[R], float *red, int wg, int warp, int lane) {
        #pragma unroll
        for (int i = 0; i < R; ++i)
            #pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
                x[i] = MAX ? fmaxf(x[i], y) : x[i] + y;
            }
        kittens::group<4>::sync(3 + wg);
        if (lane == 0)
            #pragma unroll
            for (int i = 0; i < R; ++i) red[4 * i + warp] = x[i];
        kittens::group<4>::sync(3 + wg);
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            float total = 0.f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) total = MAX ? fmaxf(total, red[4 * i + w]) : total + red[4 * i + w];
            x[i] = total;
        }
    }

    // R rows at once, so their loads and shuffles overlap; rows at or past live are skipped
    // rounds like fastvideo's eager path: fp16 norm, fp16 rotation, scale = fp16(amax / 127)
    template <typename T, int K, bool NORM, int R>
    __device__ static inline void rows(const T *src, const float *w, float eps, int8_t *q, float *scale, int live, float *red, int wg) {
        constexpr int STEPS = K / CHUNK / THREADS;
        const int t = threadIdx.x % THREADS, warp = t / 32, lane = t % 32;
        float v[R][STEPS][CHUNK];
        #pragma unroll
        for (int i = 0; i < R; ++i)
            #pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                if (i < live) load16(src + (size_t)i * K + (s * THREADS + t) * CHUNK, v[i][s]);
                else
                    #pragma unroll
                    for (int e = 0; e < CHUNK; ++e) v[i][s][e] = 0.f;
            }

        if constexpr (NORM) {
            float ss[R];
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                ss[i] = 0.f;
                #pragma unroll
                for (int s = 0; s < STEPS; ++s)
                    #pragma unroll
                    for (int e = 0; e < CHUNK; ++e) ss[i] += v[i][s][e] * v[i][s][e];
            }
            reduce<false, R>(ss, red, wg, warp, lane);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const float r = rsqrtf(ss[i] / K + eps);
                #pragma unroll
                for (int s = 0; s < STEPS; ++s) {
                    const float *ws = w + (s * THREADS + t) * CHUNK;
                    #pragma unroll
                    for (int e = 0; e < CHUNK; ++e) v[i][s][e] = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(v[i][s][e], r), ws[e])));
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < R; ++i)
                #pragma unroll
                for (int s = 0; s < STEPS; ++s)
                    #pragma unroll
                    for (int e = 0; e < CHUNK; ++e) v[i][s][e] = __half2float(__float2half_rn(v[i][s][e]));
        }

        float amax[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            amax[i] = 0.f;
            #pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                float *e = v[i][s];
                #pragma unroll
                for (int j = 0; j < 4; ++j) h4(e[j], e[4 + j], e[8 + j], e[12 + j]); // digit 1 (stride 4)
                #pragma unroll
                for (int j = 0; j < 4; ++j) h4(e[4 * j], e[4 * j + 1], e[4 * j + 2], e[4 * j + 3]); // digit 0 (stride 1)
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    float y = h4_lanes(e[j], lane, 0); // digit 2: lanes differing in bits 0-1
                    y = h4_lanes(y, lane, 2); // digit 3: lanes differing in bits 2-3
                    e[j] = __half2float(__float2half_rn(y * 0.0625f)); // the 1/16 normalization is exact
                    amax[i] = fmaxf(amax[i], fabsf(e[j]));
                }
            }
        }
        reduce<true, R>(amax, red + 4 * R, wg, warp, lane);
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            if (i >= live) continue;
            const float s16 = __half2float(__float2half_rn(amax[i] / 127.f)), rs = recip(s16);
            #pragma unroll
            for (int s = 0; s < STEPS; ++s) {
                alignas(16) int8_t out[CHUNK];
                #pragma unroll
                for (int e = 0; e < CHUNK; ++e) out[e] = quantize(v[i][s][e], s16, rs);
                *reinterpret_cast<int4 *>(q + (size_t)i * K + (s * THREADS + t) * CHUNK) = *reinterpret_cast<int4 *>(out);
            }
            if (t == 0) scale[i] = s16;
        }
    }

    // instruction: [opcode, first row, rows, source, block, eps bits]
    // the loader streams 16 KB units of rows through the pages (2 fp32 residual rows, 4 fp16 attention rows or
    // 1 fp16 swiglu row); warpgroup wg takes units wg, wg + 2, ...
    static constexpr int PAGES = config::NUM_PAGES, FULL = 0, EMPTY = PAGES;
    __device__ static inline int row_bytes(int src) { return src == H ? DEC_FFN * 2 : src == O ? DEC_HIDDEN * 2 : DEC_HIDDEN * 4; }
    __device__ static inline int unit_rows(int src) { return config::PAGE_SIZE / row_bytes(src); }
    template <typename globals>
    __device__ static inline int end_row(const globals &g, const int *ins) {
        const int src = ins[3];
        const int total = src == O ? g.dec_o.batch() * g.dec_o.depth() : src == H ? g.dec_h.rows() : g.dec_a.rows(); // the wave's rows
        return min(ins[1] + ins[2], total);
    }
    template <typename globals>
    __device__ static inline int units(const globals &g, const int *ins) {
        const int rows = end_row(g, ins) - ins[1], u = unit_rows(ins[3]);
        return rows > 0 ? (rows + u - 1) / u : 0;
    }

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return (units(g, instruction) + query) % PAGES; // pages in the order of their last unit
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[FULL + i], 1);
                kittens::init_semaphore(s.semaphores()[EMPTY + i], 4); // the warpgroup that read it
            }
            return 2 * PAGES;
        }
    };

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            const int *ins = s.instruction();
            wait_for_producers(g, s);
            const int src = ins[3], n = units(g, ins), end = end_row(g, ins), u_rows = unit_rows(src), bytes = row_bytes(src);
            const uint8_t *base = src == H ? reinterpret_cast<const uint8_t *>(g.dec_h.raw_ptr)
                                : src == O ? reinterpret_cast<const uint8_t *>(g.dec_o.raw_ptr)
                                           : reinterpret_cast<const uint8_t *>(g.dec_x.raw_ptr + (size_t)ins[6] * DEC_HIDDEN); // dec_x: the wave's rows from row ins[6]
            for (int u = n; u < PAGES; ++u) { // pages no unit uses
                const int pid = s.pid(u);
                s.wait_page_ready(pid);
                s.finish_page(pid, config::NUM_CONSUMER_WARPS);
            }
            for (int u = 0; u < n; ++u) {
                const int slot = u % PAGES, pid = s.pid(slot), row0 = ins[1] + u * u_rows;
                if (u < PAGES) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[EMPTY + slot], (u / PAGES - 1) & 1);
                const uint32_t size = min(u_rows, end - row0) * bytes;
                kittens::tma::expect_bytes(s.semaphores()[FULL + slot], size);
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[pid].data))), "l"(base + (size_t)row0 * bytes),
                                "r"(size), "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s.semaphores()[FULL + slot])))
                             : "memory");
            }
        }
    };

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            const int wg = kittens::warpid() / 4, src = ins[3], block = ins[4];
            const int n = units(g, ins), end = end_row(g, ins), u_rows = unit_rows(src);
            const float eps = __int_as_float(ins[5]);
            float *red = reinterpret_cast<float *>(s.scratch()) + 32 * wg; // 4 rows of sums, then of maxes
            int8_t *a = reinterpret_cast<int8_t *>(g.dec_a.raw_ptr), *a_ffn = reinterpret_cast<int8_t *>(g.dec_a_ffn.raw_ptr);
            for (int u = wg; u < n; u += 2) {
                const int slot = u % PAGES, pid = s.pid(slot), r = ins[1] + u * u_rows, live = end - r;
                // the other warpgroup read this slot's previous unit: wait for its release first, or a warpgroup two
                // fills ahead passes the full wait on the parity of a fill still in flight
                if (u >= PAGES) kittens::wait(s.semaphores()[EMPTY + slot], (u / PAGES - 1) & 1);
                kittens::wait(s.semaphores()[FULL + slot], (u / PAGES) & 1); // the loader waited for the producers
                const void *page = s.pages[pid].data;
                const size_t at = (size_t)r * DEC_HIDDEN;
                if (src == H)
                    rows<__half, DEC_FFN, false, 1>(reinterpret_cast<const __half *>(page), nullptr, 0.f,
                                                    a_ffn + (size_t)r * DEC_FFN, g.dec_s_ffn.raw_ptr + r, 1, red, wg);
                else if (src == O)
                    rows<__half, DEC_HIDDEN, false, 4>(reinterpret_cast<const __half *>(page), nullptr, 0.f,
                                                       a + at, g.dec_s.raw_ptr + r, live, red, wg);
                else
                    rows<float, DEC_HIDDEN, true, 2>(reinterpret_cast<const float *>(page), g.dec_norm.raw_ptr + (size_t)(2 * block + (src == X_NORM2)) * DEC_HIDDEN,
                                                     eps, a + at, g.dec_s.raw_ptr + r, live, red, wg);
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[EMPTY + slot]);
                if (u >= n - PAGES) s.warp_finish_page(pid, 2); // this warpgroup's 4 warps release it for all 8
            }
            __threadfence(); // every consumer thread's global writes come before the release
            consumers_signal_done(g, s);
        }
    };
};
