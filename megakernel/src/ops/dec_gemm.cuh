// video decoder int8 gemm with vae_fused.cu's epilogues: qkv with qk norm and rope, gated residual, swiglu

#pragma once
#include "../h3.cuh"
#include "dec_div.cuh"

struct DecGemmOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DEC_GEMM;
    static constexpr int PAGES = config::NUM_PAGES; // every page holds one 32-byte k step of a and w
    static constexpr int TM = 256, TN = 128, KSTEP = 32; // a 256 x 128 output tile
    enum { QKV, OUT, W1, W2 }; // which linear of the block
    using a_t = kittens::st_fp8e4m3<TM, KSTEP>; // 256 rows of 32 int8, fp8 = byte carrier
    using w_t = kittens::st_fp8e4m3<TN, KSTEP>; // 128 weight rows

    // instruction: [opcode, linear, row tile, column tile, block, qk norm eps bits, q/k/v buffer, dec_x row of row 0]
    __device__ static inline int steps(const int *ins) { return (ins[1] == W2 ? DEC_FFN : DEC_HIDDEN) / KSTEP; }

    // first weight row of the linear: w holds qkv, out and w1 of each block, w_ffn holds w2
    __device__ static inline int linear_row(const int *ins) {
        const int kind = ins[1], block = ins[4];
        if (kind == W2) return block * DEC_HIDDEN;
        return block * DEC_W_ROWS + (kind == QKV ? 0 : kind == OUT ? 3 * DEC_HIDDEN : 4 * DEC_HIDDEN);
    }
    // scale and bias of column 0; w2's come after every block's w rows
    __device__ static inline int channel0(const int *ins) { return (ins[1] == W2 ? DEC_BLOCKS * DEC_W_ROWS : 0) + linear_row(ins); }

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return (steps(instruction) + query) % PAGES; // pages in the order of their last k step
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // full: a and w landed
                kittens::init_semaphore(s.semaphores()[PAGES + i], config::NUM_CONSUMER_WARPS); // empty: every warp read it
            }
            return 2 * PAGES;
        }
    };

    __device__ static inline void prefetch_l2(const void *p, uint32_t bytes) {
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
    }

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            const int *ins = s.instruction();
            wait_for_producers(g, s);
            const int n = steps(ins), m = ins[2], wtile = linear_row(ins) / TN + ins[3];
            // the epilogue's reads go to L2 while the k loop runs: the rope tables first, the residual rows over
            // the first half of the k steps, since they come from DRAM
            const int rows = g.dec_a.rows(), r0 = m * TM, live = min(TM, rows - r0);
            const bool resid = ins[1] == OUT || ins[1] == W2;
            const int per_step = (2 * live + n - 1) / n;
            const float *x = g.dec_x.raw_ptr + (size_t)(ins[7] + r0) * DEC_HIDDEN + ins[3] * TN;
            if (ins[1] == QKV && ins[3] * TN < 2 * DEC_HIDDEN) { // q and k
                const size_t at = (size_t)(ins[7] + r0) * DEC_ROTARY, bytes = (size_t)live * DEC_ROTARY * sizeof(float);
                prefetch_l2(g.dec_cos.raw_ptr + at, bytes);
                prefetch_l2(g.dec_sin.raw_ptr + at, bytes);
            }
            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                if (i < PAGES) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[PAGES + slot], (i / PAGES - 1) & 1);
                auto *a = reinterpret_cast<a_t *>(s.pages[pid].data);
                auto *w = reinterpret_cast<w_t *>(reinterpret_cast<char *>(s.pages[pid].data) + sizeof(a_t));
                kittens::tma::expect_bytes(s.semaphores()[slot], sizeof(a_t) + sizeof(w_t));
                if (ins[1] == W2) {
                    megakernel::tma::load_async(*a, g.dec_a_ffn, {0, 0, m, i}, s.semaphores()[slot]);
                    megakernel::tma::load_async(*w, g.dec_w_ffn, {0, 0, wtile, i}, s.semaphores()[slot]);
                } else {
                    megakernel::tma::load_async(*a, g.dec_a, {0, 0, m, i}, s.semaphores()[slot]);
                    megakernel::tma::load_async(*w, g.dec_w, {0, 0, wtile, i}, s.semaphores()[slot]);
                }
                if (resid)
                    for (int r = i * per_step; r < min(live, (i + 1) * per_step); ++r)
                        prefetch_l2(x + (size_t)r * DEC_HIDDEN, TN * sizeof(float));
            }
        }
    };

    template <typename T>
    __device__ static inline uint32_t smem(T &t, int row, int col) {
        return static_cast<uint32_t>(__cvta_generic_to_shared(t.idx(t.data, make_int2(row, col))));
    }
    __device__ static inline void ldmatrix4(uint32_t (&r)[4], uint32_t addr) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
    }
    __device__ static inline void mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                     "{%0, %1, %2, %3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    // mbarrier wait and arrive on a shared address held in a register
    __device__ static inline void wait_parity(uint32_t bar, int phase) {
        asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n"
                     :: "r"(bar), "r"(phase) : "memory");
    }
    __device__ static inline void arrive(uint32_t bar) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
    }

    // (acc * row scale) * channel scale + bias, rounded like fastvideo's eager dequant
    __device__ static inline float dq(int acc, float xs, float ws, float b) {
        return __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc), xs), ws), b);
    }

    // warp w holds rows 64 (w % 4) .. +63 and columns 64 (w / 4) .. +63, as 4 x 8 tiles of 16 x 8
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            consumers_wait_for_producers(g, s);
            const int warp = kittens::warpid(), lane = kittens::laneid(), wm = warp % 4, wn = warp / 4;
            const int n = steps(ins);
            // what the k loop reads, in registers: page and barrier addresses, and each lane's ldmatrix offsets
            int pid[PAGES];
            uint32_t page[PAGES];
            #pragma unroll
            for (int j = 0; j < PAGES; ++j) {
                pid[j] = s.pid(j);
                page[j] = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[pid[j]].data));
            }
            const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s.semaphores()[0])); // full j, then empty j
            auto &a0 = *reinterpret_cast<a_t *>(s.pages[pid[0]].data);
            auto &w0 = *reinterpret_cast<w_t *>(reinterpret_cast<char *>(s.pages[pid[0]].data) + sizeof(a_t));
            uint32_t aoff[4], woff[4]; // matrices: rows 0-7 / 8-15, bytes 0-15 / 16-31; two 8-column tiles per ldmatrix
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                aoff[k] = smem(a0, 64 * wm + 16 * k + (lane / 8 % 2) * 8 + lane % 8, (lane / 16) * 16) - page[0];
                woff[k] = smem(w0, 64 * wn + 16 * k + (lane / 16) * 8 + lane % 8, (lane / 8 % 2) * 16) - page[0];
            }
            int acc[4][8][4] = {};
            for (int i0 = 0; i0 < n; i0 += PAGES) {
                const int phase = (i0 / PAGES) & 1;
                #pragma unroll
                for (int j = 0; j < PAGES; ++j) { // k step i0 + j is in slot j
                    if (i0 + j >= n) break;
                    wait_parity(bar + 8 * j, phase);
                    uint32_t af[4][4];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) ldmatrix4(af[mi], page[j] + aoff[mi]);
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        uint32_t bf[4];
                        ldmatrix4(bf, page[j] + woff[np]);
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            mma(acc[mi][2 * np], af[mi], bf[0], bf[1]);
                            mma(acc[mi][2 * np + 1], af[mi], bf[2], bf[3]);
                        }
                    }
                    fence_reads_before_tma();
                    __syncwarp();
                    if (lane == 0) arrive(bar + 8 * (PAGES + j)); // empty
                    if (i0 + j >= n - PAGES) s.warp_finish_page(pid[j], 1); // last k step in this page
                }
            }
            epilogue(g, ins, acc, wm, wn, lane);
            __threadfence(); // every consumer thread's global writes come before the release
            consumers_signal_done(g, s);
        }
    };

    // tile (mi, ni) of the warp: elements 0, 1 are row g, columns 2t, 2t + 1; elements 2, 3 are row g + 8. The
    // lane's tables (its 16 channels' scales, biases and gates, its 8 rows' scales) load at once, before any use
    template <typename globals>
    __device__ static inline void epilogue(const globals &g, const int *ins, const int (&acc)[4][8][4], int wm, int wn, int lane) {
        const int gr = lane >> 2, t = lane & 3, rows = g.dec_a.rows(); // the wave's rows; its dec_x rows start at ins[7]
        const int row0 = ins[2] * TM + 64 * wm + gr, col0 = ins[3] * TN + 64 * wn + 2 * t;
        const float *xs_all = ins[1] == W2 ? g.dec_s_ffn.raw_ptr : g.dec_s.raw_ptr;
        float2 ws[8], wb[8]; // columns col0 + 8 ni and the one after
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            ws[ni] = __ldg(reinterpret_cast<const float2 *>(g.dec_wscale.raw_ptr + channel0(ins) + col0 + ni * 8));
            wb[ni] = __ldg(reinterpret_cast<const float2 *>(g.dec_wbias.raw_ptr + channel0(ins) + col0 + ni * 8));
        }
        float xs[4][2]; // rows row0 + 16 mi + 8 half
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = row0 + mi * 16 + half * 8;
                xs[mi][half] = r < rows ? __ldg(xs_all + r) : 0.f;
            }
        if (ins[1] == QKV) {
            const int part = col0 / DEC_HIDDEN; // the whole tile is in one of q, k, v
            __half *out = reinterpret_cast<__half *>(part == 0 ? g.dec_q.raw_ptr : part == 1 ? g.dec_k.raw_ptr : g.dec_v.raw_ptr)
                          + (size_t)ins[6] * rows * DEC_HIDDEN;
            const int head_col0 = col0 % DEC_HIDDEN - 2 * t; // first channel of the warp's head
            const float eps = __int_as_float(ins[5]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8;
                    const bool live = r < rows;
                    float val[8][2];
                    float ss = 0.f;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        val[ni][0] = dq(acc[mi][ni][half * 2], xs[mi][half], ws[ni].x, wb[ni].x);
                        val[ni][1] = dq(acc[mi][ni][half * 2 + 1], xs[mi][half], ws[ni].y, wb[ni].y);
                        ss += val[ni][0] * val[ni][0];
                        ss += val[ni][1] * val[ni][1];
                    }
                    if (part < 2) {
                        const float *cos = g.dec_cos.raw_ptr + (size_t)(ins[7] + (live ? r : 0)) * DEC_ROTARY + 2 * t; // rope by row of the whole video
                        const float *sin = g.dec_sin.raw_ptr + (size_t)(ins[7] + (live ? r : 0)) * DEC_ROTARY + 2 * t;
                        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
                        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
                        const float rn = rsqrtf(ss / 64.f + eps);
                        float nv[8][2];
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni)
                            #pragma unroll
                            for (int e = 0; e < 2; ++e) nv[ni][e] = __fmul_rn(val[ni][e], rn);
                        // tiles ni < 3 are the first rotary half, 3 <= ni < 6 the second
                        #pragma unroll
                        for (int ni = 0; ni < 6; ++ni) {
                            const float2 cs = __ldg(reinterpret_cast<const float2 *>(cos + ni * 8));
                            const float2 sn = __ldg(reinterpret_cast<const float2 *>(sin + ni * 8));
                            const float c2[2] = {cs.x, cs.y}, s2[2] = {sn.x, sn.y};
                            #pragma unroll
                            for (int e = 0; e < 2; ++e) {
                                // rotated = cat(-second, first) over the 48 rotary channels
                                const float other = ni < 3 ? -nv[ni + 3][e] : nv[ni - 3][e];
                                val[ni][e] = __fadd_rn(__fmul_rn(nv[ni][e], c2[e]), __fmul_rn(other, s2[e]));
                            }
                        }
                        #pragma unroll
                        for (int ni = 6; ni < 8; ++ni) {
                            val[ni][0] = nv[ni][0];
                            val[ni][1] = nv[ni][1];
                        }
                    }
                    if (live) {
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni)
                            *reinterpret_cast<__half2 *>(out + (size_t)r * DEC_HIDDEN + head_col0 + ni * 8 + 2 * t) =
                                __floats2half2_rn(val[ni][0], val[ni][1]);
                    }
                }
        } else if (ins[1] == W1) {
            __half *h = reinterpret_cast<__half *>(g.dec_h.raw_ptr) + col0 / 2; // column pair c, c + 1 makes h column c / 2
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8;
                    if (r >= rows) continue;
                    float v0[8], s[8];
                    bool slow = false;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        v0[ni] = dq(acc[mi][ni][half * 2], xs[mi][half], ws[ni].x, wb[ni].x);
                        const float v1 = dq(acc[mi][ni][half * 2 + 1], xs[mi][half], ws[ni].y, wb[ni].y);
                        s[ni] = silu_fast(v1);
                        slow |= !silu_fast_ok(v1);
                    }
                    if (slow) { // a gate below -87, zero or not finite: rare, so one branch per row
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni)
                            s[ni] = silu_exact(dq(acc[mi][ni][half * 2 + 1], xs[mi][half], ws[ni].y, wb[ni].y));
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) h[(size_t)r * DEC_FFN + ni * 4] = __float2half_rn(__fmul_rn(v0[ni], s[ni]));
                }
        } else {
            // x += dequant * gate: each 16-row band's 16 loads go out before its stores
            float2 gt[8];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                gt[ni] = __ldg(reinterpret_cast<const float2 *>(g.dec_gate.raw_ptr + (size_t)(2 * ins[4] + (ins[1] == W2)) * DEC_HIDDEN + col0 + ni * 8));
            float *x = g.dec_x.raw_ptr + (size_t)ins[7] * DEC_HIDDEN + col0;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                float2 xv[2][8];
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8, rr = r < rows ? r : rows - 1; // a live row keeps the load in bounds
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) xv[half][ni] = *reinterpret_cast<const float2 *>(x + (size_t)rr * DEC_HIDDEN + ni * 8);
                }
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8;
                    if (r >= rows) continue;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const float v0 = dq(acc[mi][ni][half * 2], xs[mi][half], ws[ni].x, wb[ni].x);
                        const float v1 = dq(acc[mi][ni][half * 2 + 1], xs[mi][half], ws[ni].y, wb[ni].y);
                        float2 xr = xv[half][ni];
                        xr.x = __fadd_rn(xr.x, __fmul_rn(v0, gt[ni].x));
                        xr.y = __fadd_rn(xr.y, __fmul_rn(v1, gt[ni].y));
                        *reinterpret_cast<float2 *>(x + (size_t)r * DEC_HIDDEN + ni * 8) = xr;
                    }
                }
            }
        }
    }
};
