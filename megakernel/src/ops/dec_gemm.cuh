// video decoder int8 gemm with kernels.cu's epilogues: qkv with qk norm and rope, gated residual, swiglu

#pragma once
#include "../h3.cuh"

struct DecGemmOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DEC_GEMM;
    static constexpr int PAGES = config::NUM_PAGES; // every page holds one 64-byte k step of a and w
    static constexpr int TILE = 128, KSTEP = 64;
    enum { QKV, OUT, W1, W2 }; // which linear of the block
    using tile_t = kittens::st_fp8e4m3<TILE, KSTEP>; // 128 rows of 64 int8, fp8 = byte carrier

    // instruction: [opcode, linear, row tile, column tile, block, qk norm eps bits, q/k/v buffer]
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

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            const int *ins = s.instruction();
            wait_for_producers(g, s);
            const int n = steps(ins), m = ins[2], wtile = linear_row(ins) / TILE + ins[3];
            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                if (i < PAGES) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[PAGES + slot], (i / PAGES - 1) & 1);
                auto *a = reinterpret_cast<tile_t *>(s.pages[pid].data), *w = a + 1;
                kittens::tma::expect_bytes(s.semaphores()[slot], 2 * sizeof(tile_t));
                if (ins[1] == W2) {
                    megakernel::tma::load_async(*a, g.dec_a_ffn, {0, 0, m, i}, s.semaphores()[slot]);
                    megakernel::tma::load_async(*w, g.dec_w_ffn, {0, 0, wtile, i}, s.semaphores()[slot]);
                } else {
                    megakernel::tma::load_async(*a, g.dec_a, {0, 0, m, i}, s.semaphores()[slot]);
                    megakernel::tma::load_async(*w, g.dec_w, {0, 0, wtile, i}, s.semaphores()[slot]);
                }
            }
        }
    };

    __device__ static inline uint32_t smem(tile_t &t, int row, int col) {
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

    // (acc * row scale) * channel scale + bias, rounded like fastvideo's eager dequant
    __device__ static inline float dq(int acc, float xs, float ws, float b) {
        return __fadd_rn(__fmul_rn(__fmul_rn(static_cast<float>(acc), xs), ws), b);
    }

    // warp w holds rows 32 (w % 4) .. +31 and columns 64 (w / 4) .. +63, as 2 x 8 tiles of 16 x 8
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            consumers_wait_for_producers(g, s);
            const int warp = kittens::warpid(), lane = kittens::laneid(), wm = warp % 4, wn = warp / 4;
            const int n = steps(ins);
            int acc[2][8][4] = {};
            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                kittens::wait(s.semaphores()[slot], (i / PAGES) & 1);
                auto &a = *reinterpret_cast<tile_t *>(s.pages[pid].data), &w = *(&a + 1);
                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t af[2][4];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) // matrices: rows 0-7 / 8-15, bytes 0-15 / 16-31
                        ldmatrix4(af[mi], smem(a, 32 * wm + 16 * mi + (lane / 8 % 2) * 8 + lane % 8, 32 * kh + (lane / 16) * 16));
                    #pragma unroll
                    for (int np = 0; np < 4; ++np) { // two 8-column tiles per ldmatrix
                        uint32_t bf[4];
                        ldmatrix4(bf, smem(w, 64 * wn + 16 * np + (lane / 16) * 8 + lane % 8, 32 * kh + (lane / 8 % 2) * 16));
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma(acc[mi][2 * np], af[mi], bf[0], bf[1]);
                            mma(acc[mi][2 * np + 1], af[mi], bf[2], bf[3]);
                        }
                    }
                }
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[PAGES + slot]); // empty
                if (i >= n - PAGES) s.warp_finish_page(pid, 1); // last k step in this page
            }
            epilogue(g, ins, acc, wm, wn, lane);
            __threadfence(); // every consumer thread's global writes come before the release
            consumers_signal_done(g, s);
        }
    };

    // tile (mi, ni) of the warp: elements 0, 1 are row g, columns 2t, 2t + 1; elements 2, 3 are row g + 8
    template <typename globals>
    __device__ static inline void epilogue(const globals &g, const int *ins, const int (&acc)[2][8][4], int wm, int wn, int lane) {
        const int gr = lane >> 2, t = lane & 3, rows = g.dec_a.rows(); // the wave's rows; its dec_x rows start at ins[7]
        const int row0 = ins[2] * TILE + 32 * wm + gr, col0 = ins[3] * TILE + 64 * wn + 2 * t;
        const float *ws = g.dec_wscale.raw_ptr + channel0(ins), *wb = g.dec_wbias.raw_ptr + channel0(ins);
        const float *xs_all = ins[1] == W2 ? g.dec_s_ffn.raw_ptr : g.dec_s.raw_ptr;
        if (ins[1] == QKV) {
            const int part = col0 / DEC_HIDDEN; // the whole tile is in one of q, k, v
            __half *out = reinterpret_cast<__half *>(part == 0 ? g.dec_q.raw_ptr : part == 1 ? g.dec_k.raw_ptr : g.dec_v.raw_ptr)
                          + (size_t)ins[6] * rows * DEC_HIDDEN;
            const int head_col0 = col0 % DEC_HIDDEN - 2 * t; // first channel of the warp's head
            const float eps = __int_as_float(ins[5]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8;
                    const bool live = r < rows;
                    const float xs = live ? xs_all[r] : 0.f;
                    float val[8][2];
                    float ss = 0.f;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int c = col0 + ni * 8 + e;
                            val[ni][e] = dq(acc[mi][ni][half * 2 + e], xs, ws[c], wb[c]);
                            ss += val[ni][e] * val[ni][e];
                        }
                    if (part < 2) {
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
                        for (int ni = 0; ni < 8; ++ni) {
                            if (ni < 6 && live) {
                                const size_t at = (size_t)(ins[7] + r) * DEC_ROTARY + ni * 8 + 2 * t; // rope by row of the whole video
                                const float2 cs = *reinterpret_cast<const float2 *>(g.dec_cos.raw_ptr + at);
                                const float2 sn = *reinterpret_cast<const float2 *>(g.dec_sin.raw_ptr + at);
                                const float c2[2] = {cs.x, cs.y}, s2[2] = {sn.x, sn.y};
                                #pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    // rotated = cat(-second, first) over the 48 rotary channels
                                    const float other = ni < 3 ? -nv[ni + 3 < 8 ? ni + 3 : ni][e] : nv[ni >= 3 ? ni - 3 : ni][e];
                                    val[ni][e] = __fadd_rn(__fmul_rn(nv[ni][e], c2[e]), __fmul_rn(other, s2[e]));
                                }
                            } else {
                                val[ni][0] = nv[ni][0];
                                val[ni][1] = nv[ni][1];
                            }
                        }
                    }
                    if (live) {
                        #pragma unroll
                        for (int ni = 0; ni < 8; ++ni)
                            *reinterpret_cast<__half2 *>(out + (size_t)r * DEC_HIDDEN + head_col0 + ni * 8 + 2 * t) =
                                __floats2half2_rn(val[ni][0], val[ni][1]);
                    }
                }
        } else {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row0 + mi * 16 + half * 8;
                    if (r >= rows) continue;
                    const float xs = xs_all[r];
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int c = col0 + ni * 8;
                        const float v0 = dq(acc[mi][ni][half * 2], xs, ws[c], wb[c]);
                        const float v1 = dq(acc[mi][ni][half * 2 + 1], xs, ws[c + 1], wb[c + 1]);
                        if (ins[1] == W1) {
                            // silu as torch computes it, g / (1 + exp(-g))
                            const float silu = __fdiv_rn(v1, __fadd_rn(1.f, expf(-v1)));
                            reinterpret_cast<__half *>(g.dec_h.raw_ptr)[(size_t)r * DEC_FFN + c / 2] = __float2half_rn(__fmul_rn(v0, silu));
                        } else {
                            const float *gate = g.dec_gate.raw_ptr + (size_t)(2 * ins[4] + (ins[1] == W2)) * DEC_HIDDEN;
                            float2 *p = reinterpret_cast<float2 *>(g.dec_x.raw_ptr + (size_t)(ins[7] + r) * DEC_HIDDEN + c);
                            float2 x = *p;
                            x.x = __fadd_rn(x.x, __fmul_rn(v0, gate[c]));
                            x.y = __fadd_rn(x.y, __fmul_rn(v1, gate[c + 1]));
                            *p = x;
                        }
                    }
                }
        }
    }
};
