/*
NVFP4 GEMM: one 128x128 tile of C = A @ B.T, A = packed/scales, B = w_packed/w_scales
*/

#pragma once
#include "../h3.cuh"
#include <cute/arch/mma_sm120.hpp> // NVFP4 block-scaled mma.sync

using fp4_mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 16>;

// OPCODE picks the epilogue: OPCODE_GEMM = plain bf16 C, OPCODE_GEMM_QKV = QK-norm + RoPE into q, k, v
template <int OPCODE>
struct GemmT : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE;

    // per-head RMSNorm, then RoPE on the first 96 channels, in place on a staged 64-row half
    // same math as fused_qknorm_rope (FastVideo minimax_h3_fusions/qknorm_rope.py): fp32 from the bf16 GEMM output
    template <typename globals>
    static __device__ void qk_norm_rope(const globals &g, megakernel::state<config> &s,
                                        kittens::st_bf<64, 128> &out, int half) {
        const int row_tile = s.instruction()[1], section = s.instruction()[2] / H3_NUM_ATTENTION_HEADS; // 0 q, 1 k, 2 v
        if (section == 2) return; // v passes through
        kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // both column halves of every row are staged
        const auto &w = section == 0 ? g.q_norm_weight : g.k_norm_weight;
        const int lane = kittens::laneid(), c = 4 * lane; // lane owns cols c..c+3 of a row
        const int partner = lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane; // holds cols c +- 48, the rotate-half pair
        float wt[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) wt[j] = __bfloat162float(w.raw_ptr[c + j]);
        for (int r = 8 * kittens::warpid(); r < 8 * kittens::warpid() + 8; r++) { // 8 rows per warp
            float y[4], p[4], ss = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                const float2 v = __bfloat1622float2(*reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(r, c + 2 * j))));
                y[2 * j] = v.x, y[2 * j + 1] = v.y;
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) ss += y[j] * y[j];
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv_rms = rsqrtf(ss / H3_HEAD_DIM + NORM_EPS);
            #pragma unroll
            for (int j = 0; j < 4; j++) y[j] *= inv_rms * wt[j];
            #pragma unroll
            for (int j = 0; j < 4; j++) p[j] = __shfl_sync(0xffffffffu, y[j], partner);
            const int row = 128 * row_tile + 64 * half + r; // token, indexes cos / sin
            if (lane < 24 && row < g.rope_cos.rows()) { // pad rows past S skip the table read
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float cs = __bfloat162float(g.rope_cos.raw_ptr[row * H3_ROPE_DIM + c + j]);
                    const float sn = __bfloat162float(g.rope_sin.raw_ptr[row * H3_ROPE_DIM + c + j]);
                    y[j] = y[j] * cs + (lane < 12 ? -p[j] : p[j]) * sn;
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; j++)
                *reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(r, c + 2 * j))) = __floats2bfloat162_rn(y[2 * j], y[2 * j + 1]);
        }
    }

    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1; // last logical page is for storer
    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            constexpr int FIRST_OF_LAST = NUM_CHUNKS - INPUT_PAGES; // first of the last 4 K-steps
            if (query == INPUT_PAGES) return INPUT_PAGES; // staging page is released last
            return (FIRST_OF_LAST + query) % INPUT_PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < INPUT_PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // tile is ready, full of data for gemm
                kittens::init_semaphore(s.semaphores()[INPUT_PAGES + i], config::NUM_CONSUMER_WARPS); // tile released computation complete in consumer
            }
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES], config::NUM_CONSUMER_WARPS); // out_full: a 64-row half is staged
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES + 1], 1); // out_empty: storer done reading
            return 2 * INPUT_PAGES + 2;
        }
    };

    // K-step i -> logical page i % 4; page = A 4 KB | B 4 KB | SFA 512 B | SFB 512 B
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return; // one thread issues every block load
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            for (int i = 0; i < NUM_CHUNKS; ++i) {
                const int slot = i % INPUT_PAGES;
                const int page_id = s.pid(slot);
                if (i < INPUT_PAGES) s.wait_page_ready(page_id); // acquire page from prev. instruction
                else kittens::wait(s.semaphores()[INPUT_PAGES + slot], (i / INPUT_PAGES - 1) & 1); // consumers done with K-step i - 4

                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[page_id].data);
                auto &a = *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page);
                auto &b = *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page + 4096);
                auto &sfa = *reinterpret_cast<kittens::sv_bf<256> *>(page + 8192);
                auto &sfb = *reinterpret_cast<kittens::sv_bf<256> *>(page + 8704);
                kittens::tma::expect(s.semaphores()[slot], a, b, sfa, sfb); // once everything loaded

                /* load inputs to gemm */
                megakernel::tma::load_async(a, g.packed, {0, 0, row_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(b, g.w_packed, {0, 0, col_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfa, g.scales, {0, 0, row_tile * NUM_CHUNKS + i, 0}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfb, g.w_scales, {0, 0, col_tile * NUM_CHUNKS + i, 0}, s.semaphores()[slot]);
            }
        }
    };

    // 32x64 per each of the 8 consumer warps 
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            using tile_t = kittens::st_fp8e4m3<128, CHUNK_COLS / 2>; // 128 rows x 32 bytes (64 fp4)
            const int w = kittens::warpid(), lane = kittens::laneid();
            const int gid = lane / 4, tid = lane % 4;
            const int wm = 32 * (w % 4), wn = 64 * (w / 4); // this warp's first A row and first B row
            uint32_t a[2][4], b[8][2]; // one K-step of fragments, 8 fp4 per register
            uint32_t sfa[2], sfb[8]; // one K-step of scale fragments, 4 e4m3 per register
            // accumulators for the 32x64 piece: acc[m][n] is a 16x8 block
            // [0], [1]: row gid, cols 2*tid, +1; [2], [3]: row gid + 8, same cols
            float acc[2][8][4] = {};
            for (int i = 0; i < NUM_CHUNKS; i++) {
                const int slot = i % INPUT_PAGES;
                const int page_id = s.pid(slot);
                kittens::wait(s.semaphores()[slot], (i / INPUT_PAGES) & 1); // K-step i landed

                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[page_id].data);
                auto &at = *reinterpret_cast<tile_t *>(page);
                auto &bt = *reinterpret_cast<tile_t *>(page + 4096);

                #pragma unroll
                for (int m = 0; m < 2; m++)
                    #pragma unroll
                    for (int h = 0; h < 4; h++)
                        a[m][h] = *reinterpret_cast<uint32_t *>(at.idx(at.data, make_int2(wm + 16 * m + gid + 8 * (h & 1), 16 * (h >> 1) + 4 * tid)));
                #pragma unroll
                for (int n = 0; n < 8; n++)
                    #pragma unroll
                    for (int h = 0; h < 2; h++)
                        b[n][h] = *reinterpret_cast<uint32_t *>(bt.idx(bt.data, make_int2(wn + 8 * n + gid, 16 * h + 4 * tid)));

                // scales - one uint32 per mma (byte j scales k = 16j..16j+15)
                // 128x4 swizzle with 4 bytes together at  (r%32)*16 + (r/32)*4
                // CuTe SFALayout (mma_traits_sm120.hpp:158): lane holds A row gid + 8 * (lane % 2); SFBLayout: B row gid
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = wm + 16 * m + gid + 8 * (lane % 2);
                    sfa[m] = *reinterpret_cast<uint32_t *>(page + 8192 + (r % 32) * 16 + (r / 32) * 4);
                }
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    const int r = wn + 8 * n + gid;
                    sfb[n] = *reinterpret_cast<uint32_t *>(page + 8704 + (r % 32) * 16 + (r / 32) * 4);
                }

                /* sync to indicate data has been read from all threads */
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[INPUT_PAGES + slot]); // indicate page can be reused
                if (i >= NUM_CHUNKS - INPUT_PAGES) s.warp_finish_page(page_id, 1); // release page for instruction (final set of instructions)

                // acc += a * b^T with block scales
                // m 
                #pragma unroll
                for (int m = 0; m < 2; m++)
                    #pragma unroll
                    for (int n = 0; n < 8; n++) {
                        float *d = acc[m][n];
                        /* fused multiply add cute instruction */
                        /* 1-4 output, 5-8 A, 9-10 B, 11-14 accumulator, 15 A scales, 16 B scales*/
                        fp4_mma::fma(d[0], d[1], d[2], d[3], a[m][0], a[m][1], a[m][2], a[m][3], b[n][0], b[n][1],
                                     d[0], d[1], d[2], d[3], sfa[m], sfb[n]);
                    }
            }

            // epilogue: scale by alpha, bf16, stage the 128x128 tile as two 64-row halves in the output page
            const float alpha = __int_as_float(s.instruction()[3]);
            s.wait_page_ready(s.pid(INPUT_PAGES));
            auto &out = *reinterpret_cast<kittens::st_bf<64, 128> *>(s.pages[s.pid(INPUT_PAGES)].data);
            for (int half = 0; half < 2; half++) {
                if (half == 1) kittens::wait(s.semaphores()[2 * INPUT_PAGES + 1], 0); // storer done with half 0
                if (wm / 64 == half) { // warps 0, 1, 4, 5 own rows 0-63; 2, 3, 6, 7 own rows 64-127
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        #pragma unroll
                        for (int n = 0; n < 8; n++)
                            #pragma unroll
                            for (int h = 0; h < 2; h++) { // h = 0: row gid, 1: row gid + 8
                                const int r = wm % 64 + 16 * m + gid + 8 * h, c = wn + 8 * n + 2 * tid;
                                *reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(r, c))) =
                                    __floats2bfloat162_rn(alpha * acc[m][n][2 * h], alpha * acc[m][n][2 * h + 1]);
                            }
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // writes visible to the TMA store
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[2 * INPUT_PAGES]); // out_full: all 8 warps arrive each half
            }
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int out_pid = s.pid(INPUT_PAGES);
            s.wait_page_ready(out_pid);
            auto &out = *reinterpret_cast<kittens::st_bf<64, 128> *>(s.pages[out_pid].data);
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            for (int half = 0; half < 2; half++) {
                kittens::wait(s.semaphores()[2 * INPUT_PAGES], half); // out_full: all 8 warps staged this half
                if (kittens::laneid() == 0) {
                    kittens::tma::store_async(g.gemm_out, out, {0, 0, 2 * row_tile + half, col_tile}); // 64-row tiles of gemm_out
                    kittens::tma::store_async_read_wait(); // TMA done reading the page
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[2 * INPUT_PAGES + 1]); // empty sempahore
            }
            if (kittens::laneid() == 0) kittens::tma::store_async_wait(); // stores landed in global, wait to finish this op
            s.warp_finish_page(out_pid, config::NUM_CONSUMER_WARPS); // release output page to the next instruction
        }
    };
};
