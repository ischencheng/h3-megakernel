/*
NVFP4 GEMM: one 128x256 tile of C = A @ B.T per instruction, A = packed/scales, B = w_packed/w_scales
Every one of the 5 pages holds one 64-deep K-step (A 4 KB | B 8 KB | SFA 512 B | SFB 1 KB), so 5 K-steps are in flight.
8 consumer warps in 4 (rows) x 2 (cols) of 32x128: a warp holds whole 128-column heads, so the epilogues (QK-norm + RoPE,
SwiGLU + NVFP4, gated residual) run on the accumulators in registers and store straight to global memory.
*/

#pragma once
#include "../h3.cuh"
#include "norm_mod_quant.cuh" // NormModQuantOp::rcp_approx, cuda_fp4.h
#include <cute/arch/mma_sm120.hpp> // NVFP4 block-scaled mma.sync
#include <tuple>

using fp4_mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 16>;

// byte offset in a 32-byte-row tile with TK's 32-byte swizzle (st_fp8e4m3<rows, 32>, as TMA writes it): bit 7 into bit 4
__device__ static inline uint32_t swz32(uint32_t off) { return off ^ (((off >> 7) & 1) << 4); }

// shared-memory loads by 32-bit address, so the compiler emits LDSM / LDS instead of generic loads
__device__ static inline void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ static inline uint32_t lds_b32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
    return v;
}
__device__ static inline void lds_b64(uint32_t &lo, uint32_t &hi, uint32_t addr) {
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(lo), "=r"(hi) : "r"(addr));
}

// mbarrier arrive by every calling thread (kittens::arrive is lane 0 only)
__device__ static inline void arrive_all(kittens::semaphore &sem) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sem))) : "memory");
}

__device__ static inline float2 bf16x2_at(const kittens::bf16 *p) { // two bf16 from global as fp32
    return __bfloat1622float2(*reinterpret_cast<const kittens::bf16_2 *>(p));
}
__device__ static inline float2 round_bf16(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }

// OPCODE picks the epilogue: OPCODE_GEMM = plain bf16 C, OPCODE_GEMM_QKV = QK-norm + RoPE into q, k, v,
// OPCODE_GEMM_OUT = gated residual into x, OPCODE_GEMM_FC1 = SwiGLU + NVFP4 into ffn_packed / ffn_scales
template <int OPCODE>
struct GemmT : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE;
    static constexpr bool RESIDUAL = OPCODE == OPCODE_GEMM_OUT || OPCODE == OPCODE_GEMM_FC2; // gated residual epilogue
    static constexpr int K_STEPS = (OPCODE == OPCODE_GEMM_OUT ? H3_ATTN_DIM
                                    : OPCODE == OPCODE_GEMM_FC2 ? H3_FFN_DIM : HIDDEN_DIM) / CHUNK_COLS; // 64-wide K-steps
    static constexpr int BN = 256; // output columns per instruction: col_tile = 256-column tile of C
    static constexpr int STAGES = config::NUM_PAGES; // K-step i in logical page i % 5
    static constexpr int A_OFF = 0, B_OFF = 4096, SFA_OFF = 12288, SFB_OFF = 12800; // page layout, 13.5 KB of 16

    // A, SFA, B, SFB for this GEMM
    template <typename globals>
    static __device__ auto operands(const globals &g) {
        if constexpr (OPCODE == OPCODE_GEMM_OUT) return std::tie(g.o_packed, g.o_scales, g.w_out_packed, g.w_out_scales);
        else if constexpr (OPCODE == OPCODE_GEMM_FC2) return std::tie(g.ffn_packed, g.ffn_scales, g.w_fc2_packed, g.w_fc2_scales);
        else if constexpr (OPCODE == OPCODE_GEMM_FC1) return std::tie(g.packed, g.scales, g.w_fc1_packed, g.w_fc1_scales);
        else return std::tie(g.packed, g.scales, g.w_packed, g.w_scales);
    }

    // NVFP4 quantize this warp's 16 rows x 64 cols (tile rows 16w..16w+15) into the packed tile and 128x4-swizzled scales
    // same recipe as NormModQuantOp (FlashInfer cvt_warp_fp16_to_fp4): e4m3 scale = gsf * amax16 / 6. Used by AttnGate
    static __device__ void fp4_quant(const kittens::rt_fl<16, 64> &act, float global_sf,
                                     kittens::st_fp8e4m3<128, CHUNK_COLS / 2> &pk, uint8_t *sf) {
        const int lane = kittens::laneid();
        const int r_top = 16 * kittens::warpid() + lane / 4; // row of data[0], data[2]; data[1], data[3] are r_top + 8
        #pragma unroll
        for (int j = 0; j < 4; j++) { // 16-col block j
            kittens::rt_fl<16, 16> blk;
            kittens::rt_fl<16, 16>::col_vec amax; // .x = top row, .y = bottom row
            blk.tiles[0][0] = act.tiles[0][j];
            kittens::warp::abs(blk, blk);
            kittens::warp::row_max(amax, blk);
            float out_scale[2];
            #pragma unroll
            for (int h = 0; h < 2; h++) { // h = 0: top row, 1: bottom row
                const float vmax = h ? amax.data[0][0].y : amax.data[0][0].x;
                const __nv_fp8_e4m3 s8(global_sf * (vmax * NormModQuantOp::rcp_approx(6.0f)));
                out_scale[h] = s8.__x != 0 ? NormModQuantOp::rcp_approx(float(s8) * NormModQuantOp::rcp_approx(global_sf)) : 0.f;
                const int r = r_top + 8 * h;
                if (lane % 4 == 0) sf[(r % 32) * 16 + (r / 32) * 4 + j] = s8.__x; // pad rows: A was zero-filled, so scale 0
            }
            #pragma unroll
            for (int k = 0; k < 4; k++) { // odd k: bottom row; k >= 2: cols + 8
                float2 v = act.tiles[0][j].data[k];
                v.x *= out_scale[k & 1], v.y *= out_scale[k & 1];
                const int r = r_top + 8 * (k & 1), cb = 8 * j + lane % 4 + (k >= 2 ? 4 : 0); // byte col = col / 2
                *reinterpret_cast<uint8_t *>(pk.idx(pk.data, make_int2(r, cb))) = __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
            }
        }
    }

    // Accumulator layout of a warp: acc[m][n][e], m = 16-row block, n = 8-col block of the warp's 128 columns;
    // e = 0, 1: row gid, cols 8n + 2 tid, +1; e = 2, 3: row gid + 8. A row "slot" (m, h) = row 16m + gid + 8h of the warp.

    // per-head RMSNorm, then RoPE on the first 96 channels, on one row slot (the warp's 128 columns = one head)
    // same math as fused_qknorm_rope (FastVideo minimax_h3_fusions/qknorm_rope.py): fp32 from the bf16 GEMM output
    template <typename globals>
    static __device__ void qk_norm_rope(const globals &g, float2 (&y)[16], int row, const kittens::bf16 *norm_w) {
        const int tid = kittens::laneid() % 4;
        float ss = 0.f;
        #pragma unroll
        for (int n = 0; n < 16; n++) ss += y[n].x * y[n].x + y[n].y * y[n].y;
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        const float inv = rsqrtf(ss / H3_HEAD_DIM + NORM_EPS);
        #pragma unroll
        for (int n = 0; n < 16; n++) {
            const float2 w = bf16x2_at(norm_w + 8 * n + 2 * tid);
            y[n].x = y[n].x * inv * w.x, y[n].y = y[n].y * inv * w.y;
        }
        // RoPE (rotate half): x1 = cols 0-47 (n 0-5), x2 = cols 48-95 (n 6-11), cols 96-127 unchanged
        //   x1' = x1 * cos[0:48] - x2 * sin[0:48],  x2' = x2 * cos[48:96] + x1 * sin[48:96]
        const kittens::bf16 *cos = g.rope_cos.raw_ptr + (long long)row * H3_ROPE_DIM + 2 * tid;
        const kittens::bf16 *sin = g.rope_sin.raw_ptr + (long long)row * H3_ROPE_DIM + 2 * tid;
        #pragma unroll
        for (int n = 0; n < 6; n++) {
            const float2 c1 = bf16x2_at(cos + 8 * n), c2 = bf16x2_at(cos + 48 + 8 * n);
            const float2 s1 = bf16x2_at(sin + 8 * n), s2 = bf16x2_at(sin + 48 + 8 * n);
            const float2 x1 = y[n], x2 = y[n + 6];
            y[n] = make_float2(x1.x * c1.x - x2.x * s1.x, x1.y * c1.y - x2.y * s1.y);
            y[n + 6] = make_float2(x2.x * c2.x + x1.x * s2.x, x2.y * c2.y + x1.y * s2.y);
        }
    }

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return (K_STEPS + query) % STAGES; // pages in the order of their last K-step
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < STAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // full: the K-step landed
                kittens::init_semaphore(s.semaphores()[STAGES + i], config::NUM_CONSUMER_WARPS * kittens::WARP_THREADS); // empty: every consumer thread is done with it
            }
            return 2 * STAGES;
        }
    };

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return; // one thread issues every block load
            wait_for_producers(g, s);
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            const int layer = s.instruction()[LAYER_WORD]; // B and SFB are this layer's weight
            const auto &[A, SFA, B, SFB] = operands(g);
            using tile_t = kittens::st_fp8e4m3<128, CHUNK_COLS / 2>;
            using wide_t = kittens::st_fp8e4m3<BN, CHUNK_COLS / 2>; // B: 256 rows, one TMA
            using sf_t = kittens::sv_bf<256>;
            for (int i = 0; i < K_STEPS; ++i) {
                const int slot = i % STAGES;
                const int page_id = s.pid(slot);
                if (i < STAGES) s.wait_page_ready(page_id); // acquire page from prev. instruction
                else kittens::wait(s.semaphores()[STAGES + slot], (i / STAGES - 1) & 1); // consumers done with K-step i - 5

                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[page_id].data);
                auto &a = *reinterpret_cast<tile_t *>(page + A_OFF);
                auto &b = *reinterpret_cast<wide_t *>(page + B_OFF);
                auto &sfa = *reinterpret_cast<sf_t *>(page + SFA_OFF);
                auto &sfb0 = *reinterpret_cast<sf_t *>(page + SFB_OFF), &sfb1 = *reinterpret_cast<sf_t *>(page + SFB_OFF + 512);
                kittens::tma::expect(s.semaphores()[slot], a, b, sfa, sfb0, sfb1);
                megakernel::tma::load_async(a, A, {0, 0, row_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(b, B, {0, layer, col_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfa, SFA, {0, 0, row_tile * K_STEPS + i, 0}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfb0, SFB, {0, layer, 2 * col_tile * K_STEPS + i, 0}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfb1, SFB, {0, layer, (2 * col_tile + 1) * K_STEPS + i, 0}, s.semaphores()[slot]);
            }
        }
    };

    struct consumer {
        // a pair of B fragments, n-blocks (q, q + 4) (half 0) or (q + 8, q + 12) (half 1), and their scales
        struct bpair { uint32_t b[4], sf[2]; };
        struct lane_offsets { uint32_t a, b, sfa, sfb; }; // this lane's fragment addresses relative to a page

        static __device__ inline void load_b(bpair &f, uint32_t page, const lane_offsets &o, int q, int half) {
            ldsm_x4(f.b, page + o.b + 2048 * half + 256 * q); // 8 rows = 256 bytes, same swizzle; n + 8 = 64 rows on
            lds_b64(f.sf[0], f.sf[1], page + o.sfb + 128 * q + 8 * half);
        }
        static __device__ inline void load_a(uint32_t (&a)[4], uint32_t &sfa, uint32_t page, const lane_offsets &o, int m) {
            ldsm_x4(a, page + o.a + 512 * m); // 16 rows = 512 bytes, same swizzle
            sfa = lds_b32(page + o.sfa + 256 * m); // 16 rows = 256 bytes of scales
        }
        static __device__ inline void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t sfa, const bpair &f, int j) {
            fp4_mma::fma(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], f.b[2 * j], f.b[2 * j + 1],
                         d[0], d[1], d[2], d[3], sfa, f.sf[j]);
        }

        // one K-step on `page`, its 32 MMAs in 8 groups of 4 (one B pair x 2 A blocks). Every B pair is reloaded in place
        // right after its group, so each load has a group of MMAs to land; the next K-step's first pairs and A are loaded
        // during the last two groups. The page is handed back after the last MMA: every read of it feeds an issued MMA
        template <bool LAST_STAGES> // one of the last 5 K-steps: its page goes to the next instruction
        static __device__ inline void kstep(megakernel::state<config> &s, float (&acc)[2][16][4], uint32_t (&a)[2][4],
                                            uint32_t (&sfa)[2], bpair &x, bpair &y, int i, uint32_t pages, uint32_t &page,
                                            const lane_offsets &o) {
            const bool next = i + 1 < K_STEPS;
            uint32_t npage = page;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) mma(acc[0][q + 4 * j], a[0], sfa[0], x, j), mma(acc[1][q + 4 * j], a[1], sfa[1], x, j);
                if (q < 3) load_b(x, page, o, q + 1, 0);
                else if (next) {
                    const int ns = (i + 1) % STAGES;
                    kittens::wait(s.semaphores()[ns], ((i + 1) / STAGES) & 1); // K-step i + 1 landed
                    npage = pages + s.pid(ns) * config::PAGE_SIZE;
                    load_b(x, npage, o, 0, 0);
                }
                if (q < 3) {
                    #pragma unroll
                    for (int j = 0; j < 2; j++) mma(acc[0][q + 8 + 4 * j], a[0], sfa[0], y, j), mma(acc[1][q + 8 + 4 * j], a[1], sfa[1], y, j);
                    load_b(y, page, o, q + 1, 1);
                } else {
                    mma(acc[0][q + 8], a[0], sfa[0], y, 0), mma(acc[0][q + 12], a[0], sfa[0], y, 1);
                    if (next) load_a(a[0], sfa[0], npage, o, 0);
                    mma(acc[1][q + 8], a[1], sfa[1], y, 0), mma(acc[1][q + 12], a[1], sfa[1], y, 1);
                    if (next) load_a(a[1], sfa[1], npage, o, 1), load_b(y, npage, o, 0, 1);
                }
            }
            if constexpr (LAST_STAGES) s.warp_finish_page((page - pages) / config::PAGE_SIZE, 1);
            else arrive_all(s.semaphores()[STAGES + i % STAGES]); // the loader refills the page with K-step i + 5
            page = npage;
        }

        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int w = kittens::warpid(), lane = kittens::laneid();
            const int gid = lane / 4;
            const int wm = 32 * (w % 4), wn = 128 * (w / 4); // this warp's first A row and first B row

            // ldmatrix.x4 lane L reads 16 bytes of A row (L & 7) + 8 * ((L >> 3) & 1), bytes 16 * (L >> 4)
            // (a0..a3 = rows +0/+8 x bytes 0/16), and of B row 8 * (n + 4 * (L >> 4)) + (L & 7), bytes 16 * ((L >> 3) & 1)
            // (b[n][0..1], b[n + 4][0..1]). Scales: one uint32 per mma (byte j scales k = 16j..16j+15), 128x4 swizzle:
            // row r at (r % 32) * 16 + (r / 32) * 4. CuTe SFALayout (mma_traits_sm120.hpp:158): lane holds A row
            // gid + 8 * (lane % 2); SFBLayout: B row gid. B rows wn + 8n + gid are in the warp's 512-byte block w / 4,
            // and n, n + 4 are adjacent words
            const lane_offsets o = {
                A_OFF + swz32((wm + (lane & 7) + 8 * ((lane >> 3) & 1)) * 32 + 16 * (lane >> 4)),
                B_OFF + swz32((wn + 32 * (lane >> 4) + (lane & 7)) * 32 + 16 * ((lane >> 3) & 1)),
                uint32_t(SFA_OFF + (gid + 8 * (lane % 2)) * 16 + (wm / 32) * 4),
                uint32_t(SFB_OFF + 512 * (w / 4) + gid * 16)};
            const uint32_t pages = static_cast<uint32_t>(__cvta_generic_to_shared(&s.pages[0].data[0]));

            float acc[2][16][4] = {};
            uint32_t a[2][4], sfa[2];
            bpair x, y;
            kittens::wait(s.semaphores()[0], 0); // K-step 0 landed
            uint32_t page = pages + s.pid(0) * config::PAGE_SIZE;
            load_a(a[0], sfa[0], page, o, 0), load_a(a[1], sfa[1], page, o, 1);
            load_b(x, page, o, 0, 0), load_b(y, page, o, 0, 1);
            int i = 0;
            #pragma unroll 1
            for (; i < K_STEPS - STAGES; i++) kstep<false>(s, acc, a, sfa, x, y, i, pages, page, o);
            #pragma unroll 1
            for (; i < K_STEPS; i++) kstep<true>(s, acc, a, sfa, x, y, i, pages, page, o);

            // epilogue, straight from the accumulators to global memory; the pages already went to the next instruction
            const float alpha = __int_as_float(s.instruction()[3]);
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            #pragma unroll
            for (int m = 0; m < 2; m++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int row = 128 * row_tile + wm + 16 * m + gid + 8 * h;
                    float2 y[16];
                    #pragma unroll
                    for (int n = 0; n < 16; n++) y[n] = round_bf16(make_float2(alpha * acc[m][n][2 * h], alpha * acc[m][n][2 * h + 1]));
                    store_row(g, s, y, row, col_tile);
                }
            // the consumers' bar.sync orders every thread's plain global stores before thread 0's red.release.gpu
            // (cumulative release, as cutlass's Barrier::arrive_inc), so no per-thread fence
            consumers_signal_done(g, s);
        }

        // the epilogue of one row slot: y = bf16-rounded alpha * C of 128 columns (warp's), col = 8n + 2 tid
        template <typename globals>
        static __device__ void store_row(const globals &g, megakernel::state<config> &s, float2 (&y)[16], int row, int col_tile) {
            const int w = kittens::warpid(), lane = kittens::laneid(), tid = lane % 4;
            const int col0 = BN * col_tile + 128 * (w / 4); // first column of C this warp holds
            if constexpr (OPCODE == OPCODE_GEMM_QKV) { // col0 / 128 = section * 56 + head
                const int section = col0 / H3_ATTN_DIM, head = (col0 % H3_ATTN_DIM) / H3_HEAD_DIM;
                // every lane runs the norm (it shuffles within quads); rope tables cover whole 128-row tiles
                if (section < 2) qk_norm_rope(g, y, row, (section == 0 ? g.q_norm_weight : g.k_norm_weight).raw_ptr +
                                                         s.instruction()[LAYER_WORD] * H3_HEAD_DIM); // this layer's weight
                int dst_row = row;
                if (s.instruction()[4]) { // compact rows: scatter into tile order, never touching pad rows (they stay zero)
                    if (row >= g.row_map.cols()) return;
                    dst_row = g.row_map.raw_ptr[row];
                } else if (row >= g.q.rows()) return;
                auto &dst = section == 0 ? g.q : section == 1 ? g.k : section == 2 ? g.v : g.gate;
                kittens::bf16 *out = dst.raw_ptr + (long long)dst_row * H3_ATTN_DIM + head * H3_HEAD_DIM + 2 * tid;
                #pragma unroll
                for (int n = 0; n < 16; n++) *reinterpret_cast<kittens::bf16_2 *>(out + 8 * n) = __float22bfloat162_rn(y[n]);
            } else if constexpr (RESIDUAL) { // x + gate[index[row]] * C in place (FastVideo _gated_residual)
                if (row >= g.x.rows()) return; // pad rows past S
                const int t = g.adaln_index.raw_ptr[row];
                const int gate_off = s.instruction()[4]; // gate_msa (2H) for GEMM_OUT, gate_mlp (5H) for FC2
                const long long table_layer = (long long)s.instruction()[STEP_WORD] * (g.norm_weight_vec.rows() / 2) +
                                              s.instruction()[LAYER_WORD]; // adaln_table is [steps * blocks, ...], 2 norm rows per block
                const kittens::bf16 *gate = g.adaln_table.raw_ptr + (table_layer * g.adaln_table.rows() + t) *
                                            g.adaln_table.cols() + gate_off + col0 + 2 * tid; // this step's and layer's table
                kittens::bf16 *x = g.x.raw_ptr + (long long)row * HIDDEN_DIM + col0 + 2 * tid;
                #pragma unroll
                for (int c = 0; c < 2; c++) { // 8 column pairs at a time: their loads in flight together, registers bounded
                    float2 gv[8], xv[8];
                    #pragma unroll
                    for (int n = 0; n < 8; n++) gv[n] = bf16x2_at(gate + 64 * c + 8 * n), xv[n] = bf16x2_at(x + 64 * c + 8 * n);
                    #pragma unroll
                    for (int n = 0; n < 8; n++) {
                        const float2 v = y[8 * c + n];
                        *reinterpret_cast<kittens::bf16_2 *>(x + 64 * c + 8 * n) =
                            __float22bfloat162_rn(make_float2(xv[n].x + gv[n].x * v.x, xv[n].y + gv[n].y * v.y));
                    }
                }
            } else if constexpr (OPCODE == OPCODE_GEMM_FC1) { // [64 value | 64 gate] -> NVFP4 chunk col0 / 128 of ffn
                // SwiGLU as minimax_h3_swiglu (FastVideo minimax_h3_fusions/swiglu.py): value * (gate * sigmoid(gate)) in fp32
                // from the bf16 fc_in output, bf16 once; sigmoid with an approximate reciprocal, as Triton divides
                float2 act[8];
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    const float2 v = y[n], gt = y[n + 8];
                    const float sx = __fdividef(1.f, 1.f + __expf(-gt.x)), sy = __fdividef(1.f, 1.f + __expf(-gt.y));
                    act[n] = round_bf16(make_float2(v.x * (gt.x * sx), v.y * (gt.y * sy)));
                }
                // NVFP4 as NormModQuantOp (FlashInfer cvt_warp_fp16_to_fp4): e4m3 scale = gsf * amax16 / 6, block j = n 2j, 2j+1
                const float gsf = __int_as_float(s.instruction()[4]);
                uint32_t bytes[2] = {0, 0}; // fp4 pair of n at byte n % 4 of word n / 4
                uint32_t sf_word = 0;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float amax = fmaxf(fmaxf(fabsf(act[2 * j].x), fabsf(act[2 * j].y)), fmaxf(fabsf(act[2 * j + 1].x), fabsf(act[2 * j + 1].y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
                    const __nv_fp8_e4m3 s8(gsf * (amax * NormModQuantOp::rcp_approx(6.0f)));
                    const float out_scale = s8.__x != 0 ? NormModQuantOp::rcp_approx(float(s8) * NormModQuantOp::rcp_approx(gsf)) : 0.f;
                    sf_word |= uint32_t(s8.__x) << (8 * j);
                    #pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const int n = 2 * j + k;
                        const uint8_t q = __nv_cvt_float2_to_fp4x2(make_float2(act[n].x * out_scale, act[n].y * out_scale),
                                                                    __NV_E2M1, cudaRoundNearest);
                        bytes[n / 4] |= uint32_t(q) << (8 * (n % 4));
                    }
                }
                // lane tid has byte 4n + tid of the row's 32; swap within the quad so lane tid holds bytes 8 tid .. 8 tid + 7
                uint32_t lo = 0, hi = 0;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int p = tid ^ k; // partner: send it my bytes of n = 2p, 2p + 1, get its bytes of n = 2 tid, 2 tid + 1
                    const uint32_t mine = ((p >> 1 ? bytes[1] : bytes[0]) >> (16 * (p & 1))) & 0xffff; // no dynamic index
                    const uint32_t got = k ? __shfl_xor_sync(0xffffffff, mine, k) : mine;
                    lo |= (got & 0xff) << (8 * p), hi |= (got >> 8) << (8 * p);
                }
                const int chunk = col0 / 128;
                if (row < g.ffn_packed.rows()) {
                    uint8_t *pk = reinterpret_cast<uint8_t *>(g.ffn_packed.raw_ptr) + (long long)row * (H3_FFN_DIM / 2) + chunk * 32 + 8 * tid;
                    asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(pk), "r"(lo), "r"(hi) : "memory");
                }
                if (tid == 0) { // scales of the 4 blocks of this row in its 128-row tile's 512 bytes
                    const int r = row % 128;
                    uint8_t *sf = reinterpret_cast<uint8_t *>(g.ffn_scales.raw_ptr) +
                                  ((long long)(row / 128) * (H3_FFN_DIM / CHUNK_COLS) + chunk) * 512 + (r % 32) * 16 + (r / 32) * 4;
                    *reinterpret_cast<uint32_t *>(sf) = sf_word;
                }
            } else { // plain bf16 C
                if (row >= g.gemm_out.rows()) return;
                kittens::bf16 *out = g.gemm_out.raw_ptr + (long long)row * g.gemm_out.cols() + col0 + 2 * tid;
                #pragma unroll
                for (int n = 0; n < 16; n++) *reinterpret_cast<kittens::bf16_2 *>(out + 8 * n) = __float22bfloat162_rn(y[n]);
            }
        }
    };
};

using GemmOp = GemmT<OPCODE_GEMM>;
using GemmQkvOp = GemmT<OPCODE_GEMM_QKV>;
using GemmOutOp = GemmT<OPCODE_GEMM_OUT>;
using GemmFc1Op = GemmT<OPCODE_GEMM_FC1>;
using GemmFc2Op = GemmT<OPCODE_GEMM_FC2>;
