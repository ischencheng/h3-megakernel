/*
NVFP4 GEMM: one 128x128 tile of C = A @ B.T, A = packed/scales, B = w_packed/w_scales
*/

#pragma once
#include "../h3.cuh"
#include "norm_mod_quant.cuh" // NormModQuantOp::rcp_approx, cuda_fp4.h
#include <cute/arch/mma_sm120.hpp> // NVFP4 block-scaled mma.sync
#include <tuple>

using fp4_mma = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue4m3_t, 16>;

// OPCODE picks the epilogue: OPCODE_GEMM = plain bf16 C, OPCODE_GEMM_QKV = QK-norm + RoPE into q, k, v,
// OPCODE_GEMM_OUT = gated residual into x, OPCODE_GEMM_FC1 = SwiGLU + NVFP4 into ffn_packed / ffn_scales
template <int OPCODE>
struct GemmT : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE;
    static constexpr bool RESIDUAL = OPCODE == OPCODE_GEMM_OUT || OPCODE == OPCODE_GEMM_FC2; // gated residual epilogue
    static constexpr int K_STEPS = (OPCODE == OPCODE_GEMM_OUT ? H3_ATTN_DIM
                                    : OPCODE == OPCODE_GEMM_FC2 ? H3_FFN_DIM : HIDDEN_DIM) / CHUNK_COLS; // 64-wide K-steps

    // A, SFA, B, SFB for this GEMM
    template <typename globals>
    static __device__ auto operands(const globals &g) {
        if constexpr (OPCODE == OPCODE_GEMM_OUT) return std::tie(g.o_packed, g.o_scales, g.w_out_packed, g.w_out_scales);
        else if constexpr (OPCODE == OPCODE_GEMM_FC2) return std::tie(g.ffn_packed, g.ffn_scales, g.w_fc2_packed, g.w_fc2_scales);
        else if constexpr (OPCODE == OPCODE_GEMM_FC1) return std::tie(g.packed, g.scales, g.w_fc1_packed, g.w_fc1_scales);
        else return std::tie(g.packed, g.scales, g.w_packed, g.w_scales);
    }

    // x + gate[index[row]] * C for one column pair (FastVideo _gated_residual); C rounded to bf16 like mm_fp4's output
    template <typename globals>
    static __device__ float2 gated_residual(const globals &g, megakernel::state<config> &s, int row, int col, float2 c) {
        if (row >= g.x.rows()) return c; // pad rows past S, never stored
        c = __bfloat1622float2(__float22bfloat162_rn(c));
        const int t = g.adaln_index.raw_ptr[row];
        const int gate_off = s.instruction()[4]; // gate_msa (2H) for GEMM_OUT, gate_mlp (5H) for FC2
        const float2 gate = __bfloat1622float2(*reinterpret_cast<const kittens::bf16_2 *>(
            g.adaln_table.raw_ptr + ((long long)s.instruction()[LAYER_WORD] * g.adaln_table.rows() + t) * g.adaln_table.cols() + gate_off + col));
        const float2 x = __bfloat1622float2(*reinterpret_cast<const kittens::bf16_2 *>(
            g.x.raw_ptr + (long long)row * HIDDEN_DIM + col));
        return make_float2(x.x + gate.x * c.x, x.y + gate.y * c.y);
    }

    // SwiGLU on this warp's 16 rows of a staged half: [value 64 | gate 64] -> value * gate * sigmoid(gate)
    // same math as minimax_h3_swiglu (FastVideo minimax_h3_fusions/swiglu.py): fp32 from the bf16 fc_in output, bf16 once
    static __device__ void swiglu(kittens::st_bf<64, 128> &out, kittens::rt_fl<16, 64> &act) {
        kittens::rt_fl<16, 128> y;
        kittens::warp::load(y, out.template subtile<16, 128>({kittens::warpid() % 4, 0}));
        kittens::rt_fl<16, 64> gate, sig;
        for (int j = 0; j < 4; j++) act.tiles[0][j] = y.tiles[0][j], gate.tiles[0][j] = y.tiles[0][j + 4];
        kittens::warp::mul(sig, gate, -1.f);
        kittens::warp::exp(sig, sig);
        kittens::warp::add(sig, sig, 1.f);
        kittens::warp::div(sig, gate, sig); // silu(gate) = gate / (1 + exp(-gate))
        kittens::warp::mul(act, act, sig);
        kittens::rt_bf<16, 64> rounded; // the bf16 SwiGLU output fc_out quantizes
        kittens::warp::copy(rounded, act);
        kittens::warp::copy(act, rounded);
    }

    // NVFP4 quantize this warp's 16 rows x 64 cols (tile rows 16w..16w+15) into the packed tile and 128x4-swizzled scales
    // same recipe as NormModQuantOp (FlashInfer cvt_warp_fp16_to_fp4): e4m3 scale = gsf * amax16 / 6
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

    // per-head RMSNorm, then RoPE on the first 96 channels, in place on a staged 64-row half
    // same math as fused_qknorm_rope (FastVideo minimax_h3_fusions/qknorm_rope.py): fp32 from the bf16 GEMM output
    template <typename globals>
    static __device__ void qk_norm_rope(const globals &g, megakernel::state<config> &s,
                                        kittens::st_bf<64, 128> &out, int half) {
        const int section = s.instruction()[2] / H3_NUM_ATTENTION_HEADS; // 0 q, 1 k, 2 v, 3 gate
        if (section >= 2) return; // v and gate pass through
        kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // all 8 warps' columns of this half are staged
        if (kittens::warpid() >= 4) return; // warps 0-3 each take 16 full rows (a whole head)

        kittens::rt_fl<16, 128> y;
        kittens::group<4>::load(y, out); // warp w gets rows 16w..16w+15

        // RMSNorm: y * rsqrt(mean(y^2) + eps) * weight
        kittens::rt_fl<16, 128> sq;
        kittens::rt_fl<16, 128>::col_vec inv_rms; // one value per row
        kittens::warp::mul(sq, y, y);
        kittens::warp::row_sum(inv_rms, sq);
        for (int o = 0; o < inv_rms.outer_dim; ++o) // no vector rsqrt in TK, same loop as the norm op
            for (int n = 0; n < inv_rms.inner_dim; ++n) {
                inv_rms.data[o][n].x = rsqrtf(inv_rms.data[o][n].x / H3_HEAD_DIM + NORM_EPS);
                inv_rms.data[o][n].y = rsqrtf(inv_rms.data[o][n].y / H3_HEAD_DIM + NORM_EPS);
            }
        kittens::warp::mul_row(y, y, inv_rms);
        kittens::rt_fl<16, 128>::row_vec wv; // one weight per column
        kittens::warp::load(wv, section == 0 ? g.q_norm_weight : g.k_norm_weight, {0, 0, s.instruction()[LAYER_WORD], 0});
        kittens::warp::mul_col(y, y, wv);

        // RoPE (rotate half): x1 = cols 0-47, x2 = cols 48-95, cols 96-127 unchanged
        //   x1' = x1 * cos[0:48] - x2 * sin[0:48],  x2' = x2 * cos[48:96] + x1 * sin[48:96]
        // 48 cols = 3 register subtiles, so x1 is subtiles 0-2 of y and x2 is subtiles 3-5
        kittens::rt_fl<16, 48> x1, x2, c1, c2, s1, s2, t;
        for (int j = 0; j < 3; j++) x1.tiles[0][j] = y.tiles[0][j], x2.tiles[0][j] = y.tiles[0][j + 3];
        const int row16 = (128 * s.instruction()[1] + 64 * half) / 16 + kittens::warpid(); // this warp's tokens, in 16-row units
        kittens::warp::load(c1, g.rope_cos, {0, 0, row16, 0});
        kittens::warp::load(c2, g.rope_cos, {0, 0, row16, 1});
        kittens::warp::load(s1, g.rope_sin, {0, 0, row16, 0});
        kittens::warp::load(s2, g.rope_sin, {0, 0, row16, 1});
        kittens::warp::mul(c1, x1, c1);  // x1 cos
        kittens::warp::mul(t, x2, s1);   // x2 sin
        kittens::warp::sub(c1, c1, t);   // x1'
        kittens::warp::mul(c2, x2, c2);  // x2 cos
        kittens::warp::mul(t, x1, s2);   // x1 sin
        kittens::warp::add(c2, c2, t);   // x2'
        for (int j = 0; j < 3; j++) y.tiles[0][j] = c1.tiles[0][j], y.tiles[0][j + 3] = c2.tiles[0][j];

        kittens::group<4>::store(out, y); // fp32 -> bf16 back into the staged half
        __syncwarp();
    }

    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1; // last logical page is for storer
    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            constexpr int FIRST_OF_LAST = K_STEPS - INPUT_PAGES; // first of the last 4 K-steps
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
            wait_for_producers(g, s);
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            const auto &[A, SFA, B, SFB] = operands(g);
            const int layer = s.instruction()[LAYER_WORD]; // B is this layer's weight
            for (int i = 0; i < K_STEPS; ++i) {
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
                megakernel::tma::load_async(a, A, {0, 0, row_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(b, B, {0, layer, col_tile, i}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfa, SFA, {0, 0, row_tile * K_STEPS + i, 0}, s.semaphores()[slot]);
                megakernel::tma::load_async(sfb, SFB, {0, layer, col_tile * K_STEPS + i, 0}, s.semaphores()[slot]);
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
            for (int i = 0; i < K_STEPS; i++) {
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
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[INPUT_PAGES + slot]); // indicate page can be reused
                if (i >= K_STEPS - INPUT_PAGES) s.warp_finish_page(page_id, 1); // release page for instruction (final set of instructions)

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
            kittens::rt_fl<16, 64> act; // FC1: SwiGLU of tile rows 16w..16w+15, kept until both halves are done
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
                                float2 v = make_float2(alpha * acc[m][n][2 * h], alpha * acc[m][n][2 * h + 1]);
                                if constexpr (RESIDUAL)
                                    v = gated_residual(g, s, 128 * s.instruction()[1] + 64 * half + r, 128 * s.instruction()[2] + c, v);
                                *reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(r, c))) = __float22bfloat162_rn(v);
                            }
                }
                if constexpr (OPCODE == OPCODE_GEMM_QKV) qk_norm_rope(g, s, out, half);
                if constexpr (OPCODE == OPCODE_GEMM_FC1) {
                    kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // half staged
                    if (w / 4 == half) swiglu(out, act); // warps 0-3 take half 0, 4-7 half 1
                    if (half == 1) { // the page now holds the packed chunk + scales instead of bf16
                        kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // every warp done reading the bf16
                        uint8_t *page = reinterpret_cast<uint8_t *>(&out);
                        fp4_quant(act, __int_as_float(s.instruction()[4]),
                                  *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page), page + 4096);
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
                    if constexpr (OPCODE == OPCODE_GEMM_QKV) { // col_tile = section * 56 + head
                        const int section = col_tile / H3_NUM_ATTENTION_HEADS, head = col_tile % H3_NUM_ATTENTION_HEADS;
                        auto &dst = section == 0 ? g.q : section == 1 ? g.k : section == 2 ? g.v : g.gate;
                        kittens::tma::store_async(dst, out, {0, 0, 2 * row_tile + half, head});
                    } else if constexpr (RESIDUAL) { // residual updated in place
                        kittens::tma::store_async(g.x, out, {0, 0, 2 * row_tile + half, col_tile});
                    } else if constexpr (OPCODE == OPCODE_GEMM_FC1) { // one 64-col chunk of the fc_out input, after half 1
                        if (half == 1) {
                            uint8_t *page = reinterpret_cast<uint8_t *>(&out);
                            auto &pk = *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page);
                            auto &sf = *reinterpret_cast<kittens::sv_bf<256> *>(page + 4096);
                            kittens::tma::store_async(g.ffn_packed, pk, {0, 0, row_tile, col_tile});
                            kittens::tma::store_async(g.ffn_scales, sf, {0, 0, row_tile * (H3_FFN_DIM / CHUNK_COLS) + col_tile, 0});
                        }
                    } else {
                        kittens::tma::store_async(g.gemm_out, out, {0, 0, 2 * row_tile + half, col_tile}); // 64-row tiles of gemm_out
                    }
                    kittens::tma::store_async_read_wait(); // TMA done reading the page
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[2 * INPUT_PAGES + 1]); // empty sempahore
            }
            if (kittens::laneid() == 0) {
                kittens::tma::store_async_wait(); // stores landed in global, wait to finish this op
                signal_done(g, s);
            }
            s.warp_finish_page(out_pid, config::NUM_CONSUMER_WARPS); // release output page to the next instruction
        }
    };
};

using GemmOp = GemmT<OPCODE_GEMM>;
using GemmQkvOp = GemmT<OPCODE_GEMM_QKV>;
using GemmOutOp = GemmT<OPCODE_GEMM_OUT>;
using GemmFc1Op = GemmT<OPCODE_GEMM_FC1>;
using GemmFc2Op = GemmT<OPCODE_GEMM_FC2>;
