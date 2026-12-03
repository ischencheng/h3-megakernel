/*
NVFP4 GEMM: one 128x128 tile of C = A @ B.T, A = packed/scales, B = w_packed/w_scales
*/

#pragma once
#include "../h3.cuh"
#include "norm_mod_quant.cuh" // NormModQuantOp::rcp_approx, cuda_fp4.h
#include "attn_quant.cuh" // AttnQuantOp's fp4 helpers, for the fused QKV epilogue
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

    // QKV word 4: bit 0 pools and quantizes q, k, v in the epilogue (VsaPoolOp, AttnQuantOp numerics), bit 1 skips their bf16 store
    static constexpr int FUSE_POOL_QUANT = 1, SKIP_QKV_STORE = 2;

    // the staged, normed 64-row half is one VSA tile of one head: its mean over valid rows, and its fp4 for attention
    template <typename globals>
    static __device__ void pool_quant(const globals &g, megakernel::state<config> &s, kittens::st_bf<64, 128> &out, int half) {
        const int col_tile = s.instruction()[2], t = col_tile / H3_NUM_ATTENTION_HEADS, h = col_tile % H3_NUM_ATTENTION_HEADS;
        if (t >= 3) return; // gate
        kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // the half is staged and normed
        const int tid = threadIdx.x, tile = 2 * s.instruction()[1] + half, tiles = g.q_pooled.rows();

        const int cp = tid % 64, rq = tid / 64;
        float2 *part = reinterpret_cast<float2 *>(s.scratch()) + half * 256;
        const int valid = tile < tiles ? g.tile_sizes.raw_ptr[tile] : 0;
        float2 acc = {0.0f, 0.0f};
        #pragma unroll
        for (int r = 16 * rq; r < 16 * rq + 16; ++r) {
            if (r < valid) {
                const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(out.idx(out.data, make_int2(r, 2 * cp))));
                acc.x += x.x;
                acc.y += x.y;
            }
        }
        part[rq * 64 + cp] = acc;

        const size_t tokens = g.q_fp4.rows();
        const int tok0 = 128 * s.instruction()[1] + 64 * half;
        float x[2][16];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (t < 2) {
                const int u = tid + 256 * j, r = u / 8, c = u % 8;
                const int l = r % 32; // k rows are permuted within groups of 32
                const int src = t == 0 ? r : r - l + (l / 8) * 2 + (l % 8) / 2 * 8 + l % 2;
                #pragma unroll
                for (int e = 0; e < 16; e += 8) {
                    const uint4 raw = *reinterpret_cast<const uint4 *>(out.idx(out.data, make_int2(src, 16 * c + e)));
                    const __nv_bfloat162 *b = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f = __bfloat1622float2(b[p]);
                        x[j][e + 2 * p] = f.x;
                        x[j][e + 2 * p + 1] = f.y;
                    }
                }
            } else {
                const int d = tid % 128, grp = 2 * (tid / 128) + j;
                #pragma unroll
                for (int e = 0; e < 16; ++e) x[j][e] = __bfloat162float(out[make_int2(16 * grp + e, d)]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float amax = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) amax = fmaxf(amax, fabsf(x[j][e]));
            const uint8_t sf = AttnQuantOp::scale_of(amax);
            const uint2 packed = AttnQuantOp::to_e2m1(x[j], AttnQuantOp::inv_scale(sf));
            if (t < 2) {
                const int u = tid + 256 * j, r = u / 8, c = u % 8;
                uint8_t *fp4 = reinterpret_cast<uint8_t *>((t == 0 ? g.q_fp4 : g.k_fp4).raw_ptr);
                uint8_t *sfs = reinterpret_cast<uint8_t *>((t == 0 ? g.q_sf : g.k_sf).raw_ptr);
                *reinterpret_cast<uint2 *>(fp4 + (h * tokens + tok0 + r) * (H3_HEAD_DIM / 2) + 8 * c) = packed;
                sfs[(h * tokens + tok0) * (H3_HEAD_DIM / 16) + AttnQuantOp::sf_offset(r, c)] = sf;
            } else {
                const int d = tid % 128, tok = tok0 + 16 * (2 * (tid / 128) + j);
                uint8_t *fp4 = reinterpret_cast<uint8_t *>(g.v_fp4.raw_ptr);
                uint8_t *sfs = reinterpret_cast<uint8_t *>(g.v_sf.raw_ptr);
                *reinterpret_cast<uint2 *>(fp4 + ((size_t)h * H3_HEAD_DIM + d) * (tokens / 2) + tok / 2) = packed;
                sfs[((size_t)h * H3_HEAD_DIM + d - d % 64) * (tokens / 16) + AttnQuantOp::sf_offset(d, tok / 16)] = sf;
            }
        }

        kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // every part is written
        if (tid < 64 && tile < tiles) {
            float2 sum = part[cp];
            #pragma unroll
            for (int q = 1; q < 4; ++q) {
                sum.x += part[q * 64 + cp].x;
                sum.y += part[q * 64 + cp].y;
            }
            sum.x = sum.x / float(valid);
            sum.y = sum.y / float(valid);
            const auto &dst = t == 0 ? g.q_pooled : (t == 1 ? g.k_pooled : g.v_pooled);
            reinterpret_cast<float2 *>(dst.raw_ptr + ((size_t)h * dst.rows() + tile) * H3_HEAD_DIM)[cp] = sum;
        }
        __threadfence(); // before the storer's release of this instruction
    }

    // a stage is 128 of K: A 128x64 B | B 128x64 B in one page, its four 512 B scale chunks in the scales page
    static constexpr int STAGES = 3, SF_LID = 3, OUT_LID = 4;
    static constexpr int K_STAGES = K_STEPS / 2;
    static constexpr int SF_BYTES = 2048; // per stage: SFA k0, SFA k1, SFB k0, SFB k1
    static constexpr int FULL = 0, EMPTY = STAGES, OUT_FULL = 2 * STAGES, OUT_EMPTY = 2 * STAGES + 1,
                         X_FULL = 2 * STAGES + 2, // RESIDUAL: x's two 64-row halves, in the staging page and the scales page
                         OUT_FULL1 = 2 * STAGES + 4; // RESIDUAL: half 1 staged, apart from half 0 as nothing orders the halves
    using half_t = kittens::st_bf<64, 128>;
    static_assert(K_STEPS % 2 == 0 && K_STAGES >= STAGES);
    using stage_t = kittens::st_fp8e4m3<128, CHUNK_COLS>; // 128 rows x 64 bytes (128 fp4)

    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            if constexpr (RESIDUAL) { // the scales page holds x's second half until the store: hand it out late
                if (query == OUT_LID) return OUT_LID;
                if (query == 2) return SF_LID;
                return (K_STAGES - STAGES + (query == 3 ? 2 : query)) % STAGES;
            }
            if (query >= STAGES) return query; // scales page, then the staging page
            return (K_STAGES - STAGES + query) % STAGES; // data pages in the order of the last stages
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < STAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[FULL + i], 1); // tile is ready, full of data for gemm
                kittens::init_semaphore(s.semaphores()[EMPTY + i], config::NUM_CONSUMER_WARPS); // tile released computation complete in consumer
            }
            kittens::init_semaphore(s.semaphores()[OUT_FULL], config::NUM_CONSUMER_WARPS); // a 64-row half is staged
            kittens::init_semaphore(s.semaphores()[OUT_EMPTY], 1); // storer done reading
            kittens::init_semaphore(s.semaphores()[X_FULL], 1);
            kittens::init_semaphore(s.semaphores()[X_FULL + 1], 1);
            kittens::init_semaphore(s.semaphores()[OUT_FULL1], config::NUM_CONSUMER_WARPS);
            return 2 * STAGES + 5;
        }
    };

    struct loader {
        template <typename globals>
        static __device__ void load_b(const globals &g, megakernel::state<config> &s, int i, uint8_t *page, uint8_t *sf) {
            const auto &[A, SFA, B, SFB] = operands(g);
            const int layer = s.instruction()[LAYER_WORD], col_tile = s.instruction()[2]; // B is this layer's weight
            megakernel::tma::load_async(*reinterpret_cast<stage_t *>(page + 8192), B, {0, layer, col_tile, i}, s.semaphores()[FULL + i % STAGES]);
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                megakernel::tma::load_async(*reinterpret_cast<kittens::sv_bf<256> *>(sf + 1024 + 512 * k), SFB,
                                            {0, layer, col_tile * K_STEPS + 2 * i + k, 0}, s.semaphores()[FULL + i % STAGES]);
        }
        template <typename globals>
        static __device__ void load_a(const globals &g, megakernel::state<config> &s, int i, uint8_t *page, uint8_t *sf) {
            const auto &[A, SFA, B, SFB] = operands(g);
            const int row_tile = s.instruction()[1];
            megakernel::tma::load_async(*reinterpret_cast<stage_t *>(page), A, {0, 0, row_tile, i}, s.semaphores()[FULL + i % STAGES]);
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                megakernel::tma::load_async(*reinterpret_cast<kittens::sv_bf<256> *>(sf + 512 * k), SFA,
                                            {0, 0, row_tile * K_STEPS + 2 * i + k, 0}, s.semaphores()[FULL + i % STAGES]);
        }

        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return; // one thread issues every block load
            const int sf_pid = s.pid(SF_LID);
            uint8_t *sf = reinterpret_cast<uint8_t *>(s.pages[sf_pid].data);
            auto page = [&](int i) { return reinterpret_cast<uint8_t *>(s.pages[s.pid(i % STAGES)].data); };
            constexpr uint32_t BYTES = 2 * sizeof(stage_t) + 4 * 512;
            // weights do not depend on earlier instructions: fetch them before waiting on the producers
            s.wait_page_ready(sf_pid);
            #pragma unroll
            for (int i = 0; i < STAGES; ++i) {
                s.wait_page_ready(s.pid(i)); // acquire page from prev. instruction
                kittens::tma::expect_bytes(s.semaphores()[FULL + i], BYTES); // once everything loaded
                load_b(g, s, i, page(i), sf + SF_BYTES * i);
            }
            wait_for_producers(g, s);
            #pragma unroll
            for (int i = 0; i < STAGES; ++i) load_a(g, s, i, page(i), sf + SF_BYTES * i);
            for (int i = STAGES; i < K_STAGES; ++i) {
                const int slot = i % STAGES;
                kittens::wait(s.semaphores()[EMPTY + slot], (i / STAGES - 1) & 1); // consumers done with stage i - 3
                kittens::tma::expect_bytes(s.semaphores()[FULL + slot], BYTES); // once everything loaded

                /* load inputs to gemm */
                load_b(g, s, i, page(i), sf + SF_BYTES * slot);
                load_a(g, s, i, page(i), sf + SF_BYTES * slot);
            }
            if constexpr (RESIDUAL) { // x for the epilogue: half 0 into the staging page, half 1 over the last scales
                const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
                const int out_pid = s.pid(OUT_LID);
                s.wait_page_ready(out_pid);
                auto &x0 = *reinterpret_cast<half_t *>(s.pages[out_pid].data);
                kittens::tma::expect(s.semaphores()[X_FULL], x0);
                megakernel::tma::load_async(x0, g.x, {0, 0, 2 * row_tile, col_tile}, s.semaphores()[X_FULL]);
                constexpr int last = K_STAGES - 1;
                kittens::wait(s.semaphores()[EMPTY + last % STAGES], (last / STAGES) & 1); // consumers done with the scales
                auto &x1 = *reinterpret_cast<half_t *>(sf);
                kittens::tma::expect(s.semaphores()[X_FULL + 1], x1);
                megakernel::tma::load_async(x1, g.x, {0, 0, 2 * row_tile + 1, col_tile}, s.semaphores()[X_FULL + 1]);
            }
        }
    };

    __device__ static inline void ldsm4(uint32_t (&r)[4], uint32_t addr) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
    }

    // 32x64 per each of the 8 consumer warps
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int w = kittens::warpid(), lane = kittens::laneid();
            const int gid = lane / 4, tid = lane % 4;
            const int wm = 32 * (w % 4), wn = 64 * (w / 4); // this warp's first A row and first B row
            // ldmatrix lane addresses: matrix j = lane / 8 of an A m-tile is (rows + 8 (j & 1), bytes + 16 (j >> 1)),
            // of a B n-pair (n + (j >> 1), bytes + 16 (j & 1))
            const int j = lane / 8, r8 = lane % 8;
            const int sf_pid = s.pid(SF_LID);
            const uint32_t sf_base = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[sf_pid].data));
            const int ra = wm + gid + 8 * (lane % 2); // SFA row of m-tile 0; m-tile 1 is 16 rows down
            const uint32_t sfa_off = (ra % 32) * 16 + (ra / 32) * 4;
            const uint32_t sfb_off = 1024 + gid * 16 + (wn / 32) * 4; // n-tile n (< 4) at + 128 n, n + 4 at + 4
            uint32_t a[2][2][4], b[2][8][2], sfa[2][2], sfb[2][8];
            // accumulators for the 32x64 piece: acc[m][n] is a 16x8 block
            // [0], [1]: row gid, cols 2*tid, +1; [2], [3]: row gid + 8, same cols
            float acc[2][8][4] = {};
            for (int i = 0; i < K_STAGES; i++) {
                const int slot = i % STAGES;
                const int page_id = s.pid(slot);
                kittens::wait(s.semaphores()[FULL + slot], (i / STAGES) & 1); // stage i landed
                const uint32_t at_base = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[page_id].data));
                const uint32_t bt_base = at_base + 8192;
                const uint32_t sf = sf_base + SF_BYTES * slot;
                #pragma unroll
                for (int kh = 0; kh < 2; kh++) {
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        ldsm4(a[kh][m], stage_t::idx(at_base, make_int2(wm + 16 * m + r8 + 8 * (j & 1), 32 * kh + 16 * (j >> 1))));
                    #pragma unroll
                    for (int n = 0; n < 8; n += 2) {
                        uint32_t r[4];
                        ldsm4(r, stage_t::idx(bt_base, make_int2(wn + 8 * (n + (j >> 1)) + r8, 32 * kh + 16 * (j & 1))));
                        b[kh][n][0] = r[0], b[kh][n][1] = r[1], b[kh][n + 1][0] = r[2], b[kh][n + 1][1] = r[3];
                    }
                    // scales - one uint32 per mma (byte j scales k = 16j..16j+15)
                    // 128x4 swizzle with 4 bytes together at  (r%32)*16 + (r/32)*4
                    // CuTe SFALayout (mma_traits_sm120.hpp:158): lane holds A row gid + 8 * (lane % 2); SFBLayout: B row gid
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(sfa[kh][m]) : "r"(sf + 512 * kh + sfa_off + 256 * m));
                    #pragma unroll
                    for (int n = 0; n < 4; n++)
                        asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(sfb[kh][n]), "=r"(sfb[kh][n + 4])
                                     : "r"(sf + 512 * kh + sfb_off + 128 * n));
                }

                /* sync to indicate data has been read from all threads */
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[EMPTY + slot]); // stage can be refilled
                if (i >= K_STAGES - STAGES) s.warp_finish_page(page_id, 1); // last uses: the next instruction may load here
                if (!RESIDUAL && i == K_STAGES - 1) s.warp_finish_page(sf_pid, 1); // RESIDUAL: the storer frees it

                // acc += a * b^T with block scales
                // m 
                #pragma unroll
                for (int kh = 0; kh < 2; kh++)
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        #pragma unroll
                        for (int n = 0; n < 8; n++) {
                            float *d = acc[m][n];
                            /* fused multiply add cute instruction */
                            /* 1-4 output, 5-8 A, 9-10 B, 11-14 accumulator, 15 A scales, 16 B scales*/
                            fp4_mma::fma(d[0], d[1], d[2], d[3], a[kh][m][0], a[kh][m][1], a[kh][m][2], a[kh][m][3],
                                         b[kh][n][0], b[kh][n][1], d[0], d[1], d[2], d[3], sfa[kh][m], sfb[kh][n]);
                        }
            }

            // epilogue: scale by alpha, bf16, stage the 128x128 tile as two 64-row halves in the output page
            const float alpha = __int_as_float(s.instruction()[3]);
            if constexpr (RESIDUAL) { // x + gate[index[row]] * bf16(C) in place over the prefetched x halves
                const int row0 = 128 * s.instruction()[1], col0 = 128 * s.instruction()[2] + wn + 2 * tid;
                const kittens::bf16 *gates = g.adaln_table.raw_ptr + (long long)s.instruction()[LAYER_WORD] * g.adaln_table.rows() * g.adaln_table.cols() +
                                             s.instruction()[4] + col0; // gate_msa (2H) for GEMM_OUT, gate_mlp (5H) for FC2
                for (int half = 0; half < 2; half++) {
                    auto &xs = *reinterpret_cast<half_t *>(half == 0 ? s.pages[s.pid(OUT_LID)].data : s.pages[sf_pid].data);
                    kittens::wait(s.semaphores()[X_FULL + half], 0);
                    if (wm / 64 == half) {
                        #pragma unroll
                        for (int m = 0; m < 2; m++)
                            #pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const int r = wm % 64 + 16 * m + gid + 8 * h, row = row0 + 64 * half + r;
                                if (row >= g.x.rows()) continue; // pad rows past S, never stored
                                const kittens::bf16 *gate = gates + (long long)g.adaln_index.raw_ptr[row] * g.adaln_table.cols();
                                #pragma unroll
                                for (int n = 0; n < 8; n++) {
                                    const int c = wn + 8 * n + 2 * tid;
                                    auto *xp = reinterpret_cast<kittens::bf16_2 *>(xs.idx(xs.data, make_int2(r, c)));
                                    const float2 cv = __bfloat1622float2(__float22bfloat162_rn(make_float2(alpha * acc[m][n][2 * h], alpha * acc[m][n][2 * h + 1])));
                                    const float2 gv = __bfloat1622float2(*reinterpret_cast<const kittens::bf16_2 *>(gate + 8 * n));
                                    const float2 xv = __bfloat1622float2(*xp);
                                    *xp = __float22bfloat162_rn(make_float2(xv.x + gv.x * cv.x, xv.y + gv.y * cv.y));
                                }
                            }
                    }
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // writes visible to the TMA store
                    __syncwarp();
                    kittens::warp::arrive(s.semaphores()[half == 0 ? OUT_FULL : OUT_FULL1]);
                }
                return;
            }
            s.wait_page_ready(s.pid(OUT_LID));
            auto &out = *reinterpret_cast<kittens::st_bf<64, 128> *>(s.pages[s.pid(OUT_LID)].data);
            kittens::rt_fl<16, 64> act; // FC1: SwiGLU of tile rows 16w..16w+15, kept until both halves are done
            for (int half = 0; half < 2; half++) {
                if (half == 1) kittens::wait(s.semaphores()[OUT_EMPTY], 0); // storer done with half 0
                if (wm / 64 == half) { // warps 0, 1, 4, 5 own rows 0-63; 2, 3, 6, 7 own rows 64-127
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        #pragma unroll
                        for (int n = 0; n < 8; n++)
                            #pragma unroll
                            for (int h = 0; h < 2; h++) { // h = 0: row gid, 1: row gid + 8
                                const int r = wm % 64 + 16 * m + gid + 8 * h, c = wn + 8 * n + 2 * tid;
                                float2 v = make_float2(alpha * acc[m][n][2 * h], alpha * acc[m][n][2 * h + 1]);
                                *reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(r, c))) = __float22bfloat162_rn(v);
                            }
                }
                if constexpr (OPCODE == OPCODE_GEMM_QKV) {
                    qk_norm_rope(g, s, out, half);
                    if (s.instruction()[4] & FUSE_POOL_QUANT) pool_quant(g, s, out, half);
                }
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
                kittens::warp::arrive(s.semaphores()[OUT_FULL]); // all 8 warps arrive each half
            }
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int out_pid = s.pid(OUT_LID);
            s.wait_page_ready(out_pid);
            auto &out = *reinterpret_cast<kittens::st_bf<64, 128> *>(s.pages[out_pid].data);
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            for (int half = 0; half < 2; half++) {
                if (RESIDUAL && half == 1) kittens::wait(s.semaphores()[OUT_FULL1], 0);
                else kittens::wait(s.semaphores()[OUT_FULL], half); // all 8 warps staged this half
                if (kittens::laneid() == 0) {
                    if constexpr (OPCODE == OPCODE_GEMM_QKV) { // col_tile = section * 56 + head
                        const int section = col_tile / H3_NUM_ATTENTION_HEADS, head = col_tile % H3_NUM_ATTENTION_HEADS;
                        auto &dst = section == 0 ? g.q : section == 1 ? g.k : section == 2 ? g.v : g.gate;
                        if (section == 3 || !(s.instruction()[4] & SKIP_QKV_STORE))
                            kittens::tma::store_async(dst, out, {0, 0, 2 * row_tile + half, head});
                    } else if constexpr (RESIDUAL) { // residual updated in place, half 1 from the scales page
                        auto &src = half == 0 ? out : *reinterpret_cast<half_t *>(s.pages[s.pid(SF_LID)].data);
                        kittens::tma::store_async(g.x, src, {0, 0, 2 * row_tile + half, col_tile});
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
                kittens::warp::arrive(s.semaphores()[OUT_EMPTY]); // empty sempahore
            }
            if (kittens::laneid() == 0) {
                kittens::tma::store_async_wait(); // stores landed in global, wait to finish this op
                signal_done(g, s);
            }
            s.warp_finish_page(out_pid, config::NUM_CONSUMER_WARPS); // release output page to the next instruction
            if constexpr (RESIDUAL) s.warp_finish_page(s.pid(SF_LID), config::NUM_CONSUMER_WARPS);
        }
    };
};

using GemmOp = GemmT<OPCODE_GEMM>;
using GemmQkvOp = GemmT<OPCODE_GEMM_QKV>;
using GemmOutOp = GemmT<OPCODE_GEMM_OUT>;
using GemmFc1Op = GemmT<OPCODE_GEMM_FC1>;
using GemmFc2Op = GemmT<OPCODE_GEMM_FC2>;
