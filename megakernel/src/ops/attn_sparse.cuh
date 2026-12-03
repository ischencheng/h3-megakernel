// Block-sparse FP4 attention, a ThunderKittens/megakernel port of SageAttention3's FP4 kernel
// as modified in FastVideo (fastvideo-kernel/attn_qat_infer). Numerics, data layouts and the
// ex2 / pack_fp4x8 / pack_e4m3x2 helpers follow SageAttention3.
// SageAttention3: Copyright (c) 2025 by SageAttention team, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0). Modified for this project.

#pragma once
#include "../h3.cuh"
#include "gemm.cuh"

struct AttnSparseOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_ATTN_SPARSE;
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1;  // 4 for KVKV, 1 for Q and store
    static constexpr int KV_STAGES = INPUT_PAGES / 2;
    static constexpr int K_FULL = 0,                           // semaphore names
                         V_FULL = KV_STAGES,
                         KV_EMPTY = 2 * KV_STAGES,
                         Q_FULL = 3 * KV_STAGES,
                         Q_FREE = Q_FULL + 1,
                         OUT_FULL = Q_FULL + 2,
                         OUT_EMPTY = Q_FULL + 3,
                         NUM_SEMAPHORES = Q_FULL + 4;
    static constexpr int SF_OFFSET = 8192;  // byte offset of the scales within a page, after the 8 KB tile
    static constexpr float FP4_SCALE_LOG2 = -2.584962500721156f;

    using tile_t = kittens::st_fp8e4m3<128, H3_HEAD_DIM / 2>;
    using sf_t = kittens::sv_bf<256>;

    /* offset helpers */
    __device__ static inline constexpr int sf_offset(int r, int chunk) {
        return SF_OFFSET + (r / 64) * 512 + chunk * 256 + (r % 16) * 16 + ((r % 64) / 16) * 4;
    }

    __device__ static inline uint32_t frag_offset(int frag_row, int frag_col, int chunk, int half) {
        return frag_row * 64 + 4 * frag_col + (((2 * chunk + half) ^ ((frag_row >> 1) & 3)) << 4);
    }

    __device__ static inline constexpr int mask_col(int n, int c) {
        return 32 * ((n / 4) & 1) + 2 * (n % 4) + c;
    }

    // loads 4 bytes from 32 bit addr
    __device__ static inline uint32_t lds(uint32_t addr) {
        uint32_t v;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
        return v;
    }

    // 2^x for softmax
    __device__ static inline float ex2(float x) {
        float y;
        asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }

    // 8 floats -> 4 bytes of 2 fp4 values each -> 1 uint32 
    __device__ static inline uint32_t pack_fp4x8(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        uint32_t out;
        asm volatile("{\n"
                     ".reg .b8 b0, b1, b2, b3;\n"
                     "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                     "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                     "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
                     "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
                     "mov.b32 %0, {b0, b1, b2, b3};\n"
                     "}"
                     : "=r"(out) : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7));
        return out;
    }

    // 2 floats -> 2 fp8 e4m3 bytes
    __device__ static inline uint32_t pack_e4m3x2(float lo, float hi) {
        uint16_t out;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(lo), "f"(hi));
        return out;
    }

    __device__ static inline uint32_t p_scale_frag(float s0, float s1, int frag_col) {
        const uint32_t mine = pack_e4m3x2(s0, s1);
        const uint32_t peer = __shfl_xor_sync(0xffffffff, mine, 2);
        const uint32_t lo = (frag_col & 2) ? peer : mine, hi = (frag_col & 2) ? mine : peer;
        return (lo & 0xFF) | (hi & 0xFF) << 8 | (lo >> 8) << 16 | (hi >> 8) << 24;
    }

    // ldmatrix.x4 address of this lane for a pair of 8-row B fragments (rows 8n.., 8n + 8..) of one 32-byte chunk:
    // matrices = (n, bytes 0-15), (n, bytes 16-31), (n + 1, 0-15), (n + 1, 16-31) = b0, b1 of n, b0, b1 of n + 1;
    // lane L reads row 8 * (L >> 4) + (L & 7), 16-byte unit 2 * chunk + ((L >> 3) & 1), in the 64-byte swizzle of frag_offset
    __device__ static inline uint32_t ldsm_offset(int lane, int chunk) {
        const int row = 8 * (lane >> 4) + (lane & 7);
        return row * 64 + (((2 * chunk + ((lane >> 3) & 1)) ^ ((row >> 1) & 3)) << 4);
    }

    // used for S = QK^T and O += PV^T, on the 8-row blocks n in [N0, N1) (QK of one 64-key half: [0, 8) or [8, 16)).
    // b_ldsm = ldsm_offset(lane, chunk); scales of rows 8n + frag_row for n, n + 2, n + 4, n + 6 are the 4 consecutive
    // words at sf_offset(8n) (n = 0, 1, 8, 9), so one 128-bit load covers 4 MMAs
    template <int N0 = 0, int N1 = 16>
    __device__ static inline void mma_row(float (&acc)[16][2][2], const uint32_t (&a)[4], uint32_t a_scale, uint32_t b_smem,
                                          uint32_t b_ldsm, uint32_t sf_lane, int chunk) {
        uint32_t b_scale[16];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int n = (g & 1) + 8 * (g >> 1); // 0, 1, 8, 9
            if (n < N0 || n >= N1) continue;
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b_scale[n]), "=r"(b_scale[n + 2]), "=r"(b_scale[n + 4]), "=r"(b_scale[n + 6])
                         : "r"(b_smem + sf_lane + sf_offset(8 * n, chunk)));
        }
        #pragma unroll
        for (int p = N0 / 2; p < N1 / 2; ++p) {
            uint32_t b[4];
            ldsm_x4(b, b_smem + b_ldsm + 1024 * p);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = 2 * p + j;
                fp4_mma::fma(acc[n][0][0], acc[n][0][1], acc[n][1][0], acc[n][1][1], a[0], a[1], a[2], a[3], b[2 * j],
                             b[2 * j + 1], acc[n][0][0], acc[n][0][1], acc[n][1][0], acc[n][1][1], a_scale, b_scale[n]);
            }
        }
    }

    // 1 controller warp. these two functions are run after megakernel::controller::main_loop()
    struct controller {
        // calculates the release order of the pages for the NEXT instruction's controller to start loading into those pages asap
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            if (query == INPUT_PAGES) return INPUT_PAGES;
            // VSA_SELECT may still be writing this count: any value gives a valid page order, but all lanes must use the same one
            const int count = __shfl_sync((1u << INPUT_PAGES) - 1, g.q2k_num[{0, 0, instruction[1], instruction[2]}], 0);
            const int num_blocks = max(count, 1);  // always 0,1,2,3 (audio), then whatever top k chose
            const int last_stage = (num_blocks - 1) % KV_STAGES;
            return (2 * (last_stage + 1) + query) % INPUT_PAGES;
        }

        // these semaphores are the mechanism for inter-warp synchronization
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < KV_STAGES; ++i) {
                // waited on by consumers. loader signals that the K tiles are loaded into smem via tma, and the consumers can start calculating
                kittens::init_semaphore(s.semaphores()[K_FULL + i], 1);
                // waited on by consumers. loader signals that the V tiles are loaded into smem via tma, and the consumers can start calculating
                kittens::init_semaphore(s.semaphores()[V_FULL + i], 1);
                // waited on by loader. all 8 consumers signal that they are done with this stage
                kittens::init_semaphore(s.semaphores()[KV_EMPTY + i], config::NUM_CONSUMER_WARPS * kittens::WARP_THREADS);
            }
            // waited on by consumers. loader signals that the Q tile is loaded via tma, and the consumers can start calculating
            kittens::init_semaphore(s.semaphores()[Q_FULL], 1);
            // waited on by consumers. other consumers signal that their Q subtile has been copied to registers, and page 5 can be rewritten with O
            kittens::init_semaphore(s.semaphores()[Q_FREE], config::NUM_CONSUMER_WARPS);
            // waited on by storer. all 8 consumers signal that one half of O has been written into page 5, and the storer can store back to globals
            kittens::init_semaphore(s.semaphores()[OUT_FULL], config::NUM_CONSUMER_WARPS);
            // waited on by consumers. the storer signals that it's done writing the first half of O to gmem, and the consumers can write the second half
            kittens::init_semaphore(s.semaphores()[OUT_EMPTY], 1);
            return NUM_SEMAPHORES;
        }
    };

    // 1 loader warp (only one thread)
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;  // a single thread does all of this!
            wait_for_producers(g, s);
            const int head = s.instruction()[1], q_block = s.instruction()[2];  // this SM operates on the 128 rows starting at head, q_block
            const int num_blocks = g.q2k_num[{0, 0, head, q_block}];  // always 0,1,2,3 (audio), then whatever top k chose
            const int kv_blocks = g.attn_q.rows() / 128;  // always 334, padded S (42752) / 128

            auto load_q = [&]() {
                const int q_pid = s.pid(INPUT_PAGES);
                s.wait_page_ready(q_pid);
                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[q_pid].data);
                auto &q = *reinterpret_cast<tile_t *>(page);
                auto &sf0 = *reinterpret_cast<sf_t *>(page + SF_OFFSET);
                auto &sf1 = *reinterpret_cast<sf_t *>(page + SF_OFFSET + 512);
                kittens::tma::expect(s.semaphores()[Q_FULL], q, sf0, sf1);
                megakernel::tma::load_async(q, g.attn_q, {0, head, q_block, 0}, s.semaphores()[Q_FULL]);
                megakernel::tma::load_async(sf0, g.attn_q_scales, {0, 0, 2 * (head * kv_blocks + q_block), 0}, s.semaphores()[Q_FULL]);
                megakernel::tma::load_async(sf1, g.attn_q_scales, {0, 0, 2 * (head * kv_blocks + q_block) + 1, 0}, s.semaphores()[Q_FULL]);
            };

            for (int i = 0; i < num_blocks; ++i) {
                if (i == KV_STAGES) load_q();  // load in Q 3rd (into page 5)
                const int stage = i % KV_STAGES;
                const int kv = g.q2k_idx[{0, head, q_block, num_blocks - 1 - i}];  // which specific kv blocks?
                const int k_pid = s.pid(2 * stage), v_pid = s.pid(2 * stage + 1);

                // we need to wait for the PREVIOUS instruction on this SM to free up these smem pages for the loader to tma into for the first K,V
                if (i < KV_STAGES) {
                    s.wait_page_ready(k_pid);
                    s.wait_page_ready(v_pid);
                }
                // otherwise, we're waiting on this instruction's own consumer warps to release that semaphore (technically a spin wait)
                else kittens::wait(s.semaphores()[KV_EMPTY + stage], (i / KV_STAGES - 1) & 1);

                // tma k (and scales) into the 1st or 3rd smem page
                uint8_t *k_page = reinterpret_cast<uint8_t *>(s.pages[k_pid].data);
                auto &k = *reinterpret_cast<tile_t *>(k_page);
                auto &k_sf0 = *reinterpret_cast<sf_t *>(k_page + SF_OFFSET);
                auto &k_sf1 = *reinterpret_cast<sf_t *>(k_page + SF_OFFSET + 512);
                kittens::tma::expect(s.semaphores()[K_FULL + stage], k, k_sf0, k_sf1);
                megakernel::tma::load_async(k, g.attn_k, {0, head, kv, 0}, s.semaphores()[K_FULL + stage]);
                megakernel::tma::load_async(k_sf0, g.attn_k_scales, {0, 0, 2 * (head * kv_blocks + kv), 0}, s.semaphores()[K_FULL + stage]);
                megakernel::tma::load_async(k_sf1, g.attn_k_scales, {0, 0, 2 * (head * kv_blocks + kv) + 1, 0}, s.semaphores()[K_FULL + stage]);

                // tma v (and scales) into the 2nd or 4th smem page
                uint8_t *v_page = reinterpret_cast<uint8_t *>(s.pages[v_pid].data);
                auto &v = *reinterpret_cast<tile_t *>(v_page);
                auto &v_sf0 = *reinterpret_cast<sf_t *>(v_page + SF_OFFSET);
                auto &v_sf1 = *reinterpret_cast<sf_t *>(v_page + SF_OFFSET + 512);
                kittens::tma::expect(s.semaphores()[V_FULL + stage], v, v_sf0, v_sf1);
                megakernel::tma::load_async(v, g.attn_vt, {0, head, 0, kv}, s.semaphores()[V_FULL + stage]);
                megakernel::tma::load_async(v_sf0, g.attn_vt_scales, {0, 0, 2 * head * kv_blocks + kv, 0}, s.semaphores()[V_FULL + stage]);
                megakernel::tma::load_async(v_sf1, g.attn_vt_scales, {0, 0, (2 * head + 1) * kv_blocks + kv, 0}, s.semaphores()[V_FULL + stage]);
            }

            // load Q into the last (5th) smem page
            if (num_blocks <= KV_STAGES) load_q();
        }
    };

    // 8 consumer warps
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int warp = kittens::warpid(), lane = kittens::laneid();  // get the thread's warp and lane
            const int frag_row = lane / 4, frag_col = lane % 4;
            const int head = s.instruction()[1], q_block = s.instruction()[2];
            const float scale_log2 = __int_as_float(s.instruction()[3]);
            kittens::wait(s.semaphores()[Q_FULL], 0);  // the loader waited for VSA_SELECT before loading Q, so q2k_num is final
            const int num_blocks = g.q2k_num[{0, 0, head, q_block}];  // how many k blocks are we multiplying against? its not all of them (dense) - depends on the sparsity
            const int row_half = warp / 4;

            // edge case
            for (int stage = num_blocks; stage < KV_STAGES; ++stage) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    s.wait_page_ready(s.pid(2 * stage + p));
                    s.warp_finish_page(s.pid(2 * stage + p), 1);
                }
            }

            // load in this warp's 16 rows of fp4 Q (16 * 8 consumers = 128, the whole SM's tile) and its scales
            uint8_t *q_page = reinterpret_cast<uint8_t *>(s.pages[s.pid(INPUT_PAGES)].data);  // get the start addr of the whole 128x64 fp4 Q tile, interpret it as uint8
            auto &qt = *reinterpret_cast<tile_t *>(q_page);
            uint32_t q_frag[2][4], q_scale[2];  // q_frag is the portion of the Q tile this thread is responsible for: 2*4*8 fp4 values. q_scale is the 2*4 fp8 scales.
            #pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg)
                    q_frag[chunk][reg] = *reinterpret_cast<uint32_t *>(qt.idx(qt.data, make_int2(16 * warp + frag_row + 8 * (reg & 1), 32 * chunk + 16 * (reg >> 1) + 4 * frag_col)));
                q_scale[chunk] = *reinterpret_cast<uint32_t *>(q_page + sf_offset(16 * warp + frag_row + 8 * (lane % 2), chunk));
            }
            __syncwarp();
            kittens::warp::arrive(s.semaphores()[Q_FREE]);  // Q is now in registers

            // set up online softmax counters
            float output[16][2][2] = {};
            float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.f, 0.f};
            const uint32_t frag[2] = {ldsm_offset(lane, 0), ldsm_offset(lane, 1)};  // ldmatrix addresses, swizzled
            const uint32_t sf_lane = frag_row * 16;
            uint32_t k_smem[KV_STAGES], v_smem[KV_STAGES]; // the stages' pages are fixed for the instruction
            #pragma unroll
            for (int st = 0; st < KV_STAGES; ++st) {
                k_smem[st] = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[s.pid(2 * st)].data));
                v_smem[st] = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[s.pid(2 * st + 1)].data));
            }

            // the list entry of block i: key block, quarter mask and the valid keys of its halves; read one block ahead
            const int *list_idx = &g.q2k_idx[{0, head, q_block, 0}];
            const uint8_t *list_quad = reinterpret_cast<const uint8_t *>(&g.q2k_quad[{0, head, q_block, 0}]);
            const int *kv_valid = &g.kv_valid[{0, 0, 0, 0}];
            int next_kv = 0, next_quad = 0, next_valid0 = 0, next_valid1 = 0;
            auto fetch = [&](int i) { // list position num_blocks - 1 - i
                next_kv = list_idx[num_blocks - 1 - i];
                next_quad = list_quad[num_blocks - 1 - i];
                next_valid0 = kv_valid[2 * next_kv];
                next_valid1 = kv_valid[2 * next_kv + 1];
            };
            if (num_blocks > 0) fetch(0);

            // one listed block with the key halves HALVES (bit 0: keys 0-63, bit 1: keys 64-127) of this warp's rows.
            // An unselected half is not computed: the kernel used to mask it to -inf, which leaves the max, the row
            // sum (ex2(-inf) = +0) and the selected half's P unchanged, and its P chunk was never multiplied
            auto visit = [&]<int HALVES>(int stage, int phase, bool last_use, int quarter_mask, int valid0, int valid1) {
                constexpr int N0 = HALVES == 2 ? 8 : 0, N1 = HALVES == 1 ? 8 : 16; // 8-key blocks n of the selected halves
                constexpr int G0 = N0 / 4, G1 = N1 / 4;                            // 16-key groups
                static_assert(KV_STAGES == 2);
                const uint32_t ks = stage ? k_smem[1] : k_smem[0], vs = stage ? v_smem[1] : v_smem[0]; // no runtime index
                kittens::wait(s.semaphores()[K_FULL + stage], phase);
                float score[16][2][2] = {};
                #pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk)
                    mma_row<N0, N1>(score, q_frag[chunk], q_scale[chunk], ks, frag[chunk], sf_lane, chunk);
                fence_reads_before_tma();
                if (last_use) s.warp_finish_page(s.pid(2 * stage), 1);

                // mask the keys past the valid ones of a selected half
                if (((HALVES & 1) && valid0 != 64) || ((HALVES & 2) && valid1 != 64)) {
                    const int limit0 = valid0 - 8 * frag_col, limit1 = valid1 - 8 * frag_col;
                    #pragma unroll
                    for (int n = N0; n < N1; ++n)
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                if (mask_col(n, c) >= (n >= 8 ? limit1 : limit0)) score[n][r][c] = -INFINITY;
                }

                // perform online softmax operations
                float group_scale[2][4], rescale[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    // m_i <- max(m_{i-1}, x_i)
                    float group_max[4], new_max = row_max[r];
                    #pragma unroll
                    for (int group = G0; group < G1; ++group) {
                        group_max[group] = -INFINITY;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            group_max[group] = fmaxf(group_max[group], fmaxf(score[4 * group + j][r][0], score[4 * group + j][r][1]));
                        group_max[group] = fmaxf(group_max[group], __shfl_xor_sync(0xffffffff, group_max[group], 1));
                        new_max = fmaxf(new_max, group_max[group]);
                    }

                    // d'_i <- d'_{i-1} * e^{m_{i-1}−m_i} + e^{x_i−m_i}
                    new_max = fmaxf(new_max, __shfl_xor_sync(0xffffffff, new_max, 2));
                    rescale[r] = ex2((row_max[r] - new_max) * scale_log2);
                    row_max[r] = new_max;
                    const float max_scaled = new_max * scale_log2;
                    row_sum[r] *= rescale[r];
                    #pragma unroll
                    for (int n = N0; n < N1; ++n)
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            score[n][r][c] = ex2(score[n][r][c] * scale_log2 - max_scaled);
                            row_sum[r] += score[n][r][c];
                        }
                    // get the quantization scale; divide as __fdividef does, x * rcp.approx(gs): its guards are for a
                    // divisor above 2^126 or denormal, and gs = 2^(... + log2(1/6)) <= 1/6 comes from ex2.approx.ftz
                    #pragma unroll
                    for (int group = G0; group < G1; ++group) {
                        group_scale[r][group] = ex2(group_max[group] * scale_log2 - max_scaled + FP4_SCALE_LOG2);
                        float inv;
                        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(group_scale[r][group]));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                score[4 * group + j][r][c] = score[4 * group + j][r][c] * inv;
                    }
                }

                // final online softmax step: O *= exp(old_max − new_max)
                #pragma unroll
                for (int n = 0; n < 16; ++n)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                        #pragma unroll
                        for (int c = 0; c < 2; ++c)
                            output[n][r][c] *= rescale[r];

                // P is (almost) complete, now multiply with the V_tile
                kittens::wait(s.semaphores()[V_FULL + stage], phase);
                #pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk) {
                    if (!((HALVES >> chunk) & 1)) continue;
                    uint32_t p_frag[4];
                    #pragma unroll
                    for (int reg = 0; reg < 4; ++reg) {
                        const int group = 2 * chunk + (reg >> 1), r = reg & 1;
                        p_frag[reg] = pack_fp4x8(score[4 * group][r][0],
                                                 score[4 * group][r][1],
                                                 score[4 * group + 1][r][0],
                                                 score[4 * group + 1][r][1],
                                                 score[4 * group + 2][r][0],
                                                 score[4 * group + 2][r][1],
                                                 score[4 * group + 3][r][0],
                                                 score[4 * group + 3][r][1]);
                    }
                    // select, not group_scale[frag_col & 1]: a runtime index would put the array in local memory
                    const float s0 = (frag_col & 1) ? group_scale[1][2 * chunk] : group_scale[0][2 * chunk];
                    const float s1 = (frag_col & 1) ? group_scale[1][2 * chunk + 1] : group_scale[0][2 * chunk + 1];
                    const uint32_t p_scale = p_scale_frag(s0, s1, frag_col);
                    mma_row(output, p_frag, p_scale, vs, frag[chunk], sf_lane, chunk);
                }
                fence_reads_before_tma();
                arrive_all(s.semaphores()[KV_EMPTY + stage]);
                if (last_use) s.warp_finish_page(s.pid(2 * stage + 1), 1);
            };

            // for every K block we're going to multiply by...
            for (int i = 0; i < num_blocks; ++i) {
                const int stage = i % KV_STAGES, phase = (i / KV_STAGES) & 1;
                const int quarter_mask = next_quad, valid0 = next_valid0, valid1 = next_valid1;
                if (i + 1 < num_blocks) fetch(i + 1);
                const int my_quarters = (quarter_mask >> (2 * row_half)) & 3;
                const bool last_use = i >= num_blocks - KV_STAGES;
                switch (my_quarters) {
                case 1: visit.template operator()<1>(stage, phase, last_use, quarter_mask, valid0, valid1); break;
                case 2: visit.template operator()<2>(stage, phase, last_use, quarter_mask, valid0, valid1); break;
                case 3: visit.template operator()<3>(stage, phase, last_use, quarter_mask, valid0, valid1); break;
                default: // nothing selected for these rows. Wait for K before arriving: K_FULL of block i completes only after
                    // KV_EMPTY of block i - 2 did, so a warp that skips many blocks cannot arrive twice in one phase of
                    // KV_EMPTY; V is not needed, the warps that use it wait for it before they arrive
                    kittens::wait(s.semaphores()[K_FULL + stage], phase);
                    arrive_all(s.semaphores()[KV_EMPTY + stage]);
                    if (last_use) {
                        s.warp_finish_page(s.pid(2 * stage), 1);
                        s.warp_finish_page(s.pid(2 * stage + 1), 1);
                    }
                }
            }

            // final calculation: O = O / row_sum
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float sum = row_sum[r];
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                const float inv = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
                #pragma unroll
                for (int n = 0; n < 16; ++n)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c)
                        output[n][r][c] *= inv;
            }

            // turn O from fp32 -> bf16 and write to smem
            kittens::wait(s.semaphores()[Q_FREE], 0);
            auto &out = *reinterpret_cast<kittens::st_bf<64, H3_HEAD_DIM> *>(q_page);
            for (int half = 0; half < 2; ++half) {
                if (half == 1) kittens::wait(s.semaphores()[OUT_EMPTY], 0);
                if (row_half == half) {
                    #pragma unroll
                    for (int n = 0; n < 16; ++n)
                        #pragma unroll
                        for (int row8 = 0; row8 < 2; ++row8) {
                            const int row = 16 * (warp % 4) + frag_row + 8 * row8, col = 8 * n + 2 * frag_col;
                            *reinterpret_cast<kittens::bf16_2 *>(out.idx(out.data, make_int2(row, col))) =
                                __floats2bfloat162_rn(output[n][row8][0], output[n][row8][1]);
                        }
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[OUT_FULL]);
            }
        }
    };

    // 1 storer warp (similar to loader, only one thread)
    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int out_pid = s.pid(INPUT_PAGES);
            s.wait_page_ready(out_pid);
            auto &out = *reinterpret_cast<kittens::st_bf<64, H3_HEAD_DIM> *>(s.pages[out_pid].data);
            const int head = s.instruction()[1], q_block = s.instruction()[2];
            // for both halves of O...
            for (int half = 0; half < 2; ++half) {
                kittens::wait(s.semaphores()[OUT_FULL], half);  // wait for consumers to write
                if (kittens::laneid() == 0) {
                    kittens::tma::store_async(g.attn_out, out, {0, head, 2 * q_block + half, 0});
                    kittens::tma::store_async_read_wait();
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[OUT_EMPTY]);  // signal that its empty
            }
            if (kittens::laneid() == 0) {
                kittens::tma::store_async_wait();
                signal_done(g, s);
            }
            s.warp_finish_page(out_pid, config::NUM_CONSUMER_WARPS);
        }
    };
};
