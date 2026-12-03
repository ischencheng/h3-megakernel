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
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1;  // one K, V stage per page, 1 for Q, the scales and store
    static constexpr int KV_STAGES = INPUT_PAGES;
    static constexpr int K_FULL = 0,                           // semaphore names
                         V_FULL = KV_STAGES,
                         KV_EMPTY = 2 * KV_STAGES,
                         Q_FULL = 3 * KV_STAGES,
                         Q_FREE = Q_FULL + 1,
                         OUT_FULL = Q_FULL + 2,
                         OUT_EMPTY = Q_FULL + 3,
                         NUM_SEMAPHORES = Q_FULL + 4;
    static constexpr int V_OFFSET = 8192;   // a stage's page: the 8 KB K tile, then the 8 KB V tile
    static constexpr int SF_STAGE = 8192;   // the Q page: the 8 KB Q tile, then 2 KB of K, V scales per stage
    static constexpr int SF_BYTES = 2048;
    static constexpr float FP4_SCALE_LOG2 = -2.584962500721156f;

    using tile_t = kittens::st_fp8e4m3<128, H3_HEAD_DIM / 2>;
    using sf_t = kittens::sv_bf<256>;

    /* offset helpers */
    // byte offset of row r's scales for this 64 byte chunk, within the 1 KB of a 128 row tile's scales
    __device__ static inline constexpr int sf_offset(int r, int chunk) {
        return (r / 64) * 512 + chunk * 256 + (r % 16) * 16 + ((r % 64) / 16) * 4;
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

    // 4 8x8 b16 matrices from 4 row addresses per 8 lanes
    __device__ static inline void ldsm4(uint32_t (&r)[4], uint32_t addr) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
    }

    __device__ static inline uint4 lds4(uint32_t addr) {
        uint4 v;
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
        return v;
    }

    // this lane's ldmatrix row address: matrix j = lane / 8 is n tile n + j / 2, 16 byte half j % 2 of the chunk
    __device__ static inline uint32_t ldsm_offset(int lane, int chunk) {
        return frag_offset(lane % 8, 0, chunk, (lane / 8) & 1) + 512 * (lane / 16);
    }

    // used for S = QK^T and O += PV^T. b_lane from ldsm_offset, sf_lane = 16 * frag_row
    __device__ static inline void mma_row(float (&acc)[16][2][2], const uint32_t (&a)[4], uint32_t a_scale, uint32_t b_smem,
                                          uint32_t b_lane, uint32_t sf_smem, uint32_t sf_lane, int chunk) {
        // sf_offset(8n, chunk): n = 8 o + 2 q + p is word q of the 16 bytes at 512 o + 128 p
        #pragma unroll
        for (int o = 0; o < 2; ++o) {
            uint32_t b_scale[8];
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 v = lds4(sf_smem + 512 * o + 256 * chunk + 128 * p + sf_lane);
                b_scale[p] = v.x, b_scale[2 + p] = v.y, b_scale[4 + p] = v.z, b_scale[6 + p] = v.w;
            }
            #pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldsm4(b, b_smem + b_lane + 512 * (8 * o + n));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float (&c)[2][2] = acc[8 * o + n + h];
                    fp4_mma::fma(c[0][0], c[0][1], c[1][0], c[1][1], a[0], a[1], a[2], a[3], b[2 * h], b[2 * h + 1],
                                 c[0][0], c[0][1], c[1][0], c[1][1], a_scale, b_scale[n + h]);
                }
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
            return (last_stage + 1 + query) % INPUT_PAGES;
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
                kittens::init_semaphore(s.semaphores()[KV_EMPTY + i], config::NUM_CONSUMER_WARPS);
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
            const int q_pid = s.pid(INPUT_PAGES);
            uint8_t *q_page = reinterpret_cast<uint8_t *>(s.pages[q_pid].data);
            int kvs[KV_STAGES];

            // K and V tiles into the stage's page; each semaphore also expects the tile's scales
            auto load_tiles = [&](int i, int kv) {
                const int stage = i % KV_STAGES;
                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[s.pid(stage)].data);
                auto &k = *reinterpret_cast<tile_t *>(page);
                auto &v = *reinterpret_cast<tile_t *>(page + V_OFFSET);
                kittens::tma::expect_bytes(s.semaphores()[K_FULL + stage], sizeof(tile_t) + 2 * sizeof(sf_t));
                megakernel::tma::load_async(k, g.attn_k, {0, head, kv, 0}, s.semaphores()[K_FULL + stage]);
                kittens::tma::expect_bytes(s.semaphores()[V_FULL + stage], sizeof(tile_t) + 2 * sizeof(sf_t));
                megakernel::tma::load_async(v, g.attn_vt, {0, head, 0, kv}, s.semaphores()[V_FULL + stage]);
            };
            // their scales into the Q page
            auto load_scales = [&](int i, int kv) {
                const int stage = i % KV_STAGES;
                uint8_t *sf = q_page + SF_STAGE + SF_BYTES * stage;
                auto &k_sf0 = *reinterpret_cast<sf_t *>(sf), &k_sf1 = *reinterpret_cast<sf_t *>(sf + 512);
                auto &v_sf0 = *reinterpret_cast<sf_t *>(sf + 1024), &v_sf1 = *reinterpret_cast<sf_t *>(sf + 1536);
                megakernel::tma::load_async(k_sf0, g.attn_k_scales, {0, 0, 2 * (head * kv_blocks + kv), 0}, s.semaphores()[K_FULL + stage]);
                megakernel::tma::load_async(k_sf1, g.attn_k_scales, {0, 0, 2 * (head * kv_blocks + kv) + 1, 0}, s.semaphores()[K_FULL + stage]);
                megakernel::tma::load_async(v_sf0, g.attn_vt_scales, {0, 0, 2 * head * kv_blocks + kv, 0}, s.semaphores()[V_FULL + stage]);
                megakernel::tma::load_async(v_sf1, g.attn_vt_scales, {0, 0, (2 * head + 1) * kv_blocks + kv, 0}, s.semaphores()[V_FULL + stage]);
            };
            auto kv_at = [&](int i) { return g.q2k_idx[{0, head, q_block, num_blocks - 1 - i}]; };  // which specific kv blocks?

            // the previous instruction frees the stage pages before the Q page, so their tiles go first
            const int first = min(num_blocks, KV_STAGES);
            for (int i = 0; i < first; ++i) {
                kvs[i] = kv_at(i);
                // we need to wait for the PREVIOUS instruction on this SM to free up these smem pages for the loader to tma into for the first K,V
                s.wait_page_ready(s.pid(i));
                load_tiles(i, kvs[i]);
            }
            s.wait_page_ready(q_pid);
            auto &q = *reinterpret_cast<tile_t *>(q_page);
            kittens::tma::expect(s.semaphores()[Q_FULL], q);
            megakernel::tma::load_async(q, g.attn_q, {0, head, q_block, 0}, s.semaphores()[Q_FULL]);
            for (int i = 0; i < first; ++i) load_scales(i, kvs[i]);

            // then each stage again once all 8 consumers are done with it
            for (int i = KV_STAGES; i < num_blocks; ++i) {
                const int kv = kv_at(i);
                // otherwise, we're waiting on this instruction's own consumer warps to release that semaphore (technically a spin wait)
                kittens::wait(s.semaphores()[KV_EMPTY + i % KV_STAGES], (i / KV_STAGES - 1) & 1);
                load_tiles(i, kv);
                load_scales(i, kv);
            }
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
                s.wait_page_ready(s.pid(stage));
                s.warp_finish_page(s.pid(stage), 1);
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
            }
            {  // Q's scales straight from global (L2), which leaves the Q page's second half for the K, V scales
                const int row = 16 * warp + frag_row + 8 * (lane % 2), kv_blocks = g.attn_q.rows() / 128;
                const uint8_t *sf = reinterpret_cast<const uint8_t *>(&g.attn_q_scales[{0, 0, 2 * (head * kv_blocks + q_block) + row / 64, 0}]);
                #pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk)
                    q_scale[chunk] = __ldcg(reinterpret_cast<const unsigned int *>(sf + sf_offset(row % 64, chunk)));
            }
            __syncwarp();
            kittens::warp::arrive(s.semaphores()[Q_FREE]);  // Q is now in registers

            // set up online softmax counters
            float output[16][2][2] = {};
            float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.f, 0.f};
            const uint32_t frag[2] = {ldsm_offset(lane, 0), ldsm_offset(lane, 1)};  // swizzled
            const uint32_t sf_lane = frag_row * 16;
            const uint32_t q_smem = static_cast<uint32_t>(__cvta_generic_to_shared(q_page));

            // the block list is read one block ahead, so its loads are not waited on right away
            auto kv_at = [&](int i) { return g.q2k_idx[{0, head, q_block, num_blocks - 1 - i}]; };
            auto quad_at = [&](int i) { return (int)reinterpret_cast<const uint8_t &>(g.q2k_quad[{0, head, q_block, num_blocks - 1 - i}]); };
            int kv_next = num_blocks > 0 ? kv_at(0) : 0, quad_next = num_blocks > 0 ? quad_at(0) : 0;

            // for every K block we're going to multiply by...
            for (int i = 0; i < num_blocks; ++i) {
                const int stage = i % KV_STAGES, phase = (i / KV_STAGES) & 1;
                const int kv = kv_next;
                const int quarter_mask = quad_next;  // finer grained sparsity
                if (i + 1 < num_blocks) kv_next = kv_at(i + 1), quad_next = quad_at(i + 1);
                const int valid0 = g.kv_valid[{0, 0, 0, 2 * kv}], valid1 = g.kv_valid[{0, 0, 0, 2 * kv + 1}];
                const int my_quarters = (quarter_mask >> (2 * row_half)) & 3;
                const int kv_pid = s.pid(stage);
                const uint32_t k_smem = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[kv_pid].data)),
                               v_smem = k_smem + V_OFFSET, k_sf = q_smem + SF_STAGE + SF_BYTES * stage, v_sf = k_sf + 1024;
                const bool last_use = i >= num_blocks - KV_STAGES;

                kittens::wait(s.semaphores()[K_FULL + stage], phase);
                if (my_quarters == 0) {
                    kittens::wait(s.semaphores()[V_FULL + stage], phase);
                    fence_reads_before_tma();
                    __syncwarp();
                    kittens::warp::arrive(s.semaphores()[KV_EMPTY + stage]);
                    if (last_use) s.warp_finish_page(kv_pid, 1);
                    continue;
                }

                // multiply by the K tile
                float score[16][2][2] = {};
                #pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk)
                    mma_row(score, q_frag[chunk], q_scale[chunk], k_smem, frag[chunk], k_sf, sf_lane, chunk);

                // mask step within the Q_tile itself
                if (quarter_mask != 0xF || valid0 != 64 || valid1 != 64) {
                    const int limit0 = ((my_quarters & 1) ? valid0 : 0) - 8 * frag_col;
                    const int limit1 = ((my_quarters & 2) ? valid1 : 0) - 8 * frag_col;
                    #pragma unroll
                    for (int n = 0; n < 16; ++n)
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
                    for (int group = 0; group < 4; ++group) {
                        group_max[group] = -INFINITY;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            group_max[group] = fmaxf(group_max[group], fmaxf(score[4 * group + j][r][0], score[4 * group + j][r][1]));
                        group_max[group] = fmaxf(group_max[group], __shfl_xor_sync(0xffffffff, group_max[group], 1));
                        new_max = fmaxf(new_max, group_max[group]);
                    }

                    // d'_i <- d'_{i-1} * e^{m_{i-1}−m_i} + e^{x_i−m_i}
                    new_max = fmaxf(new_max, __shfl_xor_sync(0xffffffff, new_max, 2));
                    const bool empty = new_max == -INFINITY;  // every key so far masked: keep everything at 0
                    rescale[r] = empty ? 1.f : ex2((row_max[r] - new_max) * scale_log2);
                    row_max[r] = new_max;
                    const float max_scaled = empty ? 0.f : new_max * scale_log2;
                    // p = 2^(x - m) is quantized as p / s with the group scale s = 2^(group max - m) / 6, so
                    // p / s = 2^(x - group max) * 6 straight from one ex2, and the row sum adds s * sum(p / s)
                    float sum = 0.f;
                    #pragma unroll
                    for (int group = 0; group < 4; ++group) {
                        const float group_scaled = group_max[group] == -INFINITY ? 0.f : group_max[group] * scale_log2;
                        // get the quantization scale
                        group_scale[r][group] = ex2(group_max[group] * scale_log2 - max_scaled + FP4_SCALE_LOG2);
                        const float offset = group_scaled + FP4_SCALE_LOG2;
                        float group_sum = 0.f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            #pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                float &x = score[4 * group + j][r][c];
                                x = ex2(fmaf(x, scale_log2, -offset));
                                group_sum += x;
                            }
                        sum = fmaf(group_sum, group_scale[r][group], sum);
                    }
                    row_sum[r] = fmaf(row_sum[r], rescale[r], sum);
                }

                // final online softmax step: O *= exp(old_max − new_max), skipped when no row max in the warp moved
                if (__any_sync(0xffffffff, rescale[0] != 1.f || rescale[1] != 1.f)) {
                    #pragma unroll
                    for (int n = 0; n < 16; ++n)
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 2; ++c)
                                output[n][r][c] *= rescale[r];
                }

                // P is (almost) complete, now multiply with the V_tile
                kittens::wait(s.semaphores()[V_FULL + stage], phase);
                #pragma unroll
                for (int chunk = 0; chunk < 2; ++chunk) {
                    if (!((my_quarters >> chunk) & 1)) continue;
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
                    const uint32_t p_scale = p_scale_frag(group_scale[frag_col & 1][2 * chunk], group_scale[frag_col & 1][2 * chunk + 1], frag_col);
                    mma_row(output, p_frag, p_scale, v_smem, frag[chunk], v_sf, sf_lane, chunk);
                }
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[KV_EMPTY + stage]);
                if (last_use) s.warp_finish_page(kv_pid, 1);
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
            // O goes over the K, V scales: every warp must be done with the last block
            if (num_blocks > 0) kittens::wait(s.semaphores()[KV_EMPTY + (num_blocks - 1) % KV_STAGES], ((num_blocks - 1) / KV_STAGES) & 1);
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
