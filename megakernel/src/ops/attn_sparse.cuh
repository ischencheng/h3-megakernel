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
    // Two independent streams: the 4 warps of row half h (query rows 64h..64h+63) walk the listed key blocks that select
    // any of their quarters, one 64-key half ("unit") at a time. Stream h has the K page (logical 2h) and the V page
    // (2h + 1), each a ring of 3 unit slots; the loader warp fills stream 0 and Q, the launcher warp stream 1.
    // Q is in logical page 4. A half with nothing selected for these rows is never loaded or computed
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1;  // 4 for the two streams' K and V, 1 for Q
    static constexpr int SLOTS = 3, UNIT = 4608;               // per page: 3 x (4 KB tile + 512 B scales)
    static constexpr int K_FULL = 0, V_FULL = 1, K_EMPTY = 2, V_EMPTY = 3; // semaphore kinds, per stream and slot
    static constexpr int Q_FULL = 2 * 4 * SLOTS, NUM_SEMAPHORES = Q_FULL + 1;
    __device__ static inline constexpr int sem(int stream, int kind, int slot) { return (4 * stream + kind) * SLOTS + slot; }
    static constexpr int SF_OFFSET = 8192;  // byte offset of the scales within the Q page, after the 8 KB tile
    static constexpr float FP4_SCALE_LOG2 = -2.584962500721156f;

    using tile_t = kittens::st_fp8e4m3<128, H3_HEAD_DIM / 2>;  // Q
    using k_half_t = kittens::st_fp8e4m3<64, H3_HEAD_DIM / 2>; // 64 keys x 128 dims, 64-byte swizzle as Q
    using v_half_t = kittens::st_fp8e4m3<H3_HEAD_DIM, 32>;     // 128 dims x 64 keys of V^T, 32-byte swizzle
    using sf_t = kittens::sv_bf<256>;
    using sf_half_t = kittens::sv_bf<128>;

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

    // S += Q K^T for the 8 key blocks of one K unit (keys 64 h_k .. of the block), into score n = N0 + 0..7.
    // b_ldsm = ldsm_offset(lane, chunk) (64-byte rows); the unit's scales are one 512-byte vector at +4096, the original
    // block-tile layout with r / 64 = 0: words of keys 8n + frag_row for local n, n + 2, n + 4, n + 6 are consecutive
    template <int N0>
    __device__ static inline void qk_unit(float (&acc)[16][2][2], const uint32_t (&a)[4], uint32_t a_scale, uint32_t unit,
                                          uint32_t b_ldsm, uint32_t sf_lane, int chunk) {
        uint32_t b_scale[8];
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b_scale[n]), "=r"(b_scale[n + 2]), "=r"(b_scale[n + 4]), "=r"(b_scale[n + 6])
                         : "r"(unit + 4096 + sf_lane + chunk * 256 + (8 * n % 16) * 16));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t b[4];
            ldsm_x4(b, unit + b_ldsm + 1024 * p);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = 2 * p + j;
                float *d = acc[N0 + n][0];
                fp4_mma::fma(d[0], d[1], acc[N0 + n][1][0], acc[N0 + n][1][1], a[0], a[1], a[2], a[3], b[2 * j], b[2 * j + 1],
                             d[0], d[1], acc[N0 + n][1][0], acc[N0 + n][1][1], a_scale, b_scale[n]);
            }
        }
    }

    // O += P V for one V unit (the 64 keys of a key half): 128 dims x 32 bytes, 32-byte swizzle as GemmT's B, so lane L
    // reads dims 8 (2p + (L >> 4)) + (L & 7), bytes 16 ((L >> 3) & 1). Scales: dims 0-63 at +4096, 64-127 at +4352,
    // each the key half's 256 bytes of the block layout: dim r at (r % 16) * 16 + ((r % 64) / 16) * 4
    __device__ static inline void pv_unit(float (&acc)[16][2][2], const uint32_t (&a)[4], uint32_t a_scale, uint32_t unit,
                                          uint32_t v_ldsm, uint32_t sf_lane) {
        uint32_t b_scale[16];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int n = (g & 1) + 8 * (g >> 1); // 0, 1, 8, 9
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(b_scale[n]), "=r"(b_scale[n + 2]), "=r"(b_scale[n + 4]), "=r"(b_scale[n + 6])
                         : "r"(unit + 4096 + (n / 8) * 256 + sf_lane + (8 * n % 16) * 16));
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t b[4];
            ldsm_x4(b, unit + v_ldsm + 512 * p);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = 2 * p + j;
                fp4_mma::fma(acc[n][0][0], acc[n][0][1], acc[n][1][0], acc[n][1][1], a[0], a[1], a[2], a[3], b[2 * j],
                             b[2 * j + 1], acc[n][0][0], acc[n][0][1], acc[n][1][0], acc[n][1][1], a_scale, b_scale[n]);
            }
        }
    }

    static_assert(config::SETMAXNREG, "stream 1 is loaded by the launcher warp, which exists only with SETMAXNREG");

    struct controller {
        // the next instruction's logical page l is this one's release_lid(l): Q's page is freed first and stays the Q page,
        // each stream's pages stay that stream's, so an attention instruction after this one can start a stream early
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return query;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int h = 0; h < 2; ++h)
                #pragma unroll
                for (int i = 0; i < SLOTS; ++i) {
                    kittens::init_semaphore(s.semaphores()[sem(h, K_FULL, i)], 1);  // the unit's K landed
                    kittens::init_semaphore(s.semaphores()[sem(h, V_FULL, i)], 1);  // its V landed
                    // every thread of the stream's 4 warps is done with the slot's K (after QK) or V (after PV)
                    kittens::init_semaphore(s.semaphores()[sem(h, K_EMPTY, i)], 4 * kittens::WARP_THREADS);
                    kittens::init_semaphore(s.semaphores()[sem(h, V_EMPTY, i)], 4 * kittens::WARP_THREADS);
                }
            kittens::init_semaphore(s.semaphores()[Q_FULL], 1);
            return NUM_SEMAPHORES;
        }
    };

    // one thread loads stream h: for each listed block (in list order, last entry first) and each key half that selects a
    // quarter of the stream's rows, the K unit and the V unit into slot u % 3 of the stream's pages
    template <typename globals>
    static __device__ void load_stream(const globals &g, megakernel::state<config> &s, int h) {
        const int head = s.instruction()[1], q_block = s.instruction()[2];
        const int num_blocks = g.q2k_num[{0, 0, head, q_block}];
        const int kv_blocks = g.attn_q.rows() / 128;
        const int k_pid = s.pid(2 * h), v_pid = s.pid(2 * h + 1);
        uint8_t *k_page = reinterpret_cast<uint8_t *>(s.pages[k_pid].data), *v_page = reinterpret_cast<uint8_t *>(s.pages[v_pid].data);
        int u = 0;
        for (int i = 0; i < num_blocks; ++i) {
            const int pos = num_blocks - 1 - i;
            const int mine = (reinterpret_cast<const uint8_t &>(g.q2k_quad[{0, head, q_block, pos}]) >> (2 * h)) & 3;
            if (!mine) continue;
            const int kv = g.q2k_idx[{0, head, q_block, pos}];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (!((mine >> half) & 1)) continue;
                const int slot = u % SLOTS;
                if (u == 0) {
                    s.wait_page_ready(k_pid);  // the previous instruction frees the pages
                    s.wait_page_ready(v_pid);
                }
                if (u >= SLOTS) kittens::wait(s.semaphores()[sem(h, K_EMPTY, slot)], (u / SLOTS - 1) & 1);
                auto &k = *reinterpret_cast<k_half_t *>(k_page + slot * UNIT);
                auto &k_sf = *reinterpret_cast<sf_t *>(k_page + slot * UNIT + 4096);
                kittens::tma::expect(s.semaphores()[sem(h, K_FULL, slot)], k, k_sf);
                megakernel::tma::load_async(k, g.attn_k, {0, head, 2 * kv + half, 0}, s.semaphores()[sem(h, K_FULL, slot)]);
                megakernel::tma::load_async(k_sf, g.attn_k_scales, {0, 0, 2 * (head * kv_blocks + kv) + half, 0}, s.semaphores()[sem(h, K_FULL, slot)]);

                if (u >= SLOTS) kittens::wait(s.semaphores()[sem(h, V_EMPTY, slot)], (u / SLOTS - 1) & 1);
                auto &v = *reinterpret_cast<v_half_t *>(v_page + slot * UNIT);
                auto &v_sf0 = *reinterpret_cast<sf_half_t *>(v_page + slot * UNIT + 4096);
                auto &v_sf1 = *reinterpret_cast<sf_half_t *>(v_page + slot * UNIT + 4352);
                kittens::tma::expect(s.semaphores()[sem(h, V_FULL, slot)], v, v_sf0, v_sf1);
                megakernel::tma::load_async(v, g.attn_vt, {0, head, 0, 2 * kv + half}, s.semaphores()[sem(h, V_FULL, slot)]);
                megakernel::tma::load_async(v_sf0, g.attn_vt_scales, {0, 0, 2 * head * kv_blocks + kv, half}, s.semaphores()[sem(h, V_FULL, slot)]);
                megakernel::tma::load_async(v_sf1, g.attn_vt_scales, {0, 0, (2 * head + 1) * kv_blocks + kv, half}, s.semaphores()[sem(h, V_FULL, slot)]);
                ++u;
            }
        }
    }

    struct loader { // Q, then stream 0
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int head = s.instruction()[1], q_block = s.instruction()[2];
            const int kv_blocks = g.attn_q.rows() / 128;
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
            load_stream(g, s, 0);
        }
    };

    struct launcher { // stream 1, on the launcher warp sm_120 has no other use for
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            load_stream(g, s, 1);
        }
    };

    // 8 consumer warps: warp w has query rows 16w..16w+15 and belongs to stream w / 4
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int warp = kittens::warpid(), lane = kittens::laneid();
            const int frag_row = lane / 4, frag_col = lane % 4;
            const int head = s.instruction()[1], q_block = s.instruction()[2];
            const float scale_log2 = __int_as_float(s.instruction()[3]);
            const int h = warp / 4; // stream
            kittens::wait(s.semaphores()[Q_FULL], 0);  // the loader waited for VSA_SELECT before loading Q, so the lists are final
            const int num_blocks = g.q2k_num[{0, 0, head, q_block}];

            // load this warp's 16 rows of fp4 Q and its scales, then free Q's page
            uint8_t *q_page = reinterpret_cast<uint8_t *>(s.pages[s.pid(INPUT_PAGES)].data);
            auto &qt = *reinterpret_cast<tile_t *>(q_page);
            uint32_t q_frag[2][4], q_scale[2];
            #pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                #pragma unroll
                for (int reg = 0; reg < 4; ++reg)
                    q_frag[chunk][reg] = *reinterpret_cast<uint32_t *>(qt.idx(qt.data, make_int2(16 * warp + frag_row + 8 * (reg & 1), 32 * chunk + 16 * (reg >> 1) + 4 * frag_col)));
                q_scale[chunk] = *reinterpret_cast<uint32_t *>(q_page + sf_offset(16 * warp + frag_row + 8 * (lane % 2), chunk));
            }
            __syncwarp();
            s.warp_finish_page(s.pid(INPUT_PAGES), 1);
            // the other stream's pages: never touched by this warp, freed once the previous instruction freed them
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                s.wait_page_ready(s.pid(2 * (1 - h) + p));
                s.warp_finish_page(s.pid(2 * (1 - h) + p), 1);
            }

            float output[16][2][2] = {};
            float row_max[2] = {-INFINITY, -INFINITY}, row_sum[2] = {0.f, 0.f};
            const uint32_t k_ldsm[2] = {ldsm_offset(lane, 0), ldsm_offset(lane, 1)};  // 64-byte rows, swizzled
            const uint32_t v_ldsm = swz32((8 * (lane >> 4) + (lane & 7)) * 32 + 16 * ((lane >> 3) & 1));
            const uint32_t sf_lane = frag_row * 16;
            const uint32_t k_base = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[s.pid(2 * h)].data));
            const uint32_t v_base = static_cast<uint32_t>(__cvta_generic_to_shared(s.pages[s.pid(2 * h + 1)].data));

            // list entries read one ahead: key block's quarter mask and the valid keys of its halves
            const int *list_idx = &g.q2k_idx[{0, head, q_block, 0}];
            const uint8_t *list_quad = reinterpret_cast<const uint8_t *>(&g.q2k_quad[{0, head, q_block, 0}]);
            const int *kv_valid = &g.kv_valid[{0, 0, 0, 0}];
            int next_quad = 0, next_valid0 = 0, next_valid1 = 0;
            auto fetch = [&](int i) {
                const int kv = list_idx[num_blocks - 1 - i];
                next_quad = list_quad[num_blocks - 1 - i];
                next_valid0 = kv_valid[2 * kv];
                next_valid1 = kv_valid[2 * kv + 1];
            };
            if (num_blocks > 0) fetch(0);

            // one entry with the selected key halves HALVES (bit 0: keys 0-63 = n 0-7, bit 1: keys 64-127 = n 8-15) in
            // units u (and u + 1 for both). Same math as the block-at-a-time kernel on the selected halves
            auto visit = [&]<int HALVES>(int u, int valid0, int valid1) {
                constexpr int N0 = HALVES == 2 ? 8 : 0, N1 = HALVES == 1 ? 8 : 16;
                constexpr int G0 = N0 / 4, G1 = N1 / 4;
                constexpr int UNITS = HALVES == 3 ? 2 : 1;
                int slot[UNITS], phase[UNITS];
                #pragma unroll
                for (int j = 0; j < UNITS; ++j) slot[j] = (u + j) % SLOTS, phase[j] = ((u + j) / SLOTS) & 1;

                float score[16][2][2] = {};
                #pragma unroll
                for (int j = 0; j < UNITS; ++j) {
                    kittens::wait(s.semaphores()[sem(h, K_FULL, slot[j])], phase[j]);
                    const uint32_t unit = k_base + slot[j] * UNIT;
                    constexpr int NOFF0 = HALVES == 2 ? 8 : 0;
                    #pragma unroll
                    for (int chunk = 0; chunk < 2; ++chunk) {
                        if (j == 0) qk_unit<NOFF0>(score, q_frag[chunk], q_scale[chunk], unit, k_ldsm[chunk], sf_lane, chunk);
                        else qk_unit<8>(score, q_frag[chunk], q_scale[chunk], unit, k_ldsm[chunk], sf_lane, chunk);
                    }
                }
                fence_reads_before_tma();
                #pragma unroll
                for (int j = 0; j < UNITS; ++j) arrive_all(s.semaphores()[sem(h, K_EMPTY, slot[j])]); // the K slots refill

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

                // online softmax
                float group_scale[2][4], rescale[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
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
                    // quantization scale; x * rcp.approx(gs) as __fdividef computes it for this range of gs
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
                #pragma unroll
                for (int n = 0; n < 16; ++n)
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                        #pragma unroll
                        for (int c = 0; c < 2; ++c)
                            output[n][r][c] *= rescale[r];

                // P V, one V unit per selected half
                #pragma unroll
                for (int j = 0; j < UNITS; ++j) {
                    const int chunk = HALVES == 2 ? 1 : j; // the key half of unit j
                    kittens::wait(s.semaphores()[sem(h, V_FULL, slot[j])], phase[j]);
                    uint32_t p_frag[4];
                    #pragma unroll
                    for (int reg = 0; reg < 4; ++reg) {
                        const int group = 2 * chunk + (reg >> 1), r = reg & 1;
                        p_frag[reg] = pack_fp4x8(score[4 * group][r][0], score[4 * group][r][1],
                                                 score[4 * group + 1][r][0], score[4 * group + 1][r][1],
                                                 score[4 * group + 2][r][0], score[4 * group + 2][r][1],
                                                 score[4 * group + 3][r][0], score[4 * group + 3][r][1]);
                    }
                    // select, not group_scale[frag_col & 1]: a runtime index would put the array in local memory
                    const float s0 = (frag_col & 1) ? group_scale[1][2 * chunk] : group_scale[0][2 * chunk];
                    const float s1 = (frag_col & 1) ? group_scale[1][2 * chunk + 1] : group_scale[0][2 * chunk + 1];
                    pv_unit(output, p_frag, p_scale_frag(s0, s1, frag_col), v_base + slot[j] * UNIT, v_ldsm, sf_lane);
                }
                fence_reads_before_tma();
                #pragma unroll
                for (int j = 0; j < UNITS; ++j) arrive_all(s.semaphores()[sem(h, V_EMPTY, slot[j])]);
            };

            int u = 0; // units of this stream so far
            for (int i = 0; i < num_blocks; ++i) {
                const int quad = next_quad, valid0 = next_valid0, valid1 = next_valid1;
                if (i + 1 < num_blocks) fetch(i + 1);
                switch ((quad >> (2 * h)) & 3) {
                case 1: visit.template operator()<1>(u, valid0, valid1); u += 1; break;
                case 2: visit.template operator()<2>(u, valid0, valid1); u += 1; break;
                case 3: visit.template operator()<3>(u, valid0, valid1); u += 2; break;
                default: break; // nothing selected for this stream's rows
                }
            }
            // the stream's pages go to the next instruction; with no unit they were never waited for, so wait here
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (u == 0) s.wait_page_ready(s.pid(2 * h + p));
                s.warp_finish_page(s.pid(2 * h + p), 1);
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

            // O to bf16, straight from registers to attn_out [heads, rows, 128]; rows 16 warp + frag_row, + 8
            kittens::bf16 *out = g.attn_out.raw_ptr + ((size_t)head * g.attn_out.rows() + 128 * q_block + 16 * warp + frag_row) * H3_HEAD_DIM
                                 + 2 * frag_col;
            #pragma unroll
            for (int n = 0; n < 16; ++n)
                #pragma unroll
                for (int row8 = 0; row8 < 2; ++row8)
                    *reinterpret_cast<kittens::bf16_2 *>(out + 8 * row8 * H3_HEAD_DIM + 8 * n) =
                        __floats2bfloat162_rn(output[n][row8][0], output[n][row8][1]);
            // the consumers' bar.sync orders every thread's stores before thread 0's release (as in GemmT)
            consumers_signal_done(g, s);
        }
    };
};
