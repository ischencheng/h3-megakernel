// sparse tile selection: pooled scores, per-region top-k, then the fp4 attention's block lists

#pragma once
#include "../h3.cuh"

struct VsaSelectOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_VSA_SELECT;
    static constexpr int RING = config::NUM_PAGES - 1; // page 0 holds the query rows
    static constexpr int KEYS = 32; // key tiles per page, one per lane
    static constexpr int MAX_CHUNKS = (H3_NUM_TILES + KEYS - 1) / KEYS;
    static constexpr int ROW_BYTES = H3_HEAD_DIM * 4;
    static constexpr int EXEMPT = 1, DENSE = 2, SCORES = 4; // flags

    // instruction: [opcode, head, first of 8 query blocks, flags, prefix tiles, 3 x spans, (start, end, k) per span]
    __device__ static inline int num_chunks(int tiles) { return (tiles + KEYS - 1) / KEYS; }

    __device__ static inline void bulk_load(void *dst, const void *src, uint32_t bytes, kittens::semaphore &bar) {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes),
                        "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&bar)))
                     : "memory");
    }

    // larger float, larger key
    __device__ static inline uint32_t to_key(float f) {
        const uint32_t u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }

    __device__ static inline float from_key(uint32_t k) {
        return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
    }

    // SCORES: the key chunks, then as many v_pooled chunks for the gate's coarse branch
    __device__ static inline int total_chunks(const int *ins, int tiles) {
        return (ins[3] & SCORES) ? 2 * num_chunks(tiles) : num_chunks(tiles);
    }

    // softmax over every key tile, the same ops as AttnGateOp used to run on vsa_scores
    using probs_t = kittens::rv<float, KEYS * ((H3_NUM_TILES + 31) / 32), kittens::naive_l>; // x[c][0] is key tile 32 c + lane
    __device__ static inline void softmax(probs_t &x) {
        kittens::warp::sub(x, x, kittens::warp::max(x));
        kittens::warp::exp(x, x);
        kittens::warp::mul(x, x, 1.f / kittens::warp::sum(x));
    }

    // bit c set: column 32 c + lane is in the top k of the columns in `in`, ties go to lower columns
    __device__ static inline uint32_t top_k(const uint32_t (&key)[MAX_CHUNKS], uint32_t in, int k, int lane) {
        uint32_t kth = 0; // key of the k-th largest, one bit at a time
        for (int bit = 31; bit >= 0; --bit) {
            const uint32_t cand = kth | (1u << bit);
            int count = 0;
            #pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) count += ((in >> c) & 1) && key[c] >= cand;
            if (__reduce_add_sync(0xffffffffu, count) >= k) kth = cand;
        }
        uint32_t sel = 0, tie = 0;
        int above = 0;
        #pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            if (((in >> c) & 1) && key[c] > kth) {
                sel |= 1u << c;
                ++above;
            } else if (((in >> c) & 1) && key[c] == kth) {
                tie |= 1u << c;
            }
        }
        int need = k - __reduce_add_sync(0xffffffffu, above);
        for (int c = 0; c < MAX_CHUNKS && need > 0; ++c) {
            const uint32_t ties = __ballot_sync(0xffffffffu, (tie >> c) & 1);
            if (((tie >> c) & 1) && __popc(ties & ((1u << lane) - 1)) < need) sel |= 1u << c;
            need -= __popc(ties);
        }
        return sel;
    }

    // mask bits of one query tile, bit c for column 32 c + lane
    __device__ static inline uint32_t select_row(const int *ins, const uint32_t (&key)[MAX_CHUNKS], int row, int tiles, int lane) {
        uint32_t real = 0, prefix_cols = 0;
        #pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int col = KEYS * c + lane;
            real |= uint32_t(col < tiles) << c;
            prefix_cols |= uint32_t(col < ins[4]) << c;
        }
        if (row == tiles) return lane == 0 ? 1u : 0u; // pad row of an odd count attends tile 0 only
        if ((ins[3] & DENSE) || row < ins[4]) return real; // prefix rows stay dense
        uint32_t sel = (ins[3] & EXEMPT) ? prefix_cols : 0u;
        for (int sp = 0; sp < ins[5] / 3; ++sp) {
            const int start = ins[6 + 3 * sp], end = ins[7 + 3 * sp], k = ins[8 + 3 * sp];
            uint32_t in = 0;
            #pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) {
                const int col = KEYS * c + lane;
                in |= uint32_t(col >= start && col < end) << c;
            }
            sel |= top_k(key, in, k, lane);
        }
        return sel;
    }

    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            if (query == RING) return 0; // query rows are read until the end
            return 1 + (total_chunks(instruction, g.k_pooled.rows()) + query) % RING;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            kittens::init_semaphore(s.semaphores()[0], 1); // query rows landed
            #pragma unroll
            for (int i = 0; i < RING; ++i) {
                kittens::init_semaphore(s.semaphores()[1 + i], 1); // full: key chunk landed
                kittens::init_semaphore(s.semaphores()[1 + RING + i], config::NUM_CONSUMER_WARPS); // empty: every warp read it
            }
            return 1 + 2 * RING;
        }
    };

    // page 0: the 16 query tiles of the 8 blocks, pages 1..4: 32 key tiles at a time
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int h = s.instruction()[1], first = 2 * s.instruction()[2];
            const int tiles = g.k_pooled.rows(), n = num_chunks(tiles);
            const float *qsrc = g.q_pooled.raw_ptr + ((size_t)h * tiles + first) * H3_HEAD_DIM;
            const float *ksrc = g.k_pooled.raw_ptr + (size_t)h * tiles * H3_HEAD_DIM;
            const float *vsrc = g.v_pooled.raw_ptr + (size_t)h * tiles * H3_HEAD_DIM;
            const int total = total_chunks(s.instruction(), tiles);

            const int qpid = s.pid(0);
            const uint32_t qbytes = min(16, tiles - first) * ROW_BYTES;
            s.wait_page_ready(qpid);
            kittens::tma::expect_bytes(s.semaphores()[0], qbytes);
            bulk_load(s.pages[qpid].data, qsrc, qbytes, s.semaphores()[0]);

            for (int c = total; c < RING; ++c) { // pages no chunk uses
                const int pid = s.pid(1 + c);
                s.wait_page_ready(pid);
                s.finish_page(pid, config::NUM_CONSUMER_WARPS);
            }
            for (int c = 0; c < total; ++c) {
                const int slot = c % RING, pid = s.pid(1 + slot), part = c < n ? c : c - n;
                if (c < RING) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[1 + RING + slot], (c / RING - 1) & 1);
                const uint32_t bytes = min(KEYS, tiles - KEYS * part) * ROW_BYTES;
                kittens::tma::expect_bytes(s.semaphores()[1 + slot], bytes);
                bulk_load(s.pages[pid].data, (c < n ? ksrc : vsrc) + (size_t)KEYS * part * H3_HEAD_DIM, bytes, s.semaphores()[1 + slot]);
            }
        }
    };

    // warp w takes query block first + w: its two tiles against every key tile, lane = key
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            const int w = kittens::warpid(), lane = kittens::laneid();
            const int h = ins[1], m = ins[2] + w;
            const int tiles = g.k_pooled.rows(), blocks = (tiles + 1) / 2, n = num_chunks(tiles), total = total_chunks(ins, tiles);
            const bool active = m < blocks;
            const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)

            kittens::wait(s.semaphores()[0], 0);
            const int qpid = s.pid(0);
            const float4 *q0 = reinterpret_cast<const float4 *>(s.pages[qpid].data) + (2 * w) * (H3_HEAD_DIM / 4);
            const float4 *q1 = q0 + H3_HEAD_DIM / 4;

            uint32_t key0[MAX_CHUNKS], key1[MAX_CHUNKS];
            #pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) {
                key0[c] = key1[c] = 0;
                if (c < n) {
                    const int slot = c % RING, pid = s.pid(1 + slot);
                    kittens::wait(s.semaphores()[1 + slot], (c / RING) & 1);
                    const float4 *kr = reinterpret_cast<const float4 *>(s.pages[pid].data) + lane * (H3_HEAD_DIM / 4);
                    float d0 = 0.0f, d1 = 0.0f;
                    if (active) {
                        #pragma unroll 8
                        for (int e = 0; e < H3_HEAD_DIM / 4; ++e) {
                            const int f = (e + lane) % (H3_HEAD_DIM / 4); // lanes start at different banks
                            const float4 kv = kr[f], a = q0[f], b = q1[f];
                            d0 = fmaf(a.x, kv.x, d0); d0 = fmaf(a.y, kv.y, d0); d0 = fmaf(a.z, kv.z, d0); d0 = fmaf(a.w, kv.w, d0);
                            d1 = fmaf(b.x, kv.x, d1); d1 = fmaf(b.y, kv.y, d1); d1 = fmaf(b.z, kv.z, d1); d1 = fmaf(b.w, kv.w, d1);
                        }
                    }
                    fence_reads_before_tma();
                    __syncwarp();
                    kittens::warp::arrive(s.semaphores()[1 + RING + slot]); // empty
                    if (c >= total - RING) s.warp_finish_page(pid, 1); // last chunk in this page

                    d0 *= inv_sqrt_d;
                    d1 *= inv_sqrt_d;
                    key0[c] = to_key(d0);
                    key1[c] = to_key(d1);
                    const int col = KEYS * c + lane;
                    if (active && (ins[3] & SCORES) && col < tiles) {
                        float *scores = g.vsa_scores.raw_ptr + ((size_t)h * tiles + 2 * m) * tiles + col;
                        scores[0] = d0;
                        if (2 * m + 1 < tiles) scores[tiles] = d1;
                    }
                }
            }
            fence_reads_before_tma();
            s.warp_finish_page(qpid, 1);

            // the gate's coarse branch: softmax(scores) @ v_pooled for both tiles, summed over key tiles in order
            if (ins[3] & SCORES) {
                probs_t p0, p1;
                #pragma unroll
                for (int c = 0; c < MAX_CHUNKS; ++c) {
                    const bool real = KEYS * c + lane < tiles; // slots past the last tile get probability 0
                    p0[c][0] = real ? from_key(key0[c]) : -INFINITY;
                    p1[c][0] = real ? from_key(key1[c]) : -INFINITY;
                }
                softmax(p0);
                softmax(p1);
                float4 acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = acc0; // channels 4 lane .. 4 lane + 3
                #pragma unroll
                for (int c = 0; c < MAX_CHUNKS; ++c) {
                    if (c < n) {
                        const int chunk = n + c, slot = chunk % RING, pid = s.pid(1 + slot);
                        kittens::wait(s.semaphores()[1 + slot], (chunk / RING) & 1);
                        const float4 *vr = reinterpret_cast<const float4 *>(s.pages[pid].data) + lane;
                        if (active) {
                            const int rows = min(KEYS, tiles - KEYS * c);
                            for (int j = 0; j < rows; ++j) {
                                const float a = __shfl_sync(0xffffffffu, p0[c][0], j), b = __shfl_sync(0xffffffffu, p1[c][0], j);
                                const float4 v = vr[j * (H3_HEAD_DIM / 4)];
                                acc0.x = fmaf(a, v.x, acc0.x); acc0.y = fmaf(a, v.y, acc0.y); acc0.z = fmaf(a, v.z, acc0.z); acc0.w = fmaf(a, v.w, acc0.w);
                                acc1.x = fmaf(b, v.x, acc1.x); acc1.y = fmaf(b, v.y, acc1.y); acc1.z = fmaf(b, v.z, acc1.z); acc1.w = fmaf(b, v.w, acc1.w);
                            }
                        }
                        fence_reads_before_tma();
                        __syncwarp();
                        kittens::warp::arrive(s.semaphores()[1 + RING + slot]); // empty
                        if (chunk >= total - RING) s.warp_finish_page(pid, 1);
                    }
                }
                if (active) {
                    float4 *coarse = reinterpret_cast<float4 *>(g.vsa_coarse.raw_ptr + ((size_t)h * tiles + 2 * m) * H3_HEAD_DIM) + lane;
                    coarse[0] = acc0;
                    if (2 * m + 1 < tiles) coarse[H3_HEAD_DIM / 4] = acc1;
                }
            }
            if (!active) {
                consumers_signal_done(g, s); // idle warps still join the sync
                return;
            }

            const uint32_t sel0 = select_row(ins, key0, 2 * m, tiles, lane);
            const uint32_t sel1 = select_row(ins, key1, 2 * m + 1, tiles, lane);

            // even lane holds block 16 c + lane / 2 (columns 32 c + lane, +1), listed from the last block down
            int *idx = g.q2k_idx.raw_ptr + ((size_t)h * blocks + m) * blocks;
            uint8_t *quads = reinterpret_cast<uint8_t *>(g.q2k_quad.raw_ptr) + ((size_t)h * blocks + m) * blocks;
            int count = 0;
            #pragma unroll
            for (int c = MAX_CHUNKS - 1; c >= 0; --c) {
                if (c < n) {
                    const uint32_t a0 = (sel0 >> c) & 1, a1 = (sel1 >> c) & 1;
                    const uint32_t b0 = __shfl_down_sync(0xffffffffu, a0, 1), b1 = __shfl_down_sync(0xffffffffu, a1, 1);
                    const uint32_t quad = (lane & 1) ? 0u : (a0 | b0 << 1 | a1 << 2 | b1 << 3);
                    const uint32_t found = __ballot_sync(0xffffffffu, quad != 0);
                    if (quad) {
                        const int pos = count + __popc(found >> (lane + 1));
                        idx[pos] = KEYS / 2 * c + lane / 2;
                        quads[pos] = quad;
                    }
                    count += __popc(found);
                }
            }
            for (int p = count + lane; p < blocks; p += KEYS) { // unused list entries are zero
                idx[p] = 0;
                quads[p] = 0;
            }
            if (lane == 0) g.q2k_num.raw_ptr[(size_t)h * blocks + m] = count;
            consumers_signal_done(g, s);
        }
    };
};
