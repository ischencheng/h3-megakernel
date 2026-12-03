// coarse attention branch + NVFP4 quantize: o = attn_out + gate * (softmax(vsa_scores) @ v_pooled)[tile]
// sits between ATTN_SPARSE and GEMM_OUT, same math as vsa_fp4_attention (FastVideo minimax_h3_vsa_fp4.py:419-441)

#pragma once
#include "../h3.cuh"
#include "gemm.cuh"       // GemmFc1Op::fp4_quant
#include "vsa_select.cuh" // tile limits

struct AttnGateOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_ATTN_GATE;
    static constexpr int INPUT_PAGES = 4; // attn_out half 0, 1, gate half 0, 1
    static constexpr int IN_FULL = 0, OUT_FULL = 1; // semaphores
    static constexpr int KEYS = VsaSelectOp::KEYS, MAX_CHUNKS = VsaSelectOp::MAX_CHUNKS; // key tiles = 32 lanes x 21
    static constexpr int O_CHUNKS = H3_ATTN_DIM / CHUNK_COLS; // 112 chunks per row tile of o_packed

    using half_t = kittens::st_bf<VSA_TILE, H3_HEAD_DIM>; // one tile of one head, 16 KB

    // last page, only touched by the consumers and the storer
    struct work_t {
        kittens::st_fp8e4m3<128, CHUNK_COLS / 2> packed[2]; // output chunks: head cols 0-63, 64-127
        kittens::sv_bf<256> scales[2];                      // 512 B of e4m3 per chunk
        kittens::sv_bf<H3_HEAD_DIM> coarse[2];              // coarse attention output of the two tiles
        float probs[2][KEYS * MAX_CHUNKS];                  // softmax over every key tile
    };
    static_assert(sizeof(work_t) <= config::PAGE_SIZE);

    // instruction: [opcode, 128-row block, head, float32 bits of the to_out input global scale]
    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return query; // inputs are released first, the work page last
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            kittens::init_semaphore(s.semaphores()[IN_FULL], 1); // all four input pages landed
            kittens::init_semaphore(s.semaphores()[OUT_FULL], config::NUM_CONSUMER_WARPS); // every warp staged its rows
            return 2;
        }
    };

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int block = s.instruction()[1], head = s.instruction()[2];
            kittens::tma::expect_bytes(s.semaphores()[IN_FULL], INPUT_PAGES * sizeof(half_t));
            for (int half = 0; half < 2; ++half) {
                const int o_pid = s.pid(half), g_pid = s.pid(2 + half);
                s.wait_page_ready(o_pid);
                s.wait_page_ready(g_pid);
                megakernel::tma::load_async(*reinterpret_cast<half_t *>(s.pages[o_pid].data), g.attn_out,
                                            {0, head, 2 * block + half, 0}, s.semaphores()[IN_FULL]);
                megakernel::tma::load_async(*reinterpret_cast<half_t *>(s.pages[g_pid].data), g.gate,
                                            {0, 0, 2 * block + half, head}, s.semaphores()[IN_FULL]);
            }
        }
    };

    struct consumer {
        // softmax of one query tile's scores over every key tile, one warp per query tile
        template <typename globals>
        static __device__ void softmax(const globals &g, int head, int tile, float *probs) {
            const int tiles = g.vsa_scores.rows(), lane = kittens::laneid();
            const float *scores = g.vsa_scores.raw_ptr + ((size_t)head * tiles + tile) * tiles;
            kittens::rv<float, KEYS * MAX_CHUNKS, kittens::naive_l> x; // x[c][0] is key tile 32 c + lane
            #pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) {
                const int col = KEYS * c + lane;
                x[c][0] = col < tiles ? scores[col] : -INFINITY; // slots past the last tile get probability 0
            }
            kittens::warp::sub(x, x, kittens::warp::max(x));
            kittens::warp::exp(x, x);
            kittens::warp::mul(x, x, 1.f / kittens::warp::sum(x));
            #pragma unroll
            for (int c = 0; c < MAX_CHUNKS; ++c) probs[KEYS * c + lane] = x[c][0];
        }

        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int w = kittens::warpid(), lane = kittens::laneid();
            const int block = s.instruction()[1], head = s.instruction()[2];
            const int half = w / 4; // this warp's rows 16w..16w+15 are in tile 2 * block + half
            const int tiles = g.vsa_scores.rows();

            // the loader waited for the producers, so scores and v_pooled are only read after this
            kittens::wait(s.semaphores()[IN_FULL], 0);
            const int work_pid = s.pid(INPUT_PAGES);
            s.wait_page_ready(work_pid);
            auto &work = *reinterpret_cast<work_t *>(s.pages[work_pid].data);

            if (w < 2 && 2 * block + w < tiles) softmax(g, head, 2 * block + w, work.probs[w]);
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);

            // coarse[half] = probs @ v_pooled, each thread owns one channel of one tile
            const int ch = 32 * (w % 4) + lane;
            float acc = 0.f;
            if (2 * block + half < tiles) { // an odd tile count leaves the last half empty
                const float *v = g.v_pooled.raw_ptr + (size_t)head * tiles * H3_HEAD_DIM + ch;
                #pragma unroll 32 // 32 loads in flight per thread; same summation order as unroll 1
                for (int t = 0; t < tiles; ++t) acc = fmaf(work.probs[half][t], v[t * H3_HEAD_DIM], acc);
            }
            work.coarse[half].data[ch] = __float2bfloat16(acc); // FastVideo rounds it to bf16 too
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);

            // o = attn_out + gate * coarse on this warp's 16 rows
            auto &attn = *reinterpret_cast<half_t *>(s.pages[s.pid(half)].data);
            auto &gate = *reinterpret_cast<half_t *>(s.pages[s.pid(2 + half)].data);
            kittens::rt_fl<16, 128> o, gt;
            kittens::rt_fl<16, 128>::row_vec coarse;
            kittens::warp::load(o, attn.template subtile<16, 128>({w % 4, 0}));
            kittens::warp::load(gt, gate.template subtile<16, 128>({w % 4, 0}));
            kittens::warp::load(coarse, work.coarse[half]);
            fence_reads_before_tma();
            __syncwarp();
            #pragma unroll
            for (int p = 0; p < INPUT_PAGES; ++p) s.warp_finish_page(s.pid(p), 1); // inputs are in registers
            kittens::warp::mul_col(gt, gt, coarse);
            kittens::warp::add(o, o, gt);

            // round to the bf16 to_out sees, then quantize 64 columns at a time
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                kittens::rt_fl<16, 64> act;
                kittens::rt_bf<16, 64> rounded;
                #pragma unroll
                for (int j = 0; j < 4; ++j) act.tiles[0][j] = o.tiles[0][4 * c + j];
                kittens::warp::copy(rounded, act);
                kittens::warp::copy(act, rounded);
                GemmFc1Op::fp4_quant(act, __int_as_float(s.instruction()[3]), work.packed[c],
                                     reinterpret_cast<uint8_t *>(&work.scales[c]));
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // writes visible to the TMA store
            __syncwarp();
            kittens::warp::arrive(s.semaphores()[OUT_FULL]);
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int work_pid = s.pid(INPUT_PAGES);
            s.wait_page_ready(work_pid);
            kittens::wait(s.semaphores()[OUT_FULL], 0);
            const int lane = kittens::laneid();
            if (s.instruction()[4]) { // compact: tile-order row r goes to o_packed row tile_rows[r], pad rows (-1) dropped
                auto &work = *reinterpret_cast<work_t *>(s.pages[work_pid].data);
                const int block = s.instruction()[1], head = s.instruction()[2];
                uint8_t *packed = reinterpret_cast<uint8_t *>(g.o_packed.raw_ptr);
                uint8_t *scales = reinterpret_cast<uint8_t *>(g.o_scales.raw_ptr);
                for (int i = lane; i < 2 * 128; i += 32) { // (chunk, row) pairs
                    const int c = i / 128, r = i % 128, dst = g.tile_rows.raw_ptr[128 * block + r];
                    if (dst < 0) continue;
                    const uint8_t *pk = reinterpret_cast<const uint8_t *>(work.packed[c].data);
                    const int chunk = 2 * head + c, dr = dst % 128; // 32 bytes of the row, 32-byte swizzled in smem
                    uint4 *out = reinterpret_cast<uint4 *>(packed + (long long)dst * (H3_ATTN_DIM / 2) + chunk * 32);
                    out[0] = *reinterpret_cast<const uint4 *>(pk + swz32(r * 32));
                    out[1] = *reinterpret_cast<const uint4 *>(pk + swz32(r * 32 + 16));
                    const uint8_t *sf = reinterpret_cast<const uint8_t *>(&work.scales[c]); // 4 scales of row r, 128x4 swizzle
                    *reinterpret_cast<uint32_t *>(scales + ((long long)(dst / 128) * O_CHUNKS + chunk) * 512 + (dr % 32) * 16 + (dr / 32) * 4) =
                        *reinterpret_cast<const uint32_t *>(sf + (r % 32) * 16 + (r / 32) * 4);
                }
                __threadfence(); // plain global stores of every lane, ordered before lane 0's release
                __syncwarp();
                if (lane == 0) signal_done(g, s);
            } else if (lane == 0) {
                auto &work = *reinterpret_cast<work_t *>(s.pages[work_pid].data);
                const int block = s.instruction()[1], head = s.instruction()[2];
                for (int c = 0; c < 2; ++c) {
                    const int chunk = 2 * head + c; // 64-col chunk of the to_out input
                    kittens::tma::store_async(g.o_packed, work.packed[c], {0, 0, block, chunk});
                    kittens::tma::store_async(g.o_scales, work.scales[c], {0, 0, block * O_CHUNKS + chunk, 0});
                }
                kittens::tma::store_async_wait(); // stores landed in global
                signal_done(g, s);
            }
            __syncwarp();
            s.warp_finish_page(work_pid, config::NUM_CONSUMER_WARPS);
        }
    };
};
