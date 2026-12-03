// video decoder attention: one head of 128 query rows of a tile against all of the tile's keys, fp16 with online softmax

#pragma once
#include "../h3.cuh"

struct DecAttnOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DEC_ATTN;
    static constexpr int RING = config::NUM_PAGES - 1; // page 0 holds q, then o
    static constexpr int QROWS = 128, KEYS = 64, WROWS = 16; // query rows, keys per page, query rows per warp
    using q_t = kittens::st_hf<QROWS, DEC_HEAD_DIM>;
    using kv_t = kittens::st_hf<KEYS, DEC_HEAD_DIM>;
    using o_t = kittens::st_hf<WROWS, DEC_HEAD_DIM>; // one warp's rows of page 0
    using k16_t = kittens::st_hf<16, DEC_HEAD_DIM>; // 16 keys of a page

    // instruction: [opcode, tile, head, query block, q/k/v buffer]
    template <typename globals>
    __device__ static inline int key_pages(const globals &g) { return (g.dec_k.depth() + KEYS - 1) / KEYS; }

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            if (query == RING) return 0; // q rows, then o rows, are used until the end
            return 1 + (key_pages(g) + query) % RING; // unused pages, then pages in the order of their last keys
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            kittens::init_semaphore(s.semaphores()[0], 1); // q landed
            #pragma unroll
            for (int i = 0; i < RING; ++i) {
                kittens::init_semaphore(s.semaphores()[1 + i], 1); // full: k and v landed
                kittens::init_semaphore(s.semaphores()[1 + RING + i], config::NUM_CONSUMER_WARPS); // empty: every warp read it
            }
            return 1 + 2 * RING;
        }
    };

    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            const int *ins = s.instruction();
            wait_for_producers(g, s);
            const int b = ins[4] * g.dec_o.batch() + ins[1], h = ins[2], n = key_pages(g);
            const int qpid = s.pid(0);
            s.wait_page_ready(qpid);
            auto &q = *reinterpret_cast<q_t *>(s.pages[qpid].data);
            kittens::tma::expect(s.semaphores()[0], q);
            kittens::tma::load_async<1, kittens::cache_policy::NORMAL>(q, g.dec_q, {b, ins[3], h, 0}, s.semaphores()[0]);
            for (int c = n; c < RING; ++c) { // pages no key block uses
                const int pid = s.pid(1 + c);
                s.wait_page_ready(pid);
                s.finish_page(pid, config::NUM_CONSUMER_WARPS);
            }
            for (int c = 0; c < n; ++c) {
                const int slot = c % RING, pid = s.pid(1 + slot);
                if (c < RING) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[1 + RING + slot], (c / RING - 1) & 1);
                auto *kv = reinterpret_cast<kv_t *>(s.pages[pid].data);
                kittens::tma::expect_bytes(s.semaphores()[1 + slot], 2 * sizeof(kv_t));
                kittens::tma::load_async<1, kittens::cache_policy::NORMAL>(kv[0], g.dec_k, {b, c, h, 0}, s.semaphores()[1 + slot]);
                kittens::tma::load_async<1, kittens::cache_policy::NORMAL>(kv[1], g.dec_v, {b, c, h, 0}, s.semaphores()[1 + slot]);
            }
        }
    };

    // fp16 in, fp32 accumulate: tk's warp mma takes fp32 accumulators only with bf16
    __device__ static inline void hmma(float2 &d0, float2 &d1, const uint32_t *a, uint32_t b0, uint32_t b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                     "{%0, %1, %2, %3};"
                     : "+f"(d0.x), "+f"(d0.y), "+f"(d1.x), "+f"(d1.y)
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    // d += a b for a 16x16 base tile of b in either layout, in the register order of tk's mma_AB_base
    template <typename B>
    __device__ static inline void mma_base(kittens::rt_base<float, kittens::ducks::rt_layout::row> &d,
                                           const kittens::rt_base<kittens::half, kittens::ducks::rt_layout::row> &a, const B &b) {
        const uint32_t *ar = reinterpret_cast<const uint32_t *>(a.data), *br = reinterpret_cast<const uint32_t *>(b.data);
        hmma(d.data[0], d.data[1], ar, br[0], br[2]);
        hmma(d.data[2], d.data[3], ar, br[1], br[3]);
    }

    // keys at or past limit get -inf; base tile element 2 i + e is column 8 (i / 2) + 2 t + e
    __device__ static inline void mask_keys(kittens::rt_fl<WROWS, 16> &att, int limit) {
        const int t = kittens::laneid() % 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 8 * (i / 2) + 2 * t;
            if (col >= limit) att.tiles[0][0].data[i].x = -INFINITY;
            if (col + 1 >= limit) att.tiles[0][0].data[i].y = -INFINITY;
        }
    }

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            const int warp = kittens::warpid(), tokens = g.dec_k.depth(), n = key_pages(g);
            const float scale = 0.125f * 1.44269504089f; // 1 / sqrt(64), in log2 units for exp2
            const int qpid = s.pid(0);
            auto &qo = *reinterpret_cast<o_t *>(reinterpret_cast<char *>(s.pages[qpid].data) + warp * sizeof(o_t));

            kittens::rt_hf<WROWS, DEC_HEAD_DIM> q;
            kittens::rt_fl<WROWS, DEC_HEAD_DIM> o;
            kittens::rt_fl<WROWS, 16> att;
            kittens::rt_hf<WROWS, 16> p;
            kittens::rt_hf<16, DEC_HEAD_DIM> k;
            kittens::rt_hf<16, DEC_HEAD_DIM, kittens::ducks::rt_layout::col> v;
            typename kittens::rt_fl<WROWS, 16>::col_vec row_max, last_max, row_sum;

            kittens::wait(s.semaphores()[0], 0);
            kittens::warp::load(q, qo);
            kittens::warp::neg_infty(row_max);
            kittens::warp::zero(row_sum);
            kittens::warp::zero(o);
            for (int c = 0; c < n; ++c) {
                const int slot = c % RING, pid = s.pid(1 + slot);
                kittens::wait(s.semaphores()[1 + slot], (c / RING) & 1);
                auto *kv = reinterpret_cast<k16_t *>(s.pages[pid].data); // k in 0..3, v in 4..7
                #pragma unroll
                for (int j = 0; j < KEYS / 16; ++j) {
                    const int limit = tokens - c * KEYS - j * 16;
                    if (limit <= 0) break;
                    kittens::warp::load(k, kv[j]);
                    kittens::warp::zero(att);
                    #pragma unroll
                    for (int d = 0; d < DEC_HEAD_DIM / 16; ++d) mma_base(att.tiles[0][0], q.tiles[0][d], k.tiles[0][d]); // q k^t
                    kittens::warp::mul(att, att, scale);
                    if (limit < 16) mask_keys(att, limit);
                    kittens::warp::copy(last_max, row_max);
                    kittens::warp::row_max(row_max, att, row_max);
                    kittens::warp::sub_row(att, att, row_max);
                    kittens::warp::exp2(att, att);
                    kittens::warp::sub(last_max, last_max, row_max);
                    kittens::warp::exp2(last_max, last_max);
                    kittens::warp::mul(row_sum, row_sum, last_max);
                    kittens::warp::row_sum(row_sum, att, row_sum);
                    kittens::warp::mul_row(o, o, last_max);
                    kittens::warp::copy(p, att);
                    kittens::warp::load(v, kv[KEYS / 16 + j]);
                    #pragma unroll
                    for (int d = 0; d < DEC_HEAD_DIM / 16; ++d) mma_base(o.tiles[0][d], p.tiles[0][0], v.tiles[0][d]); // p v
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[1 + RING + slot]); // empty
                if (c >= n - RING) s.warp_finish_page(pid, 1); // last keys in this page
            }
            kittens::warp::div_row(o, o, row_sum);

            // each warp writes its rows over its q rows, then tma drops the rows past the tile's tokens
            kittens::warp::store(qo, o);
            __syncwarp();
            if (kittens::laneid() == 0) {
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                kittens::tma::store_async<1, kittens::cache_policy::NORMAL>(g.dec_o, qo, {ins[1], ins[3] * (QROWS / WROWS) + warp, ins[2], 0});
                kittens::tma::store_async_wait();
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            __syncwarp();
            s.warp_finish_page(qpid, 1);
            __threadfence(); // every consumer thread's global writes come before the release
            consumers_signal_done(g, s);
        }
    };
};
