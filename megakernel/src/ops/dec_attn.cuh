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
            megakernel::tma::load_async<1>(q, g.dec_q, {b, ins[3], h, 0}, s.semaphores()[0]);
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
                megakernel::tma::load_async<1>(kv[0], g.dec_k, {b, c, h, 0}, s.semaphores()[1 + slot]);
                megakernel::tma::load_async<1>(kv[1], g.dec_v, {b, c, h, 0}, s.semaphores()[1 + slot]);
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

    // keys at or past limit get -inf; base tile j's element i is row g + 8 (i % 2), column 16 j + 8 (i / 2) + 2 t + e,
    // with g = lane / 4 and t = lane % 4
    __device__ static inline void mask_keys(kittens::rt_fl<WROWS, KEYS> &att, int limit) {
        const int t = kittens::laneid() % 4;
        #pragma unroll
        for (int j = 0; j < KEYS / 16; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = 16 * j + 8 * (i / 2) + 2 * t;
                if (col >= limit) att.tiles[0][j].data[i].x = -INFINITY;
                if (col + 1 >= limit) att.tiles[0][j].data[i].y = -INFINITY;
            }
    }

    // att = q k^t for the page's keys; with FULL false, base tiles past limit stay zero and are masked later
    template <bool FULL>
    __device__ static inline void qk(kittens::rt_fl<WROWS, KEYS> &att, const kittens::rt_hf<WROWS, DEC_HEAD_DIM> &q,
                                     const k16_t *kv, int limit) {
        kittens::rt_hf<16, DEC_HEAD_DIM> k;
        kittens::warp::zero(att);
        #pragma unroll
        for (int j = 0; j < KEYS / 16; ++j) {
            if (!FULL && 16 * j >= limit) break;
            kittens::warp::load(k, kv[j]);
            #pragma unroll
            for (int d = 0; d < DEC_HEAD_DIM / 16; ++d) mma_base(att.tiles[0][j], q.tiles[0][d], k.tiles[0][d]);
        }
    }
    // o += p v for the page's values
    template <bool FULL>
    __device__ static inline void pv(kittens::rt_fl<WROWS, DEC_HEAD_DIM> &o, const kittens::rt_hf<WROWS, KEYS> &p,
                                     const k16_t *kv, int limit) {
        kittens::rt_hf<16, DEC_HEAD_DIM, kittens::ducks::rt_layout::col> v;
        #pragma unroll
        for (int j = 0; j < KEYS / 16; ++j) {
            if (!FULL && 16 * j >= limit) break;
            kittens::warp::load(v, kv[KEYS / 16 + j]);
            #pragma unroll
            for (int d = 0; d < DEC_HEAD_DIM / 16; ++d) mma_base(o.tiles[0][d], p.tiles[0][j], v.tiles[0][d]);
        }
    }
    // online softmax over a page: m is the running max of the raw scores of rows g and g + 8, l the thread's own part
    // of their sums (the 4 threads of a row add theirs up at the end), and o is rescaled to the new max
    __device__ static inline void softmax(kittens::rt_fl<WROWS, KEYS> &att, kittens::rt_hf<WROWS, KEYS> &p,
                                          kittens::rt_fl<WROWS, DEC_HEAD_DIM> &o, float (&m)[2], float (&l)[2]) {
        constexpr float scale = 0.125f * 1.44269504089f; // 1 / sqrt(64), in log2 units for exp2
        float mx[2] = {m[0], m[1]};
        #pragma unroll
        for (int j = 0; j < KEYS / 16; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                mx[i % 2] = fmaxf(mx[i % 2], fmaxf(att.tiles[0][j].data[i].x, att.tiles[0][j].data[i].y));
        float ms[2], alpha[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            ms[r] = mx[r] * scale;
            alpha[r] = exp2f(fmaf(m[r], scale, -ms[r]));
            m[r] = mx[r];
            l[r] *= alpha[r];
        }
        #pragma unroll
        for (int j = 0; j < KEYS / 16; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 &a = att.tiles[0][j].data[i];
                a.x = exp2f(fmaf(a.x, scale, -ms[i % 2]));
                a.y = exp2f(fmaf(a.y, scale, -ms[i % 2]));
                l[i % 2] += a.x + a.y;
            }
        #pragma unroll
        for (int d = 0; d < DEC_HEAD_DIM / 16; ++d)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o.tiles[0][d].data[i].x *= alpha[i % 2];
                o.tiles[0][d].data[i].y *= alpha[i % 2];
            }
        kittens::warp::copy(p, att);
    }

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int *ins = s.instruction();
            const int warp = kittens::warpid(), tokens = g.dec_k.depth(), n = key_pages(g);
            const int qpid = s.pid(0);
            auto &qo = *reinterpret_cast<o_t *>(reinterpret_cast<char *>(s.pages[qpid].data) + warp * sizeof(o_t));

            kittens::rt_hf<WROWS, DEC_HEAD_DIM> q;
            kittens::rt_fl<WROWS, DEC_HEAD_DIM> o;
            kittens::rt_fl<WROWS, KEYS> att, next; // a page of keys at a time: one max, one rescale per 64 keys
            kittens::rt_hf<WROWS, KEYS> p;
            float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

            // k and v of page c, once landed
            auto page = [&](int c) {
                kittens::wait(s.semaphores()[1 + c % RING], (c / RING) & 1);
                return reinterpret_cast<const k16_t *>(s.pages[s.pid(1 + c % RING)].data); // k in 0..3, v in 4..7
            };
            auto release = [&](int c) {
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[1 + RING + c % RING]); // empty
                if (c >= n - RING) s.warp_finish_page(s.pid(1 + c % RING), 1); // last keys in this page
            };

            kittens::wait(s.semaphores()[0], 0);
            kittens::warp::load(q, qo);
            kittens::warp::zero(o);
            // q k^t of the next page is issued before the softmax of this one, so the tensor cores have work while
            // the softmax runs; only the last page can be partial
            const k16_t *kv = page(0);
            if (n == 1) qk<false>(att, q, kv, tokens);
            else qk<true>(att, q, kv, KEYS);
            for (int c = 0; c + 1 < n; ++c) {
                const k16_t *kv_next = page(c + 1);
                if (c + 2 < n) qk<true>(next, q, kv_next, KEYS);
                else qk<false>(next, q, kv_next, tokens - (c + 1) * KEYS);
                softmax(att, p, o, m, l);
                pv<true>(o, p, kv, KEYS);
                release(c);
                kittens::warp::copy(att, next);
                kv = kv_next;
            }
            const int limit = tokens - (n - 1) * KEYS;
            if (limit < KEYS) mask_keys(att, limit);
            softmax(att, p, o, m, l);
            pv<false>(o, p, kv, limit);
            release(n - 1);

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
                l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
            }
            #pragma unroll
            for (int d = 0; d < DEC_HEAD_DIM / 16; ++d)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o.tiles[0][d].data[i].x /= l[i % 2];
                    o.tiles[0][d].data[i].y /= l[i % 2];
                }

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
