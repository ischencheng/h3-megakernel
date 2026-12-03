// mean of each 64-token tile of q, k and v for the sparse tile selection

#pragma once
#include "../h3.cuh"

struct VsaPoolOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_VSA_POOL;
    static constexpr int PAGES = config::NUM_PAGES; // every page is in the input ring
    using chunk_t = kittens::st_bf<VSA_TILE, H3_HEAD_DIM>; // one tile of one head, 16 KB

    // instruction: [opcode, tile, first head, heads, tensors (bit 0 q, bit 1 k, bit 2 v)]
    __device__ static inline int num_chunks(const int *ins) { return __popc(ins[4]) * ins[3]; }

    // 0 q, 1 k, 2 v for the j-th set bit
    __device__ static inline int nth_tensor(int bits, int j) {
        for (int t = 0; t < 3; ++t) {
            if ((bits >> t) & 1) {
                if (j == 0) return t;
                --j;
            }
        }
        return 0;
    }

    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            // unused pages go first, then pages in the order of their last chunk
            return (num_chunks(instruction) + query) % PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // full: chunk landed
                kittens::init_semaphore(s.semaphores()[PAGES + i], config::NUM_CONSUMER_WARPS); // empty: every warp read it
            }
            return 2 * PAGES;
        }
    };

    // chunk i is head first + i % heads of the (i / heads)-th tensor, in page i % 5
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int tile = s.instruction()[1], h0 = s.instruction()[2], nh = s.instruction()[3], bits = s.instruction()[4];
            const int n = num_chunks(s.instruction());
            for (int i = n; i < PAGES; ++i) { // pages no chunk uses
                const int pid = s.pid(i);
                s.wait_page_ready(pid);
                s.finish_page(pid, config::NUM_CONSUMER_WARPS);
            }
            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                if (i < PAGES) s.wait_page_ready(pid);
                else kittens::wait(s.semaphores()[PAGES + slot], (i / PAGES - 1) & 1);

                auto &chunk = *reinterpret_cast<chunk_t *>(s.pages[pid].data);
                kittens::tma::expect(s.semaphores()[slot], chunk);
                const int t = nth_tensor(bits, i / nh);
                const auto &src = t == 0 ? g.q : (t == 1 ? g.k : g.v);
                megakernel::tma::load_async(chunk, src, {0, 0, tile, h0 + i % nh}, s.semaphores()[slot]);
            }
        }
    };

    // thread t sums columns 2 (t % 64), +1 over rows 16 (t / 64) .. +15, then 64 threads add the 4 parts
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int tile = s.instruction()[1], h0 = s.instruction()[2], nh = s.instruction()[3], bits = s.instruction()[4];
            const int n = num_chunks(s.instruction());
            const int tid = threadIdx.x, cp = tid % 64, rq = tid / 64;
            const int valid = g.tile_sizes.raw_ptr[tile];
            float2 *part = reinterpret_cast<float2 *>(s.scratch()); // 2 buffers of [4][64] float2

            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                kittens::wait(s.semaphores()[slot], (i / PAGES) & 1);

                auto &chunk = *reinterpret_cast<chunk_t *>(s.pages[pid].data);
                float2 acc = {0.0f, 0.0f};
                #pragma unroll
                for (int r = 16 * rq; r < 16 * rq + 16; ++r) {
                    if (r < valid) { // pad rows are skipped
                        const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(chunk.idx(chunk.data, make_int2(r, 2 * cp))));
                        acc.x += x.x;
                        acc.y += x.y;
                    }
                }
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[PAGES + slot]); // empty
                if (i >= n - PAGES) s.warp_finish_page(pid, 1); // last chunk in this page

                float2 *buf = part + (i & 1) * 256; // the other buffer may still be read
                buf[rq * 64 + cp] = acc;
                kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);
                if (tid < 64) {
                    float2 sum = buf[cp];
                    #pragma unroll
                    for (int q = 1; q < 4; ++q) {
                        sum.x += buf[q * 64 + cp].x;
                        sum.y += buf[q * 64 + cp].y;
                    }
                    sum.x = sum.x / float(valid);
                    sum.y = sum.y / float(valid);
                    const int t = nth_tensor(bits, i / nh), h = h0 + i % nh;
                    const auto &dst = t == 0 ? g.q_pooled : (t == 1 ? g.k_pooled : g.v_pooled);
                    reinterpret_cast<float2 *>(dst.raw_ptr + ((size_t)h * dst.rows() + tile) * H3_HEAD_DIM)[cp] = sum;
                }
            }
            consumers_signal_done(g, s);
        }
    };
};
