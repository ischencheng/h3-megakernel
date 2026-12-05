// nvfp4 quantization of q, k and v in the layouts fastvideo's sparse fp4 attention reads, and with bit 3 of the tensors
// word the tile means VsaPool computes (each chunk is one tile of one head), from the same shared-memory chunk

#pragma once
#include <cuda_fp8.h>
#include "../h3.cuh"

struct AttnQuantOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_ATTN_QUANT;
    static constexpr int PAGES = config::NUM_PAGES; // every page is in the input ring
    using chunk_t = kittens::st_bf<VSA_TILE, H3_HEAD_DIM>; // 64 tokens of one head, 16 KB

    // instruction: [opcode, 128-token block, first head, heads, tensors (bit 0 q, bit 1 k, bit 2 v, bit 3 pool too)]
    static constexpr int POOL = 8;
    __device__ static inline int num_chunks(const int *ins) { return 2 * __popc(ins[4] & 7) * ins[3]; }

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

    // e4m3 scale of 16 values; fastvideo's fast-math build turns amax / 6 into amax * fp32(1 / 6)
    __device__ static inline uint8_t scale_of(float amax) {
        float sf;
        asm("mul.ftz.f32 %0, %1, 0f3E2AAAAB;" : "=f"(sf) : "f"(amax));
        return __nv_fp8_e4m3(sf).__x;
    }
    __device__ static inline float inv_scale(uint8_t sf) {
        __nv_fp8_e4m3 e;
        e.__x = sf;
        const float f = float(e);
        float inv;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(f));
        return f == 0.0f ? 0.0f : inv;
    }

    // 16 values times inv -> 8 bytes of e2m1, element 0 in the low nibble
    __device__ static inline uint2 to_e2m1(const float (&x)[16], float inv) {
        uint32_t w[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float y[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) asm("mul.ftz.f32 %0, %1, %2;" : "=f"(y[e]) : "f"(x[8 * h + e]), "f"(inv));
            asm("{\n"
                ".reg .b8 b0, b1, b2, b3;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
                "mov.b32 %0, {b0, b1, b2, b3};\n"
                "}"
                : "=r"(w[h])
                : "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]), "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]));
        }
        return make_uint2(w[0], w[1]);
    }

    // byte of scale (row, col) in a 64-row group, as fastvideo swizzles scales
    __device__ static inline int sf_offset(int row, int col) {
        return (col / 4) * 256 + col % 4 + (row % 64 / 16) * 4 + (row % 16) * 16;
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

    // chunk i is half i % 2 of head first + i / 2 % heads of the (i / 2 / heads)-th tensor
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int blk = s.instruction()[1], h0 = s.instruction()[2], nh = s.instruction()[3], bits = s.instruction()[4];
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
                const int t = nth_tensor(bits, i / (2 * nh));
                const auto &src = t == 0 ? g.q : (t == 1 ? g.k : g.v);
                megakernel::tma::load_async(chunk, src, {0, 0, 2 * blk + i % 2, h0 + i / 2 % nh}, s.semaphores()[slot]);
            }
        }
    };

    // each thread quantizes 2 groups of 16: q and k along the head dim, v along tokens
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int blk = s.instruction()[1], h0 = s.instruction()[2], nh = s.instruction()[3], bits = s.instruction()[4];
            const int n = num_chunks(s.instruction());
            const int tid = threadIdx.x;
            const size_t tokens = g.q.rows(); // padded to a multiple of 128
            const bool pool = bits & POOL;
            float2 *part = reinterpret_cast<float2 *>(s.scratch()); // pool: 2 buffers of [4][64] float2, as VsaPool

            for (int i = 0; i < n; ++i) {
                const int slot = i % PAGES, pid = s.pid(slot);
                const int t = nth_tensor(bits, i / (2 * nh)), h = h0 + i / 2 % nh;
                const int tok0 = blk * 128 + (i % 2) * VSA_TILE; // first token of the chunk
                kittens::wait(s.semaphores()[slot], (i / PAGES) & 1);

                auto &chunk = *reinterpret_cast<chunk_t *>(s.pages[pid].data);
                float x[2][16];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (t < 2) {
                        const int u = tid + 256 * j, r = u / 8, c = u % 8;
                        const int l = r % 32; // k rows are permuted within groups of 32
                        const int src = t == 0 ? r : r - l + (l / 8) * 2 + (l % 8) / 2 * 8 + l % 2;
                        #pragma unroll
                        for (int e = 0; e < 16; e += 8) {
                            const uint4 raw = *reinterpret_cast<const uint4 *>(chunk.idx(chunk.data, make_int2(src, 16 * c + e)));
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
                        for (int e = 0; e < 16; ++e) x[j][e] = __bfloat162float(chunk[make_int2(16 * grp + e, d)]);
                    }
                }
                // pool: thread t sums columns 2 (t % 64), +1 over rows 16 (t / 64) .. +15, pad rows skipped (VsaPool's order)
                const int tile = 2 * blk + i % 2, valid = pool ? g.tile_sizes.raw_ptr[tile] : 0;
                float2 acc = {0.0f, 0.0f};
                if (pool) {
                    const int cp = tid % 64, rq = tid / 64;
                    #pragma unroll
                    for (int r = 16 * rq; r < 16 * rq + 16; ++r) {
                        if (r < valid) {
                            const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(chunk.idx(chunk.data, make_int2(r, 2 * cp))));
                            acc.x += v.x;
                            acc.y += v.y;
                        }
                    }
                }
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[PAGES + slot]); // empty
                if (i >= n - PAGES) s.warp_finish_page(pid, 1); // last chunk in this page
                if (pool) { // the 4 row parts added by 64 threads, as VsaPool; a tile past the last one (valid 0) is skipped
                    const int cp = tid % 64, rq = tid / 64;
                    float2 *buf = part + (i & 1) * 256; // the other buffer may still be read
                    buf[rq * 64 + cp] = acc;
                    kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);
                    if (tid < 64 && valid > 0) {
                        float2 sum = buf[cp];
                        #pragma unroll
                        for (int q = 1; q < 4; ++q) {
                            sum.x += buf[q * 64 + cp].x;
                            sum.y += buf[q * 64 + cp].y;
                        }
                        sum.x = sum.x / float(valid);
                        sum.y = sum.y / float(valid);
                        const auto &dst = t == 0 ? g.q_pooled : (t == 1 ? g.k_pooled : g.v_pooled);
                        reinterpret_cast<float2 *>(dst.raw_ptr + ((size_t)h * dst.rows() + tile) * H3_HEAD_DIM)[cp] = sum;
                    }
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float amax = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) amax = fmaxf(amax, fabsf(x[j][e]));
                    const uint8_t sf = scale_of(amax);
                    const uint2 packed = to_e2m1(x[j], inv_scale(sf));
                    if (t < 2) {
                        const int u = tid + 256 * j, r = u / 8, c = u % 8;
                        uint8_t *fp4 = reinterpret_cast<uint8_t *>((t == 0 ? g.q_fp4 : g.k_fp4).raw_ptr);
                        uint8_t *sfs = reinterpret_cast<uint8_t *>((t == 0 ? g.q_sf : g.k_sf).raw_ptr);
                        *reinterpret_cast<uint2 *>(fp4 + (h * tokens + tok0 + r) * (H3_HEAD_DIM / 2) + 8 * c) = packed;
                        sfs[(h * tokens + tok0) * (H3_HEAD_DIM / 16) + sf_offset(r, c)] = sf;
                    } else {
                        const int d = tid % 128, tok = tok0 + 16 * (2 * (tid / 128) + j);
                        uint8_t *fp4 = reinterpret_cast<uint8_t *>(g.v_fp4.raw_ptr);
                        uint8_t *sfs = reinterpret_cast<uint8_t *>(g.v_sf.raw_ptr);
                        *reinterpret_cast<uint2 *>(fp4 + ((size_t)h * H3_HEAD_DIM + d) * (tokens / 2) + tok / 2) = packed;
                        sfs[((size_t)h * H3_HEAD_DIM + d - d % 64) * (tokens / 16) + sf_offset(d, tok / 16)] = sf;
                    }
                }
            }
            consumers_signal_done(g, s);
        }
    };
};
