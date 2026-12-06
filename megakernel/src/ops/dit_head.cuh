// DiT head on 128 rows of x: rmsnorm, shift and scale, proj_out + bias into head_v, in FastVideo's dtypes;
// on tiles with audio rows (instruction word 5) also audio_proj_out + bias into head_a;
// the fp32 proj_out runs on bf16 mma with each operand split into high and low halves
#pragma once
#include "../h3.cuh"

struct DitHeadOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DIT_HEAD;
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1; // x chunks; the last page is not used
    static constexpr int OUT = H3_PATCH_DIM; // 96 = 24 latent channels x 1 x 2 x 2
    static constexpr int AUDIO_OUT = H3_AUDIO_LATENT_CHANNELS; // 32

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            constexpr int FIRST_OF_LAST = 2 * NUM_CHUNKS - INPUT_PAGES;
            if (query == 0) return INPUT_PAGES; // the unused page goes first
            return (FIRST_OF_LAST + query - 1) % INPUT_PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < INPUT_PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // chunk landed
                kittens::init_semaphore(s.semaphores()[INPUT_PAGES + i], config::NUM_CONSUMER_WARPS); // chunk read
            }
            return 2 * INPUT_PAGES;
        }
    };

    // x in 64-column chunks, twice: the sum of squares, then the output
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            wait_for_producers(g, s);
            const int row_tile = s.instruction()[1];
            for (int i = 0; i < 2 * NUM_CHUNKS; i++) {
                const int slot = i % INPUT_PAGES, page_id = s.pid(slot);
                if (i < INPUT_PAGES) s.wait_page_ready(page_id);
                else kittens::wait(s.semaphores()[INPUT_PAGES + slot], (i / INPUT_PAGES - 1) & 1);
                auto &chunk = *reinterpret_cast<kittens::st_bf<128, CHUNK_COLS> *>(s.pages[page_id].data);
                kittens::tma::expect(s.semaphores()[slot], chunk);
                megakernel::tma::load_async(chunk, g.x, {0, 0, row_tile, i % NUM_CHUNKS}, s.semaphores()[slot]);
            }
        }
    };

    // mma_ABt's B fragments of rows n0.. and columns k0..k0+63 of a [96, 5376] weight (no per-warp row offset)
    template <int N>
    __device__ static inline void load_w(kittens::rt_bf<N, CHUNK_COLS> &b, const kittens::bf16 *w, int n0, int k0) {
        const int lane = kittens::laneid();
        #pragma unroll
        for (int i = 0; i < b.height; i++) {
            const kittens::bf16 *top = w + (long long)(n0 + 16 * i + lane / 4) * HIDDEN_DIM + k0 + 2 * (lane % 4);
            const kittens::bf16 *bot = top + 8 * HIDDEN_DIM;
            #pragma unroll
            for (int j = 0; j < b.width; j++) {
                b.tiles[i][j].data[0] = *reinterpret_cast<const kittens::bf16_2 *>(top + 16 * j);
                b.tiles[i][j].data[1] = *reinterpret_cast<const kittens::bf16_2 *>(bot + 16 * j);
                b.tiles[i][j].data[2] = *reinterpret_cast<const kittens::bf16_2 *>(top + 16 * j + 8);
                b.tiles[i][j].data[3] = *reinterpret_cast<const kittens::bf16_2 *>(bot + 16 * j + 8);
            }
        }
    }

    __device__ static inline float bf(float v) { return __bfloat162float(__float2bfloat16(v)); }

    // rmsnorm of n = x * inv: torch's fused rms_norm rounds n * w once, the composite one rounds n first (twice)
    __device__ static inline float norm(float n, float w, int twice) { return twice ? bf(bf(n) * w) : bf(n * w); }

    // h * (1 + scale) + shift, each op rounded to bf16, or in fp32 when the table is fp16 or fp32 (promote)
    __device__ static inline float modulate(float h, float one_plus_scale, float shift, int promote) {
        return promote ? __fadd_rn(__fmul_rn(h, one_plus_scale), shift) : bf(bf(h * one_plus_scale) + shift);
    }

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            typename kittens::rt_fl<16, 64>::col_vec sum;
            kittens::warp::zero(sum);
            int i = 0;
            for (; i < NUM_CHUNKS; ++i) { // pass 1: sum of squares per row
                const int slot = i % INPUT_PAGES, page_id = s.pid(slot);
                kittens::wait(s.semaphores()[slot], (i / INPUT_PAGES) & 1);
                auto &chunk = *reinterpret_cast<kittens::st_bf<128, 64> *>(s.pages[page_id].data);
                kittens::rt_fl<16, 64> xf;
                kittens::group<config::NUM_CONSUMER_WARPS>::load(xf, chunk);
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[INPUT_PAGES + slot]);
                kittens::warp::mul(xf, xf, xf);
                kittens::warp::row_sum(sum, xf, sum);
            }
            const float eps = __int_as_float(s.instruction()[2]);
            for (int o = 0; o < sum.outer_dim; ++o)
                for (int n = 0; n < sum.inner_dim; ++n) {
                    sum.data[o][n].x = rsqrtf(sum.data[o][n].x / HIDDEN_DIM + eps);
                    sum.data[o][n].y = rsqrtf(sum.data[o][n].y / HIDDEN_DIM + eps);
                }

            const int lane = kittens::laneid(), w = kittens::warpid();
            const int warp_row0 = s.instruction()[1] * 128 + 16 * (w / 4 + (w % 4) * 2); // group::load's rows of warp w
            const int row_top = warp_row0 + lane / 4, row_bot = row_top + 8;
            const int S = g.x.rows();
            const long long out_row0 = (long long)s.instruction()[STEP_WORD] * S; // head_v and head_a are [steps * S, ...]
            const long long stride = g.head_table.cols(); // [shift 5376 | 1 + scale 5376], fp32
            const int steps = g.adaln_table.depth() / (g.norm_weight_vec.rows() / 2); // adaln_table is [steps * blocks, ...]
            const float *step_table = g.head_table.raw_ptr + (long long)s.instruction()[STEP_WORD] * (g.head_table.rows() / steps) * stride; // head_table is [steps * timesteps, ...]
            const float *tab_top = step_table + (row_top < S ? g.head_index.raw_ptr[row_top] : 0) * stride;
            const float *tab_bot = step_table + (row_bot < S ? g.head_index.raw_ptr[row_bot] : 0) * stride;
            const kittens::bf16 *w_hi = g.head_w.raw_ptr, *w_lo = g.head_w.raw_ptr + OUT * HIDDEN_DIM;
            const int twice = s.instruction()[3], promote = s.instruction()[4], audio = s.instruction()[5];
            const kittens::bf16 *aw_hi = g.head_aw.raw_ptr, *aw_lo = g.head_aw.raw_ptr + AUDIO_OUT * HIDDEN_DIM;
            const kittens::bf16 *nw = g.head_norm.raw_ptr;

            kittens::rt_fl<16, 32> acc[3]; // output columns 0-31, 32-63, 64-95
            #pragma unroll
            for (int p = 0; p < 3; ++p) kittens::warp::zero(acc[p]);
            kittens::rt_fl<16, 32> acc_a; // audio output columns 0-31
            kittens::warp::zero(acc_a);
            for (; i < 2 * NUM_CHUNKS; ++i) { // pass 2: normalize, modulate, multiply by proj_out
                const int slot = i % INPUT_PAGES, page_id = s.pid(slot);
                kittens::wait(s.semaphores()[slot], (i / INPUT_PAGES) & 1);
                auto &chunk = *reinterpret_cast<kittens::st_bf<128, 64> *>(s.pages[page_id].data);
                kittens::rt_fl<16, 64> xf;
                kittens::group<config::NUM_CONSUMER_WARPS>::load(xf, chunk);
                fence_reads_before_tma();
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[INPUT_PAGES + slot]);
                if (i >= 2 * NUM_CHUNKS - INPUT_PAGES) s.warp_finish_page(page_id, 1);

                const int col0 = (i - NUM_CHUNKS) * CHUNK_COLS;
                kittens::warp::mul_row(xf, xf, sum); // x * inv in fp32; norm() applies the weight
                #pragma unroll
                for (int j = 0; j < xf.width; ++j) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int c = col0 + 16 * j + 2 * (lane % 4) + (k >= 2 ? 8 : 0);
                        const float *t = (k & 1) ? tab_bot : tab_top;
                        float2 &d = xf.tiles[0][j].data[k];
                        d.x = modulate(norm(d.x, __bfloat162float(nw[c]), twice), t[HIDDEN_DIM + c], t[c], promote);
                        d.y = modulate(norm(d.y, __bfloat162float(nw[c + 1]), twice), t[HIDDEN_DIM + c + 1], t[c + 1], promote);
                    }
                }
                kittens::rt_bf<16, 64> a_hi, a_lo; // y = a_hi + a_lo to about 2^-16
                kittens::warp::copy(a_hi, xf);
                kittens::rt_fl<16, 64> rest;
                kittens::warp::copy(rest, a_hi);
                kittens::warp::sub(rest, xf, rest);
                kittens::warp::copy(a_lo, rest);
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    kittens::rt_bf<32, 64> b;
                    load_w(b, w_hi, 32 * p, col0);
                    kittens::warp::mma_ABt(acc[p], a_hi, b, acc[p]);
                    kittens::warp::mma_ABt(acc[p], a_lo, b, acc[p]);
                    load_w(b, w_lo, 32 * p, col0);
                    kittens::warp::mma_ABt(acc[p], a_hi, b, acc[p]);
                }
                if (audio) { // the same three products against audio_proj_out
                    kittens::rt_bf<32, 64> b;
                    load_w(b, aw_hi, 0, col0);
                    kittens::warp::mma_ABt(acc_a, a_hi, b, acc_a);
                    kittens::warp::mma_ABt(acc_a, a_lo, b, acc_a);
                    load_w(b, aw_lo, 0, col0);
                    kittens::warp::mma_ABt(acc_a, a_hi, b, acc_a);
                }
            }

            // + bias in fp32, straight to head_v
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int row = (k & 1) ? row_bot : row_top;
                        const int c = 32 * p + 16 * j + 2 * (lane % 4) + (k >= 2 ? 8 : 0);
                        if (row >= S) continue;
                        const float2 v = acc[p].tiles[0][j].data[k];
                        *reinterpret_cast<float2 *>(g.head_v.raw_ptr + (out_row0 + row) * OUT + c) =
                            make_float2(v.x + g.head_b.raw_ptr[c], v.y + g.head_b.raw_ptr[c + 1]);
                    }
                }
            }
            if (audio) { // + bias in fp32, straight to head_a
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int row = (k & 1) ? row_bot : row_top;
                        const int c = 16 * j + 2 * (lane % 4) + (k >= 2 ? 8 : 0);
                        if (row >= S) continue;
                        const float2 v = acc_a.tiles[0][j].data[k];
                        *reinterpret_cast<float2 *>(g.head_a.raw_ptr + (out_row0 + row) * AUDIO_OUT + c) =
                            make_float2(v.x + g.head_ab.raw_ptr[c], v.y + g.head_ab.raw_ptr[c + 1]);
                    }
                }
            }
            __threadfence();
            consumers_signal_done(g, s);
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            const int pid = s.pid(INPUT_PAGES); // not used: hand it on
            s.wait_page_ready(pid);
            s.warp_finish_page(pid, config::NUM_CONSUMER_WARPS);
        }
    };
};
