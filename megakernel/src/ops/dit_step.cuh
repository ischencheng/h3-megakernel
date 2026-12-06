// the start of a denoising step on 128 compact rows: for step > 0, FastVideo's scheduler update of their video and
// audio latents from the step before's velocity (MiniMaxH3Scheduler.step, fp32, each op rounded as torch's eager ops);
// then x = bf16(proj_in(latents)) on video rows, bf16(audio_proj_in(latents)) on audio rows, the _refined_text rows
// put back, zeros on pad rows. The fp32 projections run on bf16 mma with each operand split into high and low halves
// (as DIT_HEAD), 64 columns of x at a time: the loader streams the weights' 64-row tiles through two stages of two
// pages (high, low), each warp multiplies its 16 rows, the storer writes the 128 x 64 tile of x with TMA
#pragma once
#include "../h3.cuh"

struct DitStepOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_DIT_STEP;
    static constexpr int KV = H3_VIDEO_LATENT_CHANNELS, KA = H3_AUDIO_LATENT_CHANNELS; // 96, 32
    static constexpr int KC = KV / 32; // 32-channel slices of the video latents
    static constexpr int NCHUNK = HIDDEN_DIM / 64; // 84 column chunks of x
    using w_t = kittens::st_bf<64, 32>; // 64 output rows x 32 input channels of a weight
    using out_t = kittens::st_bf<128, 64>; // a 64-column chunk of x
    static_assert(KA == 32 && (KC + 1) * sizeof(w_t) <= config::PAGE_SIZE && sizeof(out_t) <= config::PAGE_SIZE);
    // pages: stage st's high halves in 2 st, low halves in 2 st + 1 (KC video tiles, then the audio tile); x in 4
    static constexpr int OUT_PAGE = 4;
    static constexpr int FULL = 0, EMPTY = 2, OUT_FULL = 4, OUT_EMPTY = 5; // semaphores: 2 stages each, then the out page

    struct controller {
        template <typename globals>
        static __device__ int release_lid(const globals &g, typename config::instruction_t &instruction, int &query) {
            return query; // stage 0's pages, stage 1's, then the out page
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g, megakernel::state<config> &s) {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                kittens::init_semaphore(s.semaphores()[FULL + st], 1); // a chunk's weights landed
                kittens::init_semaphore(s.semaphores()[EMPTY + st], config::NUM_CONSUMER_WARPS); // every warp read them
            }
            kittens::init_semaphore(s.semaphores()[OUT_FULL], config::NUM_CONSUMER_WARPS); // every warp staged its rows
            kittens::init_semaphore(s.semaphores()[OUT_EMPTY], 1); // the TMA store read the stage
            return 6;
        }
    };

    __device__ static inline w_t &tile(megakernel::state<config> &s, int lid, int i) {
        return *reinterpret_cast<w_t *>(reinterpret_cast<char *>(s.pages[s.pid(lid)].data) + i * sizeof(w_t));
    }

    // the weights of x's column chunk n into stage n % 2: proj_in's rows n * 64.. (high halves, then low halves at
    // HIDDEN_DIM + n * 64..), and audio_proj_in's on tiles with audio rows
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return;
            const int audio = s.instruction()[8];
            for (int n = 0; n < NCHUNK; ++n) {
                const int st = n % 2;
                if (n < 2) {
                    s.wait_page_ready(s.pid(2 * st));
                    s.wait_page_ready(s.pid(2 * st + 1));
                } else kittens::wait(s.semaphores()[EMPTY + st], (n / 2 - 1) & 1);
                auto &full = s.semaphores()[FULL + st];
                kittens::tma::expect_bytes(full, (2 * KC + (audio ? 2 : 0)) * sizeof(w_t));
                #pragma unroll
                for (int kc = 0; kc < KC; ++kc) {
                    megakernel::tma::load_async(tile(s, 2 * st, kc), g.step_w, {0, 0, n, kc}, full);
                    megakernel::tma::load_async(tile(s, 2 * st + 1, kc), g.step_w, {0, 0, NCHUNK + n, kc}, full);
                }
                if (audio) {
                    megakernel::tma::load_async(tile(s, 2 * st, KC), g.step_aw, {0, 0, n, 0}, full);
                    megakernel::tma::load_async(tile(s, 2 * st + 1, KC), g.step_aw, {0, 0, NCHUNK + n, 0}, full);
                }
            }
        }
    };

    // the scheduler update's ops, each rounded as torch's eager ones: never fused into an FMA
    struct mul_rn { template <typename T> static __device__ inline T op(const T &a, const T &b) {
        return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)); } };
    struct add_rn { template <typename T> static __device__ inline T op(const T &a, const T &b) {
        return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y)); } };
    static constexpr int PAD = -1, VIDEO = -2, AUDIO = -3; // step_src of a row that is not text

    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            consumers_wait_for_producers(g, s); // the step before's head of these rows
            const int lane = kittens::laneid(), w = kittens::warpid();
            const int row_tile = s.instruction()[1], step = s.instruction()[STEP_WORD], audio = s.instruction()[8];
            const int R = g.x.rows();
            const int prev_tile = ((step - 1) * R + row_tile * 128) / 16 + w; // the step before's rows in head_v, head_a
            const int lat_tile = row_tile * 8 + w; // warp w: rows 16w..16w+15 of the tile, in 16-row units
            const float s_v = __int_as_float(s.instruction()[2]), ratio_v = __int_as_float(s.instruction()[3]),
                        rest_v = __int_as_float(s.instruction()[4]), s_a = __int_as_float(s.instruction()[5]),
                        ratio_a = __int_as_float(s.instruction()[6]), rest_a = __int_as_float(s.instruction()[7]);
            const int row_top = row_tile * 128 + 16 * w + lane / 4, row_bot = row_top + 8; // this lane's rows
            const int src_top = __ldcg(g.step_src.raw_ptr + row_top), src_bot = __ldcg(g.step_src.raw_ptr + row_bot);
            const float v_top = src_top == VIDEO, v_bot = src_bot == VIDEO, a_top = src_top == AUDIO, a_bot = src_bot == AUDIO;
            typename kittens::rt_fl<16, 64>::col_vec mask_v, mask_a, s_row, ratio_row, rest_row; // per row of this lane
            mask_v.data[0][0] = make_float2(v_top, v_bot);
            mask_a.data[0][0] = make_float2(a_top, a_bot);
            s_row.data[0][0] = make_float2(v_top ? s_v : s_a, v_bot ? s_v : s_a); // video's scalars or audio's
            ratio_row.data[0][0] = make_float2(v_top ? ratio_v : ratio_a, v_bot ? ratio_v : ratio_a);
            rest_row.data[0][0] = make_float2(v_top ? rest_v : rest_a, v_bot ? rest_v : rest_a);
            const bool text = src_top >= 0 || src_bot >= 0;

            // this warp's 16 rows of latents (step_lat is in compact row order) as mma's A operand; from step 1 on the
            // scheduler update first, written back: velocity from head_v on video rows, head_a on audio rows
            kittens::rt_bf<16, 32> a_hi[KC], a_lo[KC];
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) {
                kittens::rt_fl<16, 32> lat, vel, t;
                kittens::warp::load(lat, g.step_lat, {0, 0, lat_tile, kc});
                if (step > 0) {
                    kittens::warp::load(vel, g.head_v, {0, 0, prev_tile, kc});
                    kittens::warp::mul_row(vel, vel, mask_v); // exact: x 1 or x 0
                    if (audio && kc == 0) { // audio's 32 channels
                        kittens::warp::load(t, g.head_a, {0, 0, prev_tile, 0});
                        kittens::warp::mul_row(t, t, mask_a);
                        kittens::warp::add(vel, vel, t); // exact: one of the two is 0
                    }
                    kittens::warp::row_map<mul_rn>(t, vel, s_row);       // s * v
                    kittens::warp::bin_map<add_rn>(t, lat, t);           // denoised = x + s * v
                    kittens::warp::row_map<mul_rn>(t, t, rest_row);      // (1 - ratio) * denoised
                    kittens::warp::row_map<mul_rn>(lat, lat, ratio_row); // ratio * x
                    kittens::warp::bin_map<add_rn>(lat, lat, t);
                    kittens::warp::store(g.step_lat, lat, {0, 0, lat_tile, kc});
                }
                kittens::warp::copy(a_hi[kc], lat); // latents = a_hi + a_lo to about 2^-16
                kittens::warp::copy(t, a_hi[kc]);
                kittens::warp::sub(t, lat, t);
                kittens::warp::copy(a_lo[kc], t);
            }
            __threadfence(); // the written-back latents, before the storer's release

            auto &out = *reinterpret_cast<out_t *>(s.pages[s.pid(OUT_PAGE)].data);
            if (w == 0) s.wait_page_ready(s.pid(OUT_PAGE));
            kittens::group<config::NUM_CONSUMER_WARPS>::sync(1); // the out page is ours
            for (int n = 0; n < NCHUNK; ++n) {
                const int st = n % 2;
                kittens::wait(s.semaphores()[FULL + st], (n / 2) & 1);
                kittens::rt_fl<16, 64> acc, acc_a; // high x high + low x high + high x low
                kittens::warp::zero(acc);
                kittens::rt_bf<64, 32> b;
                #pragma unroll
                for (int kc = 0; kc < KC; ++kc) {
                    kittens::warp::load(b, tile(s, 2 * st, kc));
                    kittens::warp::mma_ABt(acc, a_hi[kc], b, acc);
                    kittens::warp::mma_ABt(acc, a_lo[kc], b, acc);
                    kittens::warp::load(b, tile(s, 2 * st + 1, kc));
                    kittens::warp::mma_ABt(acc, a_hi[kc], b, acc);
                }
                if (audio) { // audio rows' 32 channels sit in slice 0
                    kittens::warp::zero(acc_a);
                    kittens::warp::load(b, tile(s, 2 * st, KC));
                    kittens::warp::mma_ABt(acc_a, a_hi[0], b, acc_a);
                    kittens::warp::mma_ABt(acc_a, a_lo[0], b, acc_a);
                    kittens::warp::load(b, tile(s, 2 * st + 1, KC));
                    kittens::warp::mma_ABt(acc_a, a_hi[0], b, acc_a);
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[EMPTY + st]);
                if (n >= NCHUNK - 2) { // the stage's last chunk: hand its pages on
                    s.warp_finish_page(s.pid(2 * st), 1);
                    s.warp_finish_page(s.pid(2 * st + 1), 1);
                }

                // + bias, kept on video (audio) rows only; text rows copied in after; bf16
                typename kittens::rt_fl<16, 64>::row_vec bias;
                kittens::warp::load(bias, g.step_b, {0, 0, 0, n});
                kittens::warp::add_col(acc, acc, bias);
                kittens::warp::mul_row(acc, acc, mask_v);
                if (audio) {
                    kittens::warp::load(bias, g.step_ab, {0, 0, 0, n});
                    kittens::warp::add_col(acc_a, acc_a, bias);
                    kittens::warp::mul_row(acc_a, acc_a, mask_a);
                    kittens::warp::add(acc, acc, acc_a);
                }
                kittens::rt_bf<16, 64> o;
                kittens::warp::copy(o, acc);
                if (text) { // rows gathered by index: no kittens load for these
                    #pragma unroll
                    for (int j = 0; j < o.width; ++j) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int src = (k & 1) ? src_bot : src_top;
                            const int c = 64 * n + 16 * j + 2 * (lane % 4) + (k >= 2 ? 8 : 0);
                            if (src >= 0)
                                o.tiles[0][j].data[k] = *reinterpret_cast<const kittens::bf16_2 *>(
                                    g.step_text.raw_ptr + (long long)src * HIDDEN_DIM + c);
                        }
                    }
                }
                if (n > 0) kittens::wait(s.semaphores()[OUT_EMPTY], (n - 1) & 1); // the store read the chunk before
                kittens::st_subtile<out_t, 16, 64> rows_w(out, {w, 0}); // store takes the tile by non-const reference
                kittens::warp::store(rows_w, o);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // visible to the TMA store
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[OUT_FULL]);
            }
        }
    };

    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            auto &out = *reinterpret_cast<out_t *>(s.pages[s.pid(OUT_PAGE)].data);
            const int row_tile = s.instruction()[1];
            for (int n = 0; n < NCHUNK; ++n) {
                kittens::wait(s.semaphores()[OUT_FULL], n & 1);
                if (kittens::laneid() == 0) {
                    kittens::tma::store_async(g.x, out, {0, 0, row_tile, n});
                    kittens::tma::store_async_read_wait(); // the TMA store read the page
                }
                __syncwarp();
                kittens::warp::arrive(s.semaphores()[OUT_EMPTY]);
            }
            if (kittens::laneid() == 0) {
                kittens::tma::store_async_wait(); // x landed in global
                signal_done(g, s);
            }
            s.warp_finish_page(s.pid(OUT_PAGE), config::NUM_CONSUMER_WARPS);
        }
    };
};
