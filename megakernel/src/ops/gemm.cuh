/*
NVFP4 GEMM: one 128x128 tile of C = A @ B.T, A = packed/scales, B = w_packed/w_scales
*/

#pragma once
#include "../h3.cuh"

struct GemmOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_GEMM;
    static constexpr int INPUT_PAGES = config::NUM_PAGES - 1; // last logical page is for storer
    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            constexpr int FIRST_OF_LAST = NUM_CHUNKS - INPUT_PAGES; // first of the last 4 K-steps
            if (query == INPUT_PAGES) return INPUT_PAGES; // staging page is released last
            return (FIRST_OF_LAST + query) % INPUT_PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            #pragma unroll
            for (int i = 0; i < INPUT_PAGES; ++i) {
                kittens::init_semaphore(s.semaphores()[i], 1); // tile is ready, full of data for gemm
                kittens::init_semaphore(s.semaphores()[INPUT_PAGES + i], config::NUM_CONSUMER_WARPS); // tile released computation complete in consumer
            }
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES], config::NUM_CONSUMER_WARPS); // out_full: a 64-row half is staged
            kittens::init_semaphore(s.semaphores()[2 * INPUT_PAGES + 1], 1); // out_empty: storer done reading
            return 2 * INPUT_PAGES + 2;
        }
    };

    // K-step i -> logical page i % 4; page = A 4 KB | B 4 KB | SFA 512 B | SFB 512 B
    struct loader {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() != 0) return; // one thread issues every block load
            const int row_tile = s.instruction()[1], col_tile = s.instruction()[2];
            for (int i = 0; i < NUM_CHUNKS; ++i) {
                const int slot = i % INPUT_PAGES;
                const int page_id = s.pid(slot);
                if (i < INPUT_PAGES) s.wait_page_ready(page_id); // acquire page from prev. instruction
                else kittens::wait(s.semaphores()[INPUT_PAGES + slot], (i / INPUT_PAGES - 1) & 1); // consumers done with K-step i - 4

                uint8_t *page = reinterpret_cast<uint8_t *>(s.pages[page_id].data);
                auto &a = *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page);
                auto &b = *reinterpret_cast<kittens::st_fp8e4m3<128, CHUNK_COLS / 2> *>(page + 4096);
                auto &sfa = *reinterpret_cast<kittens::sv_bf<256> *>(page + 8192);
                auto &sfb = *reinterpret_cast<kittens::sv_bf<256> *>(page + 8704);
                kittens::tma::expect(s.semaphores()[slot], a, b, sfa, sfb); // once everything loaded

                /* load inputs to gemm */
                kittens::tma::load_async(a, g.packed, {0, 0, row_tile, i}, s.semaphores()[slot]);
                kittens::tma::load_async(b, g.w_packed, {0, 0, col_tile, i}, s.semaphores()[slot]);
                kittens::tma::load_async(sfa, g.scales, {0, 0, row_tile * NUM_CHUNKS + i, 0}, s.semaphores()[slot]);
                kittens::tma::load_async(sfb, g.w_scales, {0, 0, col_tile * NUM_CHUNKS + i, 0}, s.semaphores()[slot]);
            }
        }
    };
};
