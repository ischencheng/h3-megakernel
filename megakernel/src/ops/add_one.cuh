#pragma once
#include "../h3.cuh"


struct AddOneOp : megakernel::NoOp<config> {
    static constexpr int opcode = OPCODE_ADD_ONE;

    struct controller {
        template <typename globals>
        static __device__ int
        release_lid(const globals &g,
                    typename config::instruction_t &instruction, int &query) {
            // pages in the order we free them: 1-4 right away, 0 after the store,
            // so the next instruction's logical page 0 is one that's already free
            return (query + 1) % config::NUM_PAGES;
        }
        template <typename globals>
        static __device__ int init_semaphores(const globals &g,
                                              megakernel::state<config> &s) {
            kittens::init_semaphore(s.semaphores()[0], 1); // loaded
            kittens::init_semaphore(s.semaphores()[1], config::NUM_CONSUMER_WARPS); // each consumer completed
            return 2; // 2 semaphores used
        }
    };
    struct loader {
    template <typename globals>
    static __device__ void run(const globals &g, megakernel::state<config> &s) {
        int lane = kittens::laneid();
        if (lane == 0) {
            // logical page 0 holds the input tile
            int pid = s.pid(0);
            s.wait_page_ready(pid); // wait for the previous instruction to free it
            auto &tile = *reinterpret_cast<kittens::st_bf<128, 64> *>(s.pages[pid].data);
            kittens::tma::expect(s.semaphores()[0], tile); // expect one tile's worth of bytes
            megakernel::tma::load_async(tile, g.input_weights,
                                     {0, 0, s.instruction()[1], s.instruction()[2]}, // tile row, tile col
                                     s.semaphores()[0]);
        } else if (lane < config::NUM_PAGES) {
            // release the 4 pages this op doesn't use, take logical page 0
            int pid = s.pid(lane); 
            s.wait_page_ready(pid); // block until physical page is released
            s.finish_page(pid, config::NUM_CONSUMER_WARPS);
        }
    }
    };
    struct consumer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            // use thunderkittens consumers
            using consumers = kittens::group<config::NUM_CONSUMER_WARPS>;
            // the 128x64 input tile in logical page 0
            auto& tile = *static_cast<kittens::st_bf<128, 64> *>(s.pages[s.pid(0)].ptr());

            kittens::wait(s.semaphores()[0], 0); // wait for data load semaphore
            kittens::rt_bf<16, 64> r; // this warp's share: 128 rows / 8 warps
            consumers::load(r, tile); // kittens group splits 128 rows across the 8 consumer warps
            kittens::warp::add(r, r, __float2bfloat16(1.0f)); // add one op (dst, lhs, rhs)
            consumers::store(tile, r); // write this warp's rows from registers back to shared

            __syncwarp(); // all lanes' stores done before signaling
            if (kittens::laneid() == 0) kittens::arrive(s.semaphores()[1]); // 1 of NUM_CONSUMER_WARPS
        }
    };
    struct storer {
        template <typename globals>
        static __device__ void run(const globals &g, megakernel::state<config> &s) {
            if (kittens::laneid() == 0) {
                int pid = s.pid(0);
                auto &tile = *static_cast<kittens::st_bf<128, 64> *>(s.pages[pid].ptr());

                kittens::wait(s.semaphores()[1], 0); // all consumer warps finished writing
                kittens::tma::store_async(g.output_weights, tile,
                                          {0, 0, s.instruction()[1], s.instruction()[2]}); // same tile coords as load
                kittens::tma::store_async_read_wait(); // TMA done reading smem, page safe to reuse
                s.finish_page(pid, config::NUM_CONSUMER_WARPS); // release logical page 0
            }
        }
    };



};