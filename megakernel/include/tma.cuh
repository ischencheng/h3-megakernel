#pragma once

#include "kittens.cuh"

// needed to overwrite kittens::tma which has some issues with sm_120 when it comes to increasing registers/SM

namespace megakernel {
namespace tma {

// kittens::tma::load_async writes shared::cluster, which ptxas turns into an extern call on sm_120 (CALL.ABS), and an
// extern call makes it ignore setmaxnreg (C7506); these write shared::cta. axis = the tile's row axis of the descriptor
template <int axis, kittens::ducks::st::all ST, kittens::ducks::gl::all GL, kittens::ducks::coord::tile COORD = kittens::coord<ST>>
__device__ static inline void load_async(ST &dst, const GL &src, const COORD &idx, kittens::semaphore &bar) {
    const uint64_t tma_ptr = reinterpret_cast<uint64_t>(src.template get_tma<ST, axis>());
    const uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    const uint32_t dst_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst));
    const kittens::coord<kittens::ducks::default_type> unit_coord = idx.template unit_coord<axis, 3>();
    const int4 c = kittens::tma::detail::tma_coords<ST, axis>(unit_coord);
    asm volatile("cp.async.bulk.tensor.5d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%3, %4, %5, %6, %7}], [%2];"
                 :: "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr), "n"(0), "r"(c.x), "r"(c.y), "r"(c.z), "r"(c.w)
                 : "memory");
}
template <kittens::ducks::st::all ST, kittens::ducks::gl::all GL, kittens::ducks::coord::tile COORD = kittens::coord<ST>>
__device__ static inline void load_async(ST &dst, const GL &src, const COORD &idx, kittens::semaphore &bar) {
    load_async<kittens::dim::ROW, ST, GL, COORD>(dst, src, idx, bar);
}

template <kittens::ducks::sv::all SV, kittens::ducks::gl::all GL, kittens::ducks::coord::vec COORD = kittens::coord<SV>>
__device__ static inline void load_async(SV &dst, const GL &src, const COORD &idx, kittens::semaphore &bar) {
    constexpr int dim1 = kittens::detail::tma::sv_tma_dim1<SV>;
    const kittens::coord<> unit_coord = idx.template unit_coord<-1, 3>();
    const uint64_t tma_ptr = reinterpret_cast<uint64_t>(src.template get_tma<SV, -1>());
    const uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
    const uint32_t dst_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst));
    #pragma unroll
    for (int i = 0; i < kittens::detail::tma::sv_tma_dim2<SV>; i++) {
        kittens::coord<> c = unit_coord;
        c.c += i * dim1;
        asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%3, %4, %5, %6}], [%2];"
                     :: "r"(dst_ptr + i * dim1 * static_cast<uint32_t>(sizeof(typename SV::dtype))), "l"(tma_ptr),
                        "r"(mbar_ptr), "r"(c.c), "r"(c.r), "r"(c.d), "r"(c.b)
                     : "memory");
    }
}

} // namespace tma
} // namespace megakernel
