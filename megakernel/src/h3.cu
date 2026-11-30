// Python binding for the H3 megakernel: one kernel that dispatches every op by opcode.
// Add each new op to the mk<...> list below.

#include "h3.cuh"
#include "ops/add_one.cuh"
#include "ops/norm_mod_quant.cuh"
#include "ops/gemm.cuh"
#include "ops/vsa_pool.cuh"
#include "ops/attn_quant.cuh"
#include "ops/vsa_select.cuh"
#include "ops/dec_rowquant.cuh"
#include "ops/dec_gemm.cuh"
#include "ops/dec_attn.cuh"
#include "pyutils/pyutils.cuh"
#include <cute/arch/mma_sm120.hpp> // CUTLASS's NVFP4 mma

// fail the build if the FP4 mma not available
#if defined(__CUDA_ARCH__) && !defined(CUTE_ARCH_MXF4NVF4_4X_UE4M3_MMA_ENABLED)
#error "mxf4nvf4 block-scaled mma.sync not enabled: compile for sm_120a"
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // argument order must match the member order in globals_t
    // template arg is the kernel to launch (megakernel)
    // m: pybind module
    // name: python func name
    // remaining python args, which are the input weights and output weight storage
    kittens::py::bind_kernel<megakernel::mk<config, globals_t,
                                      AddOneOp, NormModQuantOp, GemmOp, VsaPoolOp, AttnQuantOp, VsaSelectOp,
                                      DecRowquantOp, DecGemmOp, DecAttnOp>>(
        m, "h3",
        &globals_t::instructions, // these are the 4 args
        &globals_t::timings,
        &globals_t::input_weights,
        &globals_t::output_weights,
        &globals_t::x,
        &globals_t::norm_weight_vec,
        &globals_t::adaln_table,
        &globals_t::adaln_index,
        &globals_t::packed,
        &globals_t::scales,
        &globals_t::w_packed,
        &globals_t::w_scales,
        &globals_t::gemm_out,
        &globals_t::q,
        &globals_t::k,
        &globals_t::v,
        &globals_t::q_pooled,
        &globals_t::k_pooled,
        &globals_t::v_pooled,
        &globals_t::tile_sizes,
        &globals_t::q_fp4,
        &globals_t::q_sf,
        &globals_t::k_fp4,
        &globals_t::k_sf,
        &globals_t::v_fp4,
        &globals_t::v_sf,
        &globals_t::q2k_idx,
        &globals_t::q2k_num,
        &globals_t::q2k_quad,
        &globals_t::vsa_scores,
        &globals_t::counters,
        &globals_t::dec_x,
        &globals_t::dec_norm,
        &globals_t::dec_o,
        &globals_t::dec_h,
        &globals_t::dec_a,
        &globals_t::dec_s,
        &globals_t::dec_a_ffn,
        &globals_t::dec_s_ffn,
        &globals_t::dec_q,
        &globals_t::dec_k,
        &globals_t::dec_v,
        &globals_t::dec_w,
        &globals_t::dec_w_ffn,
        &globals_t::dec_wscale,
        &globals_t::dec_wbias,
        &globals_t::dec_gate,
        &globals_t::dec_cos,
        &globals_t::dec_sin);
}
