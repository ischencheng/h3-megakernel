#pragma once

// third party recognition: parts inspired by demo from Hazy Research
// See megakernel/include for LICENSE


#include "kittens.cuh" // for thunderkittens
#include "megakernel.cuh" // for our megakernal runtime
#include <iostream>

using config = megakernel::default_config;

// operations
#define OPCODE_TEST 1
#define OPCODE_ADD_ONE 2 // for writing with add_one
#define OPCODE_NORM_MOD_QUANT 3
#define OPCODE_GEMM 4
#define OPCODE_VSA_POOL 5
#define OPCODE_ATTN_QUANT 6
#define OPCODE_VSA_SELECT 7
#define OPCODE_ATTN_SPARSE 8
#define OPCODE_GEMM_QKV 9 // GEMM + QK-norm + RoPE epilogue
#define OPCODE_GEMM_OUT 10 // GEMM + gated residual epilogue
#define OPCODE_GEMM_FC1 11 // GEMM + SwiGLU + NVFP4 quantize epilogue
#define OPCODE_GEMM_FC2 12 // GEMM + gated residual epilogue, as GEMM_OUT

// constants for h3 architecture

#define RTX6000_SM_COUNT 188

#define HIDDEN_DIM 5376 // pref HIDDEN_DIM
#define H3_HIDDEN_DIM 5376 // repeat but leaving in in case i use both in different places
#define CHUNK_COLS 64 // how many columns are in one chunk (16 rows, 64 of hidden dim columns)
#define NUM_CHUNKS (HIDDEN_DIM / CHUNK_COLS)
#define NORM_EPS 1e-5f // the epsilon that fastvideo uses for RMSNorm calcs


#define H3_NUM_BLOCKS 50
#define H3_NUM_STEPS 8
#define H3_FFN_DIM 14336
#define H3_HEAD_DIM 128
#define H3_NUM_ATTENTION_HEADS 56
#define H3_ATTN_DIM (H3_NUM_ATTENTION_HEADS * H3_HEAD_DIM) // 7168, width of q, k and v
#define H3_ROPE_DIM 96 // RoPE rotates the first 96 of 128 head channels (2 * 3 * rope_freq_dim)
#define VSA_TILE 64 // tokens per sparse attention tile
#define H3_NUM_MODALITIES 3
#define H3_TEXT_EMBED_DIM 5120
#define H3_VIDEO_LATENT_CHANNELS 96
#define H3_AUDIO_LATENT_CHANNELS 32

#define H3_VIDEO_TOKENS 37296
#define H3_AUDIO_TOKENS 414
#define H3_NUM_TILES 668


struct globals_t {
    using instruction_layout = megakernel::instruction_layout<config>;
    using timing_layout = megakernel::timing_layout<config>;

    // kittens::gl encodes device pointer + 4D shape, Each dim either fixed at compile or -1, meaning it
    // needs to be passed in construction
    using test_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM, kittens::st_bf<128, 64>>; // [rows, 5376]

    using hidden_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM, kittens::st_bf<128, 64>, kittens::st_bf<64, 128>>; // [S, 5376], hidden dim for DiT; 64x128 = GEMM_OUT store
    using hidden_col_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM>; // [2 * layers, 5376], row 2 * layer + norm (0 = norm1, 1 = norm2)
    using adaln_table_t = kittens::gl<kittens::bf16, 1, -1, -1, -1>; // [layers, unique timesteps, row stride], shift/scale/gate at offsets
    using token_index_t = kittens::gl<int, 1, 1, 1, -1>; // [S], which table row each token uses
    using packed_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, H3_HIDDEN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [S, 2688]
    using scales_t = kittens::gl<kittens::bf16, 1, 1, -1, 256, kittens::sv_bf<256>>; // [ceil(S/128) * 84, 512 bytes] swizzled e4m3 scales, bf16 = carrier (TK has no fp8 sv)
    using gemm_out_t = kittens::gl<kittens::bf16, 1, 1, -1, -1, kittens::st_bf<64, 128>>; // 128x128 tile, 64 row half
    using packed_attn_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, H3_ATTN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [rows, 3584] fp4, K = 7168
    using packed_ffn_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, H3_FFN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [rows, 7168] fp4, K = 14336
    using barriers_t = kittens::gl<int, 1, -1, -1, -1>; // [layers, opcodes, indices + 1] finished-instruction counts
    using w_packed_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_HIDDEN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [layers, N, 2688] fp4 weights, K = 5376
    using w_packed_attn_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_ATTN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [layers, N, 3584], K = 7168
    using w_packed_ffn_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_FFN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [layers, N, 7168], K = 14336
    using w_scales_t = kittens::gl<kittens::bf16, 1, -1, -1, 256, kittens::sv_bf<256>>; // [layers, N / 128 * K / 64, 512 bytes]
    using head_vec_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HEAD_DIM>; // [layers, 128] per-head RMSNorm weight
    using rope_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_ROPE_DIM>; // [S, 96] cos or sin per token, rows padded to a multiple of 128

    using qkv_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_ATTN_DIM, kittens::st_bf<VSA_TILE, H3_HEAD_DIM>>; // [rows, 7168] in tile order
    using pooled_t = kittens::gl<float, 1, H3_NUM_ATTENTION_HEADS, -1, H3_HEAD_DIM>; // [56, tiles, 128]
    using tile_sizes_t = kittens::gl<int, 1, 1, 1, -1>; // [tiles], valid tokens per tile
    using fp4_rows_t = kittens::gl<kittens::fp8e4m3, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, tokens, bytes], fp8 = byte carrier
    using lists_t = kittens::gl<int, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, blocks, blocks]
    using counts_t = kittens::gl<int, 1, 1, H3_NUM_ATTENTION_HEADS, -1>; // [56, blocks]
    using scores_t = kittens::gl<float, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, tiles, tiles]
    using fp4_cols_t = kittens::gl<kittens::fp8e4m3, 1, H3_NUM_ATTENTION_HEADS, H3_HEAD_DIM, -1>; // [56, 128, bytes] for v
    using attn_qk_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_HEAD_DIM / 2, kittens::st_fp8e4m3<128, H3_HEAD_DIM / 2>>; // [H, L, 64] fp4 Q, or K with rows permuted in 32-key groups
    using attn_vt_t = kittens::gl<kittens::fp8e4m3, 1, -1, H3_HEAD_DIM, -1, kittens::st_fp8e4m3<H3_HEAD_DIM, 64>>; // [H, 128, L/2] fp4 V transposed
    using attn_valid_t = kittens::gl<int, 1, 1, 1, -1>; // [2 * L/128] valid keys per 64-key half
    using attn_out_t = kittens::gl<kittens::bf16, 1, -1, -1, H3_HEAD_DIM, kittens::st_bf<64, H3_HEAD_DIM>>; // [H, L, 128]


    // usage: g.instructions[{sm_id, i, 0}] and g.timings[{sm_id, i, 0}]
    instruction_layout instructions; // [num_sms, num_instructions, INSTRUCTION_WIDTH]
    timing_layout timings;           // [num_sms, num_instructions, TIMING_WIDTH]

    test_t input_weights; // DO NOT USE
    test_t output_weights; // DO NOT USE

    hidden_t x; // hidden weights of Dit
    hidden_col_t norm_weight_vec; // weights per dim for RMS norm, norm1 and norm2 of every layer
    adaln_table_t adaln_table; // AdaLN modulation table, one row per unique timestep
    token_index_t adaln_index; // table row for each token
    packed_t packed; // output for norm mod quant op
    scales_t scales; // output for norm mod quant op
    w_packed_t w_packed; // W_qkv fp4 info
    w_scales_t w_scales; // W_qkv scale factors for dequantization
    gemm_out_t gemm_out; // GEMM output
    head_vec_t q_norm_weight, k_norm_weight; // norm_q / norm_k weights for the QKV epilogue
    rope_t rope_cos, rope_sin;
    packed_attn_t o_packed; // fp4 attention output, the to_out input [S, 7168]
    scales_t o_scales;
    w_packed_attn_t w_out_packed; // W_out fp4 [5376, 7168]
    w_scales_t w_out_scales;
    w_packed_t w_fc1_packed; // W_fc1 fp4 [2 * 14336, 5376], rows repacked so each 128-row tile is 64 value | 64 gate
    w_scales_t w_fc1_scales;
    packed_ffn_t ffn_packed; // fp4 SwiGLU output, the fc_out input [S, 14336]
    scales_t ffn_scales;
    w_packed_ffn_t w_fc2_packed; // W_fc2 fp4 [5376, 14336]
    w_scales_t w_fc2_scales;
    barriers_t barriers; // cross-SM dependencies, wait_for_producers and signal_done helpers defined below

    qkv_t q, k, v; // attention inputs after qk norm and rope, pad rows zero
    pooled_t q_pooled, k_pooled, v_pooled; // mean of each tile
    tile_sizes_t tile_sizes;
    fp4_rows_t q_fp4, q_sf, k_fp4, k_sf; // [56, tokens, 64] e2m1 pairs, [56, tokens, 8] e4m3 scales
    fp4_cols_t v_fp4, v_sf; // [56, 128, tokens / 2], [56, 128, tokens / 16]
    lists_t q2k_idx; // key blocks of each query block, last first, zero after the count
    counts_t q2k_num;
    fp4_rows_t q2k_quad; // which 64x64 quarters of each listed block, bits 1 2 4 8
    scores_t vsa_scores; // pooled q . k / sqrt(128), for the gate branch
    
    attn_qk_t attn_q; // sparse attention inputs, SageAttention3 FP4 layouts (attn_qat_infer/api.py)
    scales_t attn_q_scales; // e4m3 per 16, 512 B per 64 rows
    attn_qk_t attn_k;
    scales_t attn_k_scales;
    attn_vt_t attn_vt;
    scales_t attn_vt_scales;
    attn_valid_t kv_valid;
    attn_out_t attn_out; // bf16 attention output

    // launch shape for kittens::py::bind_kernel: one block per SM, since the
    // runtime indexes instructions by get_smid(), not blockIdx.x
    dim3 grid() { return dim3(instructions.depth()); }
    dim3 block() { return dim3(config::NUM_THREADS); }
    int dynamic_shared_memory() { return config::DYNAMIC_SHARED_MEMORY; }
};


// Call after reading a shared-memory page with normal loads and before giving it back (an "empty" arrive or
// finish_page) to a loader that refills it with TMA. TMA writes through the async proxy, which is not ordered
// with our generic-proxy reads by the semaphore alone, so without this the refill can land mid-read.
// (NORM was nondeterministic at 37710 rows without it.)
__device__ inline void fence_reads_before_tma() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

/* these helpers are for enforcing cross SM dependencies in the DAG set up by the python compiler */
// format is g.barriers[layer][opcode][index] and the value stored is the number of finished instructions of that op
// for that index, so you might need this value to be a certain number before you can perform an op on the tile.
// The last index column counts every instruction of the op in the layer ("all").
// Words 28-31 of every instruction are reserved for this; scheduler.py fills them from the DAG:
//   28: signal index, the counter this instruction adds 1 to when it finishes
//   29: layer
//   30: wait = producer opcode (bits 0-7) | WAIT_PREV_LAYER (bit 8) | wait index << 9 (-1 = all of that op)
//   31: wait count

#define SIGNAL_INDEX_WORD 28
#define LAYER_WORD 29
#define WAIT_WORD 30
#define WAIT_COUNT_WORD 31
#define WAIT_PREV_LAYER (1 << 8) // producer is in the previous layer, e.g. NORM1 waiting on the last block's FC2

// called in loader and uses one thread. Needs to spin before producers are done
template <typename globals>
__device__ inline void wait_for_producers(const globals &g, megakernel::state<config> &s) {
    const int wait = s.instruction()[WAIT_WORD], count = s.instruction()[WAIT_COUNT_WORD];
    const int op = wait & 0xff;
    if (op == 0) return;
    const int layer = s.instruction()[LAYER_WORD] - ((wait & WAIT_PREV_LAYER) ? 1 : 0);
    const int index = wait >> 9; // arithmetic shift keeps -1
    const int *bar = &g.barriers[{0, layer, op, index < 0 ? g.barriers.cols() - 1 : index}];
    int done;
    while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(bar) : "memory");
        if (done >= count) break;
        __nanosleep(64);
    }
    asm volatile("fence.proxy.async.global;\n" ::: "memory"); // producers' writes visible to our TMA loads
}

// call in storer, increment this instruction's counter and its op's "all" counter
template <typename globals>
__device__ inline void signal_done(const globals &g, megakernel::state<config> &s) {
    const int layer = s.instruction()[LAYER_WORD], op = s.instruction()[0];
    int *bar = &g.barriers[{0, layer, op, s.instruction()[SIGNAL_INDEX_WORD]}];
    int *all = &g.barriers[{0, layer, op, g.barriers.cols() - 1}];
    asm volatile("fence.proxy.async.global;\n" ::: "memory"); // our TMA stores ordered before the release
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(bar) : "memory");
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(all) : "memory");
}
