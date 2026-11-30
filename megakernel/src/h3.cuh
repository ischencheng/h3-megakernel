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
#define OPCODE_DEC_ROWQUANT 8
#define OPCODE_DEC_GEMM 9
#define OPCODE_DEC_ATTN 10

// instruction words 26-31 hold the cross-sm dependencies, see deps.cuh
#define DEP_WAIT 26 // counter to wait on
#define DEP_COUNT 27 // count it must reach, 0 for no wait
#define DEP_SIGNAL 28 // counters to add one to when done, stored + 1, 0 for none
#define DEP_SIGNALS 4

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
#define VSA_TILE 64 // tokens per sparse attention tile
#define H3_NUM_MODALITIES 3
#define H3_TEXT_EMBED_DIM 5120
#define H3_VIDEO_LATENT_CHANNELS 96
#define H3_AUDIO_LATENT_CHANNELS 32

#define H3_VIDEO_TOKENS 37296
#define H3_AUDIO_TOKENS 414
#define H3_NUM_TILES 668

// constants for the h3 video decoder: 26 vit blocks of 32 heads of 64
#define DEC_BLOCKS 26
#define DEC_HIDDEN 2048
#define DEC_FFN 8192
#define DEC_HEADS 32
#define DEC_HEAD_DIM 64
#define DEC_ROTARY 48 // rope channels of each head
#define DEC_W_ROWS (4 * DEC_HIDDEN + 2 * DEC_FFN) // qkv, out and w1 rows of one block


struct globals_t {
    using instruction_layout = megakernel::instruction_layout<config>;
    using timing_layout = megakernel::timing_layout<config>;

    // kittens::gl encodes device pointer + 4D shape, Each dim either fixed at compile or -1, meaning it
    // needs to be passed in construction
    using test_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM, kittens::st_bf<128, 64>>; // [rows, 5376]

    using hidden_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM, kittens::st_bf<128, 64>>; // [S, 5376], hidden dim for DiT
    using hidden_col_t = kittens::gl<kittens::bf16, 1, 1, 1, H3_HIDDEN_DIM>; // [5376] shape
    using adaln_table_t = kittens::gl<kittens::bf16, 1, 1, -1, -1>; // [unique timesteps, row stride], shift/scale/gate at offsets
    using token_index_t = kittens::gl<int, 1, 1, 1, -1>; // [S], which table row each token uses
    using packed_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, H3_HIDDEN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>>; // [S, 2688]
    using scales_t = kittens::gl<kittens::bf16, 1, 1, -1, 256, kittens::sv_bf<256>>; // [ceil(S/128) * 84, 512 bytes] swizzled e4m3 scales, bf16 = carrier (TK has no fp8 sv)
    using gemm_out_t = kittens::gl<kittens::bf16, 1, 1, -1, -1, kittens::st_bf<64, 128>>; // 128x128 tile, 64 row half

    using qkv_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_ATTN_DIM, kittens::st_bf<VSA_TILE, H3_HEAD_DIM>>; // [rows, 7168] in tile order
    using pooled_t = kittens::gl<float, 1, H3_NUM_ATTENTION_HEADS, -1, H3_HEAD_DIM>; // [56, tiles, 128]
    using tile_sizes_t = kittens::gl<int, 1, 1, 1, -1>; // [tiles], valid tokens per tile
    using fp4_rows_t = kittens::gl<kittens::fp8e4m3, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, tokens, bytes], fp8 = byte carrier
    using lists_t = kittens::gl<int, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, blocks, blocks]
    using counts_t = kittens::gl<int, 1, 1, H3_NUM_ATTENTION_HEADS, -1>; // [56, blocks]
    using scores_t = kittens::gl<float, 1, H3_NUM_ATTENTION_HEADS, -1, -1>; // [56, tiles, tiles]
    using fp4_cols_t = kittens::gl<kittens::fp8e4m3, 1, H3_NUM_ATTENTION_HEADS, H3_HEAD_DIM, -1>; // [56, 128, bytes] for v
    using counters_t = kittens::gl<int, 1, 1, 1, -1>; // [counters]

    using dec_rows_t = kittens::gl<float, 1, 1, -1, DEC_HIDDEN>; // [rows, 2048] fp32 residual stream
    using dec_table_t = kittens::gl<float, 1, 1, -1, -1>; // [entries, columns]
    using dec_vec_t = kittens::gl<float, 1, 1, 1, -1>; // per row or per channel
    using dec_heads_t = kittens::gl<kittens::half, -1, -1, DEC_HEADS, DEC_HEAD_DIM,
                                    kittens::tma::descriptor<kittens::st_hf<128, DEC_HEAD_DIM>, 1>,
                                    kittens::tma::descriptor<kittens::st_hf<64, DEC_HEAD_DIM>, 1>,
                                    kittens::tma::descriptor<kittens::st_hf<16, DEC_HEAD_DIM>, 1>>; // [tiles, tokens, 32, 64], tokens are tma rows
    using dec_half_t = kittens::gl<kittens::half, 1, 1, -1, DEC_FFN>; // [rows, 8192]
    using dec_i8_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, DEC_HIDDEN, kittens::st_fp8e4m3<128, 64>>; // int8 rows, fp8 = byte carrier
    using dec_i8_ffn_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, DEC_FFN, kittens::st_fp8e4m3<128, 64>>;


    // usage: g.instructions[{sm_id, i, 0}] and g.timings[{sm_id, i, 0}]
    instruction_layout instructions; // [num_sms, num_instructions, INSTRUCTION_WIDTH]
    timing_layout timings;           // [num_sms, num_instructions, TIMING_WIDTH]

    test_t input_weights; // DO NOT USE
    test_t output_weights; // DO NOT USE

    hidden_t x; // hidden weights of Dit
    hidden_col_t norm_weight_vec; // weights per dim for RMS norm
    adaln_table_t adaln_table; // AdaLN modulation table, one row per unique timestep
    token_index_t adaln_index; // table row for each token
    packed_t packed; // output for norm mod quant op
    scales_t scales; // output for norm mod quant op
    packed_t w_packed; // W_qkv fp4 info
    scales_t w_scales; // W_qkv scale factors for dequantization
    gemm_out_t gemm_out; // GEMM output

    qkv_t q, k, v; // attention inputs after qk norm and rope, pad rows zero
    pooled_t q_pooled, k_pooled, v_pooled; // mean of each tile
    tile_sizes_t tile_sizes;
    fp4_rows_t q_fp4, q_sf, k_fp4, k_sf; // [56, tokens, 64] e2m1 pairs, [56, tokens, 8] e4m3 scales
    fp4_cols_t v_fp4, v_sf; // [56, 128, tokens / 2], [56, 128, tokens / 16]
    lists_t q2k_idx; // key blocks of each query block, last first, zero after the count
    counts_t q2k_num;
    fp4_rows_t q2k_quad; // which 64x64 quarters of each listed block, bits 1 2 4 8
    scores_t vsa_scores; // pooled q . k / sqrt(128), for the gate branch
    counters_t counters; // dependency counters, zeroed before each launch

    dec_rows_t dec_x; // decoder residual stream, updated in place
    dec_table_t dec_norm; // [2 x blocks, 2048] norm1 and norm2 weights
    dec_heads_t dec_o; // attention output
    dec_half_t dec_h; // swiglu output
    dec_i8_t dec_a; // int8 rows for the 2048-deep linears
    dec_vec_t dec_s; // their scales
    dec_i8_ffn_t dec_a_ffn; // int8 rows for w2
    dec_vec_t dec_s_ffn;
    dec_heads_t dec_q, dec_k, dec_v; // [2 x tiles, tokens, 32, 64]: two buffers, so a block's qkv never overwrites keys the last block's attention reads
    dec_i8_t dec_w; // [blocks x 24576, 2048] int8 qkv, out and w1 of each block
    dec_i8_ffn_t dec_w_ffn; // [blocks x 2048, 8192] int8 w2
    dec_vec_t dec_wscale, dec_wbias; // per output channel, w2's after every block's w rows
    dec_table_t dec_gate; // [2 x blocks, 2048] scale1 and scale2
    dec_table_t dec_cos, dec_sin; // [rows, 48]

    // launch shape for kittens::py::bind_kernel: one block per SM, since the
    // runtime indexes instructions by get_smid(), not blockIdx.x
    dim3 grid() { return dim3(instructions.depth()); }
    dim3 block() { return dim3(config::NUM_THREADS); }
    int dynamic_shared_memory() { return config::DYNAMIC_SHARED_MEMORY; }
};