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
#define OPCODE_ATTN_GATE 13 // attn_out + gate * coarse branch, NVFP4 quantized for GEMM_OUT
#define OPCODE_DEC_ROWQUANT 14 // video decoder: RMSNorm, Hadamard rotation and INT8 quantize of rows
#define OPCODE_DEC_GEMM 15 // video decoder: INT8 GEMM with its epilogues
#define OPCODE_DEC_ATTN 16 // video decoder: attention of one tile
#define OPCODE_DIT_HEAD 17 // DiT output head: norm_out and proj_out of 128 rows, the velocity
#define OPCODE_DEC_INPUT 18 // video decoder input from the velocity: Euler step, post_quant_conv and proj_in
#define OPCODE_DIT_STEP 19 // a denoising step's start on 128 rows: scheduler update of the latents, proj_in into x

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
#define H3_PATCH_DIM H3_VIDEO_LATENT_CHANNELS // proj_out's width: 24 latent channels x 1 x 2 x 2
#define H3_LATENT_CHANNELS 24

#define H3_VIDEO_TOKENS 37296
#define H3_AUDIO_TOKENS 414
#define H3_NUM_TILES 704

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

    using hidden_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM, kittens::st_bf<128, 64>, kittens::st_bf<64, 128>>; // [S, 5376], hidden dim for DiT; 64x128 = GEMM_OUT store
    using hidden_col_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_HIDDEN_DIM>; // [2 * layers, 5376], row 2 * layer + norm
    using adaln_table_t = kittens::gl<kittens::bf16, 1, -1, -1, -1>; // [layers, unique timesteps, row stride], shift/scale/gate at offsets
    using token_index_t = kittens::gl<int, 1, 1, 1, -1>; // [S], which table row each token uses
    using packed_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_HIDDEN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>, kittens::st_fp8e4m3<256, CHUNK_COLS / 2>>; // [S, 2688], weights [layers, N, 2688]; 256-row tiles for GEMM weights
    using scales_t = kittens::gl<kittens::bf16, 1, -1, -1, 256, kittens::sv_bf<256>, kittens::sv_bf<128>>; // [ceil(S/128) * 84, 512 bytes] swizzled e4m3 scales, bf16 = carrier (TK has no fp8 sv); weights [layers, ...]; halves for ATTN_SPARSE's V
    using gemm_out_t = kittens::gl<kittens::bf16, 1, 1, -1, -1, kittens::st_bf<64, 128>>; // 128x128 tile, 64 row half
    using packed_attn_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_ATTN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>, kittens::st_fp8e4m3<256, CHUNK_COLS / 2>>; // [rows, 3584] fp4, K = 7168
    using packed_ffn_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_FFN_DIM / 2, kittens::st_fp8e4m3<128, CHUNK_COLS / 2>, kittens::st_fp8e4m3<256, CHUNK_COLS / 2>>; // [rows, 7168] fp4, K = 14336
    using barriers_t = kittens::gl<int, 1, 1, 1, -1>; // [slots] finished-instruction counts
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
    using attn_qk_t = kittens::gl<kittens::fp8e4m3, 1, -1, -1, H3_HEAD_DIM / 2, kittens::st_fp8e4m3<128, H3_HEAD_DIM / 2>,
                                  kittens::st_fp8e4m3<64, H3_HEAD_DIM / 2>>; // [H, L, 64] fp4 Q, or K with rows permuted in 32-key groups; 64-key halves of K
    using attn_vt_t = kittens::gl<kittens::fp8e4m3, 1, -1, H3_HEAD_DIM, -1, kittens::st_fp8e4m3<H3_HEAD_DIM, 64>,
                                  kittens::st_fp8e4m3<H3_HEAD_DIM, 32>>; // [H, 128, L/2] fp4 V transposed; 64-key halves
    using attn_valid_t = kittens::gl<int, 1, 1, 1, -1>; // [2 * L/128] valid keys per 64-key half
    using attn_out_t = kittens::gl<kittens::bf16, 1, -1, -1, H3_HEAD_DIM, kittens::st_bf<64, H3_HEAD_DIM>>; // [H, L, 128]

    using dec_rows_t = kittens::gl<float, 1, 1, -1, DEC_HIDDEN>; // [rows, 2048] fp32 residual stream
    using dec_table_t = kittens::gl<float, 1, 1, -1, -1>; // [entries, columns]
    using dec_vec_t = kittens::gl<float, 1, 1, 1, -1>; // per row or per channel
    using step_w_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_VIDEO_LATENT_CHANNELS, kittens::st_bf<64, 32>>; // [2 x 5376, 96]
    using step_aw_t = kittens::gl<kittens::bf16, 1, 1, -1, H3_AUDIO_LATENT_CHANNELS, kittens::st_bf<64, 32>>; // [2 x 5376, 32]
    using dec_heads_t = kittens::gl<kittens::half, -1, -1, DEC_HEADS, DEC_HEAD_DIM,
                                    kittens::tma::descriptor<kittens::st_hf<128, DEC_HEAD_DIM>, 1>,
                                    kittens::tma::descriptor<kittens::st_hf<64, DEC_HEAD_DIM>, 1>,
                                    kittens::tma::descriptor<kittens::st_hf<16, DEC_HEAD_DIM>, 1>>; // [tiles, tokens, 32, 64], tokens are tma rows
    using dec_half_t = kittens::gl<kittens::half, 1, 1, -1, DEC_FFN>; // [rows, 8192]
    using dec_i8_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, DEC_HIDDEN, kittens::st_fp8e4m3<256, 32>, kittens::st_fp8e4m3<128, 32>>; // int8 rows, fp8 = byte carrier: 32-byte k steps of 256 rows (a) or 128 (w)
    using dec_i8_ffn_t = kittens::gl<kittens::fp8e4m3, 1, 1, -1, DEC_FFN, kittens::st_fp8e4m3<256, 32>, kittens::st_fp8e4m3<128, 32>>;
    using int_table_t = kittens::gl<int, 1, 1, -1, -1>;


    // usage: g.instructions[{sm_id, i, 0}] and g.timings[{sm_id, i, 0}]
    instruction_layout instructions; // [num_sms, num_instructions, INSTRUCTION_WIDTH]
    timing_layout timings;           // [num_sms, num_instructions, TIMING_WIDTH]

    test_t input_weights; // DO NOT USE
    test_t output_weights; // DO NOT USE

    hidden_t x; // hidden weights of Dit
    hidden_col_t norm_weight_vec; // weights per dim for RMS norm, row 0 = norm1, row 1 = norm2
    adaln_table_t adaln_table; // AdaLN modulation table, one row per unique timestep
    token_index_t adaln_index; // table row for each token
    packed_t packed; // output for norm mod quant op
    scales_t scales; // output for norm mod quant op
    packed_t w_packed; // W_qkv fp4 info, q, k, v, gate rows stacked
    scales_t w_scales; // W_qkv scale factors for dequantization
    gemm_out_t gemm_out; // GEMM output
    head_vec_t q_norm_weight, k_norm_weight; // norm_q / norm_k weights for the QKV epilogue
    rope_t rope_cos, rope_sin;
    packed_attn_t o_packed; // fp4 attention output, the to_out input [S, 7168]
    scales_t o_scales;
    packed_attn_t w_out_packed; // W_out fp4 [5376, 7168]
    scales_t w_out_scales;
    packed_t w_fc1_packed; // W_fc1 fp4 [2 * 14336, 5376], rows repacked so each 128-row tile is 64 value | 64 gate
    scales_t w_fc1_scales;
    packed_ffn_t ffn_packed; // fp4 SwiGLU output, the fc_out input [S, 14336]
    scales_t ffn_scales;
    packed_ffn_t w_fc2_packed; // W_fc2 fp4 [5376, 14336]
    scales_t w_fc2_scales;
    barriers_t barriers; // cross-SM dependencies, wait_for_producers and signal_done helpers defined below

    qkv_t q, k, v; // attention inputs after qk norm and rope, pad rows zero
    qkv_t gate; // W_gate * x (combines the coarse attention)
    pooled_t q_pooled, k_pooled, v_pooled; // mean of each tile
    tile_sizes_t tile_sizes;
    fp4_rows_t q_fp4, q_sf, k_fp4, k_sf; // [56, tokens, 64] e2m1 pairs, [56, tokens, 8] e4m3 scales
    fp4_cols_t v_fp4, v_sf; // [56, 128, tokens / 2], [56, 128, tokens / 16]
    lists_t q2k_idx; // key blocks of each query block, last first, zero after the count
    counts_t q2k_num;
    fp4_rows_t q2k_quad; // which 64x64 quarters of each listed block, bits 1 2 4 8
    scores_t vsa_scores; // pooled q . k / sqrt(128), for the gate branch
    pooled_t vsa_coarse; // softmax(vsa_scores) @ v_pooled, the gate branch's coarse attention, from VSA_SELECT
    
    attn_qk_t attn_q; // sparse attention inputs, SageAttention3 FP4 layouts (attn_qat_infer/api.py)
    scales_t attn_q_scales; // e4m3 per 16, 512 B per 64 rows
    attn_qk_t attn_k;
    scales_t attn_k_scales;
    attn_vt_t attn_vt;
    scales_t attn_vt_scales;
    attn_valid_t kv_valid;
    attn_out_t attn_out; // bf16 attention output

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

    // the DiT block's linears run on compact rows (VSA pad rows left out), attention on rows in tile order
    token_index_t row_map;   // [S] tile-order row of each compact row, for GEMM_QKV's scatter
    token_index_t tile_rows; // [rows] compact row of each tile-order row, -1 for a pad row, for ATTN_GATE

    // the DiT's output head and the video decoder's input, so the decoder runs in the DiT's launch
    hidden_col_t head_norm;  // [1, 5376] norm_out weight
    dec_table_t head_table;  // [timesteps, 2 x 5376] fp32: norm_out's shift | 1 + scale per timestep
    token_index_t head_index; // [S] head_table row of each compact row
    hidden_col_t head_w;     // [2 x 96, 5376] proj_out's fp32 weight as bf16 high halves, then low halves
    dec_vec_t head_b;        // [96] proj_out bias, fp32
    dec_table_t head_v;      // [S, 96] fp32 velocity of each compact row
    hidden_col_t head_aw;    // [2 x 32, 5376] audio_proj_out's fp32 weight as bf16 high halves, then low halves
    dec_vec_t head_ab;       // [32] audio_proj_out bias, fp32
    dec_table_t head_a;      // [S, 32] fp32 audio velocity of each compact row, written on tiles with DitHead.audio
    int_table_t din_vidx, din_lidx; // [decoder rows, 24] element of head_v / din_latents each channel reads
    dec_table_t din_latents; // [video rows, 96] x_t, the latents the last step starts from
    dec_vec_t din_params;    // [49] the last step's 1 - t (x0 = x + (1 - t) v), then latents_mean, latents_std
    dec_table_t din_conv;    // [24, 25] post_quant_conv weight | bias
    dec_table_t din_proj;    // [2048, 25] proj_in weight | bias
    dec_rows_t din_reg;      // [5, 2048] the register tokens, then the cls token (zeros)

    // DIT_STEP: the latents live here for the whole launch, and each step's x is made from them
    dec_table_t step_lat;    // [rows, 96] fp32 latents per compact row, updated in place each step: a video row's 96,
                             // an audio row's 32 in columns 0-31; zero elsewhere
    hidden_col_t step_text;  // [text tokens, 5376] bf16 _refined_text rows, put back into x every step
    token_index_t step_src;  // [rows] per compact row: its row of step_text, -2 video, -3 audio, -1 pad
    step_w_t step_w;         // [2 x 5376, 96] proj_in's fp32 weight as bf16 high halves, then low halves
    dec_vec_t step_b;        // [5376] proj_in bias, fp32
    step_aw_t step_aw;       // [2 x 5376, 32] audio_proj_in's fp32 weight as bf16 high halves, then low halves
    dec_vec_t step_ab;       // [5376] audio_proj_in bias, fp32

    // launch shape for kittens::py::bind_kernel: one block per SM, since the
    // runtime indexes instructions by get_smid(), not blockIdx.x
    dim3 grid() { return dim3(instructions.depth()); }
    dim3 block() { return dim3(config::NUM_THREADS); }
    int dynamic_shared_memory() { return config::DYNAMIC_SHARED_MEMORY; }
};


// Call after reading a shared-memory page with normal loads and before giving it back 
__device__ inline void fence_reads_before_tma() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

/* these helpers are for enforcing cross SM dependencies in the DAG set up by the python compiler */
// g.barriers[slot] counts the finished instructions that signal that slot. Python (scheduler.tensorize_instructions)
// picks the slots and writes them into the last three instruction words

// words 0-8 are the op's own; 16 words, 64 bytes, per instruction (config.cuh)
#define LAYER_STEP_WORD 9 // denoising step << 16 | DiT block: which block's weights, which step's tables
#define WAIT2_SLOT_WORD 10 // a second slot to wait on, e.g. the layer before's last readers of a buffer
#define WAIT2_COUNT_WORD 11 // 0 = no second wait
#define SIGNAL_SLOT2_WORD 12 // a second slot to increment, for output that two waiters' slots cover; 0 = none
#define SIGNAL_SLOT_WORD 13 // 0 = nobody waits on this instruction
#define WAIT_SLOT_WORD 14
#define WAIT_COUNT_WORD 15 // 0 = no wait

__device__ inline int ins_layer(const int *ins) { return ins[LAYER_STEP_WORD] & 0xffff; } // the DiT block
__device__ inline int ins_step(const int *ins) { return ins[LAYER_STEP_WORD] >> 16; } // the denoising step

// spin until barrier slot `slot` reaches `count`, one thread
template <typename globals>
__device__ inline void spin_on_slot(const globals &g, int slot, int count) {
    const int *bar = g.barriers.raw_ptr + slot;
    int done;
    while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(bar) : "memory");
        if (done >= count) break;
        __nanosleep(64);
    }
}

// called in loader and uses one thread. Needs to spin before producers are done
template <typename globals>
__device__ inline void wait_for_producers(const globals &g, megakernel::state<config> &s) {
    const int count = s.instruction()[WAIT_COUNT_WORD], count2 = s.instruction()[WAIT2_COUNT_WORD];
    if (count == 0 && count2 == 0) return;
    s.record(megakernel::TEVENT_AT_GMEM_WAIT);
    if (count) spin_on_slot(g, s.instruction()[WAIT_SLOT_WORD], count);
    if (count2) spin_on_slot(g, s.instruction()[WAIT2_SLOT_WORD], count2);
    s.record(megakernel::TEVENT_DONE_GMEM_WAIT);
    asm volatile("fence.proxy.async.global;\n" ::: "memory"); // producers' writes visible to our TMA loads
}

// for ops whose consumers read global memory themselves: each consumer warp calls it before its first read
template <typename globals>
__device__ inline void consumers_wait_for_producers(const globals &g, megakernel::state<config> &s) {
    const int count = s.instruction()[WAIT_COUNT_WORD], count2 = s.instruction()[WAIT2_COUNT_WORD];
    if (count == 0 && count2 == 0) return;
    if (kittens::laneid() == 0) {
        if (count) spin_on_slot(g, s.instruction()[WAIT_SLOT_WORD], count);
        if (count2) spin_on_slot(g, s.instruction()[WAIT2_SLOT_WORD], count2);
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    __syncwarp();
    int done; // every lane acquires
    if (count) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(g.barriers.raw_ptr + s.instruction()[WAIT_SLOT_WORD]) : "memory");
    if (count2) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(g.barriers.raw_ptr + s.instruction()[WAIT2_SLOT_WORD]) : "memory");
}

// call in storer with one thread, increment the count of this instruction's slots
template <typename globals>
__device__ inline void signal_done(const globals &g, megakernel::state<config> &s) {
    const int slot = s.instruction()[SIGNAL_SLOT_WORD], slot2 = s.instruction()[SIGNAL_SLOT2_WORD];
    if (slot == 0) return;
    asm volatile("fence.proxy.async.global;\n" ::: "memory"); // our TMA stores ordered before the release
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(g.barriers.raw_ptr + slot) : "memory");
    if (slot2) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(g.barriers.raw_ptr + slot2) : "memory");
}

// for ops whose consumers write global memory themselves: every consumer warp calls it after its last write
template <typename globals>
__device__ inline void consumers_signal_done(const globals &g, megakernel::state<config> &s) {
    kittens::group<config::NUM_CONSUMER_WARPS>::sync(1);
    if (threadIdx.x == 0) signal_done(g, s);
}
