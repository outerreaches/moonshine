#ifndef DS41_VISION_H
#define DS41_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native DeepSeek-V4.1-Flash-1214 Vision Encoder + 3x3 Aligner (`deepseek41v`,
 * `mmproj-1214.gguf`, 927 MiB, 298 tensors).
 *
 * Architecture:
 *   - Preprocessing (exact port of mtmd_image_preprocessor_deepseek41v):
 *       plan_grid (patch=14, merge=3, max_n_token=1024, min_pixels=295936),
 *       BICUBIC resize + centered gray-127 pad, mean=std=0.5 normalization,
 *       BF16 round-to-nearest-even of normalized pixels.
 *   - Patch embedding: Conv2D 14x14 stride 14 -> 1024 dims + bias.
 *   - 32 ViT blocks: RMSNorm (eps=1e-6), 16-head bidirectional attention
 *     (head_dim=64) with 2D Vision RoPE (theta=10000, sections={16,16,0,0})
 *     and exact FP32-accumulated 512-query-blocked attention, SiLU SwiGLU FFN
 *     (1024->2816->1024), v.post_ln RMSNorm.
 *   - Aligner: 3x3 spatial unfold (zero-padded to multiple of 3, 9216 dims) ->
 *     mm.1 (9216->5120 + bias) -> GELU_ERF -> mm.2 (5120->5120 + bias).
 *   - Reading-order sentinel assembly:
 *       [IMAGE_START] ([IMAGE]*n_llm_w [IMAGE_NEWLINE])*n_llm_h [IMAGE_END]
 *     output as host F32 [n_tokens, 5120] rows for direct injection into
 *     ds41_worker_prefill_embd (skipping Engram and using exp_probs_b_vl).
 *
 * Precision & Memory:
 *   - Uses strict FP32 accumulation (hipblasSgemm) for EVERY ViT matmul and
 *     attention op, avoiding the gfx1151 F16-accumulation drift documented in
 *     mtmd/models/deepseek4v.cpp.
 *   - Supports `--mmproj-stream` (`stream_layers = true`): validates all 298
 *     tensors fail-closed at startup with 0 B permanent GPU VRAM, streams one
 *     ~26 MiB ViT block at a time with overlapped CPU pread(), and frees all
 *     temporary GPU weights + activations before returning.
 */

typedef struct ds41_vision ds41_vision;

typedef struct {
    float   *embd_f32;   /* malloc'd [n_tokens, DS41_HIDDEN_SIZE] host F32 embeddings */
    uint32_t n_tokens;   /* n_llm_h * (n_llm_w + 1) + 2 */
    uint32_t grid_x;     /* n_llm_w (merged 3x3 cells wide) */
    uint32_t grid_y;     /* n_llm_h (merged 3x3 cells tall) */
    uint32_t resized_w;  /* padded width (multiple of 14) */
    uint32_t resized_h;  /* padded height (multiple of 14) */
    double   preproc_ms;
    double   encode_ms;
} ds41_vision_output;

bool ds41_vision_create(ds41_vision **out,
                        const char   *mmproj_gguf_path,
                        bool          stream_layers,
                        char         *error,
                        size_t        error_size);

bool ds41_vision_is_streamed(const ds41_vision *v);

void ds41_vision_destroy(ds41_vision *v);

void ds41_vision_output_free(ds41_vision_output *out);

/* Decode encoded image bytes (JPEG/PNG/GIF/BMP/TGA via Wuffs) and run ViT + aligner. */
bool ds41_vision_encode_memory(ds41_vision        *v,
                               const uint8_t      *img_bytes,
                               size_t              img_len,
                               ds41_vision_output *out,
                               char               *error,
                               size_t              error_size);

/* Encode raw RGB u8 pixels [height, width, 3]. */
bool ds41_vision_encode_rgb(ds41_vision        *v,
                            const uint8_t      *rgb,
                            int                 width,
                            int                 height,
                            ds41_vision_output *out,
                            char               *error,
                            size_t              error_size);

#ifdef __cplusplus
}
#endif

#endif /* DS41_VISION_H */
