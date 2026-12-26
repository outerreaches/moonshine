#ifndef HY41_VISION_H
#define HY41_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native Tencent Hy4.1-flash SigLIP2 Vision Encoder + RMSNorm MLP Adapter
 * (`vision.hy41`, 0.87 GiB, 441 BF16 tensors, zero hipBLAS dependency).
 *
 * Exact match to SGLang / HuggingFace HYV4VisionTransformer:
 *   - Preprocessing: smart_resize(factor=32, min_pixels=4096, max_pixels=4194304),
 *     PyTorch/PIL bicubic resize (a=-0.75), mean=std=0.5 normalization, 16x16 patchify.
 *   - Patch embedding: Conv2D(3 -> 1152, k=16, s=16) + bias + bilinear interpolated
 *     position_embedding[1:] (128x128 -> grid_h x grid_w, scale=(grid+0.1)/128, align_corners=False).
 *   - 27 ViT layers: LayerNorm (eps=1e-5, with mean & bias), 16-head bidirectional
 *     tiled online-softmax FlashAttention (head_dim=72, scale=1/sqrt(72), no causal mask,
 *     no 2D RoPE), MLP 1152 -> 4304 -> 1152 with exact GELU(erf) and biases.
 *   - Perceive adapter: RMSNorm(1152, eps=1e-5) -> 2x2 spatial unfold (4608) ->
 *     proj.0 (4608->4608+bias) -> GELU(erf) -> proj.2 (4608->3072+bias) ->
 *     append image_newline[3072] at end of every merged row -> [rows * (cols_m + 1), 3072].
 *   - Supports resident mode (0.87 GiB permanent GPU arena) or on-demand mode
 *     (0 B idle GPU RAM; validates all 441 tensors fail-closed at startup).
 */

typedef struct hy41_vision hy41_vision;

typedef struct {
    float   *embd_f32;   /* malloc'd [n_tokens, HY41_VIT_OUT_HIDDEN_SIZE] host F32 embeddings */
    uint32_t n_tokens;   /* grid_rows * grid_cols (visual tokens replacing IMAGE_PAD span) */
    uint32_t grid_rows;  /* grid_h / 2 */
    uint32_t grid_cols;  /* grid_w / 2 + 1 (includes trailing image_newline column) */
    uint32_t resized_w;  /* smart_resize width (multiple of 32) */
    uint32_t resized_h;  /* smart_resize height (multiple of 32) */
    double   preproc_ms;
    double   encode_ms;
} hy41_vision_output;

bool hy41_vision_create(hy41_vision **out,
                        const char   *vision_pack_path,
                        bool          on_demand,
                        char         *error,
                        size_t        error_size);

bool hy41_vision_is_on_demand(const hy41_vision *v);

void hy41_vision_destroy(hy41_vision *v);

void hy41_vision_output_free(hy41_vision_output *out);

/* Decode PNG/JPEG/GIF/BMP/TGA bytes via Wuffs and encode into visual token embeddings. */
bool hy41_vision_encode_memory(hy41_vision        *v,
                               const uint8_t      *img_bytes,
                               size_t              img_len,
                               hy41_vision_output *out,
                               char               *error,
                               size_t              error_size);

/* Encode raw RGB u8 pixels [height, width, 3]. */
bool hy41_vision_encode_rgb(hy41_vision        *v,
                            const uint8_t      *rgb,
                            int                 width,
                            int                 height,
                            hy41_vision_output *out,
                            char               *error,
                            size_t              error_size);

/* Exact Hy4.1-flash 3D MRoPE position builder (matches SGLang get_hy_v4_vl_mrope_positions):
 *   - `tokens`:        [n_tokens] full prompt token IDs containing paired IMAGE_START/PAD/END spans
 *   - `img_grid_rows`: [n_images] grid_rows (= grid_h / 2) for each image
 *   - `img_grid_cols`: [n_images] grid_cols (= grid_w / 2 + 1, including newline col) for each image
 *   - `out_pos_xyz`:   caller-allocated [n_tokens * 3] int32 ([t, h, w] per token)
 *   - `out_delta`:     receives mrope_delta = max(pos_xyz) + 1 - n_tokens for subsequent decode steps. */
bool hy41_build_mrope_positions(const uint32_t *tokens,
                                size_t          n_tokens,
                                const uint32_t *img_grid_rows,
                                const uint32_t *img_grid_cols,
                                size_t          n_images,
                                int32_t        *out_pos_xyz,
                                int32_t        *out_delta,
                                char           *error,
                                size_t          error_size);

#ifdef __cplusplus
}
#endif

#endif /* HY41_VISION_H */
