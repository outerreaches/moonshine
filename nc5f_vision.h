#ifndef NC5F_VISION_H
#define NC5F_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native Pixtral Vision Encoder + Spatial Patch Merger + MLP Projector for
 * Mistral 5 Flash (mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf).
 *
 * Architecture (277 GGUF tensors, 3.2 GiB BF16/F32):
 *   - Preprocessing: OpenCV bicubic resize (a=-0.75) preserving aspect ratio,
 *     longest_edge <= 1540, aligned up to patch_size * merge_size = 28,
 *     CLIP mean/std channel normalization.
 *   - Patch embedding: Conv2D 14x14 stride 14 -> 2048 dims, pre_ln RMSNorm.
 *   - 30 ViT blocks: RMSNorm (eps=1e-5), 16-head bidirectional attention
 *     (head_dim=128) with 2D interleaved-frequency RoPE (theta=10000) and
 *     exact FP32-accumulated online softmax, SiLU SwiGLU FFN (2048->6144->2048).
 *   - Projector: mm.input_norm RMSNorm -> 2x2 spatial patch_merger (8192->2048)
 *     -> GELU MLP (2048->H->H, H=5632 Flash / 3072 Nano) -> row-end v.token_embd.img_break interleave.
 */

#define NC5F_TOKEN_IMG_BREAK 12u
#define NC5F_TOKEN_IMG_END   13u

typedef struct nc5f_vision nc5f_vision;

typedef struct {
    uint16_t *embd_bf16; /* malloc'd [n_tokens, NC5F_HIDDEN_SIZE] host BF16 embeddings */
    uint32_t  n_tokens;  /* p_x * p_y + (p_y - 1) (excludes trailing [IMG_END]) */
    uint32_t  grid_x;    /* merged patches wide */
    uint32_t  grid_y;    /* merged patches tall */
    uint32_t  resized_w;
    uint32_t  resized_h;
    double    preproc_ms;
    double    encode_ms;
} nc5f_vision_output;

bool nc5f_vision_create(nc5f_vision **out,
                        const char   *mmproj_gguf_path,
                        char         *error,
                        size_t        error_size);

/* Extended create: when stream_layers=true, validates all 277 tensors up front with
 * 0 B permanent GPU weight footprint and streams each ViT block (104 MiB) + projector
 * on demand during image encoding (100% bit-exact BF16 output). */
bool nc5f_vision_create_ex(nc5f_vision **out,
                           const char   *mmproj_gguf_path,
                           bool          stream_layers,
                           char         *error,
                           size_t        error_size);

bool nc5f_vision_is_streamed(const nc5f_vision *v);

void nc5f_vision_destroy(nc5f_vision *v);

void nc5f_vision_output_free(nc5f_vision_output *out);

/* Inspect encoded image header (JPEG/PNG/GIF/BMP/TGA) via Wuffs on CPU only (zero GPU/ViT work)
 * and return the exact Pixtral merged token count matching nc5f_vision_encode_memory(). */
bool nc5f_vision_measure_memory(const nc5f_vision *v,
                                const uint8_t     *img_bytes,
                                size_t             img_len,
                                uint32_t          *out_n_tokens,
                                char              *error,
                                size_t             error_size);

/* Decode encoded image bytes (JPEG/PNG/GIF/BMP/TGA) via Wuffs and run the
 * Pixtral ViT + projector on GPU. Returns host BF16 [n_tokens, NC5F_HIDDEN_SIZE] rows. */
bool nc5f_vision_encode_memory(nc5f_vision        *v,
                               const uint8_t      *img_bytes,
                               size_t              img_len,
                               nc5f_vision_output *out,
                               char               *error,
                               size_t              error_size);

/* Encode raw RGB u8 pixels [height, width, 3]. */
bool nc5f_vision_encode_rgb(nc5f_vision        *v,
                            const uint8_t      *rgb,
                            int                 width,
                            int                 height,
                            nc5f_vision_output *out,
                            char               *error,
                            size_t              error_size);

#ifdef __cplusplus
}
#endif

#endif
