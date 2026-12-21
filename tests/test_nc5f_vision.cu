#include "nc5f_vision.h"
#include "nc5f_architecture.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float bf16_to_f32_h(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof f);
    return f;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mmproj.gguf> <image.jpg|png> [--stream | --compare-stream]\n", argv[0]);
        return 2;
    }
    bool stream_only = false;
    bool compare_stream = false;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--stream") == 0) stream_only = true;
        else if (strcmp(argv[i], "--compare-stream") == 0) compare_stream = true;
    }
    char err[512];
    const double t0 = now_s();
    nc5f_vision *v = nullptr;
    if (!nc5f_vision_create_ex(&v, argv[1], stream_only, err, sizeof err)) {
        fprintf(stderr, "FAIL: nc5f_vision_create_ex: %s\n", err);
        return 1;
    }
    printf("Loaded Pixtral vision encoder (%s, H=%u) in %.2fs\n",
           stream_only ? "streamed" : "resident", NC5F_HIDDEN_SIZE, now_s() - t0);

    FILE *f = fopen(argv[2], "rb");
    if (!f) { fprintf(stderr, "FAIL: cannot open %s\n", argv[2]); nc5f_vision_destroy(v); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t)sz);
    if (fread(bytes.data(), 1, (size_t)sz, f) != (size_t)sz) { fclose(f); nc5f_vision_destroy(v); return 1; }
    fclose(f);

    nc5f_vision_output out{};
    if (!nc5f_vision_encode_memory(v, bytes.data(), bytes.size(), &out, err, sizeof err)) {
        fprintf(stderr, "FAIL: nc5f_vision_encode_memory: %s\n", err);
        nc5f_vision_destroy(v);
        return 1;
    }
    double sum = 0.0, sq = 0.0;
    size_t nans = 0u;
    const size_t n = (size_t)out.n_tokens * (size_t)NC5F_HIDDEN_SIZE;
    for (size_t i = 0u; i < n; ++i) {
        const float x = bf16_to_f32_h(out.embd_bf16[i]);
        if (!std::isfinite(x)) nans++;
        else { sum += x; sq += (double)x * x; }
    }
    printf("PASS [vision encode]: resized=%ux%u grid=%ux%u tokens=%u (+1 [IMG_END]) "
           "preproc=%.1fms gpu=%.1fms mean=%.5f rms=%.5f nans=%zu\n",
           out.resized_w, out.resized_h, out.grid_x, out.grid_y, out.n_tokens,
           out.preproc_ms, out.encode_ms, sum / n, sqrt(sq / n), nans);

    nc5f_vision_output out2{};
    if (!nc5f_vision_encode_memory(v, bytes.data(), bytes.size(), &out2, err, sizeof err)) {
        fprintf(stderr, "FAIL: 2nd nc5f_vision_encode_memory: %s\n", err);
        nc5f_vision_output_free(&out);
        nc5f_vision_destroy(v);
        return 1;
    }
    const bool exact_repeat = (out.n_tokens == out2.n_tokens) &&
        (memcmp(out.embd_bf16, out2.embd_bf16, n * sizeof(uint16_t)) == 0);
    printf("PASS [vision repeat]: preproc=%.1fms gpu_warm=%.1fms bit_exact_repeat=%s\n",
           out2.preproc_ms, out2.encode_ms, exact_repeat ? "YES" : "NO");
    nc5f_vision_output_free(&out2);
    nc5f_vision_destroy(v);

    bool exact_stream = true;
    if (compare_stream && !stream_only) {
        const double ts0 = now_s();
        nc5f_vision *vs = nullptr;
        if (!nc5f_vision_create_ex(&vs, argv[1], true, err, sizeof err)) {
            fprintf(stderr, "FAIL: streamed nc5f_vision_create_ex: %s\n", err);
            nc5f_vision_output_free(&out);
            return 1;
        }
        const double load_s = now_s() - ts0;
        nc5f_vision_output outs1{}, outs2{};
        if (!nc5f_vision_encode_memory(vs, bytes.data(), bytes.size(), &outs1, err, sizeof err) ||
            !nc5f_vision_encode_memory(vs, bytes.data(), bytes.size(), &outs2, err, sizeof err)) {
            fprintf(stderr, "FAIL: streamed encode: %s\n", err);
            nc5f_vision_output_free(&outs1);
            nc5f_vision_output_free(&outs2);
            nc5f_vision_destroy(vs);
            nc5f_vision_output_free(&out);
            return 1;
        }
        exact_stream = (outs1.n_tokens == out.n_tokens) &&
                       (memcmp(outs1.embd_bf16, out.embd_bf16, n * sizeof(uint16_t)) == 0) &&
                       (memcmp(outs2.embd_bf16, out.embd_bf16, n * sizeof(uint16_t)) == 0);
        printf("%s [stream vs resident]: load=%.3fs cold=%.1fms warm=%.1fms bit_exact=%s\n",
               exact_stream ? "PASS" : "FAIL", load_s, outs1.encode_ms, outs2.encode_ms,
               exact_stream ? "YES" : "NO");
        nc5f_vision_output_free(&outs1);
        nc5f_vision_output_free(&outs2);
        nc5f_vision_destroy(vs);
    }

    nc5f_vision_output_free(&out);
    if (!exact_repeat || !exact_stream) return 1;
    return nans == 0u ? 0 : 1;
}
