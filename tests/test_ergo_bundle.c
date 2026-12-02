#include "ergo_bundle.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fail_count = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);         \
            fail_count++;                                                     \
        }                                                                     \
    } while (0)

static bool write_text(const char *path, const char *text)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    const size_t n = strlen(text);
    const bool ok = fwrite(text, 1u, n, fp) == n;
    fclose(fp);
    return ok;
}

int main(void)
{
    char dir[] = "/tmp/ergo_bundle_test_XXXXXX";
    CHECK(mkdtemp(dir) != NULL, "mkdtemp");
    char mpath[512];
    snprintf(mpath, sizeof mpath, "%s/moonshine-bundle.json", dir);
    char err[256];

    /* 1. Absent manifest -> detect returns false cleanly. */
    bool present = true;
    CHECK(ergo_bundle_detect(dir, &present, err, sizeof err), "detect empty");
    CHECK(!present, "absent bundle detected as false");

    /* 2. Valid bundle manifest. */
    const char *valid_json =
        "{\n"
        "  \"schema\": \"moonshine-ergo-mzg2-bundle-v1\",\n"
        "  \"static_file\": \"model-static.safetensors\",\n"
        "  \"static_sha256\": \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\n"
        "  \"mzg2_dir\": \"expert-store-mzg2\",\n"
        "  \"source_manifest_sha256\": \"0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba\",\n"
        "  \"moe_layers\": 63,\n"
        "  \"experts_per_layer\": 256,\n"
        "  \"static_tensor_count\": 1023,\n"
        "  \"static_file_bytes\": 51002736640\n"
        "}\n";
    CHECK(write_text(mpath, valid_json), "write valid manifest");
    CHECK(ergo_bundle_detect(dir, &present, err, sizeof err) && present, "detect present");

    ergo_bundle b;
    CHECK(ergo_bundle_load(&b, dir, err, sizeof err), "load valid bundle");
    CHECK(b.layers == 63u && b.experts_per_layer == 256u && b.static_tensor_count == 1023u,
          "bundle fields exact");

    /* 3. Negative tests: traversal path, wrong schema, wrong layer count, bad hex. */
    const char *bad_cases[4] = {
        /* traversal */
        "{\"schema\":\"moonshine-ergo-mzg2-bundle-v1\",\"static_file\":\"../evil.safetensors\","
        "\"static_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"mzg2_dir\":\"expert-store-mzg2\","
        "\"source_manifest_sha256\":\"0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba\","
        "\"moe_layers\":63,\"experts_per_layer\":256,\"static_tensor_count\":1023,\"static_file_bytes\":100}",
        /* wrong schema */
        "{\"schema\":\"moonshine-k31-mzg2-bundle-v1\",\"static_file\":\"model-static.safetensors\","
        "\"static_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"mzg2_dir\":\"expert-store-mzg2\","
        "\"source_manifest_sha256\":\"0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba\","
        "\"moe_layers\":63,\"experts_per_layer\":256,\"static_tensor_count\":1023,\"static_file_bytes\":100}",
        /* wrong layers */
        "{\"schema\":\"moonshine-ergo-mzg2-bundle-v1\",\"static_file\":\"model-static.safetensors\","
        "\"static_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\","
        "\"mzg2_dir\":\"expert-store-mzg2\","
        "\"source_manifest_sha256\":\"0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba\","
        "\"moe_layers\":64,\"experts_per_layer\":256,\"static_tensor_count\":1023,\"static_file_bytes\":100}",
        /* uppercase hex */
        "{\"schema\":\"moonshine-ergo-mzg2-bundle-v1\",\"static_file\":\"model-static.safetensors\","
        "\"static_sha256\":\"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\","
        "\"mzg2_dir\":\"expert-store-mzg2\","
        "\"source_manifest_sha256\":\"0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba\","
        "\"moe_layers\":63,\"experts_per_layer\":256,\"static_tensor_count\":1023,\"static_file_bytes\":100}",
    };
    for (int i = 0; i < 4; i++) {
        CHECK(write_text(mpath, bad_cases[i]), "write bad manifest");
        CHECK(!ergo_bundle_load(&b, dir, err, sizeof err), "bad manifest must be rejected");
    }

    (void)unlink(mpath);
    (void)rmdir(dir);

    if (fail_count != 0) {
        fprintf(stderr, "test_ergo_bundle: %d failure(s)\n", fail_count);
        return 1;
    }
    printf("test_ergo_bundle: OK\n");
    return 0;
}
