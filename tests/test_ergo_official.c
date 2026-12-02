#include "ergo_architecture.h"
#include "ergo_config.h"
#include "ergo_manifest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Official Amazon-FMR/Ergo checkpoint contract audit.
 *
 * Usage:
 *   test_ergo_official <checkpoint_root>
 *   test_ergo_official <checkpoint_root> --partial <N> [--index <path>]
 */
int main(int argc, char **argv)
{
    const char *root = argc > 1 ? argv[1] : getenv("ERGO_ROOT");
    if (root == NULL || root[0] == '\0') {
        fprintf(stderr, "usage: %s <checkpoint_root> [--partial N] [--index path]\n",
                argv[0]);
        return 2;
    }
    size_t partial_shards = 0u;
    const char *index_path = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) {
            partial_shards = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) {
            index_path = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    char error[512];
    if (!ergo_config_validate_file(root, error, sizeof error)) {
        fprintf(stderr, "FAIL config.json: %s\n", error);
        return 1;
    }
    if (!ergo_generation_config_validate_file(root, error, sizeof error)) {
        fprintf(stderr, "FAIL generation_config.json: %s\n", error);
        return 1;
    }

    ergo_manifest manifest;
    const bool loaded = index_path != NULL
                            ? ergo_manifest_load_file(&manifest, index_path,
                                                      error, sizeof error)
                            : ergo_manifest_load(&manifest, root,
                                                 error, sizeof error);
    if (!loaded) {
        fprintf(stderr, "FAIL manifest: %s\n", error);
        return 1;
    }

    k3_st_model model;
    memset(&model, 0, sizeof model);
    ergo_architecture_report report;
    if (partial_shards == 0u) {
        if (!ergo_manifest_open_model(&manifest, root, &model,
                                      error, sizeof error)) {
            fprintf(stderr, "FAIL open_model: %s\n", error);
            ergo_manifest_free(&manifest);
            return 1;
        }
        if (!ergo_manifest_reconcile(&manifest, &model, error, sizeof error)) {
            fprintf(stderr, "FAIL reconcile: %s\n", error);
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
        if (!ergo_architecture_validate(&model, &report, error, sizeof error)) {
            fprintf(stderr, "FAIL architecture: %s\n", error);
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
    } else {
        if (!ergo_manifest_open_shard_prefix(&manifest, root, partial_shards,
                                             &model, error, sizeof error)) {
            fprintf(stderr, "FAIL open_shard_prefix(%zu): %s\n",
                    partial_shards, error);
            ergo_manifest_free(&manifest);
            return 1;
        }
        if (!ergo_manifest_reconcile_partial(&manifest, &model, partial_shards,
                                             error, sizeof error)) {
            fprintf(stderr, "FAIL reconcile_partial(%zu): %s\n",
                    partial_shards, error);
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
        if (!ergo_architecture_validate_partial(&model, &report,
                                                error, sizeof error)) {
            fprintf(stderr, "FAIL architecture_partial(%zu): %s\n",
                    partial_shards, error);
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
    }

    /* Spot-check expert span resolution on every present MoE layer. */
    for (uint32_t layer = 1u; layer <= report.moe_layers; layer++) {
        ergo_expert_spans sp0, sp255;
        if (!ergo_resolve_expert_spans(&model, layer, 0u, &sp0,
                                       error, sizeof error) ||
            !ergo_resolve_expert_spans(&model, layer, 255u, &sp255,
                                       error, sizeof error)) {
            fprintf(stderr, "FAIL expert spans layer %u: %s\n", layer, error);
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
    }

    printf("test_ergo_official: OK (%s, shards=%zu, tensors=%zu, "
           "global=%zu, dense=%zu, moe=%zu, swa=%zu, global_nope=%zu, expert_stacks=%zu)\n",
           partial_shards ? "partial" : "complete",
           model.shard_count, model.tensor_count,
           report.global_count, report.dense_layers, report.moe_layers,
           report.local_swa_layers, report.global_nope_layers,
           report.expert_stack_count);

    k3_st_model_close(&model);
    ergo_manifest_free(&manifest);
    return 0;
}
