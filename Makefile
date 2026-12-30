CC ?= cc
CXX ?= c++
AR ?= ar
HIPCC ?= $(shell command -v hipcc 2>/dev/null || echo /opt/rocm/bin/hipcc)
ROCM_HOME ?= /opt/rocm
ROCM_ARCH ?= gfx1151
PYTHON ?= python3

CFLAGS ?= -O3 -ffast-math -g -fno-finite-math-only -march=native -fPIC \
	-Wall -Wextra -std=c99 -D_GNU_SOURCE
HIPFLAGS ?= -O3 -ffast-math -g -fno-finite-math-only -march=native \
	-pthread -D__HIP_PLATFORM_AMD__ -Wno-unused-command-line-argument \
	-I$(ROCM_HOME)/include --offload-arch=$(ROCM_ARCH)
LDLIBS ?= -lm -pthread -lzstd
ROCM_LDLIBS ?= -lm -pthread -lhipblas -lhipblaslt -lzstd
ICU_LDLIBS ?= $(shell pkg-config --libs icu-i18n 2>/dev/null || \
	echo -licui18n -licuuc -licudata)

MOONSHINE_MODEL ?=
MOONSHINE_CONTEXT ?= 8192
MOONSHINE_PREFILL_TOKENS ?= 512
MOONSHINE_CROSSOVER_TOKENS ?= 2 3 4 6 8 12 16 24 32 42
MOONSHINE_RETRIEVAL_TARGET ?= 16000
MOONSHINE_RETRIEVAL_BACKEND ?=
MOONSHINE_STATE_DIR ?= /tmp
MOONSHINE_DECODE_TRACE ?=
MOONSHINE_DECODE_LEDGER_TRACE ?=
MOONSHINE_DECODE_CACHE_TRACE ?=
MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY ?=
MOONSHINE_DECODE_CACHE_FRESH_EMPTY_SOURCE ?= 0
MOONSHINE_DECODE_CACHE_CAPACITIES ?= 24 26 28 30 31 32 34 36 40
MOONSHINE_CACHE_ANALYZER_GOLDEN_RUN ?=
GLM53_OFFICIAL_ROOT ?=

GLM53_OBJS := \
	glm53_arch_math.o \
	glm53_architecture.o \
	glm53_dense_ops.o \
	glm53_engine_plan.o \
	glm53_expert_plan.o \
	glm53_expert_stream.o \
	glm53_fp8_dynamic.o \
	glm53_fp8_oracle.o \
	glm53_kda_aux_ops.o \
	glm53_kda_gate_ops.o \
	glm53_kda_ops.o \
	glm53_manifest.o \
	glm53_mhc_ops.o \
	glm53_official_tensor.o \
	glm53_phase5c.o \
	glm53_process_memory.o \
	glm53_residency.o \
	glm53_rocm_ops.o \
	glm53_state_oracle.o \
	glm53_vector_ops.o \
	glm53_static_bindings.o \
	glm53_static_layout.o \
	glm53_static_loader.o \
	glm53_weights.o

MIMO26_CPU_TESTS := \
	tests/test_mimo26_architecture \
	tests/test_mimo26_manifest \
	tests/test_mimo26_fp8 \
	tests/test_mimo26_router \
	tests/test_mimo26_ops \
	tests/test_mimo26_attention \
	tests/test_mimo26_kv \
	tests/test_mimo26_expert_cache

ERGO_CPU_TESTS := \
	tests/test_ergo_architecture \
	tests/test_ergo_config \
	tests/test_ergo_manifest \
	tests/test_ergo_bundle \
	tests/test_ergo_openai \
	tests/test_ergo_tokenizer \
	tests/test_ergo_ops \
	tests/test_ergo_kv \
	tests/test_ergo_attention \
	tests/test_ergo_expert_cache \
	tests/test_ergo_tp \
	tests/test_ergo_speculate

GLM53_CPU_TESTS := \
	tests/test_glm53_arch_math \
	tests/test_glm53_architecture \
	tests/test_glm53_engine_plan \
	tests/test_glm53_expert_plan \
	tests/test_glm53_expert_stream \
	tests/test_glm53_fp8_dynamic \
	tests/test_glm53_fp8_oracle \
	tests/test_glm53_manifest \
	tests/test_glm53_official_tensor \
	tests/test_glm53_process_memory \
	tests/test_glm53_residency \
	tests/test_glm53_state_oracle \
	tests/test_glm53_static_bindings \
	tests/test_glm53_static_layout \
	tests/test_glm53_weights

GLM53_ROCM_TESTS := \
	tests/test_glm53_dense_ops \
	tests/test_glm53_fp8_dynamic_rocm \
	tests/test_glm53_kda_aux_ops \
	tests/test_glm53_kda_gate_ops \
	tests/test_glm53_kda_ops \
	tests/test_glm53_mhc_ops \
	tests/test_glm53_phase5c \
	tests/test_glm53_rocm_ops \
	tests/test_glm53_static_loader \
	tests/test_glm53_vector_ops

GLM53_OFFICIAL_TESTS := \
	tests/test_glm53_architecture_official \
	tests/test_glm53_official_components \
	tests/test_glm53_official_kda \
	tests/test_glm53_official_projection \
	tests/test_glm53_phase5a_official \
	tests/test_glm53_phase5b_expert_official \
	tests/test_glm53_phase5b_loader_official \
	tests/test_glm53_phase5c_mhc_official

K3_OBJS := \
	k3_chat.o \
	k3_bundle.o \
	k3_engine.o \
	k3_prefill.o \
	k3_static_store.o \
	k3_static_layout.o \
	k3_expert_cache.o \
	k3_rlens_math.o \
	ergo_expert_cache.o \
	k3_io_uring.o \
	k3_striped_io.o \
	k3_tp.o \
	k3_mzg.o \
	k3_mzg2.o \
	k3_json.o \
	k3_openai.o \
	k3_prefix_reuse.o \
	k3_prefix_catalog.o \
	k3_prefix_bundle.o \
	k3_prefill_route_index.o \
	k3_rocm_ops.o \
	k3_safetensors.o \
	k3_sha256.o \
	k3_tokenizer.o \
	k31_dsa_memory.o \
	k31_dsa_reference.o \
	k31_dsa_rocm.o \
	k31_model.o

PORTABLE_CPU_TESTS := \
	tests/test_k3_expert_cache \
	tests/test_k3_rlens \
	tests/test_k3_bundle \
	tests/test_k3_prefix_reuse \
	tests/test_k3_prefix_bundle \
	tests/test_k3_prefix_catalog \
	tests/test_k3_prefill_route_index \
	tests/test_k3_prefill_timeline \
	tests/test_k3_q8_codec \
	tests/test_k3_json \
	tests/test_k3_openai \
	tests/test_k3_server_slot \
	tests/test_k3_safetensors_file \
	tests/test_k3_striped_io \
	tests/test_k3_tp \
	tests/test_k3_sha256 \
	tests/test_k31_dsa_memory \
	tests/test_k31_dsa_reference \
	tests/test_k31_model

MODEL_CPU_TESTS := \
	tests/test_k3_prefill_plan \
	tests/test_k3_safetensors \
	tests/test_k3_mzg_store \
	tests/test_k3_io_qd

CPU_TESTS := $(PORTABLE_CPU_TESTS) $(MODEL_CPU_TESTS)

ASSET_TESTS := \
	tests/test_k3_tokenizer

ROCM_TESTS := \
	tests/test_k31_engine_profile \
	tests/test_k31_identity \
	tests/test_k31_mzg2_identity \
	tests/test_k31_dsa_rocm \
	tests/test_k3_cache_registration \
	tests/test_k3_dense_mlp \
	tests/test_k3_embedding_output \
	tests/test_k3_engine_hello \
	tests/test_k3_engine_init \
	tests/test_k3_expert_smoke \
	tests/test_k3_kda_layer_smoke \
	tests/test_k3_kda_recurrent \
	tests/test_k3_mla_batch_determinism \
	tests/test_k3_mla_batch_kernels \
	tests/test_k3_mla_decode \
	tests/test_k3_mla_layer_smoke \
	tests/test_k3_moe_tail_profile \
	tests/test_k3_moe_smoke \
	tests/test_k3_mxfp4_envelope \
	tests/test_k3_prefill_512 \
	tests/test_k3_prefill_chunk \
	tests/test_k3_prefill_crossover \
	tests/test_k3_prefill_gemm_shapes \
	tests/test_k3_prefill_ops \
	tests/test_k3_q8_projection \
	tests/test_k3_residual_spine \
	tests/test_k3_rocm_components \
	tests/test_k3_state_checkpoint \
	tests/test_k3_static_store

CHAT_TESTS := \
	tests/test_k3_chat_session \
	tests/test_k3_prefix_checkpoint \
	tests/test_k3_long_context

ALL_TESTS := $(CPU_TESTS) $(ASSET_TESTS) $(ROCM_TESTS) $(CHAT_TESTS) \
	$(MIMO26_CPU_TESTS) \
	$(GLM53_CPU_TESTS) $(GLM53_ROCM_TESTS) $(GLM53_OFFICIAL_TESTS)

.PHONY: all help tests test test-cpu check-model \
	test-mimo26-schema test-mimo26-checkpoint mimo26-budget \
	mimo26-layer-parity \
	test-ergo-schema test-ergo-checkpoint \
	test-model-layout test-model-components test-engine-init \
	test-engine-hello test-chat-hello test-state-checkpoint test-tokenizer \
	test-prefill-2 test-prefill-scale test-prefill-kda-blas \
	test-prefill-crossover test-prefill-gemm-shapes \
	test-long-context-retrieval \
	test-prefix-checkpoint \
	test-mla-batch-determinism test-mla-batch-kernels \
	test-moe-tail-profile test-decode-cache-replay test-cache-analyzer \
	test-prefill-screen-analyzer test-anchor-recovery-analyzer \
	bench-k31-dsa \
	test-static-q8-screen test-mzg-transcoder test-mzg2-bundle \
	test-k31-checkpoint test-placement test-k31-bundle-roundtrip \
	test-reduction-qualification test-openai-sdk \
	test-glm53-phase2 test-glm53-phase3 test-glm53-phase4 \
	test-glm53-phase4-official test-glm53-phase5a \
	test-glm53-phase5a-official test-glm53-phase5b \
	test-glm53-phase5b-official test-glm53-phase5b-full \
	test-glm53-phase5c test-glm53-phase5c-official \
	test-glm53-phase5d-kda clean

all: libmoonshine.a moonshine-chat moonshine-server tools/k3_tp_follower

help:
	@echo "Moonshine targets:"
	@echo ""
	@echo "  THREE MODEL LANES. 'make' builds the Kimi K3 binaries ONLY."
	@echo "    Kimi K3           moonshine-chat, moonshine-server   (default build)"
	@echo "    MiMo V2.6 Flash   tools/mimo26_server                (build explicitly)"
	@echo "    GLM 5.3 Flash     no servable binary in this tree    (components only)"
	@echo ""
	@echo "  make                         Build library, chat client, and API server (K3)"
	@echo "  make moonshine-chat          Build the interactive deterministic client"
	@echo "  make moonshine-server        Build the OpenAI-compatible one-slot server"
	@echo "  make tests                   Build every test binary"
	@echo ""
	@echo " MiMo V2.6 Flash:"
	@echo "  make tools/mimo26_server     Build the MiMo OpenAI-compatible server"
	@echo "  make tests/test_mimo26_attention_deep"
	@echo "                               Deep-history attention, bit-exact to 131072"
	@echo "                               MIMO26_DEEP_BENCH=<n> / _DECOMPOSE=<n> to profile"
	@echo "  make tests/test_mimo26_finish_reason"
	@echo "                               Stop reasons stay inside the OpenAI schema"
	@echo "  make tests/test_mimo26_worker_overrides"
	@echo "                               Strict env overrides and assigned defaults"
	@echo "  See RELEASING.md for packaging, activation and signing (mimo26_package.py)."
	@echo ""
	@echo " GLM 5.3 Flash (components only, not servable from this tree):"
	@echo "  make test-glm53-phase2 .. test-glm53-phase5d-kda"
	@echo "                               Phase-gated component tests"
	@echo "  make test-glm53-phase4-official GLM53_OFFICIAL_ROOT=/path/to/official"
	@echo "                               Regenerates its weight-derived goldens;"
	@echo "                               see docs/glm53-phase4-goldens.md"
	@echo ""
	@echo " All lanes -- general and Kimi K3 tests:"
	@echo "  make test-cpu                Run portable tests without ROCm or weights"
	@echo "  make test                    Run model-free CPU/ROCm tests"
	@echo "  make bench-k31-dsa          Profile DSA kernels at real 8K shapes"
	@echo "  make test-openai-sdk         Run the optional official Python SDK SSE fixture"
	@echo "  make test-mzg-transcoder     Run MZG format/transcoder tests (python-zstandard)"
	@echo "  make test-mzg2-bundle       Run model-free MZG2 bundle and resume tests"
	@echo "  make test-k31-checkpoint    Run synthetic K3.1 checkpoint inspection tests"
	@echo "  make test-placement        Run weighted sidecar placement tests"
	@echo "  make test-static-q8-screen  Run model-free Q8 codec tests and build the offline screen"
	@echo "  make test-model-layout MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Validate the pinned 96-shard layout and plan"
	@echo "  make test-model-components MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Run bounded real-weight component oracles"
	@echo "  make test-engine-init MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_CONTEXT=8192"
	@echo "                               Allocate and validate the selected context"
	@echo "  make test-engine-hello MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_CONTEXT=8192"
	@echo "                               Run the locked greedy hello at the selected context"
	@echo "  make test-chat-hello MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Run native tokenizer-to-text chat end to end"
	@echo "  make test-state-checkpoint MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Prove checksummed export/import continuation"
	@echo "  make test-tokenizer MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Check native tokenizer and XTML parity"
	@echo "  make test-prefill-2 MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Compare two-token range and sequential state"
	@echo "  make test-prefill-scale MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_PREFILL_TOKENS=512"
	@echo "                               Run the default layer-major scale fixture"
	@echo "  make test-prefill-kda-blas MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_PREFILL_TOKENS=8192"
	@echo "                               Run the diagnostic KDA hipBLAS candidate"
	@echo "  make test-prefill-crossover MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_CROSSOVER_TOKENS='2 4 8 16'"
	@echo "                               Compare exact warm sequential/range suffixes"
	@echo "  make test-prefill-gemm-shapes"
	@echo "                               Screen exact MXFP4 expert tiles at production scale"
	@echo "  make test-long-context-retrieval MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro MOONSHINE_RETRIEVAL_TARGET=512|16000|32000|64000"
	@echo "                               Run a deterministic natural-text gate"
	@echo "  make test-mla-batch-determinism"
	@echo "                               Compare looped and strided-batched MLA GEMMs"
	@echo "  make test-mla-batch-kernels  Check exact batched MLA launch primitives"
	@echo "  make test-moe-tail-profile  Profile model-shape MoE-tail kernels"
	@echo "  make test-decode-cache-replay MOONSHINE_DECODE_CACHE_TRACE=/path/to/cache.csv \\"
	@echo "       MOONSHINE_DECODE_LEDGER_TRACE=/path/to/ledger.csv \\"
	@echo "       MOONSHINE_DECODE_TRACE=/path/to/routes.csv MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY=32"
	@echo "                               Validate one capture and replay LRU capacities"
	@echo "       Set MOONSHINE_DECODE_CACHE_FRESH_EMPTY_SOURCE=1 only for a proven fresh empty seed"
	@echo "  make test-cache-analyzer"
	@echo "                               Run portable offline cache-analysis tests"
	@echo "       MOONSHINE_CACHE_ANALYZER_GOLDEN_RUN=/path/to/accepted-run adds offline goldens"
	@echo "  make test-reduction-qualification MOONSHINE_MODEL=/path/to/Kimi-K3.1-Pro"
	@echo "                               Run the MXFP4 reduction-change gate bundle"
	@echo "  make clean                  Remove local build products"

libmoonshine.a: $(K3_OBJS) $(GLM53_OBJS)
	$(AR) rcs $@ $^

tests: $(ALL_TESTS)

%.o: %.c
	$(CC) $(CFLAGS) -I. -c -o $@ $<

%.o: %.cu
	$(HIPCC) $(HIPFLAGS) -I. -c -o $@ $<

k3_engine.o: k3_engine.cu k3_engine_state.inc k3_engine_prefill.inc \
	k3_engine_ep.inc k3_engine_rlens.inc k3_engine.h k3_rlens_math.h \
	k3_bundle.h k3_prefill.h k3_static_store.h k3_expert_cache.h \
	ergo_expert_cache.h k3_io_uring.h k3_striped_io.h k3_tp.h \
	k3_mzg.h k3_mzg2.h k3_rocm_ops.h k3_safetensors.h
k3_prefix_bundle.o: k3_prefix_bundle.c k3_prefix_bundle.h \
	k3_engine.h k3_tokenizer.h
k3_chat.o: k3_chat.c k3_chat.h k3_engine.h k3_tokenizer.h \
	k3_prefix_reuse.h k3_prefix_bundle.h
k3_prefix_catalog.o: k3_prefix_catalog.c k3_prefix_catalog.h \
	k3_engine.h k3_prefix_reuse.h
k3_prefill_route_index.o: k3_prefill_route_index.c \
	k3_prefill_route_index.h
k3_bundle.o: k3_bundle.c k3_bundle.h k3_json.h k3_sha256.h
k3_prefix_reuse.o: k3_prefix_reuse.c k3_prefix_reuse.h
k3_chat_cli.o: k3_chat_cli.c k3_chat.h k3_engine.h moonshine_version.h
k3_server.o: k3_server.c k3_server_slot.h k3_chat.h k3_json.h k3_openai.h \
	moonshine_version.h
k3_server_slot.o: k3_server_slot.c k3_server_slot.h
k3_prefill.o: k3_prefill.c k3_prefill.h k3_safetensors.h
k3_static_store.o: k3_static_store.cu k3_static_store.h \
	k3_rocm_ops.h k3_safetensors.h
k3_static_layout.o: k3_static_layout.c k3_static_store.h k3_safetensors.h
k3_q8_codec.o: k3_q8_codec.c k3_q8_codec.h
k3_q8_codec.o: CFLAGS += -fno-fast-math -frounding-math
k3_expert_cache.o: k3_expert_cache.c k3_expert_cache.h
k3_io_uring.o: k3_io_uring.c k3_io_uring.h
k3_striped_io.o: k3_striped_io.c k3_striped_io.h k3_io_uring.h
tests/test_k3_striped_io.o: tests/test_k3_striped_io.c k3_striped_io.h
tests/test_k3_striped_io: tests/test_k3_striped_io.o k3_striped_io.o k3_io_uring.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
k3_tp.o: k3_tp.c k3_tp.h
tests/test_k3_tp.o: tests/test_k3_tp.c k3_tp.h
tests/test_k3_tp: tests/test_k3_tp.o k3_tp.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
k3_mzg.o: k3_mzg.c k3_mzg.h
k3_mzg2.o: k3_mzg2.cu k3_mzg2.h k3_striped_io.h
k3_json.o: k3_json.c k3_json.h
k3_openai.o: k3_openai.c k3_openai.h k3_json.h k3_chat.h
k3_rocm_ops.o: k3_rocm_ops.cu k3_rocm_ops.h
k31_dsa_reference.o: k31_dsa_reference.c k31_dsa_reference.h
k31_dsa_rocm.o: k31_dsa_rocm.cu k31_dsa_rocm.h
k31_dsa_memory.o: k31_dsa_memory.c k31_dsa_memory.h
k31_model.o: k31_model.c k31_model.h k3_json.h
k3_safetensors.o: k3_safetensors.c k3_safetensors.h
k3_sha256.o: k3_sha256.c k3_sha256.h
k3_tokenizer.o: k3_tokenizer.c k3_tokenizer.h
glm53_arch_math.o: glm53_arch_math.c glm53_arch_math.h
glm53_arch_math.o: CFLAGS += -fno-fast-math
glm53_architecture.o: glm53_architecture.c glm53_architecture.h \
	k3_safetensors.h
glm53_engine_plan.o: glm53_engine_plan.c glm53_engine_plan.h
glm53_expert_stream.o: glm53_expert_stream.c glm53_expert_stream.h \
	glm53_expert_plan.h k3_safetensors.h
glm53_expert_plan.o: glm53_expert_plan.c glm53_expert_plan.h k3_safetensors.h
glm53_fp8_dynamic.o: glm53_fp8_dynamic.c glm53_fp8_dynamic.h
glm53_fp8_dynamic.o: CFLAGS += -fno-fast-math
glm53_fp8_oracle.o: glm53_fp8_oracle.c glm53_fp8_oracle.h
glm53_fp8_oracle.o: CFLAGS += -fno-fast-math
tests/test_mimo26_fp8.o: CFLAGS += -fno-fast-math
glm53_manifest.o: glm53_manifest.c glm53_manifest.h k3_json.h \
	k3_safetensors.h
glm53_official_tensor.o: glm53_official_tensor.c glm53_official_tensor.h \
	k3_safetensors.h
glm53_process_memory.o: glm53_process_memory.c glm53_process_memory.h
glm53_residency.o: glm53_residency.c glm53_residency.h
glm53_rocm_ops.o: glm53_rocm_ops.cu glm53_rocm_ops.h
glm53_rocm_ops.o tests/test_glm53_fp8_dynamic_rocm.o \
	tests/test_glm53_phase5b_expert_official.o \
	tests/test_glm53_rocm_ops.o tests/test_glm53_official_projection.o: \
	HIPFLAGS += -fno-fast-math
glm53_state_oracle.o: glm53_state_oracle.c glm53_state_oracle.h
glm53_state_oracle.o: CFLAGS += -fno-fast-math
glm53_static_layout.o: glm53_static_layout.c glm53_static_layout.h \
	glm53_weights.h
glm53_static_loader.o: glm53_static_loader.cu glm53_static_loader.h \
	glm53_static_layout.h k3_safetensors.h
glm53_weights.o: glm53_weights.c glm53_weights.h glm53_architecture.h \
	glm53_expert_plan.h glm53_manifest.h k3_safetensors.h

tests/test_glm53_arch_math.o: tests/test_glm53_arch_math.c glm53_arch_math.h
tests/test_glm53_architecture.o: tests/test_glm53_architecture.c \
	glm53_architecture.h
tests/test_glm53_engine_plan.o: tests/test_glm53_engine_plan.c \
	glm53_engine_plan.h
tests/test_glm53_expert_stream.o: tests/test_glm53_expert_stream.c \
	glm53_expert_stream.h
tests/test_glm53_architecture_official.o: \
	tests/test_glm53_architecture_official.c glm53_architecture.h \
	glm53_manifest.h k3_safetensors.h
tests/test_glm53_expert_plan.o: tests/test_glm53_expert_plan.c \
	glm53_expert_plan.h
tests/test_glm53_fp8_dynamic.o: tests/test_glm53_fp8_dynamic.c \
	glm53_fp8_dynamic.h
tests/test_glm53_fp8_dynamic.o: CFLAGS += -fno-fast-math
tests/test_glm53_fp8_oracle.o: tests/test_glm53_fp8_oracle.c \
	glm53_fp8_oracle.h
tests/test_glm53_manifest.o: tests/test_glm53_manifest.c glm53_manifest.h
tests/test_glm53_official_components.o: \
	tests/test_glm53_official_components.c glm53_arch_math.h
tests/test_glm53_official_kda.o: tests/test_glm53_official_kda.c \
	glm53_state_oracle.h
tests/test_glm53_official_projection.o: \
	tests/test_glm53_official_projection.cu glm53_fp8_oracle.h \
	glm53_manifest.h glm53_official_tensor.h glm53_rocm_ops.h k3_safetensors.h
tests/test_glm53_official_tensor.o: tests/test_glm53_official_tensor.c \
	glm53_official_tensor.h
tests/test_glm53_state_oracle.o: tests/test_glm53_state_oracle.c \
	glm53_state_oracle.h
tests/test_glm53_weights.o: tests/test_glm53_weights.c glm53_weights.h \
	glm53_architecture.h glm53_engine_plan.h
tests/test_glm53_process_memory.o: tests/test_glm53_process_memory.c \
	glm53_process_memory.h
tests/test_glm53_static_layout.o: tests/test_glm53_static_layout.c \
	glm53_static_layout.h glm53_weights.h
tests/test_glm53_static_loader.o: tests/test_glm53_static_loader.cu \
	glm53_static_loader.h glm53_static_layout.h
tests/test_glm53_static_bindings.o: tests/test_glm53_static_bindings.c \
	glm53_static_bindings.h glm53_static_loader.h glm53_static_layout.h \
	glm53_weights.h
tests/test_glm53_phase5b_loader_official.o: \
	tests/test_glm53_phase5b_loader_official.cu glm53_static_loader.h \
	glm53_static_layout.h glm53_process_memory.h glm53_weights.h
tests/test_glm53_phase5c_mhc_official.o: \
	tests/test_glm53_phase5c_mhc_official.cu glm53_mhc_ops.h \
	glm53_vector_ops.h glm53_process_memory.h glm53_weights.h
tests/test_glm53_phase5a_official.o: \
	tests/test_glm53_phase5a_official.c glm53_weights.h \
	glm53_expert_stream.h glm53_engine_plan.h
tests/test_glm53_residency.o: tests/test_glm53_residency.c glm53_residency.h
tests/test_glm53_rocm_ops.o: tests/test_glm53_rocm_ops.cu \
	glm53_rocm_ops.h glm53_fp8_oracle.h k3_rocm_ops.h
tests/test_glm53_vector_ops.o: tests/test_glm53_vector_ops.cu \
	glm53_vector_ops.h
tests/test_glm53_kda_aux_ops.o: tests/test_glm53_kda_aux_ops.cu \
	glm53_kda_aux_ops.h
tests/test_glm53_kda_gate_ops.o: tests/test_glm53_kda_gate_ops.cu \
	glm53_kda_gate_ops.h
tests/test_glm53_kda_ops.o: tests/test_glm53_kda_ops.cu glm53_kda_ops.h
glm53_kda_aux_ops.o: glm53_kda_aux_ops.cu glm53_kda_aux_ops.h
glm53_kda_gate_ops.o: glm53_kda_gate_ops.cu glm53_kda_gate_ops.h
glm53_kda_ops.o: glm53_kda_ops.cu glm53_kda_ops.h

glm53_kda_aux_ops.o glm53_kda_gate_ops.o glm53_kda_ops.o \
	tests/test_glm53_kda_aux_ops.o tests/test_glm53_kda_gate_ops.o \
	tests/test_glm53_kda_ops.o: HIPFLAGS += -fno-fast-math
glm53_mhc_ops.o: glm53_mhc_ops.cu glm53_mhc_ops.h
tests/test_glm53_dense_ops.o: tests/test_glm53_dense_ops.cu \
	glm53_dense_ops.h glm53_rocm_ops.h glm53_vector_ops.h
tests/test_glm53_phase5c.o: tests/test_glm53_phase5c.cu glm53_phase5c.h \
	glm53_static_bindings.h

tests/test_k3_bundle.o: tests/test_k3_bundle.c k3_bundle.h
tests/test_k3_chat_session.o: tests/test_k3_chat_session.c k3_chat.h
tests/test_k3_long_context.o: tests/test_k3_long_context.c k3_chat.h
tests/test_k3_openai.o: tests/test_k3_openai.c k3_openai.h k3_chat.h
tests/test_k3_prefix_checkpoint.o: tests/test_k3_prefix_checkpoint.c k3_chat.h
tests/test_k3_server_slot.o: tests/test_k3_server_slot.c k3_server_slot.h
tests/test_k3_safetensors_file.o: tests/test_k3_safetensors_file.c \
	k3_safetensors.h
tests/test_k3_sha256.o: tests/test_k3_sha256.c k3_sha256.h
tests/test_k31_model.o: tests/test_k31_model.c k31_model.h
tests/test_k31_dsa_memory.o: tests/test_k31_dsa_memory.c k31_dsa_memory.h
tests/test_k31_dsa_reference.o: tests/test_k31_dsa_reference.c k31_dsa_reference.h
tests/test_k31_dsa_rocm.o: tests/test_k31_dsa_rocm.cu k31_dsa_rocm.h
tests/test_k31_mzg2_identity.o: tests/test_k31_mzg2_identity.c k3_mzg2.h
tests/test_k31_identity.o: tests/test_k31_identity.c k31_identity.h
tests/test_k31_engine_profile.o: tests/test_k31_engine_profile.c k3_engine.h
tests/test_k3_mzg_store.o: tests/test_k3_mzg_store.c k3_mzg.h k3_safetensors.h
tests/test_k3_prefix_reuse.o: tests/test_k3_prefix_reuse.c k3_prefix_reuse.h
tests/test_k3_prefix_catalog.o: tests/test_k3_prefix_catalog.c \
	k3_prefix_catalog.h k3_engine.h
tests/test_k3_prefix_bundle.o: tests/test_k3_prefix_bundle.c \
	k3_prefix_bundle.h
tests/test_k3_state_checkpoint.o: tests/test_k3_state_checkpoint.cu k3_engine.h
tests/test_k3_prefill_route_index.o: tests/test_k3_prefill_route_index.c \
	k3_prefill_route_index.h
tests/test_k3_prefill_timeline.o: tests/test_k3_prefill_timeline.c \
	k3_prefill.h
tests/test_k3_tokenizer.o: tests/test_k3_tokenizer.c k3_tokenizer.h
tools/transcode_mzg2_layer.o: tools/transcode_mzg2_layer.cu \
	k3_mzg2.h k3_safetensors.h
tools/bench_k31_dsa.o: tools/bench_k31_dsa.cu k31_dsa_rocm.h
tools/screen_static_q8.o: tools/screen_static_q8.c \
	k3_q8_codec.h k3_static_store.h k3_safetensors.h

tools/transcode_mzg2_layer: tools/transcode_mzg2_layer.o k3_safetensors.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tools/bench_k31_dsa: tools/bench_k31_dsa.o k31_dsa_rocm.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tools/screen_static_q8: tools/screen_static_q8.o k3_q8_codec.o \
		k3_static_layout.o k3_safetensors.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_glm53_arch_math: tests/test_glm53_arch_math.o glm53_arch_math.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_architecture.o: mimo26_architecture.c mimo26_architecture.h \
	k3_safetensors.h
tests/test_mimo26_architecture.o: tests/test_mimo26_architecture.c \
	mimo26_architecture.h k3_safetensors.h
tests/test_mimo26_official.o: tests/test_mimo26_official.c \
	mimo26_manifest.h mimo26_architecture.h k3_safetensors.h
tests/test_mimo26_official: tests/test_mimo26_official.o \
		mimo26_manifest.o mimo26_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tools/mimo26_dump_ops.o: tools/mimo26_dump_ops.c \
	mimo26_attention.h mimo26_ops.h mimo26_router.h
tools/mimo26_dump_ops.o: CFLAGS += -fno-fast-math
tools/mimo26_dump_ops: tools/mimo26_dump_ops.o mimo26_ops.o \
		mimo26_router.o mimo26_attention.o mimo26_architecture.o \
		k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tools/mimo26_dump_rope.o: tools/mimo26_dump_rope.c \
	mimo26_attention.h mimo26_ops.h
tools/mimo26_dump_rope.o: CFLAGS += -fno-fast-math
tools/mimo26_dump_rope: tools/mimo26_dump_rope.o mimo26_attention.o \
		mimo26_ops.o mimo26_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_mimo26_expert_cache.o: tests/test_mimo26_expert_cache.c \
	k3_expert_cache.h mimo26_architecture.h mimo26_manifest.h \
	mimo26_router.h
tests/test_mimo26_expert_cache: tests/test_mimo26_expert_cache.o \
		k3_expert_cache.o mimo26_manifest.o mimo26_architecture.o \
		mimo26_router.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tools/mimo26_dump_weights.o: tools/mimo26_dump_weights.c \
	mimo26_weights.h mimo26_manifest.h mimo26_architecture.h \
	mimo26_router.h
tools/mimo26_dump_weights: tools/mimo26_dump_weights.o \
		mimo26_weights.o mimo26_manifest.o mimo26_architecture.o \
		mimo26_attention.o mimo26_ops.o mimo26_router.o \
		glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tools/mimo26_run.o: tools/mimo26_run.c mimo26_worker.h
tools/mimo26_run: tools/mimo26_run.o mimo26_worker.o mimo26_layer.o \
		mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o k3_expert_cache.o glm53_fp8_oracle.o \
		k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_worker.o: mimo26_worker.c mimo26_worker.h mimo26_layer.h \
	mimo26_weights.h mimo26_manifest.h mimo26_ops.h k3_expert_cache.h
mimo26_worker.o: CFLAGS += -fno-fast-math
mimo26_layer.o: mimo26_layer.c mimo26_layer.h mimo26_weights.h \
	mimo26_kv.h mimo26_router.h mimo26_ops.h mimo26_architecture.h
mimo26_layer.o: CFLAGS += -fno-fast-math
tests/test_mimo26_layer_parity.o: tests/test_mimo26_layer_parity.c \
	mimo26_layer.h mimo26_weights.h mimo26_manifest.h mimo26_ops.h \
	mimo26_architecture.h
tests/test_mimo26_layer_parity.o: CFLAGS += -fno-fast-math
tests/test_mimo26_layer_parity: tests/test_mimo26_layer_parity.o \
		mimo26_layer.o mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_server_slot.o: mimo26_server_slot.c mimo26_server_slot.h
tests/test_mimo26_server_slot.o: tests/test_mimo26_server_slot.c \
	mimo26_server_slot.h
tests/test_mimo26_server_slot: tests/test_mimo26_server_slot.o \
		mimo26_server_slot.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# Quarantine and recovery, against the real slot state machine.
#
# Both of these existed and passed but had no rule, so `make` fell through to
# its builtin and linked with $(CC), which cannot link a hipcc object. A gate
# that cannot be built is a gate nobody runs -- the 2026-09-25 qualification
# recorded quarantine as "not covered" when in fact it was covered and
# unbuildable.
#
# The recovery gate includes mimo26_server.cu whole and mocks only the two
# worker reset entry points, so --gc-sections is what drops the HTTP server
# and leaves the slot machine as the sole external dependency.
tests/mimo26_server_recovery_gate: tests/mimo26_server_recovery_gate.cu \
		mimo26_server_slot.o
	$(HIPCC) $(HIPFLAGS) -ffunction-sections -fdata-sections -o $@ \
		tests/mimo26_server_recovery_gate.cu -x none mimo26_server_slot.o \
		-Wl,--gc-sections $(LDLIBS)

tests/test_mimo26_retention_fault_model: \
		tests/test_mimo26_retention_fault_model.c k3_expert_cache.o
	$(CC) $(CFLAGS) -I. -o $@ $^ $(LDLIBS)

tests/mimo26_prefix_reuse_gate: tests/mimo26_prefix_reuse_gate.o \
		mimo26_gpu_worker.o mimo26_rocm_layer.o mimo26_rocm_ops.o \
		k3_rocm_ops.o mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o mimo26_tokenizer.o glm53_fp8_oracle.o \
		k3_safetensors.o k3_json.o k3_io_uring.o k3_striped_io.o k3_expert_cache.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)

tests/test_mimo26_qualify.o: tests/test_mimo26_qualify.c mimo26_worker.h
tests/test_mimo26_qualify.o: CFLAGS += -fno-fast-math
tests/test_mimo26_qualify: tests/test_mimo26_qualify.o \
		mimo26_worker.o mimo26_layer.o mimo26_weights.o mimo26_kv.o \
		mimo26_manifest.o mimo26_architecture.o mimo26_attention.o \
		mimo26_ops.o mimo26_router.o k3_expert_cache.o \
		glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_weights.o: mimo26_weights.c mimo26_weights.h \
	mimo26_architecture.h mimo26_attention.h mimo26_ops.h \
	mimo26_router.h glm53_fp8_oracle.h k3_safetensors.h
mimo26_weights.o: CFLAGS += -fno-fast-math
mimo26_kv.o: mimo26_kv.c mimo26_kv.h mimo26_attention.h \
	mimo26_architecture.h
tests/test_mimo26_kv.o: tests/test_mimo26_kv.c mimo26_kv.h \
	mimo26_architecture.h mimo26_ops.h
tests/test_mimo26_kv: tests/test_mimo26_kv.o mimo26_kv.o \
		mimo26_attention.o mimo26_ops.o mimo26_architecture.o \
		k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_attention.o: mimo26_attention.c mimo26_attention.h \
	mimo26_architecture.h mimo26_ops.h
mimo26_attention.o: CFLAGS += -fno-fast-math
tests/test_mimo26_attention.o: tests/test_mimo26_attention.c \
	mimo26_attention.h mimo26_ops.h
tests/test_mimo26_attention.o: CFLAGS += -fno-fast-math
tests/test_mimo26_attention: tests/test_mimo26_attention.o \
		mimo26_attention.o mimo26_ops.o mimo26_architecture.o \
		k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_ops.o: mimo26_ops.c mimo26_ops.h
mimo26_ops.o: CFLAGS += -fno-fast-math
tests/test_mimo26_ops.o: tests/test_mimo26_ops.c mimo26_ops.h \
	glm53_arch_math.h
tests/test_mimo26_ops.o: CFLAGS += -fno-fast-math
tests/test_mimo26_ops: tests/test_mimo26_ops.o mimo26_ops.o \
		glm53_arch_math.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_router.o: mimo26_router.c mimo26_router.h
mimo26_router.o: CFLAGS += -fno-fast-math
tests/test_mimo26_router.o: tests/test_mimo26_router.c \
	mimo26_router.h glm53_arch_math.h
tests/test_mimo26_router.o: CFLAGS += -fno-fast-math
tests/test_mimo26_router: tests/test_mimo26_router.o mimo26_router.o \
		glm53_arch_math.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_mimo26_fp8.o: tests/test_mimo26_fp8.c \
	glm53_fp8_oracle.h mimo26_architecture.h
tests/test_mimo26_fp8: tests/test_mimo26_fp8.o glm53_fp8_oracle.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
mimo26_manifest.o: mimo26_manifest.c mimo26_manifest.h \
	mimo26_architecture.h k3_safetensors.h k3_json.h
tests/test_mimo26_manifest.o: tests/test_mimo26_manifest.c \
	mimo26_manifest.h mimo26_architecture.h k3_safetensors.h
tests/test_mimo26_manifest: tests/test_mimo26_manifest.o \
		mimo26_manifest.o mimo26_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_mimo26_architecture: tests/test_mimo26_architecture.o \
		mimo26_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
ergo_architecture.o: ergo_architecture.c ergo_architecture.h k3_safetensors.h
ergo_manifest.o: ergo_manifest.c ergo_manifest.h ergo_architecture.h \
	k3_safetensors.h k3_json.h
ergo_config.o: ergo_config.c ergo_config.h ergo_architecture.h k3_json.h
ergo_config.o: CFLAGS += -fno-fast-math
ergo_tokenizer.o: ergo_tokenizer.c ergo_tokenizer.h k3_json.h
tests/test_ergo_tokenizer.o: tests/test_ergo_tokenizer.c ergo_tokenizer.h
tests/test_ergo_tokenizer: tests/test_ergo_tokenizer.o \
		ergo_tokenizer.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
ergo_ops.o: ergo_ops.c ergo_ops.h ergo_architecture.h
ergo_ops.o: CFLAGS += -fno-fast-math
ergo_kv.o: ergo_kv.c ergo_kv.h ergo_architecture.h
ergo_attention.o: ergo_attention.c ergo_attention.h ergo_kv.h ergo_ops.h \
	ergo_architecture.h
ergo_attention.o: CFLAGS += -fno-fast-math
tests/test_ergo_ops.o: tests/test_ergo_ops.c ergo_ops.h ergo_architecture.h
tests/test_ergo_ops.o: CFLAGS += -fno-fast-math
tests/test_ergo_kv.o: tests/test_ergo_kv.c ergo_kv.h ergo_ops.h \
	ergo_architecture.h
tests/test_ergo_kv.o: CFLAGS += -fno-fast-math
tests/test_ergo_attention.o: tests/test_ergo_attention.c ergo_attention.h \
	ergo_kv.h ergo_ops.h ergo_architecture.h
tests/test_ergo_attention.o: CFLAGS += -fno-fast-math
tests/test_ergo_ops: tests/test_ergo_ops.o ergo_ops.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tests/test_ergo_kv: tests/test_ergo_kv.o ergo_kv.o ergo_ops.o \
		ergo_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tests/test_ergo_attention: tests/test_ergo_attention.o ergo_attention.o \
		ergo_kv.o ergo_ops.o ergo_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
ergo_rocm_ops.o: ergo_rocm_ops.cu ergo_rocm_ops.h ergo_architecture.h
ergo_rocm_ops.o: HIPFLAGS += -fno-fast-math
tests/test_ergo_rocm_ops.o: tests/test_ergo_rocm_ops.cu ergo_rocm_ops.h \
	ergo_attention.h ergo_kv.h ergo_ops.h ergo_architecture.h k3_rocm_ops.h
tests/test_ergo_rocm_ops.o: HIPFLAGS += -fno-fast-math
tests/test_ergo_rocm_ops: tests/test_ergo_rocm_ops.o ergo_rocm_ops.o \
		k3_rocm_ops.o ergo_attention.o ergo_kv.o ergo_ops.o \
		ergo_architecture.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tools/ergo_m3_parity.o: tools/ergo_m3_parity.cu ergo_rocm_ops.h ergo_ops.h \
	ergo_kv.h ergo_manifest.h ergo_architecture.h k3_rocm_ops.h k3_safetensors.h
tools/ergo_m3_parity.o: HIPFLAGS += -fno-fast-math
tools/ergo_m3_parity: tools/ergo_m3_parity.o ergo_rocm_ops.o k3_rocm_ops.o \
		ergo_ops.o ergo_manifest.o ergo_architecture.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
ergo_mzg2.o: ergo_mzg2.cu ergo_mzg2.h ergo_manifest.h ergo_architecture.h
ergo_expert_cache.o: ergo_expert_cache.c ergo_expert_cache.h
ergo_expert_cache.o: CFLAGS += -fno-fast-math
tests/test_ergo_expert_cache.o: tests/test_ergo_expert_cache.c ergo_expert_cache.h
tests/test_ergo_expert_cache.o: CFLAGS += -fno-fast-math
tests/test_ergo_expert_cache: tests/test_ergo_expert_cache.o ergo_expert_cache.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
ergo_tp.o: ergo_tp.c ergo_tp.h k3_tp.h
tests/test_ergo_tp.o: tests/test_ergo_tp.c ergo_tp.h k3_tp.h
tests/test_ergo_tp: tests/test_ergo_tp.o ergo_tp.o k3_tp.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
ergo_speculate.o: ergo_speculate.c ergo_speculate.h
ergo_speculate.o: CFLAGS += -fno-fast-math
tests/test_ergo_speculate.o: tests/test_ergo_speculate.c ergo_speculate.h
tests/test_ergo_speculate.o: CFLAGS += -fno-fast-math
tests/test_ergo_speculate: tests/test_ergo_speculate.o ergo_speculate.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tools/ergo_tp_probe.o: tools/ergo_tp_probe.c ergo_tp.h k3_tp.h
tools/ergo_tp_probe: tools/ergo_tp_probe.o ergo_tp.o k3_tp.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
ergo_bundle.o: ergo_bundle.c ergo_bundle.h ergo_architecture.h k3_json.h \
	k3_sha256.h k3_safetensors.h
tests/test_ergo_bundle.o: tests/test_ergo_bundle.c ergo_bundle.h
tests/test_ergo_bundle: tests/test_ergo_bundle.o ergo_bundle.o \
		ergo_architecture.o k3_safetensors.o k3_json.o k3_sha256.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
ergo_worker.o: ergo_worker.cu ergo_worker_rlens.inc ergo_worker.h ergo_bundle.h ergo_mzg2.h \
	ergo_rocm_ops.h ergo_ops.h ergo_kv.h ergo_config.h ergo_manifest.h \
	ergo_architecture.h ergo_expert_cache.h ergo_speculate.h ergo_tp.h \
	k3_rocm_ops.h k3_io_uring.h k3_striped_io.h k3_safetensors.h k3_sha256.h
ergo_worker.o: HIPFLAGS += -fno-fast-math
tests/ergo_m4_gate.o: tests/ergo_m4_gate.cu ergo_worker.h ergo_ops.h \
	ergo_kv.h ergo_config.h ergo_manifest.h ergo_architecture.h
tests/ergo_m4_gate.o: HIPFLAGS += -fno-fast-math
tests/ergo_m4_gate: tests/ergo_m4_gate.o ergo_worker.o ergo_bundle.o \
		ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o ergo_ops.o ergo_kv.o \
		ergo_config.o ergo_manifest.o ergo_architecture.o ergo_expert_cache.o \
		ergo_speculate.o ergo_tp.o k3_tp.o k3_io_uring.o k3_striped_io.o k3_safetensors.o k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tests/ergo_tp2_parity_gate.o: tests/ergo_tp2_parity_gate.cu ergo_worker.h
tests/ergo_tp2_parity_gate.o: HIPFLAGS += -fno-fast-math
tests/ergo_tp2_parity_gate: tests/ergo_tp2_parity_gate.o ergo_worker.o \
		ergo_bundle.o ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o ergo_ops.o \
		ergo_kv.o ergo_config.o ergo_manifest.o ergo_architecture.o \
		ergo_expert_cache.o ergo_speculate.o ergo_tp.o k3_tp.o k3_io_uring.o k3_striped_io.o k3_safetensors.o \
		k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tools/ergo_tp_follower.o: tools/ergo_tp_follower.cu ergo_tp.h ergo_mzg2.h \
	ergo_rocm_ops.h ergo_ops.h ergo_config.h ergo_architecture.h \
	k3_rocm_ops.h k3_striped_io.h k3_safetensors.h k3_sha256.h
tools/ergo_tp_follower.o: HIPFLAGS += -fno-fast-math
tools/ergo_tp_follower: tools/ergo_tp_follower.o ergo_tp.o k3_tp.o ergo_mzg2.o \
		ergo_rocm_ops.o k3_rocm_ops.o ergo_ops.o ergo_config.o \
		ergo_architecture.o k3_io_uring.o k3_striped_io.o k3_safetensors.o k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tools/transcode_ergo_mzg2_layer.o: tools/transcode_ergo_mzg2_layer.cu \
	ergo_mzg2.h ergo_manifest.h ergo_architecture.h k3_safetensors.h
tools/transcode_ergo_mzg2_layer: tools/transcode_ergo_mzg2_layer.o \
		ergo_mzg2.o ergo_manifest.o ergo_architecture.o \
		k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tools/ergo_mzg2_contention_gate.o: tools/ergo_mzg2_contention_gate.cu \
	ergo_mzg2.h ergo_worker.h k3_io_uring.h k3_rocm_ops.h k3_safetensors.h
tools/ergo_mzg2_contention_gate.o: HIPFLAGS += -fno-fast-math
tools/ergo_mzg2_contention_gate: tools/ergo_mzg2_contention_gate.o \
		ergo_worker.o ergo_bundle.o ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o \
		ergo_ops.o ergo_kv.o ergo_config.o ergo_manifest.o \
		ergo_architecture.o ergo_expert_cache.o ergo_speculate.o ergo_tp.o k3_tp.o k3_io_uring.o k3_striped_io.o \
		k3_safetensors.o k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tools/ergo_chat_cli.o: tools/ergo_chat_cli.cu ergo_worker.h ergo_tokenizer.h ergo_speculate.h
tools/ergo_chat_cli.o: HIPFLAGS += -fno-fast-math
tools/ergo_chat_cli: tools/ergo_chat_cli.o ergo_worker.o ergo_bundle.o \
		ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o ergo_tokenizer.o \
		ergo_ops.o ergo_kv.o ergo_config.o ergo_manifest.o \
		ergo_architecture.o ergo_expert_cache.o ergo_speculate.o ergo_tp.o k3_tp.o k3_io_uring.o k3_striped_io.o \
		k3_safetensors.o k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tools/ergo_rlens_bench.o: tools/ergo_rlens_bench.cu ergo_worker.h ergo_tokenizer.h
tools/ergo_rlens_bench.o: HIPFLAGS += -fno-fast-math
tools/ergo_rlens_bench: tools/ergo_rlens_bench.o ergo_worker.o ergo_bundle.o \
		ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o ergo_tokenizer.o \
		ergo_ops.o ergo_kv.o ergo_config.o ergo_manifest.o ergo_attention.o \
		ergo_architecture.o ergo_expert_cache.o ergo_speculate.o ergo_tp.o k3_tp.o k3_io_uring.o k3_striped_io.o \
		k3_safetensors.o k3_json.o k3_sha256.o k3_q8_codec.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)
ergo_openai.o: ergo_openai.c ergo_openai.h ergo_tokenizer.h k3_json.h
ergo_openai.o: CFLAGS += -fno-fast-math
tests/test_ergo_openai.o: tests/test_ergo_openai.c ergo_openai.h k3_json.h
tests/test_ergo_openai: tests/test_ergo_openai.o ergo_openai.o k3_json.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tools/ergo_server.o: tools/ergo_server.cu ergo_worker.h ergo_tokenizer.h \
	ergo_openai.h k3_server_slot.h
tools/ergo_server.o: HIPFLAGS += -fno-fast-math
tools/ergo_server: tools/ergo_server.o ergo_worker.o ergo_bundle.o \
		ergo_mzg2.o ergo_rocm_ops.o k3_rocm_ops.o ergo_tokenizer.o \
		ergo_openai.o k3_server_slot.o ergo_ops.o ergo_kv.o ergo_config.o \
		ergo_manifest.o ergo_architecture.o ergo_expert_cache.o ergo_speculate.o ergo_tp.o k3_tp.o \
		k3_io_uring.o k3_striped_io.o k3_safetensors.o k3_json.o k3_sha256.o
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -o $@ $^ $(ROCM_LDLIBS)
tests/test_ergo_architecture.o: tests/test_ergo_architecture.c \
	ergo_architecture.h k3_safetensors.h
tests/test_ergo_config.o: tests/test_ergo_config.c ergo_config.h \
	ergo_architecture.h
tests/test_ergo_config.o: CFLAGS += -fno-fast-math
tests/test_ergo_manifest.o: tests/test_ergo_manifest.c ergo_manifest.h \
	ergo_architecture.h k3_safetensors.h
tests/test_ergo_official.o: tests/test_ergo_official.c ergo_config.h \
	ergo_manifest.h ergo_architecture.h k3_safetensors.h
tests/test_ergo_architecture: tests/test_ergo_architecture.o \
		ergo_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_ergo_config: tests/test_ergo_config.o \
		ergo_config.o ergo_architecture.o k3_json.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tests/test_ergo_manifest: tests/test_ergo_manifest.o \
		ergo_manifest.o ergo_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_ergo_official: tests/test_ergo_official.o ergo_config.o \
		ergo_manifest.o ergo_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ $(LDLIBS)
tests/test_glm53_architecture: tests/test_glm53_architecture.o \
		glm53_architecture.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_architecture_official: \
		tests/test_glm53_architecture_official.o glm53_architecture.o \
		glm53_manifest.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_engine_plan: tests/test_glm53_engine_plan.o \
		glm53_engine_plan.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_expert_plan: tests/test_glm53_expert_plan.o \
		glm53_expert_plan.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_expert_stream: tests/test_glm53_expert_stream.o \
		glm53_expert_stream.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_fp8_dynamic: tests/test_glm53_fp8_dynamic.o \
		glm53_fp8_dynamic.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_fp8_oracle: tests/test_glm53_fp8_oracle.o \
		glm53_fp8_oracle.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_manifest: tests/test_glm53_manifest.o glm53_manifest.o \
		k3_json.o k3_safetensors.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_official_tensor: tests/test_glm53_official_tensor.o \
		glm53_official_tensor.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_process_memory: tests/test_glm53_process_memory.o \
		glm53_process_memory.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_residency: tests/test_glm53_residency.o glm53_residency.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_state_oracle: tests/test_glm53_state_oracle.o \
		glm53_state_oracle.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_static_bindings: tests/test_glm53_static_bindings.o \
		glm53_static_bindings.o glm53_static_loader.o glm53_static_layout.o \
		glm53_weights.o glm53_architecture.o glm53_expert_plan.o \
		glm53_manifest.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_vector_ops: tests/test_glm53_vector_ops.o glm53_vector_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_kda_aux_ops: tests/test_glm53_kda_aux_ops.o glm53_kda_aux_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_kda_gate_ops: tests/test_glm53_kda_gate_ops.o glm53_kda_gate_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_kda_ops: tests/test_glm53_kda_ops.o glm53_kda_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_mhc_ops: tests/test_glm53_mhc_ops.o glm53_mhc_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_dense_ops: tests/test_glm53_dense_ops.o glm53_dense_ops.o \
		glm53_rocm_ops.o glm53_vector_ops.o glm53_fp8_dynamic.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_phase5c: tests/test_glm53_phase5c.o glm53_phase5c.o \
		glm53_dense_ops.o glm53_mhc_ops.o glm53_rocm_ops.o \
		glm53_vector_ops.o glm53_fp8_dynamic.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_static_layout: tests/test_glm53_static_layout.o \
		glm53_static_layout.o glm53_weights.o glm53_architecture.o \
		glm53_expert_plan.o glm53_manifest.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_weights: tests/test_glm53_weights.o glm53_weights.o \
		glm53_architecture.o glm53_expert_plan.o glm53_manifest.o \
		k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_phase5a_official: \
		tests/test_glm53_phase5a_official.o glm53_weights.o \
		glm53_expert_stream.o glm53_engine_plan.o glm53_architecture.o \
		glm53_expert_plan.o glm53_manifest.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_fp8_dynamic_rocm: \
		tests/test_glm53_fp8_dynamic_rocm.o glm53_rocm_ops.o \
		glm53_fp8_dynamic.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_rocm_ops: tests/test_glm53_rocm_ops.o glm53_rocm_ops.o \
		glm53_fp8_oracle.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_static_loader: tests/test_glm53_static_loader.o \
		glm53_static_loader.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_phase5b_expert_official: \
		tests/test_glm53_phase5b_expert_official.o glm53_rocm_ops.o \
		glm53_fp8_dynamic.o glm53_weights.o glm53_expert_stream.o \
		glm53_architecture.o glm53_expert_plan.o glm53_manifest.o \
		k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_phase5b_loader_official: \
		tests/test_glm53_phase5b_loader_official.o glm53_static_loader.o \
		glm53_static_bindings.o glm53_static_layout.o glm53_phase5c.o \
		glm53_dense_ops.o glm53_mhc_ops.o glm53_rocm_ops.o \
		glm53_vector_ops.o glm53_fp8_dynamic.o glm53_process_memory.o \
		glm53_weights.o glm53_architecture.o glm53_expert_plan.o \
		glm53_manifest.o k3_rocm_ops.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_phase5c_mhc_official: \
		tests/test_glm53_phase5c_mhc_official.o glm53_mhc_ops.o \
		glm53_vector_ops.o glm53_process_memory.o glm53_weights.o \
		glm53_architecture.o glm53_expert_plan.o glm53_manifest.o \
		k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_glm53_official_components: \
		tests/test_glm53_official_components.o glm53_arch_math.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_official_kda: tests/test_glm53_official_kda.o \
		glm53_state_oracle.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_glm53_official_projection: \
		tests/test_glm53_official_projection.o glm53_rocm_ops.o \
		glm53_fp8_oracle.o glm53_official_tensor.o glm53_manifest.o \
		k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

tests/test_k3_bundle: tests/test_k3_bundle.o k3_bundle.o k3_json.o k3_sha256.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k3_sha256: tests/test_k3_sha256.o k3_sha256.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k31_dsa_reference: tests/test_k31_dsa_reference.o k31_dsa_reference.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k31_dsa_memory: tests/test_k31_dsa_memory.o k31_dsa_memory.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k31_model: tests/test_k31_model.o k31_model.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

k3_rlens_math.o: CFLAGS += -fno-fast-math
k3_rlens_math.o: k3_rlens_math.c k3_rlens_math.h
tests/test_k3_rlens.o: CFLAGS += -fno-fast-math
tests/test_k3_rlens.o: tests/test_k3_rlens.c k3_rlens_math.h
tests/test_k3_rlens: tests/test_k3_rlens.o k3_rlens_math.o
	$(CC) $(CFLAGS) -fno-fast-math -o $@ $^ -lm

tests/test_k3_expert_cache: tests/test_k3_expert_cache.o k3_expert_cache.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_mimo26_next_use_cache.o: tests/test_mimo26_next_use_cache.c k3_expert_cache.h
tests/test_mimo26_next_use_cache: tests/test_mimo26_next_use_cache.o k3_expert_cache.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_mimo26_expert_group_plan.o: tests/test_mimo26_expert_group_plan.c mimo26_expert_group_plan.h k3_expert_cache.h
tests/test_mimo26_expert_group_plan: tests/test_mimo26_expert_group_plan.o k3_expert_cache.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
.PHONY: test-mimo26-expert-group-plan
test-mimo26-expert-group-plan: tests/test_mimo26_expert_group_plan
	./tests/test_mimo26_expert_group_plan

.PHONY: test-mimo26-next-use-cache
test-mimo26-next-use-cache: tests/test_mimo26_next_use_cache
	./tests/test_mimo26_next_use_cache

tests/test_mimo26_server_options: tests/test_mimo26_server_options.c \
	mimo26_server_options.h mimo26_gpu_worker.h
	$(CC) $(CFLAGS) -I. -o $@ $<
tests/test_mimo26_finish_reason: tests/test_mimo26_finish_reason.c \
	mimo26_server_slot.c mimo26_server_slot.h
	$(CC) $(CFLAGS) -I. -o $@ tests/test_mimo26_finish_reason.c mimo26_server_slot.c

# Compile the actual server callback into a CPU-only socket regression;
# unused GPU entry points are discarded, not linked or initialized.
tests/mimo26_server_prefill_gate: tests/mimo26_server_prefill_gate.cu \
	mimo26_server.cu mimo26_server_options.h mimo26_server_slot.h \
	mimo26_gpu_worker.h mimo26_tokenizer.h k3_json.h mimo26_server_slot.c k3_json.c
	$(CXX) -O1 -g -ffunction-sections -fdata-sections -I. -x c++ \
		tests/mimo26_server_prefill_gate.cu mimo26_server_slot.c k3_json.c \
		-Wl,--gc-sections -o $@

.PHONY: test-mimo26-server-options
test-mimo26-server-options: tests/test_mimo26_server_options tests/mimo26_server_prefill_gate
	./tests/test_mimo26_server_options
	./tests/mimo26_server_prefill_gate

# Request-option parsing only: the real parse_chat, no GPU and no sockets.
# Unlike the transport gate, this one actually calls parse_chat, so the JSON
# reader cannot be discarded by --gc-sections and has to be linked in.
tests/mimo26_chat_options_gate: tests/mimo26_chat_options_gate.cu mimo26_server.cu \
	mimo26_server_options.h mimo26_server_slot.h mimo26_gpu_worker.h mimo26_tokenizer.h \
	k3_json.h k3_json.c
	$(CXX) -O1 -g -ffunction-sections -fdata-sections -pthread -I. -x c++ $< \
		-x c k3_json.c -Wl,--gc-sections -o $@

.PHONY: test-mimo26-chat-options
test-mimo26-chat-options: tests/mimo26_chat_options_gate
	./tests/mimo26_chat_options_gate

tests/mimo26_transport_gate: tests/mimo26_transport_gate.cu mimo26_server.cu \
	mimo26_server_options.h mimo26_server_slot.h mimo26_gpu_worker.h mimo26_tokenizer.h k3_json.h
	$(CXX) -O1 -g -ffunction-sections -fdata-sections -pthread -I. -x c++ $< \
		-Wl,--gc-sections -o $@

.PHONY: test-mimo26-transport
test-mimo26-transport: tests/mimo26_transport_gate
	./tests/mimo26_transport_gate

tests/mimo26_server_controls_gate: tests/mimo26_server_controls_gate.cu mimo26_server.cu \
	mimo26_server_options.h mimo26_server_slot.h mimo26_gpu_worker.h mimo26_tokenizer.h k3_json.h \
	mimo26_server_slot.c k3_json.c
	$(CXX) -O1 -g -ffunction-sections -fdata-sections -I. -x c++ $< \
		mimo26_server_slot.c k3_json.c -Wl,--gc-sections -o $@

.PHONY: test-mimo26-server-controls
test-mimo26-server-controls: tests/mimo26_server_controls_gate
	./tests/mimo26_server_controls_gate

tests/mimo26_server_retention_gate: tests/mimo26_server_retention_gate.cu mimo26_server.cu \
	mimo26_server_options.h mimo26_server_slot.h mimo26_gpu_worker.h mimo26_tokenizer.h k3_json.h \
	mimo26_server_slot.c
	$(CXX) -O1 -g -ffunction-sections -fdata-sections -I. -x c++ $< \
		mimo26_server_slot.c -Wl,--gc-sections -o $@

.PHONY: test-mimo26-server-retention
test-mimo26-server-retention: tests/mimo26_server_retention_gate
	./tests/mimo26_server_retention_gate

tests/test_k3_json: tests/test_k3_json.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k3_prefix_reuse: tests/test_k3_prefix_reuse.o k3_prefix_reuse.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k3_prefix_bundle: tests/test_k3_prefix_bundle.o \
		k3_prefix_bundle.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_k3_prefix_catalog: tests/test_k3_prefix_catalog.o \
		k3_prefix_catalog.o k3_prefix_reuse.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_k3_server_slot: tests/test_k3_server_slot.o k3_server_slot.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_k3_safetensors_file: tests/test_k3_safetensors_file.o \
		k3_safetensors.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_k3_prefill_route_index: tests/test_k3_prefill_route_index.o \
		k3_prefill_route_index.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_k3_prefill_timeline: tests/test_k3_prefill_timeline.o k3_prefill.o \
		k3_safetensors.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
tests/test_k3_q8_codec: tests/test_k3_q8_codec.o k3_q8_codec.o \
		k3_static_layout.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)


tests/test_k3_openai: tests/test_k3_openai.o k3_openai.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(MODEL_CPU_TESTS): %: %.o libmoonshine.a
	$(CC) $(CFLAGS) -o $@ $< libmoonshine.a $(LDLIBS)

tests/test_k3_tokenizer: tests/test_k3_tokenizer.o libmoonshine.a
	$(CC) $(CFLAGS) -o $@ $< libmoonshine.a $(LDLIBS) $(ICU_LDLIBS)

$(CHAT_TESTS): %: %.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ $< libmoonshine.a \
		$(ROCM_LDLIBS) $(ICU_LDLIBS)

moonshine-chat: k3_chat_cli.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ k3_chat_cli.o libmoonshine.a \
		$(ROCM_LDLIBS) $(ICU_LDLIBS)

moonshine-server: k3_server.o k3_server_slot.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ k3_server.o k3_server_slot.o libmoonshine.a \
		$(ROCM_LDLIBS) $(ICU_LDLIBS)

tools/k3_tp_follower.o: tools/k3_tp_follower.cu k3_tp.h k3_striped_io.h \
	k3_mzg2.h k3_bundle.h k3_rocm_ops.h
tools/k3_tp_follower: tools/k3_tp_follower.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ tools/k3_tp_follower.o libmoonshine.a $(ROCM_LDLIBS)

tools/k3_rlens_bench.o: tools/k3_rlens_bench.c k3_engine.h k3_rlens_math.h k3_tokenizer.h
tools/k3_rlens_bench: tools/k3_rlens_bench.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ tools/k3_rlens_bench.o libmoonshine.a $(ROCM_LDLIBS) $(ICU_LDLIBS)

tools/k3_chat_qual.o: tools/k3_chat_qual.c k3_chat.h k3_engine.h k3_tokenizer.h
tools/k3_chat_qual: tools/k3_chat_qual.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ tools/k3_chat_qual.o libmoonshine.a $(ROCM_LDLIBS) $(ICU_LDLIBS)

k3_engine_fault.o: k3_engine.cu k3_engine_state.inc k3_engine_prefill.inc \
	k3_engine_ep.inc k3_engine_rlens.inc k3_engine.h k3_rlens_math.h \
	k3_bundle.h k3_prefill.h k3_static_store.h k3_expert_cache.h \
	ergo_expert_cache.h k3_io_uring.h k3_striped_io.h k3_tp.h \
	k3_mzg.h k3_mzg2.h k3_rocm_ops.h k3_safetensors.h
	$(HIPCC) $(HIPFLAGS) -DMOONSHINE_ENABLE_FAULT_INJECT -I. -c -o $@ $<

tests/test_k3_ep2_recovery.o: tests/test_k3_ep2_recovery.c k3_engine.h k3_prefill.h
tests/test_k3_ep2_recovery: tests/test_k3_ep2_recovery.o k3_engine_fault.o $(filter-out k3_engine.o,$(K3_OBJS))
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)

$(ROCM_TESTS): %: %.o libmoonshine.a
	$(HIPCC) $(HIPFLAGS) -o $@ $< libmoonshine.a $(ROCM_LDLIBS)

bench-k31-dsa: tools/bench_k31_dsa
	./tools/bench_k31_dsa
test-glm53-phase2: $(GLM53_CPU_TESTS)
	./tests/test_glm53_manifest
	./tests/test_glm53_expert_plan
	./tests/test_glm53_residency

test-glm53-phase3: tests/test_glm53_fp8_oracle $(GLM53_ROCM_TESTS)
	./tests/test_glm53_fp8_oracle
	./tests/test_glm53_rocm_ops

test-glm53-phase4: tests/test_glm53_arch_math \
		tests/test_glm53_architecture tests/test_glm53_official_tensor \
		tests/test_glm53_state_oracle
	./tests/test_glm53_arch_math
	./tests/test_glm53_architecture
	./tests/test_glm53_official_tensor
	./tests/test_glm53_state_oracle

test-glm53-phase5a: tests/test_glm53_engine_plan \
		tests/test_glm53_expert_stream tests/test_glm53_weights
	./tests/test_glm53_engine_plan
	./tests/test_glm53_expert_stream
	./tests/test_glm53_weights

test-glm53-phase5a-official: tests/test_glm53_phase5a_official
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to the verified official artifact" >&2; exit 2)
	./tests/test_glm53_phase5a_official "$(GLM53_OFFICIAL_ROOT)"

test-glm53-phase5d-kda: tests/test_glm53_kda_aux_ops \
		tests/test_glm53_kda_gate_ops tests/test_glm53_kda_ops
	./tests/test_glm53_kda_aux_ops
	./tests/test_glm53_kda_gate_ops
	./tests/test_glm53_kda_ops

test-glm53-phase5c: tests/test_glm53_static_bindings \
		tests/test_glm53_vector_ops tests/test_glm53_mhc_ops \
		tests/test_glm53_dense_ops tests/test_glm53_phase5c
	./tests/test_glm53_static_bindings
	./tests/test_glm53_vector_ops
	./tests/test_glm53_mhc_ops
	./tests/test_glm53_dense_ops
	./tests/test_glm53_phase5c

test-glm53-phase5c-official: tests/test_glm53_phase5c_mhc_official
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to the verified official artifact" >&2; exit 2)
	./tests/test_glm53_phase5c_mhc_official "$(GLM53_OFFICIAL_ROOT)"

test-glm53-phase5b: tests/test_glm53_fp8_dynamic \
		tests/test_glm53_fp8_dynamic_rocm tests/test_glm53_process_memory \
		tests/test_glm53_static_layout tests/test_glm53_static_loader
	./tests/test_glm53_fp8_dynamic
	./tests/test_glm53_fp8_dynamic_rocm
	./tests/test_glm53_process_memory
	./tests/test_glm53_static_layout
	./tests/test_glm53_static_loader

test-glm53-phase5b-official: tests/test_glm53_phase5b_expert_official \
		tests/test_glm53_phase5b_loader_official
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to the verified official artifact" >&2; exit 2)
	./tests/test_glm53_phase5b_expert_official "$(GLM53_OFFICIAL_ROOT)"
	./tests/test_glm53_phase5b_loader_official "$(GLM53_OFFICIAL_ROOT)"

test-glm53-phase5b-full: tests/test_glm53_phase5b_loader_official
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to the verified official artifact" >&2; exit 2)
	./tests/test_glm53_phase5b_loader_official "$(GLM53_OFFICIAL_ROOT)" full

# Phase-4 goldens are derived from official zai-org/GLM-5.3-Flash weights, so the
# repository carries their provenance and digests but not their bytes. These two
# regenerate from the caller's own checkpoint; both generators refuse a source
# whose identity does not match the pin.
tests/fixtures/glm53_phase4_components.bin: \
		tests/generate_glm53_phase4_component_fixture.py
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to regenerate $@" >&2; exit 2)
	$(PYTHON) $< "$(GLM53_OFFICIAL_ROOT)" $@ \
		tests/fixtures/glm53_phase4_components.json

tests/fixtures/glm53_phase4_kda_v1.bin: \
		tests/generate_glm53_phase4_kda_fixture.py
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to regenerate $@" >&2; exit 2)
	$(PYTHON) $< "$(GLM53_OFFICIAL_ROOT)" --output $@

test-glm53-phase4-official: tests/test_glm53_architecture_official \
		tests/test_glm53_official_components tests/test_glm53_official_kda \
		tests/test_glm53_official_projection \
		tests/verify_glm53_phase4_reference.py \
		tests/fixtures/glm53_phase4_reference.json \
		tests/fixtures/glm53_phase4_kda_v1.json \
		tests/fixtures/glm53_phase4_kda_v1.bin \
		tests/fixtures/glm53_phase4_components.json \
		tests/fixtures/glm53_phase4_components.bin
	@test -n "$(GLM53_OFFICIAL_ROOT)" || \
		(echo "set GLM53_OFFICIAL_ROOT to the verified official artifact" >&2; exit 2)
	$(PYTHON) tests/verify_glm53_phase4_reference.py \
		"$(GLM53_OFFICIAL_ROOT)" \
		tests/fixtures/glm53_phase4_reference.json \
		tests/fixtures/glm53_official_projection_f32.bin \
		tests/fixtures/glm53_phase4_kda_v1.json \
		tests/fixtures/glm53_phase4_kda_v1.bin \
		tests/fixtures/glm53_phase4_components.json \
		tests/fixtures/glm53_phase4_components.bin
	./tests/test_glm53_architecture_official "$(GLM53_OFFICIAL_ROOT)"
	./tests/test_glm53_official_components \
		tests/fixtures/glm53_phase4_components.bin
	./tests/test_glm53_official_kda \
		tests/fixtures/glm53_phase4_kda_v1.bin
	@# The projection golden has no in-tree generator: nothing here reproduces the
	@# reduction order its digest pins. Skip loudly rather than fail the other
	@# four checks, and name what a reconstruction has to match.
	@if [ -f tests/fixtures/glm53_official_projection_f32.bin ]; then \
		./tests/test_glm53_official_projection "$(GLM53_OFFICIAL_ROOT)" \
			tests/fixtures/glm53_official_projection_f32.bin; \
	else \
		echo "SKIP test_glm53_official_projection: golden absent"; \
		echo "     derived from official weights, so not committed, and no"; \
		echo "     generator in this tree reproduces it -- see"; \
		echo "     docs/glm53-phase4-goldens.md"; \
	fi

test-cache-analyzer:
	PYTHONDONTWRITEBYTECODE=1 \
		MOONSHINE_CACHE_ANALYZER_GOLDEN_RUN="$(MOONSHINE_CACHE_ANALYZER_GOLDEN_RUN)" \
		$(PYTHON) -m unittest discover -s tests \
		-p 'test_analyze_decode_cache.py' -v

test-prefill-screen-analyzer:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_analyze_prefill_screen.py


test-anchor-recovery-analyzer:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_analyze_anchor_recovery.py

test-static-q8-screen: tests/test_k3_q8_codec tools/screen_static_q8
	./tests/test_k3_q8_codec
	./tools/screen_static_q8 --self-test

test-mzg-transcoder:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_transcode_mzg.py

test-mimo26-schema: tools/mimo26_dump_rope tools/mimo26_dump_ops tests/test_mimo26_architecture \
		tests/test_mimo26_manifest tests/test_mimo26_server_slot
	./tests/test_mimo26_architecture
	./tests/test_mimo26_manifest
	./tests/test_mimo26_server_slot
	./tests/test_mimo26_fp8
	./tests/test_mimo26_router
	./tests/test_mimo26_ops
	./tests/test_mimo26_attention
	./tests/test_mimo26_kv
	./tests/test_mimo26_expert_cache
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_mimo26_rope_vs_torch.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_mimo26_ops_vs_reference.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_mimo26_audit.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_mimo26_tokenizer.py

# Full-metadata audit against a real checkpoint. Header-only and read-only;
# requires MIMO26_ROOT to point at an official download.
test-mimo26-checkpoint: tests/test_mimo26_official \
		tools/mimo26_dump_weights tests/test_mimo26_tokenizer_c
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/audit_mimo26_checkpoint.py \
		$(MIMO26_ROOT)
	./tests/test_mimo26_official $(MIMO26_ROOT)
	MIMO26_ROOT=$(MIMO26_ROOT) PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) tests/test_mimo26_tokenizer.py
	MIMO26_ROOT=$(MIMO26_ROOT) ./tests/test_mimo26_tokenizer_c
	MIMO26_ROOT=$(MIMO26_ROOT) PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) tests/test_mimo26_weights_vs_reference.py

# Layer parity against the reference. Needs a checkpoint and a fixture
# from tools/mimo26_reference_layer.py, so it is separate from the
# checkpoint schema target.
mimo26-layer-parity: tests/test_mimo26_layer_parity
	@for layer in 0 1 5; do \
	  PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/mimo26_reference_layer.py \
	    --root $(MIMO26_ROOT) --layer $$layer --tokens 1 \
	    --out mimo26-layer$$layer.bin >/dev/null 2>&1 || exit 1; \
	  ./tests/test_mimo26_layer_parity $(MIMO26_ROOT) \
	    mimo26-layer$$layer.bin || exit 1; \
	  rm -f mimo26-layer$$layer.bin; \
	done

# M4 operational qualification: determinism, cache-independence, rollback,
# reset, fault containment and the memory guard, against a real checkpoint.
# About a minute per decoded token on CPU, so it is not part of test-mimo26.
mimo26-qualify: tests/test_mimo26_qualify
	MIMO26_ROOT=$(MIMO26_ROOT) ./tests/test_mimo26_qualify

tools/mimo26_eval.o: tools/mimo26_eval.c mimo26_worker.h
tools/mimo26_eval.o: CFLAGS += -fno-fast-math
tools/mimo26_eval: tools/mimo26_eval.o \
		mimo26_worker.o mimo26_layer.o mimo26_weights.o mimo26_kv.o \
		mimo26_manifest.o mimo26_architecture.o mimo26_attention.o \
		mimo26_ops.o mimo26_router.o k3_expert_cache.o \
		glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests/test_mimo26_gpu_mxfp4.o: tests/test_mimo26_gpu_mxfp4.cu \
	k3_rocm_ops.h k3_safetensors.h mimo26_weights.h mimo26_ops.h \
	mimo26_manifest.h mimo26_architecture.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_mxfp4: tests/test_mimo26_gpu_mxfp4.o \
		k3_rocm_ops.o mimo26_weights.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

mimo26_rocm_ops.o: mimo26_rocm_ops.cu mimo26_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_ops.o: tests/test_mimo26_gpu_ops.cu \
	mimo26_rocm_ops.h k3_rocm_ops.h mimo26_ops.h mimo26_router.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_ops: tests/test_mimo26_gpu_ops.o \
		mimo26_rocm_ops.o k3_rocm_ops.o mimo26_ops.o mimo26_router.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

tests/test_mimo26_gpu_attention.o: tests/test_mimo26_gpu_attention.cu \
	mimo26_rocm_ops.h mimo26_attention.h mimo26_ops.h mimo26_architecture.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_attention: tests/test_mimo26_gpu_attention.o \
		mimo26_rocm_ops.o mimo26_attention.o mimo26_ops.o \
		mimo26_architecture.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_mimo26_attention_deep.o: tests/test_mimo26_attention_deep.cu \
		mimo26_attention.h mimo26_gpu_worker.h \
		mimo26_rocm_ops.h mimo26_ops.h mimo26_architecture.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_kv_footprint.o: tests/test_mimo26_kv_footprint.cu \
		mimo26_attention.h mimo26_gpu_worker.h mimo26_architecture.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_kv_footprint: tests/test_mimo26_kv_footprint.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_mimo26_attention_deep: tests/test_mimo26_attention_deep.o \
		mimo26_rocm_ops.o mimo26_attention.o mimo26_ops.o \
		mimo26_architecture.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

# G3: MiMo attention on the GPU, bit-exact against the CPU oracle.
mimo26-gpu-attention: tests/test_mimo26_gpu_attention
	./tests/test_mimo26_gpu_attention

# G2: MiMo's own GPU primitives, where its contracts diverge from K3's.
mimo26-gpu-ops: tests/test_mimo26_gpu_ops
	./tests/test_mimo26_gpu_ops

tools/mimo26_gpu_bench.o: tools/mimo26_gpu_bench.cu k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -I. -c -o $@ $<
tools/mimo26_gpu_bench: tools/mimo26_gpu_bench.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

mimo26_rocm_layer.o: mimo26_rocm_layer.cu mimo26_rocm_layer.h \
	mimo26_rocm_ops.h k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_layer.o: tests/test_mimo26_gpu_layer.cu \
	mimo26_rocm_layer.h mimo26_rocm_ops.h mimo26_layer.h mimo26_weights.h \
	mimo26_kv.h mimo26_manifest.h mimo26_attention.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_layer: tests/test_mimo26_gpu_layer.o \
		mimo26_rocm_layer.o mimo26_rocm_ops.o k3_rocm_ops.o \
		mimo26_layer.o mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

# G4: a whole layer on the GPU against the CPU layer, on real weights.
mimo26-gpu-layer: tests/test_mimo26_gpu_layer
	MIMO26_ROOT=$(MIMO26_ROOT) ./tests/test_mimo26_gpu_layer

mimo26_gpu_worker.o: mimo26_gpu_worker.cu mimo26_gpu_worker.h mimo26_expert_group_plan.h \
	mimo26_rocm_layer.h mimo26_rocm_ops.h k3_rocm_ops.h mimo26_weights.h \
	mimo26_kv.h mimo26_manifest.h mimo26_attention.h k3_expert_cache.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tools/mimo26_gpu_run.o: tools/mimo26_gpu_run.cu mimo26_gpu_worker.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tools/mimo26_gpu_run: tools/mimo26_gpu_run.o mimo26_gpu_worker.o \
		mimo26_rocm_layer.o mimo26_rocm_ops.o k3_rocm_ops.o \
		mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o \
		k3_io_uring.o k3_striped_io.o k3_expert_cache.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

tests/test_mimo26_gpu_qualify.o: tests/test_mimo26_gpu_qualify.cu \
	mimo26_gpu_worker.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_gpu_qualify: tests/test_mimo26_gpu_qualify.o \
		mimo26_gpu_worker.o mimo26_rocm_layer.o mimo26_rocm_ops.o \
		k3_rocm_ops.o mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o \
		k3_io_uring.o k3_striped_io.o k3_expert_cache.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

# GPU operational qualification, mirroring mimo26-qualify on the CPU.
mimo26-gpu-qualify: tests/test_mimo26_gpu_qualify
	MIMO26_ROOT=$(MIMO26_ROOT) ./tests/test_mimo26_gpu_qualify

mimo26_server.o: mimo26_server.cu mimo26_gpu_worker.h \
	mimo26_server_slot.h mimo26_server_options.h mimo26_tokenizer.h k3_json.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tools/mimo26_server: mimo26_server.o mimo26_server_slot.o \
		mimo26_tokenizer.o mimo26_gpu_worker.o mimo26_rocm_layer.o \
		mimo26_rocm_ops.o k3_rocm_ops.o mimo26_weights.o mimo26_kv.o \
		mimo26_manifest.o mimo26_architecture.o mimo26_attention.o \
		mimo26_ops.o mimo26_router.o glm53_fp8_oracle.o \
		k3_safetensors.o k3_json.o k3_io_uring.o k3_striped_io.o k3_expert_cache.o \
		k3_prefix_reuse.o k3_prefix_bundle.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)

# Sustained mixed-request soak against a running server. Start the server
# first; this drives it and checks health, refusals and residency after.
mimo26-soak:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/soak_mimo26_server.py \
	  $(MIMO26_SERVER_URL) --seconds $(MIMO26_SOAK_SECONDS)

tools/mimo26_context_gate.o: tools/mimo26_context_gate.cu \
	mimo26_gpu_worker.h mimo26_tokenizer.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tools/mimo26_context_gate: tools/mimo26_context_gate.o mimo26_gpu_worker.o \
		mimo26_tokenizer.o mimo26_rocm_layer.o mimo26_rocm_ops.o \
		k3_rocm_ops.o mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o \
		k3_io_uring.o k3_striped_io.o k3_expert_cache.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)

# Fresh, isolated builds are required when changing the shared scratch ABI.
MIMO26_EM_GATE_OBJS = mimo26_gpu_worker.o mimo26_tokenizer.o \
	mimo26_rocm_layer.o mimo26_rocm_ops.o k3_rocm_ops.o mimo26_weights.o \
	mimo26_kv.o mimo26_manifest.o mimo26_architecture.o mimo26_attention.o \
	mimo26_ops.o mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o \
	k3_json.o k3_io_uring.o k3_striped_io.o k3_expert_cache.o
tests/mimo26_expert_major_gate.o: tests/mimo26_expert_major_gate.cu mimo26_gpu_worker.h mimo26_tokenizer.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_worker_overrides.o: tests/test_mimo26_worker_overrides.cu mimo26_gpu_worker.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_mimo26_worker_overrides: tests/test_mimo26_worker_overrides.o $(MIMO26_EM_GATE_OBJS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)
tests/mimo26_expert_major_projection_guard.o: tests/mimo26_expert_major_projection_guard.cu mimo26_rocm_layer.h k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/mimo26_expert_major_gate: tests/mimo26_expert_major_gate.o $(MIMO26_EM_GATE_OBJS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)
tests/mimo26_expert_major_repeat_gate: tests/mimo26_expert_major_gate.o $(MIMO26_EM_GATE_OBJS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS) $(ICU_LDLIBS)
tests/mimo26_allocation_guard.o: tests/mimo26_allocation_guard.cu
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/mimo26_allocation_guard_gate.o: tests/mimo26_allocation_guard_gate.cu
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/mimo26_allocation_guard_gate: tests/mimo26_allocation_guard_gate.o tests/mimo26_allocation_guard.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ -Wl,--wrap=hipMalloc -Wl,--wrap=hipFree -Wl,--wrap=hipMemcpy $(ROCM_LDLIBS)
tests/mimo26_expert_major_guarded_gate: tests/mimo26_expert_major_gate.o tests/mimo26_allocation_guard.o $(MIMO26_EM_GATE_OBJS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^ -Wl,--wrap=hipMalloc -Wl,--wrap=hipFree -Wl,--wrap=hipMemcpy $(ROCM_LDLIBS) $(ICU_LDLIBS)
tests/mimo26_expert_major_projection_gate: tests/mimo26_expert_major_gate.o tests/mimo26_expert_major_projection_guard.o $(MIMO26_EM_GATE_OBJS)
	$(HIPCC) $(HIPFLAGS) -o $@ $^ -Wl,--wrap=k3_rocm_mxfp4_gemm_bf16 -Wl,--wrap=k3_rocm_mxfp4_gemv_rows_bf16 -Wl,--wrap=mimo26_rocm_layer_prefill $(ROCM_LDLIBS) $(ICU_LDLIBS)
tests/replay_mimo26_projection.o: tests/replay_mimo26_projection.cu k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/replay_mimo26_projection: tests/replay_mimo26_projection.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/mimo26_mxfp4_oracle_sweep.o: tests/mimo26_mxfp4_oracle_sweep.cu k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/mimo26_mxfp4_oracle_sweep: tests/mimo26_mxfp4_oracle_sweep.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)
tests/test_k3_mxfp4_gemv_rows.o: tests/test_k3_mxfp4_gemv_rows.cu k3_rocm_ops.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tests/test_k3_mxfp4_gemv_rows: tests/test_k3_mxfp4_gemv_rows.o k3_rocm_ops.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

# The context ladder: prefill latency, retrieval, replay and memory per rung.
mimo26-context-gate: tools/mimo26_context_gate
	./tools/mimo26_context_gate $(MIMO26_ROOT) --depths $(MIMO26_DEPTHS)

tools/mimo26_gpu_eval.o: tools/mimo26_gpu_eval.cu mimo26_gpu_worker.h
	$(HIPCC) $(HIPFLAGS) -fno-fast-math -I. -c -o $@ $<
tools/mimo26_gpu_eval: tools/mimo26_gpu_eval.o mimo26_gpu_worker.o \
		mimo26_rocm_layer.o mimo26_rocm_ops.o k3_rocm_ops.o \
		mimo26_weights.o mimo26_kv.o mimo26_manifest.o \
		mimo26_architecture.o mimo26_attention.o mimo26_ops.o \
		mimo26_router.o glm53_fp8_oracle.o k3_safetensors.o k3_json.o \
		k3_io_uring.o k3_striped_io.o k3_expert_cache.o
	$(HIPCC) $(HIPFLAGS) -o $@ $^ $(ROCM_LDLIBS)

# The whole GPU gate set, in dependency order.
mimo26-gpu: mimo26-gpu-ops mimo26-gpu-attention mimo26-gpu-mxfp4 \
	mimo26-gpu-layer mimo26-gpu-qualify

# G1: the MiMo expert path on the GPU against the verified CPU dequantizer.
mimo26-gpu-mxfp4: tests/test_mimo26_gpu_mxfp4
	MIMO26_ROOT=$(MIMO26_ROOT) ./tests/test_mimo26_gpu_mxfp4

# M4 functional-quality gate. Teacher-forced over the corpus frozen in
# tests/mimo26_eval_spec.json, scored against thresholds frozen with it.
# Hours on CPU at roughly a minute per token.
mimo26-eval: tools/mimo26_eval
	MIMO26_ROOT=$(MIMO26_ROOT) PYTHONDONTWRITEBYTECODE=1 \
	  $(PYTHON) tests/mimo26_eval_tokens.py > mimo26-eval-tokens.txt
	./tools/mimo26_eval $(MIMO26_ROOT) < mimo26-eval-tokens.txt \
	  > mimo26-eval.jsonl
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/score_mimo26_eval.py \
	  mimo26-eval.jsonl

mimo26-budget:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/mimo26_budget.py \
		$(MIMO26_ROOT)

test-mzg2-bundle:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_build_mzg2_bundle.py

test-k31-checkpoint:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_k31_checkpoint.py

test-placement:
	PYTHONDONTWRITEBYTECODE=1 \
		$(PYTHON) -m unittest -v tests/test_moonshine_placement.py

test-k31-bundle-roundtrip: tests/test_k3_bundle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/test_k31_bundle_roundtrip.py

# Portable: no ROCm, no hipcc, no weights. Anything linked with $(HIPCC) belongs
# in `test` or a phase target, not here -- test_glm53_static_bindings was in this
# list and pulled in glm53_static_loader.o, which is a .cu. That built fine on a
# developer box with ROCm installed and failed in CI, which is the only place the
# claim "portable" was ever actually tested.
test-cpu: $(PORTABLE_CPU_TESTS) $(ERGO_CPU_TESTS) test-glm53-phase4 test-glm53-phase5a \
		tests/test_glm53_fp8_dynamic tests/test_glm53_process_memory \
		tests/test_glm53_static_layout tests/test_ds41_architecture \
		tests/test_ds41_tokenizer tests/test_ds41_server \
		tests/test_hy41_architecture tests/test_hy41_tokenizer tests/test_hy41_server \
		tests/test_ling33_architecture tests/test_ling33_tokenizer tests/test_ling33_server \
		tests/test_nc5f_spec_sample \
		tests/test_nc5f_kv_pool tests/test_nc5f_scheduler tests/test_nc5f_server tests/test_nc5n_server \
		test-cache-analyzer \
	test-prefill-screen-analyzer test-anchor-recovery-analyzer \
	test-mzg2-bundle test-k31-checkpoint test-placement test-k31-bundle-roundtrip test-hy41-pack test-ling33-pack
	./tests/test_ergo_architecture
	./tests/test_ergo_config
	./tests/test_ergo_manifest
	./tests/test_ergo_bundle
	./tests/test_ergo_openai
	./tests/test_ergo_tokenizer
	./tests/test_ergo_ops
	./tests/test_ergo_kv
	./tests/test_ergo_attention
	./tests/test_ergo_expert_cache
	./tests/test_k3_expert_cache
	./tests/test_k3_rlens
	./tests/test_k3_bundle
	./tests/test_k3_safetensors_file
	./tests/test_k3_sha256
	./tests/test_k31_dsa_memory
	./tests/test_k31_dsa_reference
	./tests/test_k31_model
	./tests/test_k3_prefix_bundle
	./tests/test_k3_prefix_reuse
	./tests/test_k3_prefix_catalog
	./tests/test_k3_prefill_route_index
	./tests/test_k3_prefill_timeline
	./tests/test_k3_q8_codec
	./tests/test_k3_json
	./tests/test_k3_openai
	./tests/test_k3_server_slot
	./tests/test_glm53_fp8_dynamic
	./tests/test_glm53_process_memory
	./tests/test_glm53_static_layout
	./tests/test_ds41_architecture
	./tests/test_ds41_tokenizer
	./tests/test_ds41_server
	./tests/test_hy41_architecture
	./tests/test_hy41_tokenizer
	./tests/test_hy41_server
	./tests/test_ling33_architecture
	./tests/test_ling33_tokenizer
	./tests/test_ling33_server
	./tests/test_nc5f_spec_sample
	./tests/test_nc5f_kv_pool
	./tests/test_nc5f_scheduler
	./tests/test_nc5f_server
	./tests/test_nc5n_server

test-decode-cache-replay: tests/test_k3_expert_cache
	@test -n "$(MOONSHINE_DECODE_TRACE)" || \
		{ echo "error: set MOONSHINE_DECODE_TRACE"; exit 2; }
	@test -n "$(MOONSHINE_DECODE_CACHE_TRACE)" || \
		{ echo "error: set MOONSHINE_DECODE_CACHE_TRACE"; exit 2; }
	@test -n "$(MOONSHINE_DECODE_LEDGER_TRACE)" || \
		{ echo "error: set MOONSHINE_DECODE_LEDGER_TRACE"; exit 2; }
	@test -n "$(MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY)" || \
		{ echo "error: set MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY"; exit 2; }
	@test "$(MOONSHINE_DECODE_CACHE_FRESH_EMPTY_SOURCE)" = 0 -o \
		"$(MOONSHINE_DECODE_CACHE_FRESH_EMPTY_SOURCE)" = 1 || \
		{ echo "error: fresh-empty source flag must be 0 or 1"; exit 2; }
	@set -e; source_seen=0; provenance=; \
	if test "$(MOONSHINE_DECODE_CACHE_FRESH_EMPTY_SOURCE)" = 1; then \
		provenance=fresh-empty-source; \
	fi; \
	for capacity in $(MOONSHINE_DECODE_CACHE_CAPACITIES); do \
		if test "$$capacity" = \
			"$(MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY)"; then \
			source_seen=1; \
		fi; \
		./tests/test_k3_expert_cache \
			"$(MOONSHINE_DECODE_CACHE_TRACE)" \
			"$(MOONSHINE_DECODE_LEDGER_TRACE)" \
			"$(MOONSHINE_DECODE_TRACE)" \
			"$(MOONSHINE_DECODE_CACHE_SOURCE_CAPACITY)" "$$capacity" \
			$$provenance; \
	done; \
	test "$$source_seen" = 1 || \
		{ echo "error: capacity sweep must include source capacity"; exit 2; }

test: \
	test-glm53-phase4 \
	test-glm53-phase5a \
	test-glm53-phase5b \
	test-glm53-phase5c \
	test-glm53-phase5d-kda \
	tests/test_k3_expert_cache \
	tests/test_k31_dsa_rocm \
	tests/test_k3_prefix_reuse \
	tests/test_k3_json \
	tests/test_k3_openai \
	tests/test_k3_rocm_components \
	tests/test_k3_mxfp4_envelope \
	tests/test_k3_kda_recurrent \
	tests/test_k3_mla_decode \
	tests/test_k3_prefill_ops
	./tests/test_k3_expert_cache
	./tests/test_k31_dsa_rocm
	./tests/test_k3_prefix_reuse
	./tests/test_k3_json
	./tests/test_k3_openai
	./tests/test_k3_rocm_components
	./tests/test_k3_mxfp4_envelope
	./tests/test_k3_kda_recurrent
	./tests/test_k3_mla_decode
	./tests/test_k3_prefill_ops

test-openai-sdk:
	@$(PYTHON) -c 'import openai' 2>/dev/null || \
		{ echo "error: install tests/requirements-sdk.txt in an isolated environment"; exit 2; }
	$(PYTHON) tests/test_openai_sdk.py

check-model:
	@test -n "$(MOONSHINE_MODEL)" || \
		{ echo "error: set MOONSHINE_MODEL=/path/to/moonshotai__Kimi-K3.1-Pro"; exit 2; }
	@test -f "$(MOONSHINE_MODEL)/config.json" || \
		{ echo "error: MOONSHINE_MODEL lacks config.json"; exit 2; }
	@if test ! -f "$(MOONSHINE_MODEL)/model-00001-of-000096.safetensors" && \
		test ! -f "$(MOONSHINE_MODEL)/moonshine-bundle.json"; then \
		echo "error: MOONSHINE_MODEL is neither a 96-shard tree nor a Moonshine bundle"; \
		exit 2; \
	fi

test-model-layout: check-model \
	tests/test_k3_safetensors tests/test_k3_prefill_plan
	./tests/test_k3_safetensors "$(MOONSHINE_MODEL)"
	./tests/test_k3_prefill_plan "$(MOONSHINE_MODEL)"

test-model-components: check-model \
	tests/test_k3_q8_projection \
	tests/test_k3_kda_layer_smoke \
	tests/test_k3_mla_layer_smoke \
	tests/test_k3_embedding_output \
	tests/test_k3_residual_spine \
	tests/test_k3_dense_mlp \
	tests/test_k3_expert_smoke \
	tests/test_k3_moe_smoke
	./tests/test_k3_q8_projection "$(MOONSHINE_MODEL)"
	./tests/test_k3_kda_layer_smoke "$(MOONSHINE_MODEL)"
	./tests/test_k3_mla_layer_smoke "$(MOONSHINE_MODEL)"
	./tests/test_k3_embedding_output "$(MOONSHINE_MODEL)"
	./tests/test_k3_residual_spine "$(MOONSHINE_MODEL)"
	./tests/test_k3_dense_mlp "$(MOONSHINE_MODEL)"
	./tests/test_k3_expert_smoke "$(MOONSHINE_MODEL)"
	./tests/test_k3_moe_smoke "$(MOONSHINE_MODEL)"

test-prefix-checkpoint: check-model tests/test_k3_prefix_checkpoint
	./tests/test_k3_prefix_checkpoint "$(MOONSHINE_MODEL)"

test-engine-init: check-model tests/test_k3_engine_init
	./tests/test_k3_engine_init "$(MOONSHINE_MODEL)" "$(MOONSHINE_CONTEXT)"

test-engine-hello: check-model tests/test_k3_engine_hello
	./tests/test_k3_engine_hello \
		"$(MOONSHINE_MODEL)" q8 32 "$(MOONSHINE_CONTEXT)"

test-chat-hello: check-model tests/test_k3_chat_session
	./tests/test_k3_chat_session "$(MOONSHINE_MODEL)"

test-state-checkpoint: check-model tests/test_k3_state_checkpoint
	./tests/test_k3_state_checkpoint "$(MOONSHINE_MODEL)" "$(MOONSHINE_STATE_DIR)"

test-tokenizer: check-model tests/test_k3_tokenizer
	./tests/test_k3_tokenizer "$(MOONSHINE_MODEL)"

test-prefill-2: check-model tests/test_k3_prefill_chunk
	./tests/test_k3_prefill_chunk "$(MOONSHINE_MODEL)"

test-prefill-scale: check-model tests/test_k3_prefill_512
	./tests/test_k3_prefill_512 \
		"$(MOONSHINE_MODEL)" "$(MOONSHINE_PREFILL_TOKENS)" \
		"$(MOONSHINE_CONTEXT)"

test-prefill-kda-blas: check-model tests/test_k3_prefill_512
	./tests/test_k3_prefill_512 \
		"$(MOONSHINE_MODEL)" "$(MOONSHINE_PREFILL_TOKENS)" \
		"$(MOONSHINE_CONTEXT)" kda-blas

test-prefill-crossover: check-model tests/test_k3_prefill_crossover
	./tests/test_k3_prefill_crossover \
		"$(MOONSHINE_MODEL)" $(MOONSHINE_CROSSOVER_TOKENS)

test-prefill-gemm-shapes: tests/test_k3_prefill_gemm_shapes
	./tests/test_k3_prefill_gemm_shapes

test-long-context-retrieval: check-model tests/test_k3_long_context
	MOONSHINE_RETRIEVAL_TARGET="$(MOONSHINE_RETRIEVAL_TARGET)" \
	MOONSHINE_RETRIEVAL_BACKEND="$(MOONSHINE_RETRIEVAL_BACKEND)" \
		./tests/test_k3_long_context "$(MOONSHINE_MODEL)"

test-mla-batch-determinism: tests/test_k3_mla_batch_determinism
	./tests/test_k3_mla_batch_determinism

test-mla-batch-kernels: tests/test_k3_mla_batch_kernels
	./tests/test_k3_mla_batch_kernels

test-moe-tail-profile: tests/test_k3_moe_tail_profile
	./tests/test_k3_moe_tail_profile

test-reduction-qualification: check-model \
	tests/test_k3_rocm_components \
	tests/test_k3_mxfp4_envelope \
	tests/test_k3_expert_smoke \
	tests/test_k3_moe_smoke \
	tests/test_k3_engine_init \
	tests/test_k3_engine_hello \
	tests/test_k3_tokenizer
	./tests/test_k3_rocm_components
	./tests/test_k3_mxfp4_envelope
	./tests/test_k3_expert_smoke "$(MOONSHINE_MODEL)"
	./tests/test_k3_moe_smoke "$(MOONSHINE_MODEL)"
	./tests/test_k3_engine_init "$(MOONSHINE_MODEL)" 8192
	./tests/test_k3_tokenizer "$(MOONSHINE_MODEL)"
	./tests/test_k3_engine_hello "$(MOONSHINE_MODEL)" q8 32 8192

.PHONY: ergo test-ergo-schema test-ergo-checkpoint
ergo: tools/ergo_server tools/ergo_chat_cli tools/ergo_tp_follower \
		tools/ergo_tp_probe tools/transcode_ergo_mzg2_layer

test-ergo-schema: $(ERGO_CPU_TESTS)
	./tests/test_ergo_architecture
	./tests/test_ergo_config
	./tests/test_ergo_manifest
	./tests/test_ergo_bundle
	./tests/test_ergo_openai
	./tests/test_ergo_tokenizer
	./tests/test_ergo_ops
	./tests/test_ergo_kv
	./tests/test_ergo_attention
	./tests/test_ergo_expert_cache
	./tests/test_ergo_tp
	./tests/test_ergo_speculate
	$(PYTHON) tools/ergo_budget.py

test-ergo-checkpoint: tests/test_ergo_official
	@test -n "$(ERGO_ROOT)" || { echo "error: set ERGO_ROOT=/path/to/Amazon-FMR__Ergo-MXFP4"; exit 2; }
	./tests/test_ergo_official "$(ERGO_ROOT)"

clean:
	rm -f libmoonshine.a moonshine-chat moonshine-server \
		k3_chat_cli.o k3_server.o k3_server_slot.o k3_q8_codec.o \
		tools/transcode_mzg2_layer tools/transcode_mzg2_layer.o \
		tools/bench_k31_dsa tools/bench_k31_dsa.o \
		tools/k3_rlens_bench tools/k3_rlens_bench.o \
		tools/k3_chat_qual tools/k3_chat_qual.o \
		k3_engine_fault.o tests/test_k3_ep2_recovery tests/test_k3_ep2_recovery.o \
		tools/screen_static_q8 tools/screen_static_q8.o \
		tools/ergo_m3_parity tools/ergo_m3_parity.o \
		tools/transcode_ergo_mzg2_layer tools/transcode_ergo_mzg2_layer.o \
		tools/ergo_mzg2_contention_gate tools/ergo_mzg2_contention_gate.o \
		tools/ergo_chat_cli tools/ergo_chat_cli.o \
		tools/ergo_server tools/ergo_server.o \
		tools/ergo_tp_follower tools/ergo_tp_follower.o \
		tools/ergo_tp_probe tools/ergo_tp_probe.o \
		tests/ergo_m4_gate tests/ergo_m4_gate.o \
		tests/ergo_tp2_parity_gate tests/ergo_tp2_parity_gate.o \
		tests/test_ergo_official tests/test_ergo_rocm_ops \
		ergo_*.o $(ERGO_CPU_TESTS) \
		nc5f_*.o tools/nc5f_*.o tools/transcode_nc5f_mzg2_layer.o \
		vendor/wuffs/*.o \
		tools/nc5f_server tools/nc5f_bench tools/nc5f_node_probe \
		tools/transcode_nc5f_mzg2_layer tools/nc5f_mzg2_contention_gate \
		tests/test_nc5f_architecture tests/test_nc5f_tokenizer \
		tests/test_nc5f_spec_sample tests/test_nc5f_vision \
		tests/test_nc5f_kv_pool tests/test_nc5f_scheduler tests/test_nc5f_server tests/test_nc5n_server \
		ds41_*.o tools/ds41_*.o tools/transcode_ds41_mzg2_layer.o \
		tools/ds41_bench tools/ds41_server tools/transcode_ds41_mzg2_layer \
		tests/test_ds41_architecture tests/test_ds41_tokenizer tests/test_ds41_server tests/test_ds41_rocm_ops \
		hy41_*.o tools/hy41_*.o tools/hy41_bench tools/hy41_server tests/test_hy41_architecture tests/test_hy41_tokenizer tests/test_hy41_server tests/test_hy41_rocm_ops \
		ling33_*.o tools/ling33_*.o tools/ling33_bench tools/ling33_server tools/ling33_dspark_pack tools/ling33_fp8_to_mxfp4 tests/test_ling33_architecture tests/test_ling33_tokenizer tests/test_ling33_server tests/test_ling33_rocm_ops tests/test_ling33_dspark tests/test_ling33_worker_state \
		$(K3_OBJS) $(GLM53_OBJS) tests/*.o $(ALL_TESTS)

mimo26_tokenizer.o: mimo26_tokenizer.c mimo26_tokenizer.h k3_json.h
tests/test_mimo26_tokenizer_c.o: tests/test_mimo26_tokenizer_c.c \
	mimo26_tokenizer.h
tests/test_mimo26_tokenizer_c: tests/test_mimo26_tokenizer_c.o \
		mimo26_tokenizer.o k3_json.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(ICU_LDLIBS)

# ---- Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview) ----
NC5F_CFLAGS   := -O3 -std=gnu11 -D_GNU_SOURCE -fPIC -Wall -Wextra -I.
NC5F_HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Wall -Wextra -I. -I$(ROCM_HOME)/include

NC5F_CORE_OBJS := \
	nc5f_worker.o nc5f_kv_pool.o nc5f_scheduler.o nc5f_spec_sample.o nc5f_prefill_ops.o nc5f_batch_ops.o nc5f_rocm_ops.o \
	nc5f_fast_gemv.o nc5f_mzg2.o nc5f_architecture.o nc5f_gguf.o \
	ergo_rocm_ops.o ergo_expert_cache.o k3_io_uring.o k3_rocm_ops.o k3_sha256.o

NC5F_VISION_OBJS := \
	nc5f_vision.o vendor/wuffs/wuffs-image.o vendor/wuffs/wuffs-v0.4-impl.o

nc5f_gguf.o: nc5f_gguf.c nc5f_gguf.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
nc5f_architecture.o: nc5f_architecture.c nc5f_architecture.h nc5f_gguf.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
nc5f_spec_sample.o: nc5f_spec_sample.c nc5f_spec_sample.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
nc5f_kv_pool.o: nc5f_kv_pool.c nc5f_kv_pool.h k3_sha256.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
nc5f_scheduler.o: nc5f_scheduler.c nc5f_scheduler.h nc5f_kv_pool.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
nc5f_tokenizer.o: nc5f_tokenizer.c nc5f_tokenizer.h ergo_tokenizer.h k3_json.h
	$(CC) $(NC5F_CFLAGS) -c $< -o $@
vendor/wuffs/wuffs-v0.4-impl.o: vendor/wuffs/wuffs-v0.4-impl.c vendor/wuffs/wuffs-config.h vendor/wuffs/wuffs-v0.4.c
	$(CC) -O3 -std=gnu11 -Wno-unused-function -Ivendor/wuffs -c $< -o $@
vendor/wuffs/wuffs-image.o: vendor/wuffs/wuffs-image.c vendor/wuffs/wuffs-image.h vendor/wuffs/wuffs-config.h vendor/wuffs/wuffs-v0.4.c
	$(CC) -O3 -std=gnu11 -Wno-unused-function -Ivendor/wuffs -c $< -o $@
nc5f_vision.o: nc5f_vision.cu nc5f_vision.h nc5f_architecture.h nc5f_gguf.h vendor/wuffs/wuffs-image.h
	$(HIPCC) $(NC5F_HIPFLAGS) -Wno-unused-function -c $< -o $@
nc5f_mzg2.o: nc5f_mzg2.cu nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
nc5f_rocm_ops.o: nc5f_rocm_ops.cu nc5f_rocm_ops.h nc5f_architecture.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
nc5f_fast_gemv.o: nc5f_fast_gemv.cu nc5f_rocm_ops.h nc5f_architecture.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
nc5f_batch_ops.o: nc5f_batch_ops.cu nc5f_batch_ops.h nc5f_rocm_ops.h nc5f_architecture.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
nc5f_prefill_ops.o: nc5f_prefill_ops.cu nc5f_prefill_ops.h nc5f_architecture.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
nc5f_worker.o: nc5f_worker.cu nc5f_worker.h nc5f_phase_scratch.h nc5f_kv_pool.h nc5f_scheduler.h nc5f_spec_sample.h nc5f_prefill_ops.h nc5f_batch_ops.h nc5f_rocm_ops.h nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@

tools/nc5f_bench.o: tools/nc5f_bench.cu nc5f_worker.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
tools/nc5f_server.o: tools/nc5f_server.cu nc5f_worker.h nc5f_prefill_ops.h nc5f_kv_pool.h nc5f_scheduler.h nc5f_vision.h nc5f_tokenizer.h ergo_openai.h k3_json.h k3_sha256.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
tools/nc5f_node_probe.o: tools/nc5f_node_probe.cu nc5f_worker.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
tools/transcode_nc5f_mzg2_layer.o: tools/transcode_nc5f_mzg2_layer.cu nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
tools/nc5f_mzg2_contention_gate.o: tools/nc5f_mzg2_contention_gate.cu nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h
	$(HIPCC) $(NC5F_HIPFLAGS) -c $< -o $@
tests/test_nc5f_vision.o: tests/test_nc5f_vision.cu nc5f_vision.h
	$(HIPCC) $(NC5F_HIPFLAGS) -Wno-unused-function -c $< -o $@

tools/nc5f_bench: tools/nc5f_bench.o $(NC5F_CORE_OBJS)
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas -lpthread -lm

tools/nc5f_server: tools/nc5f_server.o $(NC5F_CORE_OBJS) $(NC5F_VISION_OBJS) \
		nc5f_tokenizer.o ergo_openai.o ergo_tokenizer.o k3_json.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas $(ICU_LDLIBS) -lpthread -lm

tools/nc5f_node_probe: tools/nc5f_node_probe.o $(NC5F_CORE_OBJS)
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas -lpthread -lm

tools/transcode_nc5f_mzg2_layer: tools/transcode_nc5f_mzg2_layer.o nc5f_mzg2.o nc5f_architecture.o nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tools/nc5f_mzg2_contention_gate: tools/nc5f_mzg2_contention_gate.o nc5f_mzg2.o nc5f_architecture.o nc5f_gguf.o k3_io_uring.o ergo_rocm_ops.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tests/test_nc5f_architecture: tests/test_nc5f_architecture.c nc5f_architecture.o nc5f_gguf.o
	$(CC) $(NC5F_CFLAGS) -o $@ $^ -lm

tests/test_nc5f_tokenizer: tests/test_nc5f_tokenizer.c nc5f_tokenizer.o ergo_tokenizer.o k3_json.o
	$(CC) $(NC5F_CFLAGS) -o $@ $^ $(ICU_LDLIBS) -lm

tests/test_nc5f_spec_sample: tests/test_nc5f_spec_sample.c nc5f_spec_sample.o
	$(CC) $(NC5F_CFLAGS) -o $@ $^ -lm

tests/test_nc5f_kv_pool: tests/test_nc5f_kv_pool.c nc5f_kv_pool.o k3_sha256.o
	$(CC) $(NC5F_CFLAGS) -o $@ $^ -lm

tests/test_nc5f_scheduler: tests/test_nc5f_scheduler.c nc5f_scheduler.o nc5f_kv_pool.o k3_sha256.o
	$(CC) $(NC5F_CFLAGS) -o $@ $^ -lm

tests/test_nc5f_server: tests/test_nc5f_server.cpp tools/nc5f_server.cu nc5f_worker.h nc5f_prefill_ops.h nc5f_phase_scratch.h nc5f_architecture.h ergo_openai.o k3_json.o k3_sha256.o nc5f_scheduler.o nc5f_kv_pool.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -pthread -I. -o $@ tests/test_nc5f_server.cpp ergo_openai.o k3_json.o k3_sha256.o nc5f_scheduler.o nc5f_kv_pool.o -lm

tests/test_nc5n_server: tests/test_nc5f_server.cpp tools/nc5f_server.cu nc5f_worker.h nc5f_prefill_ops.h nc5f_phase_scratch.h nc5f_architecture.h ergo_openai.o k3_json.o k3_sha256.o nc5f_scheduler.o nc5f_kv_pool.o
	$(CXX) -O2 -std=c++17 -DNC5F_VARIANT_NANO=1 -Wall -Wextra -pthread -I. -o $@ tests/test_nc5f_server.cpp ergo_openai.o k3_json.o k3_sha256.o nc5f_scheduler.o nc5f_kv_pool.o -lm

tests/test_nc5f_vision: tests/test_nc5f_vision.o $(NC5F_VISION_OBJS) nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas -lm

.PHONY: nc5f
nc5f: tools/nc5f_server tools/nc5f_bench tools/nc5f_node_probe \
      tools/transcode_nc5f_mzg2_layer tools/nc5f_mzg2_contention_gate \
      tests/test_nc5f_architecture tests/test_nc5f_tokenizer \
      tests/test_nc5f_spec_sample tests/test_nc5f_kv_pool tests/test_nc5f_scheduler \
      tests/test_nc5f_server tests/test_nc5f_vision

# ---- Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) ----
NC5N_DIR      := build_nc5n
NC5N_CPUFLAGS ?=
NC5N_CFLAGS   := -O3 -std=gnu11 -D_GNU_SOURCE -DNC5F_VARIANT_NANO=1 $(NC5N_CPUFLAGS) -fPIC -Wall -Wextra -I.
NC5N_HIPFLAGS := -O3 -std=c++17 -DNC5F_VARIANT_NANO=1 $(NC5N_CPUFLAGS) --offload-arch=$(ROCM_ARCH) -Wall -Wextra -I. -I$(ROCM_HOME)/include

NC5N_CORE_OBJS := \
	$(NC5N_DIR)/nc5f_worker.o $(NC5N_DIR)/nc5f_kv_pool.o $(NC5N_DIR)/nc5f_scheduler.o \
	$(NC5N_DIR)/nc5f_spec_sample.o $(NC5N_DIR)/nc5f_prefill_ops.o \
	$(NC5N_DIR)/nc5f_batch_ops.o $(NC5N_DIR)/nc5f_rocm_ops.o $(NC5N_DIR)/nc5f_fast_gemv.o \
	$(NC5N_DIR)/nc5f_mzg2.o $(NC5N_DIR)/nc5f_architecture.o $(NC5N_DIR)/nc5f_gguf.o \
	$(NC5N_DIR)/ergo_rocm_ops.o $(NC5N_DIR)/ergo_expert_cache.o $(NC5N_DIR)/k3_io_uring.o $(NC5N_DIR)/k3_rocm_ops.o $(NC5N_DIR)/k3_sha256.o

NC5N_VISION_OBJS := \
	$(NC5N_DIR)/nc5f_vision.o $(NC5N_DIR)/wuffs-image.o $(NC5N_DIR)/wuffs-v0.4-impl.o

$(NC5N_DIR):
	@mkdir -p $(NC5N_DIR)

$(NC5N_DIR)/nc5f_gguf.o: nc5f_gguf.c nc5f_gguf.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_architecture.o: nc5f_architecture.c nc5f_architecture.h nc5f_gguf.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_spec_sample.o: nc5f_spec_sample.c nc5f_spec_sample.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_kv_pool.o: nc5f_kv_pool.c nc5f_kv_pool.h k3_sha256.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_scheduler.o: nc5f_scheduler.c nc5f_scheduler.h nc5f_kv_pool.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_tokenizer.o: nc5f_tokenizer.c nc5f_tokenizer.h nc5f_architecture.h ergo_tokenizer.h k3_json.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/ergo_openai.o: ergo_openai.c ergo_openai.h k3_json.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/ergo_tokenizer.o: ergo_tokenizer.c ergo_tokenizer.h k3_json.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/k3_json.o: k3_json.c k3_json.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/k3_server_slot.o: k3_server_slot.c k3_server_slot.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/ergo_expert_cache.o: ergo_expert_cache.c ergo_expert_cache.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/k3_io_uring.o: k3_io_uring.c k3_io_uring.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/k3_sha256.o: k3_sha256.c k3_sha256.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/wuffs-v0.4-impl.o: vendor/wuffs/wuffs-v0.4-impl.c vendor/wuffs/wuffs-config.h vendor/wuffs/wuffs-v0.4.c | $(NC5N_DIR)
	$(CC) -O3 -std=gnu11 $(NC5N_CPUFLAGS) -Wno-unused-function -Ivendor/wuffs -c $< -o $@
$(NC5N_DIR)/wuffs-image.o: vendor/wuffs/wuffs-image.c vendor/wuffs/wuffs-image.h vendor/wuffs/wuffs-config.h vendor/wuffs/wuffs-v0.4.c | $(NC5N_DIR)
	$(CC) -O3 -std=gnu11 $(NC5N_CPUFLAGS) -Wno-unused-function -Ivendor/wuffs -c $< -o $@

$(NC5N_DIR)/ergo_rocm_ops.o: ergo_rocm_ops.cu ergo_rocm_ops.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -Wno-unused-function -c $< -o $@
$(NC5N_DIR)/k3_rocm_ops.o: k3_rocm_ops.cu k3_rocm_ops.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -Wno-unused-function -c $< -o $@
$(NC5N_DIR)/nc5f_vision.o: nc5f_vision.cu nc5f_vision.h nc5f_architecture.h nc5f_gguf.h vendor/wuffs/wuffs-image.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -Wno-unused-function -c $< -o $@
$(NC5N_DIR)/nc5f_mzg2.o: nc5f_mzg2.cu nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_rocm_ops.o: nc5f_rocm_ops.cu nc5f_rocm_ops.h nc5f_architecture.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_fast_gemv.o: nc5f_fast_gemv.cu nc5f_rocm_ops.h nc5f_architecture.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_batch_ops.o: nc5f_batch_ops.cu nc5f_batch_ops.h nc5f_rocm_ops.h nc5f_architecture.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_prefill_ops.o: nc5f_prefill_ops.cu nc5f_prefill_ops.h nc5f_architecture.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_worker.o: nc5f_worker.cu nc5f_worker.h nc5f_phase_scratch.h nc5f_kv_pool.h nc5f_scheduler.h nc5f_spec_sample.h nc5f_prefill_ops.h nc5f_batch_ops.h nc5f_rocm_ops.h nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_bench.o: tools/nc5f_bench.cu nc5f_worker.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/nc5f_server.o: tools/nc5f_server.cu nc5f_worker.h nc5f_prefill_ops.h nc5f_kv_pool.h nc5f_scheduler.h nc5f_vision.h nc5f_tokenizer.h ergo_openai.h k3_json.h k3_sha256.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/transcode_nc5f_mzg2_layer.o: tools/transcode_nc5f_mzg2_layer.cu nc5f_mzg2.h nc5f_architecture.h nc5f_gguf.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@
$(NC5N_DIR)/test_nc5f_architecture.o: tests/test_nc5f_architecture.c nc5f_architecture.h nc5f_gguf.h | $(NC5N_DIR)
	$(CC) $(NC5N_CFLAGS) -c $< -o $@
$(NC5N_DIR)/test_nc5f_vision.o: tests/test_nc5f_vision.cu nc5f_vision.h nc5f_architecture.h | $(NC5N_DIR)
	$(HIPCC) $(NC5N_HIPFLAGS) -c $< -o $@

tools/nc5n_bench: $(NC5N_DIR)/nc5f_bench.o $(NC5N_CORE_OBJS)
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas -lpthread -lm

tools/nc5n_server: $(NC5N_DIR)/nc5f_server.o $(NC5N_CORE_OBJS) $(NC5N_VISION_OBJS) \
		$(NC5N_DIR)/nc5f_tokenizer.o $(NC5N_DIR)/ergo_openai.o $(NC5N_DIR)/ergo_tokenizer.o \
		$(NC5N_DIR)/k3_json.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas $(ICU_LDLIBS) -lpthread -lm

tools/transcode_nc5n_mzg2_layer: $(NC5N_DIR)/transcode_nc5f_mzg2_layer.o $(NC5N_DIR)/nc5f_mzg2.o \
		$(NC5N_DIR)/nc5f_architecture.o $(NC5N_DIR)/nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tests/test_nc5n_architecture: $(NC5N_DIR)/test_nc5f_architecture.o $(NC5N_DIR)/nc5f_architecture.o $(NC5N_DIR)/nc5f_gguf.o
	$(CC) $(NC5N_CFLAGS) -o $@ $^ -lm

tests/test_nc5n_vision: $(NC5N_DIR)/test_nc5f_vision.o $(NC5N_VISION_OBJS) $(NC5N_DIR)/nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas -lpthread -lm

.PHONY: nc5n
nc5n: tools/nc5n_server tools/nc5n_bench tools/transcode_nc5n_mzg2_layer tests/test_nc5n_architecture tests/test_nc5n_server tests/test_nc5n_vision

# ---- DeepSeek-V4.1-Flash-1214 (ds41) ----
DS41_CFLAGS   := -O3 -std=gnu11 -D_GNU_SOURCE -fPIC -Wall -Wextra -I.
DS41_HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Wall -Wextra -I. -I$(ROCM_HOME)/include

ds41_architecture.o: ds41_architecture.c ds41_architecture.h nc5f_gguf.h
	$(CC) $(DS41_CFLAGS) -c $< -o $@
ds41_snapshot.o: ds41_snapshot.c ds41_snapshot.h ds41_worker.h ds41_architecture.h
	$(CC) $(DS41_CFLAGS) -c $< -o $@
ds41_tokenizer.o: ds41_tokenizer.c ds41_tokenizer.h ergo_tokenizer.h nc5f_gguf.h k3_json.h
	$(CC) $(DS41_CFLAGS) -c $< -o $@
ds41_mzg2.o: ds41_mzg2.cu ds41_mzg2.h ds41_architecture.h nc5f_gguf.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
ds41_rocm_ops.o: ds41_rocm_ops.cu ds41_rocm_ops.h ds41_architecture.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
ds41_dspark.o: ds41_dspark.cu ds41_dspark.h ds41_rocm_ops.h ds41_architecture.h nc5f_gguf.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
ds41_vision.o: ds41_vision.cu ds41_vision.h ds41_architecture.h nc5f_gguf.h vendor/wuffs/wuffs-image.h
	$(HIPCC) $(DS41_HIPFLAGS) -Wno-unused-function -c $< -o $@
ds41_worker.o: ds41_worker.cu ds41_worker.h ds41_snapshot.h ds41_rocm_ops.h ds41_mzg2.h ds41_architecture.h ergo_expert_cache.h k3_io_uring.h nc5f_gguf.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
tools/transcode_ds41_mzg2_layer.o: tools/transcode_ds41_mzg2_layer.cu ds41_mzg2.h ds41_architecture.h nc5f_gguf.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
tools/ds41_bench.o: tools/ds41_bench.cu ds41_worker.h ds41_dspark.h ds41_architecture.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
tools/ds41_server.o: tools/ds41_server.cu ds41_worker.h ds41_dspark.h ds41_vision.h ds41_tokenizer.h ergo_openai.h k3_json.h nc5f_spec_sample.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@
tests/test_ds41_rocm_ops.o: tests/test_ds41_rocm_ops.cu ds41_rocm_ops.h ds41_dspark.h ds41_architecture.h
	$(HIPCC) $(DS41_HIPFLAGS) -c $< -o $@

tools/transcode_ds41_mzg2_layer: tools/transcode_ds41_mzg2_layer.o ds41_mzg2.o ds41_architecture.o nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tools/ds41_bench: tools/ds41_bench.o ds41_worker.o ds41_snapshot.o ds41_dspark.o ds41_rocm_ops.o ds41_mzg2.o ds41_architecture.o ergo_expert_cache.o k3_io_uring.o nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tools/ds41_server: tools/ds41_server.o ds41_worker.o ds41_snapshot.o ds41_dspark.o ds41_vision.o ds41_rocm_ops.o ds41_mzg2.o \
		ds41_architecture.o ds41_tokenizer.o ergo_openai.o ergo_tokenizer.o ergo_expert_cache.o \
		k3_io_uring.o k3_json.o nc5f_gguf.o nc5f_spec_sample.o \
		vendor/wuffs/wuffs-image.o vendor/wuffs/wuffs-v0.4-impl.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lhipblas $(ICU_LDLIBS) -lpthread -lm

tests/test_ds41_architecture: tests/test_ds41_architecture.c ds41_architecture.o ds41_snapshot.o nc5f_gguf.o ds41_worker.h ds41_snapshot.h ds41_architecture.h
	$(CC) $(DS41_CFLAGS) -o $@ $(filter %.c %.o,$^) -lm

tests/test_ds41_tokenizer: tests/test_ds41_tokenizer.c ds41_tokenizer.o nc5f_gguf.o ergo_tokenizer.o k3_json.o
	$(CC) $(DS41_CFLAGS) -o $@ $^ $(ICU_LDLIBS) -lm

tests/test_ds41_server: tests/test_ds41_server.cpp tools/ds41_server.cu ds41_snapshot.o ergo_openai.o k3_json.o nc5f_spec_sample.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -pthread -I. -o $@ tests/test_ds41_server.cpp ds41_snapshot.o ergo_openai.o k3_json.o nc5f_spec_sample.o -lm

tests/test_ds41_rocm_ops: tests/test_ds41_rocm_ops.o ds41_rocm_ops.o ds41_dspark.o nc5f_gguf.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

.PHONY: ds41-prep ds41
ds41-prep: tools/transcode_ds41_mzg2_layer tests/test_ds41_architecture tests/test_ds41_tokenizer tests/test_ds41_server
ds41: ds41-prep tools/ds41_bench tools/ds41_server tests/test_ds41_rocm_ops

# ---- Tencent Hy4.1-flash (hy41) ----
HY41_CFLAGS   := -O3 -std=gnu11 -D_GNU_SOURCE -fPIC -Wall -Wextra -I.
HY41_HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Wall -Wextra -I. -I$(ROCM_HOME)/include

hy41_architecture.o: hy41_architecture.c hy41_architecture.h
	$(CC) $(HY41_CFLAGS) -c $< -o $@
hy41_tokenizer.o: hy41_tokenizer.c hy41_tokenizer.h hy41_architecture.h ergo_tokenizer.h k3_json.h
	$(CC) $(HY41_CFLAGS) -c $< -o $@
hy41_rocm_ops.o: hy41_rocm_ops.cu hy41_rocm_ops.h hy41_architecture.h
	$(HIPCC) $(HY41_HIPFLAGS) -c $< -o $@
hy41_worker.o: hy41_worker.cu hy41_worker.h hy41_rocm_ops.h hy41_architecture.h hy41_tokenizer.h ergo_expert_cache.h k3_io_uring.h k3_json.h nc5f_spec_sample.h
	$(HIPCC) $(HY41_HIPFLAGS) -c $< -o $@
hy41_vision.o: hy41_vision.cu hy41_vision.h hy41_rocm_ops.h hy41_architecture.h vendor/wuffs/wuffs-image.h
	$(HIPCC) $(HY41_HIPFLAGS) -Wno-unused-function -c $< -o $@
tools/hy41_bench.o: tools/hy41_bench.cu hy41_worker.h hy41_vision.h hy41_tokenizer.h hy41_architecture.h
	$(HIPCC) $(HY41_HIPFLAGS) -c $< -o $@
tools/hy41_server.o: tools/hy41_server.cu hy41_worker.h hy41_vision.h hy41_tokenizer.h hy41_architecture.h ergo_openai.h k3_json.h nc5f_spec_sample.h
	$(HIPCC) $(HY41_HIPFLAGS) -c $< -o $@
tests/test_hy41_rocm_ops.o: tests/test_hy41_rocm_ops.cu hy41_rocm_ops.h hy41_architecture.h
	$(HIPCC) $(HY41_HIPFLAGS) -c $< -o $@

tests/test_hy41_architecture: tests/test_hy41_architecture.c hy41_architecture.o hy41_architecture.h
	$(CC) $(HY41_CFLAGS) -o $@ $(filter %.c %.o,$^) -lm

tests/test_hy41_tokenizer: tests/test_hy41_tokenizer.c hy41_tokenizer.o hy41_architecture.o ergo_tokenizer.o k3_json.o
	$(CC) $(HY41_CFLAGS) -o $@ $^ $(ICU_LDLIBS) -lm

tests/test_hy41_server: tests/test_hy41_server.cpp tools/hy41_server.cu hy41_worker.h hy41_tokenizer.o hy41_architecture.o ergo_openai.o ergo_tokenizer.o k3_json.o nc5f_spec_sample.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -pthread -I. -o $@ tests/test_hy41_server.cpp hy41_tokenizer.o hy41_architecture.o ergo_openai.o ergo_tokenizer.o k3_json.o nc5f_spec_sample.o $(ICU_LDLIBS) -lm

tests/test_hy41_rocm_ops: tests/test_hy41_rocm_ops.o hy41_rocm_ops.o hy41_architecture.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

HY41_VISION_OBJS := hy41_vision.o vendor/wuffs/wuffs-image.o vendor/wuffs/wuffs-v0.4-impl.o

tools/hy41_bench: tools/hy41_bench.o hy41_worker.o $(HY41_VISION_OBJS) hy41_rocm_ops.o hy41_architecture.o hy41_tokenizer.o ergo_tokenizer.o ergo_expert_cache.o k3_io_uring.o k3_json.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ $(ICU_LDLIBS) -lpthread -lm

tools/hy41_server: tools/hy41_server.o hy41_worker.o $(HY41_VISION_OBJS) hy41_rocm_ops.o hy41_architecture.o hy41_tokenizer.o ergo_openai.o ergo_tokenizer.o ergo_expert_cache.o k3_io_uring.o k3_json.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ $(ICU_LDLIBS) -lpthread -lm

tools/hy41_quantize_int8: tools/hy41_quantize_int8.cpp hy41_architecture.o hy41_architecture.h k3_json.o k3_json.h
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread -I. -o $@ tools/hy41_quantize_int8.cpp hy41_architecture.o k3_json.o -lm

.PHONY: test-hy41-pack hy41-prep hy41
test-hy41-pack:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v tests/test_hy41_pack.py
hy41-prep: tests/test_hy41_architecture tests/test_hy41_tokenizer tests/test_hy41_server tools/hy41_quantize_int8 test-hy41-pack
hy41: hy41-prep tests/test_hy41_rocm_ops tools/hy41_bench tools/hy41_server

# ---- inclusionAI Ling-3.3-flash (ling33) ----
LING33_CFLAGS   := -O3 -std=gnu11 -D_GNU_SOURCE -fPIC -Wall -Wextra -I.
LING33_HIPFLAGS := -O3 -std=c++17 --offload-arch=$(ROCM_ARCH) -Wall -Wextra -I. -I$(ROCM_HOME)/include

ling33_architecture.o: ling33_architecture.c ling33_architecture.h
	$(CC) $(LING33_CFLAGS) -c $< -o $@
ling33_tokenizer.o: ling33_tokenizer.c ling33_tokenizer.h ling33_architecture.h ergo_tokenizer.h k3_json.h
	$(CC) $(LING33_CFLAGS) -c $< -o $@
ling33_rocm_ops.o: ling33_rocm_ops.cu ling33_rocm_ops.h ling33_architecture.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
ling33_dspark.o: ling33_dspark.cu ling33_dspark.h ling33_rocm_ops.h ling33_architecture.h nc5f_spec_sample.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
ling33_worker.o: ling33_worker.cu ling33_worker.h ling33_dspark.h ling33_rocm_ops.h ling33_architecture.h ergo_expert_cache.h k3_io_uring.h nc5f_spec_sample.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
tools/ling33_bench.o: tools/ling33_bench.cu ling33_worker.h ling33_tokenizer.h ling33_architecture.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
tools/ling33_server.o: tools/ling33_server.cu ling33_worker.h ling33_tokenizer.h ling33_architecture.h ergo_openai.h k3_json.h nc5f_spec_sample.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
tests/test_ling33_rocm_ops.o: tests/test_ling33_rocm_ops.cu ling33_rocm_ops.h ling33_architecture.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
tests/test_ling33_dspark.o: tests/test_ling33_dspark.cu ling33_dspark.h ling33_architecture.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@
tests/test_ling33_worker_state.o: tests/test_ling33_worker_state.cu ling33_worker.h ling33_tokenizer.h ling33_architecture.h
	$(HIPCC) $(LING33_HIPFLAGS) -c $< -o $@

tools/ling33_dspark_pack: tools/ling33_dspark_pack.cpp ling33_architecture.o k3_json.o k3_sha256.o
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread -I. -o $@ $^ -lm

tools/ling33_fp8_to_mxfp4: tools/ling33_fp8_to_mxfp4.cpp ling33_architecture.o k3_sha256.o
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread -I. -o $@ $^ -lm

tests/test_ling33_architecture: tests/test_ling33_architecture.c ling33_architecture.o ling33_architecture.h
	$(CC) $(LING33_CFLAGS) -o $@ $(filter %.c %.o,$^) -lm

tests/test_ling33_tokenizer: tests/test_ling33_tokenizer.c ling33_tokenizer.o ergo_tokenizer.o k3_json.o
	$(CC) $(LING33_CFLAGS) -o $@ $^ $(ICU_LDLIBS) -lm

tests/test_ling33_server: tests/test_ling33_server.cpp tools/ling33_server.cu ling33_tokenizer.o ling33_architecture.o ergo_openai.o ergo_tokenizer.o k3_json.o nc5f_spec_sample.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -pthread -I. -o $@ tests/test_ling33_server.cpp ling33_tokenizer.o ling33_architecture.o ergo_openai.o ergo_tokenizer.o k3_json.o nc5f_spec_sample.o $(ICU_LDLIBS) -lm

tests/test_ling33_rocm_ops: tests/test_ling33_rocm_ops.o ling33_rocm_ops.o ling33_architecture.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tests/test_ling33_dspark: tests/test_ling33_dspark.o ling33_dspark.o ling33_rocm_ops.o ling33_architecture.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ -lpthread -lm

tests/test_ling33_worker_state: tests/test_ling33_worker_state.o ling33_worker.o ling33_dspark.o ling33_rocm_ops.o ling33_architecture.o ling33_tokenizer.o ergo_tokenizer.o ergo_expert_cache.o k3_io_uring.o k3_json.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ $(ICU_LDLIBS) -lpthread -lm

tools/ling33_bench: tools/ling33_bench.o ling33_worker.o ling33_dspark.o ling33_rocm_ops.o ling33_architecture.o ling33_tokenizer.o ergo_tokenizer.o ergo_expert_cache.o k3_io_uring.o k3_json.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ $(ICU_LDLIBS) -lpthread -lm

tools/ling33_server: tools/ling33_server.o ling33_worker.o ling33_dspark.o ling33_rocm_ops.o ling33_architecture.o ling33_tokenizer.o ergo_openai.o ergo_tokenizer.o ergo_expert_cache.o k3_io_uring.o k3_json.o nc5f_spec_sample.o
	$(HIPCC) -O3 --offload-arch=$(ROCM_ARCH) -o $@ $^ $(ICU_LDLIBS) -lpthread -lm

.PHONY: test-ling33-pack ling33-prep ling33
test-ling33-pack:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest -v tests/test_ling33_pack.py
ling33-prep: tests/test_ling33_architecture tests/test_ling33_tokenizer tests/test_ling33_server tools/ling33_dspark_pack tools/ling33_fp8_to_mxfp4 test-ling33-pack
ling33: ling33-prep tests/test_ling33_rocm_ops tests/test_ling33_dspark tests/test_ling33_worker_state tools/ling33_bench tools/ling33_server
