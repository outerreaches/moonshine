#include "ergo_mzg2.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr uint32_t kScaleBits = 12u;
constexpr uint32_t kRansLowerBound = 1u << 16u;
constexpr uint32_t kWaveSize = 32u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kWavesPerBlock = kThreads / kWaveSize; /* 8 */
constexpr uint32_t kLayers = ERGO_MOE_LAYER_COUNT;        /* 63 (layers 1..63) */
constexpr uint32_t kExperts = ERGO_ROUTED_EXPERTS_PER_LAYER; /* 256 */
constexpr uint32_t kMaxFiles = kLayers;

constexpr uint32_t kTileEndPlane0 = ERGO_EXPERT_UP_PACKED_BYTES / ERGO_MZG2_TILE_BYTES; /* 1024 */
constexpr uint32_t kTileEndPlane1 = kTileEndPlane0 + ERGO_EXPERT_UP_SCALE_BYTES / ERGO_MZG2_TILE_BYTES; /* 1088 */
constexpr uint32_t kTileEndPlane2 = kTileEndPlane1 + ERGO_EXPERT_DOWN_PACKED_BYTES / ERGO_MZG2_TILE_BYTES; /* 2112 */
constexpr uint32_t kTileEndPlane3 = kTileEndPlane2 + ERGO_EXPERT_DOWN_SCALE_BYTES / ERGO_MZG2_TILE_BYTES; /* 2176 */

static_assert(kTileEndPlane3 == ERGO_MZG2_TILE_COUNT, "tile count mismatch");
static_assert(kTileEndPlane0 % kWavesPerBlock == 0u, "plane 0 wave alignment");
static_assert(kTileEndPlane1 % kWavesPerBlock == 0u, "plane 1 wave alignment");
static_assert(kTileEndPlane2 % kWavesPerBlock == 0u, "plane 2 wave alignment");
static_assert(kTileEndPlane3 % kWavesPerBlock == 0u, "plane 3 wave alignment");

__host__ __device__ inline uint32_t tile_expected_model(uint32_t tile_index)
{
    if (tile_index < kTileEndPlane0) return ERGO_MZG2_MODEL_UP_PACKED;
    if (tile_index < kTileEndPlane1) return ERGO_MZG2_MODEL_UP_SCALE;
    if (tile_index < kTileEndPlane2) return ERGO_MZG2_MODEL_DOWN_PACKED;
    return ERGO_MZG2_MODEL_DOWN_SCALE;
}

__host__ __device__ inline uint32_t word_checksum(uint32_t word, uint32_t dword_index)
{
    const uint32_t rotation = dword_index & 31u;
    const uint32_t rotated = rotation
        ? (word << rotation) | (word >> (32u - rotation))
        : word;
    return rotated ^ (dword_index * UINT32_C(0x9e3779b9));
}

bool parse_manifest_sha256(const char *text, uint8_t output[32])
{
    if (!text || !output || strlen(text) != 64u) return false;
    for (uint32_t index = 0u; index < 32u; ++index) {
        for (uint32_t nibble = 0u; nibble < 2u; ++nibble) {
            const char c = text[index * 2u + nibble];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
                return false;
            }
        }
        char digits[3] = { text[index * 2u], text[index * 2u + 1u], '\0' };
        char *end = nullptr;
        errno = 0;
        const unsigned long val = strtoul(digits, &end, 16);
        if (errno != 0 || end != digits + 2 || val > 0xffu) return false;
        output[index] = static_cast<uint8_t>(val);
    }
    return true;
}

struct StoreFile {
    int      fd;
    int      direct_fd;
    int      mirror_direct_fd;
    uint32_t layer;
    uint64_t bytes;
};

struct MapEntry {
    uint16_t file;
    bool     present;
    uint64_t offset;
    uint32_t bytes;
};

struct StoreImpl {
    StoreFile files[kMaxFiles];
    uint16_t  file_count;
    uint32_t  max_block_bytes;
    uint64_t  present_experts;
    uint32_t  drive0_pct;
    bool      has_mirror;
    MapEntry *map;
};

void set_error(char *error, size_t error_size, const char *format, ...)
{
    if (!error || error_size == 0u) return;
    va_list args;
    va_start(args, format);
    (void)vsnprintf(error, error_size, format, args);
    va_end(args);
}

bool pread_full(int fd, void *buffer, size_t bytes, uint64_t offset)
{
    uint8_t *cursor = static_cast<uint8_t *>(buffer);
    while (bytes != 0u) {
        const ssize_t res = pread(fd, cursor, bytes, static_cast<off_t>(offset));
        if (res < 0 && errno == EINTR) continue;
        if (res <= 0) return false;
        cursor += static_cast<size_t>(res);
        bytes -= static_cast<size_t>(res);
        offset += static_cast<uint64_t>(res);
    }
    return true;
}

bool quick_check_model(const ergo_mzg2_model &m, bool expect_packed)
{
    const uint32_t count = m.symbol_count;
    if (m.is_packed != (expect_packed ? 1u : 0u)) return false;
    if (count == 0u || count > ERGO_MZG2_MAX_SYMBOLS) return false;
    if (expect_packed && count > 15u) return false;
    return true;
}

bool quick_check_model_entry(const ergo_mzg2_model_entry &entry)
{
    return quick_check_model(entry.model[ERGO_MZG2_MODEL_UP_PACKED], true) &&
           quick_check_model(entry.model[ERGO_MZG2_MODEL_UP_SCALE], false) &&
           quick_check_model(entry.model[ERGO_MZG2_MODEL_DOWN_PACKED], true) &&
           quick_check_model(entry.model[ERGO_MZG2_MODEL_DOWN_SCALE], false);
}

__global__ void ergo_mzg2_decode_tiles_kernel(
    const uint8_t                   *block,
    uint32_t                         block_bytes,
    const ergo_mzg2_tile_descriptor *descriptors,
    uint32_t                         tile_count,
    const ergo_mzg2_model_entry     *entry,
    uint8_t                         *output,
    uint32_t                        *error_flags)
{
    /* Each workgroup covers 8 consecutive tiles belonging to a single plane/model.
     * Pack (freq-1)[31:20] | (slot-cum)[19:8] | value[7:0] into one 16 KiB LDS
     * table (fast_lut[4096]) in parallel across 256 threads so the hot rANS loop
     * executes 1 LDS load instead of 4 dependent loads + zero symbol checks. */
    const uint32_t first_tile = blockIdx.x * kWavesPerBlock;
    const uint32_t block_model = tile_expected_model(first_tile);
    const bool expect_packed = (block_model == ERGO_MZG2_MODEL_UP_PACKED ||
                                block_model == ERGO_MZG2_MODEL_DOWN_PACKED);
    const ergo_mzg2_model *gm = &entry->model[block_model];

    __shared__ uint32_t fast_lut[ERGO_MZG2_MODEL_TOTAL];
    __shared__ uint32_t model_bad_s;
    __shared__ uint16_t sym_count_s;
    __shared__ uint8_t  is_packed_s;
    __shared__ ergo_mzg2_tile_descriptor tile_descriptors[kWavesPerBlock];

    if (threadIdx.x == 0u) {
        const uint32_t sc = gm->symbol_count;
        const uint8_t ip = gm->is_packed;
        sym_count_s = static_cast<uint16_t>(sc);
        is_packed_s = ip;
        const bool hdr_ok =
            (ip == (expect_packed ? 1u : 0u)) &&
            sc > 0u && sc <= ERGO_MZG2_MAX_SYMBOLS &&
            (!expect_packed || sc <= 15u);
        model_bad_s = hdr_ok ? 0u : 1u;
    }
    if (threadIdx.x < kWavesPerBlock) {
        const uint32_t ti = first_tile + threadIdx.x;
        if (ti < tile_count) {
            tile_descriptors[threadIdx.x] = descriptors[ti];
        }
    }
    __syncthreads();

    if (model_bad_s != 0u) {
        if (threadIdx.x == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_STATE);
        return;
    }

    const uint32_t sym_count = sym_count_s;
    uint32_t local_bad = 0u;
    if (threadIdx.x < sym_count) {
        const uint32_t f = gm->frequency[threadIdx.x];
        const uint32_t c = gm->cumulative[threadIdx.x];
        const uint32_t v = gm->values[threadIdx.x];
        if (f == 0u || c + f > ERGO_MZG2_MODEL_TOTAL ||
            (expect_packed && (v > 15u || v == 8u))) {
            local_bad = 1u;
        }
    }
    for (uint32_t idx = threadIdx.x; idx < ERGO_MZG2_MODEL_TOTAL; idx += blockDim.x) {
        const uint32_t sym = gm->decode[idx];
        if (sym >= sym_count) {
            local_bad = 1u;
            fast_lut[idx] = 0u;
        } else {
            const uint32_t f = gm->frequency[sym];
            const uint32_t c = gm->cumulative[sym];
            if (f == 0u || idx < c || idx >= c + f) {
                local_bad = 1u;
                fast_lut[idx] = 0u;
            } else {
                const uint32_t v = gm->values[sym];
                if (expect_packed) {
                    /* Packed values are 4-bit (0..15): store f directly in [31:19] (13 bits),
                     * (idx-c) in [18:7] (12 bits), v in [3:0] to avoid +1 per nibble. */
                    fast_lut[idx] = (f << 19u) | ((idx - c) << 7u) | (v & 0xfu);
                } else {
                    fast_lut[idx] = ((f - 1u) << 20u) | ((idx - c) << 8u) | v;
                }
            }
        }
    }
    if (local_bad != 0u) {
        atomicOr(&model_bad_s, 1u);
    }
    __syncthreads();

    if (model_bad_s != 0u) {
        if (threadIdx.x == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_STATE);
        return;
    }

    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    const uint32_t wave = threadIdx.x / kWaveSize;
    const uint32_t tile_index = first_tile + wave;
    if (tile_index >= tile_count) return;

    const ergo_mzg2_tile_descriptor desc = tile_descriptors[wave];
    const uint32_t model = desc.kind & ERGO_MZG2_MODEL_MASK;
    const uint32_t kind_flags = desc.kind & ~ERGO_MZG2_MODEL_MASK;
    bool valid =
        model == block_model &&
        (kind_flags & ~(ERGO_MZG2_TILE_RAW | ERGO_MZG2_TILE_ZERO)) == 0u &&
        !((kind_flags & ERGO_MZG2_TILE_RAW) && (kind_flags & ERGO_MZG2_TILE_ZERO)) &&
        desc.reserved == 0u &&
        desc.output_bytes == ERGO_MZG2_TILE_BYTES &&
        desc.output_offset == tile_index * ERGO_MZG2_TILE_BYTES &&
        desc.output_offset <= ERGO_MZG2_EXPERT_BYTES &&
        desc.output_bytes <= ERGO_MZG2_EXPERT_BYTES - desc.output_offset &&
        desc.payload_offset % 4u == 0u &&
        desc.payload_offset <= block_bytes &&
        desc.payload_bytes <= block_bytes - desc.payload_offset;
    if (!valid) {
        if (lane == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_BOUNDS);
        return;
    }

    const uint8_t *payload = block + desc.payload_offset;
    uint8_t *destination = output + desc.output_offset;
    uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(destination);
    uint32_t checksum = 0u;

    if (kind_flags & ERGO_MZG2_TILE_ZERO) {
        if (desc.payload_bytes != 0u) {
            if (lane == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_BOUNDS);
            return;
        }
        for (uint32_t offset = lane * 4u; offset < desc.output_bytes;
             offset += kWaveSize * 4u) {
            *reinterpret_cast<uint32_t *>(destination + offset) = 0u;
            checksum ^= word_checksum(0u, offset / 4u);
        }
    } else if (kind_flags & ERGO_MZG2_TILE_RAW) {
        if (desc.payload_bytes != desc.output_bytes) {
            if (lane == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_BOUNDS);
            return;
        }
        for (uint32_t offset = lane * 4u; offset < desc.output_bytes;
             offset += kWaveSize * 4u) {
            const uint32_t word = *reinterpret_cast<const uint32_t *>(payload + offset);
            *reinterpret_cast<uint32_t *>(destination + offset) = word;
            checksum ^= word_checksum(word, offset / 4u);
        }
    } else {
        if (desc.payload_bytes < kWaveSize * sizeof(uint32_t) ||
            (desc.payload_bytes - kWaveSize * sizeof(uint32_t)) % 2u != 0u) {
            if (lane == 0u) atomicOr(error_flags, ERGO_MZG2_ERROR_BOUNDS);
            return;
        }
        const uint32_t *initial_states = reinterpret_cast<const uint32_t *>(payload);
        const uint16_t *words =
            reinterpret_cast<const uint16_t *>(payload + kWaveSize * sizeof(uint32_t));
        const uint32_t word_count =
            (desc.payload_bytes - kWaveSize * sizeof(uint32_t)) / 2u;
        uint32_t state = initial_states[lane];
        if (__ballot(state < kRansLowerBound)) valid = false;

        uint32_t cursor = 0u;
        const bool packed = (is_packed_s != 0u);
        const uint32_t dwords_per_lane = desc.output_bytes / (kWaveSize * 4u);

        if (valid && packed) {
            for (uint32_t w = 0u; w < dwords_per_lane; ++w) {
                uint32_t assembled = 0u;
#pragma unroll
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    const uint32_t e = fast_lut[state & (ERGO_MZG2_MODEL_TOTAL - 1u)];
                    /* freq in [1, 4096] (< 2^13) and (state >> 12) < 2^20 both fit strictly
                     * in unsigned 24-bit integers -> __umul24 is 100% exact & full-rate! */
                    state = __umul24(e >> 19u, state >> kScaleBits) +
                            ((e >> 7u) & 0xfffu);
                    const bool need = state < kRansLowerBound;
                    const uint32_t mask = static_cast<uint32_t>(__ballot(need));
                    const uint32_t needed = __popc(mask);
                    if (needed > word_count - cursor) {
                        valid = false;
                        break;
                    }
                    if (need) {
                        state = (state << 16u) |
                                words[cursor + __mbcnt_lo(mask, 0u)];
                    }
                    cursor += needed;
                    assembled |= (e & 0xfu) << (sub * 4u);
                }
                if (!valid) break;
                const uint32_t dword_idx = w * kWaveSize + lane;
                dst_u32[dword_idx] = assembled;
                checksum ^= word_checksum(assembled, dword_idx);
            }
        } else if (valid) {
            for (uint32_t w = 0u; w < dwords_per_lane; ++w) {
                uint32_t assembled = 0u;
#pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t e = fast_lut[state & (ERGO_MZG2_MODEL_TOTAL - 1u)];
                    state = __umul24((e >> 20u) + 1u, state >> kScaleBits) +
                            ((e >> 8u) & 0xfffu);
                    const bool need = state < kRansLowerBound;
                    const uint32_t mask = static_cast<uint32_t>(__ballot(need));
                    const uint32_t needed = __popc(mask);
                    if (needed > word_count - cursor) {
                        valid = false;
                        break;
                    }
                    if (need) {
                        state = (state << 16u) |
                                words[cursor + __mbcnt_lo(mask, 0u)];
                    }
                    cursor += needed;
                    assembled |= (e & 0xffu) << (sub * 8u);
                }
                if (!valid) break;
                const uint32_t dword_idx = w * kWaveSize + lane;
                dst_u32[dword_idx] = assembled;
                checksum ^= word_checksum(assembled, dword_idx);
            }
        }
        if (__ballot(!valid || cursor != word_count || state != kRansLowerBound)) {
            if (lane == 0u) {
                atomicOr(error_flags,
                         valid ? ERGO_MZG2_ERROR_TERMINAL : ERGO_MZG2_ERROR_STATE);
            }
            return;
        }
    }

    for (uint32_t delta = 16u; delta > 0u; delta >>= 1u) {
        checksum ^= __shfl_xor(checksum, delta, kWaveSize);
    }
    if (lane == 0u && checksum != static_cast<uint32_t>(desc.checksum)) {
        atomicOr(error_flags, ERGO_MZG2_ERROR_CHECKSUM);
    }
}

bool load_file(StoreImpl     *store,
               const char    *path,
               const uint8_t  expected_manifest[32],
               char          *error,
               size_t         error_size)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    int direct_fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    struct stat st{};
    ergo_mzg2_file_header hdr{};
    if (fd < 0 || direct_fd < 0 || fstat(fd, &st) != 0 ||
        !pread_full(fd, &hdr, sizeof hdr, 0u) ||
        memcmp(hdr.magic, "ERMZG2\0\0", 8u) != 0 ||
        hdr.version != ERGO_MZG2_VERSION ||
        hdr.header_bytes != ERGO_MZG2_FILE_HEADER_BYTES ||
        hdr.alignment != ERGO_MZG2_ALIGNMENT ||
        hdr.layer == 0u || hdr.layer > kLayers ||
        hdr.expert_count == 0u || hdr.expert_count > kExperts ||
        hdr.index_entry_bytes != sizeof(ergo_mzg2_index_entry) ||
        hdr.model_entry_bytes != sizeof(ergo_mzg2_model_entry) ||
        hdr.tile_bytes != ERGO_MZG2_TILE_BYTES ||
        hdr.flags != 0u ||
        hdr.index_offset != ERGO_MZG2_FILE_HEADER_BYTES ||
        hdr.index_bytes != static_cast<uint64_t>(hdr.expert_count) *
                               sizeof(ergo_mzg2_index_entry) ||
        hdr.data_offset < hdr.index_offset + hdr.index_bytes ||
        hdr.data_offset % ERGO_MZG2_ALIGNMENT != 0u ||
        hdr.max_block_bytes == 0u ||
        hdr.max_block_bytes > UINT32_MAX ||
        hdr.max_block_bytes % ERGO_MZG2_ALIGNMENT != 0u ||
        hdr.data_offset > static_cast<uint64_t>(st.st_size) ||
        memcmp(hdr.source_manifest_sha256, expected_manifest, 32u) != 0) {
        const int saved = errno;
        if (direct_fd >= 0) close(direct_fd);
        if (fd >= 0) close(fd);
        set_error(error, error_size, "invalid Ergo MZG2 sidecar %s (%s)",
                  path, saved ? strerror(saved) : "header mismatch");
        return false;
    }
    if (store->file_count >= kMaxFiles) {
        close(direct_fd);
        close(fd);
        set_error(error, error_size, "too many Ergo MZG2 sidecar files");
        return false;
    }
    auto *index = static_cast<ergo_mzg2_index_entry *>(
        malloc(static_cast<size_t>(hdr.index_bytes)));
    if (!index || !pread_full(fd, index, static_cast<size_t>(hdr.index_bytes),
                              hdr.index_offset)) {
        free(index);
        close(direct_fd);
        close(fd);
        set_error(error, error_size, "failed to read MZG2 index %s", path);
        return false;
    }
    const uint16_t file_index = store->file_count;
    for (uint32_t item = 0u; item < hdr.expert_count; ++item) {
        const ergo_mzg2_index_entry &e = index[item];
        if (e.layer != hdr.layer || e.expert >= kExperts ||
            e.block_bytes == 0u ||
            e.block_bytes % ERGO_MZG2_ALIGNMENT != 0u ||
            e.block_bytes > hdr.max_block_bytes ||
            e.block_offset % ERGO_MZG2_ALIGNMENT != 0u ||
            e.block_offset < hdr.data_offset ||
            e.block_offset > static_cast<uint64_t>(st.st_size) ||
            e.block_bytes > static_cast<uint64_t>(st.st_size) - e.block_offset) {
            free(index);
            close(direct_fd);
            close(fd);
            set_error(error, error_size, "invalid MZG2 index item %u in %s", item, path);
            return false;
        }
        MapEntry &m = store->map[static_cast<uint64_t>(e.layer - 1u) * kExperts + e.expert];
        if (m.present) {
            free(index);
            close(direct_fd);
            close(fd);
            set_error(error, error_size, "duplicate MZG2 layer %u expert %u",
                      e.layer, e.expert);
            return false;
        }
        m.file = file_index;
        m.present = true;
        m.offset = e.block_offset;
        m.bytes = e.block_bytes;
        store->present_experts++;
    }
    free(index);
    store->files[file_index].fd = fd;
    store->files[file_index].direct_fd = direct_fd;
    store->files[file_index].mirror_direct_fd = -1;
    store->files[file_index].layer = hdr.layer;
    store->files[file_index].bytes = static_cast<uint64_t>(st.st_size);
    store->file_count++;
    if (hdr.max_block_bytes > store->max_block_bytes) {
        store->max_block_bytes = static_cast<uint32_t>(hdr.max_block_bytes);
    }
    return true;
}

}  // namespace

struct ergo_mzg2_store : StoreImpl {};

extern "C" bool ergo_mzg2_store_open_path(ergo_mzg2_store **out,
                                          const char       *path,
                                          const char       *source_manifest_sha256,
                                          bool              require_complete,
                                          char             *error,
                                          size_t            error_size)
{
    if (out) *out = nullptr;
    if (error && error_size) error[0] = '\0';
    uint8_t expected_manifest[32];
    if (!out || !parse_manifest_sha256(source_manifest_sha256, expected_manifest)) {
        set_error(error, error_size,
                  "Ergo MZG2 source_manifest_sha256 must be 64 lowercase hex digits");
        return false;
    }
    if (!path || path[0] != '/') {
        set_error(error, error_size, "Ergo MZG2 store path must be absolute");
        return false;
    }
    struct stat st{};
    if (stat(path, &st) != 0 || (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode))) {
        set_error(error, error_size, "invalid Ergo MZG2 path %s: %s",
                  path, strerror(errno));
        return false;
    }

    auto *store = static_cast<ergo_mzg2_store *>(calloc(1u, sizeof(ergo_mzg2_store)));
    if (!store) {
        set_error(error, error_size, "OOM allocating Ergo MZG2 store");
        return false;
    }
    for (uint32_t f = 0u; f < kMaxFiles; ++f) {
        store->files[f].fd = -1;
        store->files[f].direct_fd = -1;
    }
    store->map = static_cast<MapEntry *>(
        calloc(static_cast<size_t>(kLayers) * kExperts, sizeof *store->map));
    if (!store->map) {
        ergo_mzg2_store_destroy(store);
        set_error(error, error_size, "OOM allocating Ergo MZG2 map");
        return false;
    }

    if (S_ISREG(st.st_mode)) {
        if (require_complete) {
            ergo_mzg2_store_destroy(store);
            set_error(error, error_size, "complete Ergo MZG2 store must be a directory");
            return false;
        }
        if (!load_file(store, path, expected_manifest, error, error_size)) {
            ergo_mzg2_store_destroy(store);
            return false;
        }
    } else {
        for (uint32_t layer = 1u; layer <= kLayers; ++layer) {
            char sidecar[4096];
            const int len = snprintf(sidecar, sizeof sidecar, "%s/layer-%03u.mzg2",
                                     path, layer);
            if (len < 0 || static_cast<size_t>(len) >= sizeof sidecar) {
                ergo_mzg2_store_destroy(store);
                set_error(error, error_size, "MZG2 sidecar path overflow");
                return false;
            }
            struct stat fst{};
            if (stat(sidecar, &fst) != 0) {
                if (require_complete) {
                    ergo_mzg2_store_destroy(store);
                    set_error(error, error_size, "missing MZG2 sidecar %s", sidecar);
                    return false;
                }
                continue;
            }
            if (!load_file(store, sidecar, expected_manifest, error, error_size)) {
                ergo_mzg2_store_destroy(store);
                return false;
            }
        }
        if (store->present_experts == 0u) {
            ergo_mzg2_store_destroy(store);
            set_error(error, error_size, "no Ergo MZG2 sidecars found in %s", path);
            return false;
        }
        if (require_complete &&
            store->present_experts != static_cast<uint64_t>(kLayers) * kExperts) {
            ergo_mzg2_store_destroy(store);
            set_error(error, error_size,
                      "Ergo MZG2 directory incomplete: %llu/%llu experts",
                      static_cast<unsigned long long>(store->present_experts),
                      static_cast<unsigned long long>(static_cast<uint64_t>(kLayers) * kExperts));
            return false;
        }
    }
    *out = store;
    return true;
}

extern "C" void ergo_mzg2_store_destroy(ergo_mzg2_store *store)
{
    if (!store) return;
    for (uint16_t f = 0u; f < store->file_count; ++f) {
        if (store->files[f].mirror_direct_fd >= 0) close(store->files[f].mirror_direct_fd);
        if (store->files[f].direct_fd >= 0) close(store->files[f].direct_fd);
        if (store->files[f].fd >= 0) close(store->files[f].fd);
    }
    free(store->map);
    free(store);
}

extern "C" bool ergo_mzg2_store_attach_mirror(ergo_mzg2_store *store,
                                              const char      *dir2,
                                              uint32_t         drive0_pct,
                                              char            *error,
                                              size_t           error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!store || !dir2 || dir2[0] != '/' || drive0_pct < 10u || drive0_pct > 90u) {
        set_error(error, error_size, "invalid Ergo MZG2 mirror arguments");
        return false;
    }
    int opened[kMaxFiles];
    for (uint16_t f = 0u; f < kMaxFiles; ++f) opened[f] = -1;

    for (uint16_t f = 0u; f < store->file_count; ++f) {
        char path2[4200];
        snprintf(path2, sizeof(path2), "%s/layer-%03u.mzg2", dir2, store->files[f].layer);
        int mfd = open(path2, O_RDONLY | O_CLOEXEC);
        int dfd = open(path2, O_RDONLY | O_CLOEXEC | O_DIRECT);
        struct stat st{};
        ergo_mzg2_file_header hdr0{}, hdr1{};
        if (mfd < 0 || dfd < 0 || fstat(mfd, &st) != 0 ||
            static_cast<uint64_t>(st.st_size) != store->files[f].bytes ||
            !pread_full(store->files[f].fd, &hdr0, sizeof(hdr0), 0u) ||
            !pread_full(mfd, &hdr1, sizeof(hdr1), 0u) ||
            memcmp(&hdr0, &hdr1, sizeof(hdr0)) != 0) {
            if (dfd >= 0) close(dfd);
            if (mfd >= 0) close(mfd);
            for (uint16_t j = 0u; j < f; ++j) {
                if (opened[j] >= 0) close(opened[j]);
            }
            set_error(error, error_size, "MZG2 mirror %s missing or header/size mismatch", path2);
            return false;
        }
        close(mfd);
        opened[f] = dfd;
    }
    for (uint16_t f = 0u; f < store->file_count; ++f) {
        if (store->files[f].mirror_direct_fd >= 0) close(store->files[f].mirror_direct_fd);
        store->files[f].mirror_direct_fd = opened[f];
    }
    store->drive0_pct = drive0_pct;
    store->has_mirror = true;
    return true;
}

extern "C" bool ergo_mzg2_store_has_mirror(const ergo_mzg2_store *store)
{
    return store ? store->has_mirror : false;
}

extern "C" uint32_t ergo_mzg2_store_max_block_bytes(const ergo_mzg2_store *store)
{
    return store ? store->max_block_bytes : 0u;
}

extern "C" uint64_t ergo_mzg2_store_expert_count(const ergo_mzg2_store *store)
{
    return store ? store->present_experts : 0u;
}

extern "C" bool ergo_mzg2_store_span(const ergo_mzg2_store *store,
                                     uint32_t               layer,
                                     uint32_t               expert,
                                     ergo_mzg2_span        *span)
{
    if (span) {
        memset(span, 0, sizeof *span);
        span->direct_fd = -1;
        span->mirror_fd = -1;
    }
    if (!store || !span || layer == 0u || layer > kLayers || expert >= kExperts) {
        return false;
    }
    const MapEntry &m = store->map[static_cast<uint64_t>(layer - 1u) * kExperts + expert];
    if (!m.present || m.file >= store->file_count) return false;
    span->direct_fd = store->files[m.file].direct_fd;
    span->mirror_fd = store->files[m.file].mirror_direct_fd;
    span->offset = m.offset;
    span->bytes = m.bytes;
    if (span->mirror_fd >= 0 && m.bytes >= 2u * ERGO_MZG2_ALIGNMENT) {
        uint32_t sp = static_cast<uint32_t>((static_cast<uint64_t>(m.bytes) * store->drive0_pct) / 100u);
        sp &= ~(ERGO_MZG2_ALIGNMENT - 1u);
        if (sp < ERGO_MZG2_ALIGNMENT) sp = ERGO_MZG2_ALIGNMENT;
        if (sp > m.bytes - ERGO_MZG2_ALIGNMENT) sp = m.bytes - ERGO_MZG2_ALIGNMENT;
        span->split_bytes = sp;
    }
    return true;
}

extern "C" bool ergo_mzg2_decode_block_launch(uint32_t    layer,
                                              uint32_t    expert,
                                              const void *block_host,
                                              const void *block_device,
                                              uint32_t    block_bytes,
                                              void       *destination,
                                              uint32_t   *error_device,
                                              void       *stream_opaque,
                                              char       *error,
                                              size_t      error_size)
{
    if (error && error_size) error[0] = '\0';
    if (layer == 0u || layer > kLayers || expert >= kExperts ||
        !block_host || !block_device || !destination || !error_device ||
        block_bytes < sizeof(ergo_mzg2_block_header)) {
        set_error(error, error_size, "invalid Ergo MZG2 launch arguments");
        return false;
    }
    const auto *hdr = static_cast<const ergo_mzg2_block_header *>(block_host);
    if (memcmp(hdr->magic, "EM2BLOCK", 8u) != 0 ||
        hdr->version != ERGO_MZG2_VERSION ||
        hdr->header_bytes != sizeof(*hdr) ||
        hdr->layer != layer ||
        hdr->expert != expert ||
        hdr->tile_bytes != ERGO_MZG2_TILE_BYTES ||
        hdr->tile_count != ERGO_MZG2_TILE_COUNT ||
        hdr->output_bytes != ERGO_MZG2_EXPERT_BYTES ||
        hdr->flags != 0u ||
        hdr->block_bytes != block_bytes ||
        hdr->model_offset < hdr->header_bytes ||
        hdr->model_offset % alignof(ergo_mzg2_model_entry) != 0u ||
        hdr->model_bytes != sizeof(ergo_mzg2_model_entry) ||
        hdr->model_offset > block_bytes ||
        hdr->model_bytes > block_bytes - hdr->model_offset ||
        hdr->descriptor_offset < hdr->model_offset + hdr->model_bytes ||
        hdr->descriptor_offset % alignof(ergo_mzg2_tile_descriptor) != 0u ||
        hdr->descriptor_bytes != hdr->tile_count * sizeof(ergo_mzg2_tile_descriptor) ||
        hdr->descriptor_offset > block_bytes ||
        hdr->descriptor_bytes > block_bytes - hdr->descriptor_offset ||
        hdr->payload_offset < hdr->descriptor_offset + hdr->descriptor_bytes ||
        hdr->payload_offset % 4u != 0u ||
        hdr->payload_offset > block_bytes) {
        set_error(error, error_size,
                  "Ergo MZG2 block header mismatch layer %u expert %u",
                  layer, expert);
        return false;
    }
    const auto *host_models = reinterpret_cast<const ergo_mzg2_model_entry *>(
        static_cast<const uint8_t *>(block_host) + hdr->model_offset);
    if (!quick_check_model_entry(*host_models)) {
        set_error(error, error_size,
                  "Ergo MZG2 model header check failed layer %u expert %u",
                  layer, expert);
        return false;
    }

    hipStream_t stream = static_cast<hipStream_t>(stream_opaque);
    hipError_t status = hipMemsetAsync(error_device, 0, sizeof(*error_device), stream);
    if (status != hipSuccess) {
        set_error(error, error_size, "clear MZG2 error flag: %s",
                  hipGetErrorString(status));
        return false;
    }
    const auto *dev_bytes = static_cast<const uint8_t *>(block_device);
    const auto *dev_models = reinterpret_cast<const ergo_mzg2_model_entry *>(
        dev_bytes + hdr->model_offset);
    const auto *dev_descs = reinterpret_cast<const ergo_mzg2_tile_descriptor *>(
        dev_bytes + hdr->descriptor_offset);
    const uint32_t blocks = (hdr->tile_count + kWavesPerBlock - 1u) / kWavesPerBlock;
    hipLaunchKernelGGL(
        ergo_mzg2_decode_tiles_kernel,
        dim3(blocks), dim3(kThreads), 0, stream,
        dev_bytes, block_bytes, dev_descs, hdr->tile_count, dev_models,
        static_cast<uint8_t *>(destination), error_device);
    status = hipGetLastError();
    if (status != hipSuccess) {
        set_error(error, error_size, "launch Ergo MZG2 decode: %s",
                  hipGetErrorString(status));
        return false;
    }
    return true;
}

extern "C" bool ergo_mzg2_store_launch(ergo_mzg2_store *store,
                                       uint32_t         layer,
                                       uint32_t         expert,
                                       const void      *block_host,
                                       const void      *block_device,
                                       uint32_t         block_bytes,
                                       void            *destination,
                                       uint32_t        *error_device,
                                       void            *stream_opaque,
                                       char            *error,
                                       size_t           error_size)
{
    if (!store) {
        set_error(error, error_size, "invalid Ergo MZG2 store");
        return false;
    }
    return ergo_mzg2_decode_block_launch(layer, expert, block_host, block_device,
                                         block_bytes, destination, error_device,
                                         stream_opaque, error, error_size);
}

static_assert(sizeof(ergo_mzg2_file_header) == 108u, "Ergo MZG2 file header ABI");
static_assert(sizeof(ergo_mzg2_index_entry) == 16u, "Ergo MZG2 index ABI");
static_assert(sizeof(ergo_mzg2_block_header) == 64u, "Ergo MZG2 block header ABI");
static_assert(sizeof(ergo_mzg2_tile_descriptor) == 32u, "Ergo MZG2 tile descriptor ABI");
static_assert(sizeof(ergo_mzg2_model) == 5384u, "Ergo MZG2 model ABI");
static_assert(sizeof(ergo_mzg2_model_entry) == 21536u, "Ergo MZG2 model entry ABI");
