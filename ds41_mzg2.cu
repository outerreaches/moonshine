#include "ds41_mzg2.h"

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
constexpr uint32_t kMoeLayers = DS41_LAYER_COUNT;         /* 40 */
constexpr uint32_t kExperts = DS41_ROUTED_EXPERTS_PER_LAYER; /* 384 */
constexpr uint32_t kMaxFiles = kMoeLayers;

struct PlaneLayout {
    uint32_t offset;
    uint32_t bytes;
    uint32_t first_tile;
    uint32_t tile_count;
    uint32_t first_blk;
    uint32_t blk_count;
    uint8_t  is_packed;
};

constexpr uint32_t kPackedTiles = 360u; /* 5,898,240 / 16,384 */
constexpr uint32_t kScaleTiles  = 23u;  /* 22 * 16,384 + 8,192 = 368,640 */
constexpr uint32_t kPackedBlks  = 45u;  /* 360 / 8 */
constexpr uint32_t kScaleBlks   = 3u;   /* ceil(23 / 8) */

__device__ __constant__ PlaneLayout kPlaneLayouts[DS41_MZG2_MODEL_COUNT] = {
    { (uint32_t)DS41_EXPERT_GATE_PACKED_OFF, (uint32_t)DS41_EXPERT_MAT_PACKED_BYTES,   0u, kPackedTiles,   0u, kPackedBlks, 1u },
    { (uint32_t)DS41_EXPERT_GATE_SCALE_OFF,  (uint32_t)DS41_EXPERT_MAT_SCALE_BYTES,  360u, kScaleTiles,   45u, kScaleBlks,  0u },
    { (uint32_t)DS41_EXPERT_UP_PACKED_OFF,   (uint32_t)DS41_EXPERT_MAT_PACKED_BYTES, 383u, kPackedTiles,  48u, kPackedBlks, 1u },
    { (uint32_t)DS41_EXPERT_UP_SCALE_OFF,    (uint32_t)DS41_EXPERT_MAT_SCALE_BYTES,  743u, kScaleTiles,   93u, kScaleBlks,  0u },
    { (uint32_t)DS41_EXPERT_DOWN_PACKED_OFF, (uint32_t)DS41_EXPERT_MAT_PACKED_BYTES, 766u, kPackedTiles,  96u, kPackedBlks, 1u },
    { (uint32_t)DS41_EXPERT_DOWN_SCALE_OFF,  (uint32_t)DS41_EXPERT_MAT_SCALE_BYTES, 1126u, kScaleTiles,  141u, kScaleBlks,  0u },
};

static_assert((kPackedTiles + kScaleTiles) * 3u == DS41_MZG2_TILE_COUNT, "tile count mismatch");
static_assert((kPackedBlks + kScaleBlks) * 3u == DS41_MZG2_GRID_BLOCKS, "grid blocks mismatch");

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
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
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

bool quick_check_model(const ds41_mzg2_model &m, bool expect_packed)
{
    const uint32_t count = m.symbol_count;
    if (m.is_packed != (expect_packed ? 1u : 0u)) return false;
    if (count == 0u || count > DS41_MZG2_MAX_SYMBOLS) return false;
    if (expect_packed && count > 15u) return false;
    return true;
}

bool quick_check_model_entry(const ds41_mzg2_model_entry &entry)
{
    return quick_check_model(entry.model[DS41_MZG2_MODEL_GATE_PACKED], true) &&
           quick_check_model(entry.model[DS41_MZG2_MODEL_GATE_SCALE],  false) &&
           quick_check_model(entry.model[DS41_MZG2_MODEL_UP_PACKED],   true) &&
           quick_check_model(entry.model[DS41_MZG2_MODEL_UP_SCALE],    false) &&
           quick_check_model(entry.model[DS41_MZG2_MODEL_DOWN_PACKED], true) &&
           quick_check_model(entry.model[DS41_MZG2_MODEL_DOWN_SCALE],  false);
}

__device__ __forceinline__ void ds41_mzg2_decode_block_body(
    const uint8_t                   *block,
    uint32_t                         block_bytes,
    const ds41_mzg2_tile_descriptor *descriptors,
    uint32_t                         tile_count,
    const ds41_mzg2_model_entry     *entry,
    uint8_t                         *output,
    uint32_t                        *error_flags)
{
    /* Plane-aligned workgroup dispatch: 3 matrices x (45 packed + 3 scale) = 144 blocks. */
    const uint32_t mat = blockIdx.x / (kPackedBlks + kScaleBlks);
    const uint32_t rem = blockIdx.x - mat * (kPackedBlks + kScaleBlks);
    const uint32_t block_model = (mat * 2u) + ((rem >= kPackedBlks) ? 1u : 0u);
    const PlaneLayout pl = kPlaneLayouts[block_model];
    const uint32_t local_blk = blockIdx.x - pl.first_blk;
    const uint32_t first_tile = pl.first_tile + local_blk * kWavesPerBlock;
    const uint32_t plane_end = pl.first_tile + pl.tile_count;
    const uint32_t active_waves =
        (plane_end - first_tile < kWavesPerBlock) ? (plane_end - first_tile) : kWavesPerBlock;

    const bool expect_packed = (pl.is_packed != 0u);
    const ds41_mzg2_model *gm = &entry->model[block_model];

    __shared__ uint32_t fast_lut[DS41_MZG2_MODEL_TOTAL];
    __shared__ uint32_t model_bad_s;
    __shared__ uint16_t sym_count_s;
    __shared__ uint8_t  is_packed_s;
    __shared__ ds41_mzg2_tile_descriptor tile_descriptors[kWavesPerBlock];

    if (threadIdx.x == 0u) {
        const uint32_t sc = gm->symbol_count;
        const uint8_t ip = gm->is_packed;
        sym_count_s = static_cast<uint16_t>(sc);
        is_packed_s = ip;
        const bool hdr_ok =
            (ip == (expect_packed ? 1u : 0u)) &&
            sc > 0u && sc <= DS41_MZG2_MAX_SYMBOLS &&
            (!expect_packed || sc <= 15u);
        model_bad_s = hdr_ok ? 0u : 1u;
    }
    if (threadIdx.x < active_waves) {
        const uint32_t ti = first_tile + threadIdx.x;
        if (ti < tile_count) {
            tile_descriptors[threadIdx.x] = descriptors[ti];
        }
    }
    __syncthreads();

    if (model_bad_s != 0u) {
        if (threadIdx.x == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_STATE);
        return;
    }

    const uint32_t sym_count = sym_count_s;
    uint32_t local_bad = 0u;
    if (threadIdx.x < sym_count) {
        const uint32_t f = gm->frequency[threadIdx.x];
        const uint32_t c = gm->cumulative[threadIdx.x];
        const uint32_t v = gm->values[threadIdx.x];
        if (f == 0u || c + f > DS41_MZG2_MODEL_TOTAL ||
            (expect_packed && (v > 15u || v == 8u))) {
            local_bad = 1u;
        }
    }
    for (uint32_t idx = threadIdx.x; idx < DS41_MZG2_MODEL_TOTAL; idx += blockDim.x) {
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
                    fast_lut[idx] = (f << 19u) | ((idx - c) << 7u) | (v & 0xfu);
                } else {
                    fast_lut[idx] = ((f - 1u) << 20u) | ((idx - c) << 8u) | v;
                }
            }
        }
    }
    if (local_bad != 0u) atomicOr(&model_bad_s, 1u);
    __syncthreads();

    if (model_bad_s != 0u) {
        if (threadIdx.x == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_STATE);
        return;
    }

    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    const uint32_t wave = threadIdx.x / kWaveSize;
    if (wave >= active_waves) return;
    const uint32_t tile_index = first_tile + wave;
    if (tile_index >= tile_count) return;

    const uint32_t local_tile = tile_index - pl.first_tile;
    const uint32_t exp_off = pl.offset + local_tile * DS41_MZG2_TILE_BYTES;
    const uint32_t rem_bytes = pl.bytes - local_tile * DS41_MZG2_TILE_BYTES;
    const uint32_t exp_bytes = (rem_bytes < DS41_MZG2_TILE_BYTES) ? rem_bytes : DS41_MZG2_TILE_BYTES;

    const ds41_mzg2_tile_descriptor desc = tile_descriptors[wave];
    const uint32_t model = desc.kind & DS41_MZG2_MODEL_MASK;
    const uint32_t kind_flags = desc.kind & ~DS41_MZG2_MODEL_MASK;
    bool valid =
        model == block_model &&
        (kind_flags & ~(DS41_MZG2_TILE_RAW | DS41_MZG2_TILE_ZERO)) == 0u &&
        !((kind_flags & DS41_MZG2_TILE_RAW) && (kind_flags & DS41_MZG2_TILE_ZERO)) &&
        desc.reserved == 0u &&
        desc.output_bytes == exp_bytes &&
        (desc.output_bytes % (kWaveSize * 4u)) == 0u &&
        desc.output_offset == exp_off &&
        desc.output_offset <= DS41_MZG2_EXPERT_BYTES &&
        desc.output_bytes <= DS41_MZG2_EXPERT_BYTES - desc.output_offset &&
        desc.payload_offset % 4u == 0u &&
        desc.payload_offset <= block_bytes &&
        desc.payload_bytes <= block_bytes - desc.payload_offset;
    if (!valid) {
        if (lane == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_BOUNDS);
        return;
    }

    const uint8_t *payload = block + desc.payload_offset;
    uint8_t *destination = output + desc.output_offset;
    uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(destination);
    uint32_t checksum = 0u;

    if (kind_flags & DS41_MZG2_TILE_ZERO) {
        if (desc.payload_bytes != 0u) {
            if (lane == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_BOUNDS);
            return;
        }
        for (uint32_t offset = lane * 4u; offset < desc.output_bytes;
             offset += kWaveSize * 4u) {
            *reinterpret_cast<uint32_t *>(destination + offset) = 0u;
            checksum ^= word_checksum(0u, offset / 4u);
        }
    } else if (kind_flags & DS41_MZG2_TILE_RAW) {
        if (desc.payload_bytes != desc.output_bytes) {
            if (lane == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_BOUNDS);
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
            if (lane == 0u) atomicOr(error_flags, DS41_MZG2_ERROR_BOUNDS);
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
                    const uint32_t e = fast_lut[state & (DS41_MZG2_MODEL_TOTAL - 1u)];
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
                    const uint32_t e = fast_lut[state & (DS41_MZG2_MODEL_TOTAL - 1u)];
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
                         valid ? DS41_MZG2_ERROR_TERMINAL : DS41_MZG2_ERROR_STATE);
            }
            return;
        }
    }

    for (uint32_t delta = 16u; delta > 0u; delta >>= 1u) {
        checksum ^= __shfl_xor(checksum, delta, kWaveSize);
    }
    if (lane == 0u && checksum != static_cast<uint32_t>(desc.checksum)) {
        atomicOr(error_flags, DS41_MZG2_ERROR_CHECKSUM);
    }
}

__global__ void ds41_mzg2_decode_tiles_kernel(
    const uint8_t                   *block,
    uint32_t                         block_bytes,
    const ds41_mzg2_tile_descriptor *descriptors,
    uint32_t                         tile_count,
    const ds41_mzg2_model_entry     *entry,
    uint8_t                         *output,
    uint32_t                        *error_flags)
{
    ds41_mzg2_decode_block_body(block, block_bytes, descriptors, tile_count, entry, output, error_flags);
}

struct Mzg2BatchArgs {
    const uint8_t                   *block[DS41_MZG2_MAX_BATCH];
    const ds41_mzg2_tile_descriptor *descs[DS41_MZG2_MAX_BATCH];
    const ds41_mzg2_model_entry     *entry[DS41_MZG2_MAX_BATCH];
    uint8_t                         *output[DS41_MZG2_MAX_BATCH];
    uint32_t                        *err[DS41_MZG2_MAX_BATCH];
    uint32_t                         block_bytes[DS41_MZG2_MAX_BATCH];
};

__global__ void ds41_mzg2_decode_tiles_batch_kernel(Mzg2BatchArgs args)
{
    const uint32_t b = blockIdx.y;
    ds41_mzg2_decode_block_body(args.block[b], args.block_bytes[b],
                                args.descs[b], DS41_MZG2_TILE_COUNT,
                                args.entry[b], args.output[b], args.err[b]);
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
    ds41_mzg2_file_header hdr{};
    if (fd < 0 || direct_fd < 0 || fstat(fd, &st) != 0 ||
        !pread_full(fd, &hdr, sizeof hdr, 0u) ||
        memcmp(hdr.magic, "D4MZG2\0\0", 8u) != 0 ||
        hdr.version != DS41_MZG2_VERSION ||
        hdr.header_bytes != DS41_MZG2_FILE_HEADER_BYTES ||
        hdr.alignment != DS41_MZG2_ALIGNMENT ||
        hdr.layer >= kMoeLayers ||
        hdr.expert_count == 0u || hdr.expert_count > kExperts ||
        hdr.index_entry_bytes != sizeof(ds41_mzg2_index_entry) ||
        hdr.model_entry_bytes != sizeof(ds41_mzg2_model_entry) ||
        hdr.tile_bytes != DS41_MZG2_TILE_BYTES ||
        hdr.flags != 0u ||
        hdr.index_offset != DS41_MZG2_FILE_HEADER_BYTES ||
        hdr.index_bytes != static_cast<uint64_t>(hdr.expert_count) *
                               sizeof(ds41_mzg2_index_entry) ||
        hdr.data_offset < hdr.index_offset + hdr.index_bytes ||
        hdr.data_offset % DS41_MZG2_ALIGNMENT != 0u ||
        hdr.max_block_bytes == 0u ||
        hdr.max_block_bytes > UINT32_MAX ||
        hdr.max_block_bytes % DS41_MZG2_ALIGNMENT != 0u ||
        hdr.data_offset > static_cast<uint64_t>(st.st_size) ||
        memcmp(hdr.source_manifest_sha256, expected_manifest, 32u) != 0) {
        const int saved = errno;
        if (direct_fd >= 0) close(direct_fd);
        if (fd >= 0) close(fd);
        set_error(error, error_size, "invalid DS41 MZG2 sidecar %s (%s)",
                  path, saved ? strerror(saved) : "header mismatch");
        return false;
    }
    if (store->file_count >= kMaxFiles) {
        close(direct_fd);
        close(fd);
        set_error(error, error_size, "too many DS41 MZG2 sidecar files");
        return false;
    }
    auto *index = static_cast<ds41_mzg2_index_entry *>(
        malloc(static_cast<size_t>(hdr.index_bytes)));
    if (!index || !pread_full(fd, index, static_cast<size_t>(hdr.index_bytes),
                              hdr.index_offset)) {
        free(index);
        close(direct_fd);
        close(fd);
        set_error(error, error_size, "failed to read DS41 MZG2 index %s", path);
        return false;
    }
    const uint16_t file_index = store->file_count;
    const uint32_t layer = hdr.layer;
    for (uint32_t item = 0u; item < hdr.expert_count; ++item) {
        const ds41_mzg2_index_entry &e = index[item];
        if (e.layer != layer || e.expert >= kExperts ||
            e.block_bytes == 0u ||
            e.block_bytes % DS41_MZG2_ALIGNMENT != 0u ||
            e.block_bytes > hdr.max_block_bytes ||
            e.block_offset % DS41_MZG2_ALIGNMENT != 0u ||
            e.block_offset < hdr.data_offset ||
            e.block_offset > static_cast<uint64_t>(st.st_size) ||
            e.block_bytes > static_cast<uint64_t>(st.st_size) - e.block_offset) {
            free(index);
            close(direct_fd);
            close(fd);
            set_error(error, error_size, "invalid DS41 MZG2 index item %u in %s", item, path);
            return false;
        }
        MapEntry &m = store->map[static_cast<uint64_t>(layer) * kExperts + e.expert];
        if (m.present) {
            free(index);
            close(direct_fd);
            close(fd);
            set_error(error, error_size, "duplicate DS41 MZG2 layer %u expert %u",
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
    store->files[file_index].layer = layer;
    store->files[file_index].bytes = static_cast<uint64_t>(st.st_size);
    store->file_count++;
    if (hdr.max_block_bytes > store->max_block_bytes) {
        store->max_block_bytes = static_cast<uint32_t>(hdr.max_block_bytes);
    }
    return true;
}

}  // namespace

struct ds41_mzg2_store : StoreImpl {};

extern "C" bool ds41_mzg2_store_open_path(ds41_mzg2_store **out,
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
                  "DS41 MZG2 source_manifest_sha256 must be 64 lowercase hex digits");
        return false;
    }
    if (!path || path[0] != '/') {
        set_error(error, error_size, "DS41 MZG2 store path must be absolute");
        return false;
    }
    struct stat st{};
    if (stat(path, &st) != 0 || (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode))) {
        set_error(error, error_size, "invalid DS41 MZG2 path %s: %s",
                  path, strerror(errno));
        return false;
    }

    auto *store = static_cast<ds41_mzg2_store *>(calloc(1u, sizeof(ds41_mzg2_store)));
    if (!store) {
        set_error(error, error_size, "OOM allocating DS41 MZG2 store");
        return false;
    }
    for (uint32_t f = 0u; f < kMaxFiles; ++f) {
        store->files[f].fd = -1;
        store->files[f].direct_fd = -1;
        store->files[f].mirror_direct_fd = -1;
    }
    store->map = static_cast<MapEntry *>(
        calloc(static_cast<size_t>(kMoeLayers) * kExperts, sizeof *store->map));
    if (!store->map) {
        ds41_mzg2_store_destroy(store);
        set_error(error, error_size, "OOM allocating DS41 MZG2 map");
        return false;
    }

    if (S_ISREG(st.st_mode)) {
        if (require_complete) {
            ds41_mzg2_store_destroy(store);
            set_error(error, error_size, "complete DS41 MZG2 store must be a directory");
            return false;
        }
        if (!load_file(store, path, expected_manifest, error, error_size)) {
            ds41_mzg2_store_destroy(store);
            return false;
        }
    } else {
        for (uint32_t layer = 0u; layer < kMoeLayers; ++layer) {
            char sidecar[4096];
            const int len = snprintf(sidecar, sizeof sidecar, "%s/layer-%03u.mzg2", path, layer);
            if (len < 0 || static_cast<size_t>(len) >= sizeof sidecar) {
                ds41_mzg2_store_destroy(store);
                set_error(error, error_size, "DS41 MZG2 sidecar path overflow");
                return false;
            }
            struct stat fst{};
            if (stat(sidecar, &fst) != 0) {
                if (require_complete) {
                    ds41_mzg2_store_destroy(store);
                    set_error(error, error_size, "missing DS41 MZG2 sidecar %s", sidecar);
                    return false;
                }
                continue;
            }
            if (!load_file(store, sidecar, expected_manifest, error, error_size)) {
                ds41_mzg2_store_destroy(store);
                return false;
            }
        }
        if (store->present_experts == 0u) {
            ds41_mzg2_store_destroy(store);
            set_error(error, error_size, "no DS41 MZG2 sidecars found in %s", path);
            return false;
        }
        if (require_complete &&
            store->present_experts != static_cast<uint64_t>(kMoeLayers) * kExperts) {
            ds41_mzg2_store_destroy(store);
            set_error(error, error_size,
                      "DS41 MZG2 directory incomplete: %llu/%llu experts",
                      static_cast<unsigned long long>(store->present_experts),
                      static_cast<unsigned long long>(static_cast<uint64_t>(kMoeLayers) * kExperts));
            return false;
        }
    }
    *out = store;
    return true;
}

extern "C" bool ds41_mzg2_store_add_dir(ds41_mzg2_store *store,
                                        const char      *dir,
                                        const char      *source_manifest_sha256,
                                        char            *error,
                                        size_t           error_size)
{
    if (error && error_size) error[0] = '\0';
    uint8_t expected_manifest[32];
    if (!store || !dir || dir[0] != '/' ||
        !parse_manifest_sha256(source_manifest_sha256, expected_manifest)) {
        set_error(error, error_size, "invalid ds41_mzg2_store_add_dir arguments");
        return false;
    }
    for (uint32_t layer = 0u; layer < kMoeLayers; ++layer) {
        char sidecar[4096];
        snprintf(sidecar, sizeof sidecar, "%s/layer-%03u.mzg2", dir, layer);
        struct stat fst{};
        if (stat(sidecar, &fst) != 0) continue;
        if (!load_file(store, sidecar, expected_manifest, error, error_size)) {
            return false;
        }
    }
    return true;
}

extern "C" void ds41_mzg2_store_destroy(ds41_mzg2_store *store)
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

extern "C" bool ds41_mzg2_store_attach_mirror(ds41_mzg2_store *store,
                                              const char      *dir2,
                                              uint32_t         drive0_pct,
                                              char            *error,
                                              size_t           error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!store || !dir2 || dir2[0] != '/' || drive0_pct < 10u || drive0_pct > 90u) {
        set_error(error, error_size, "invalid DS41 MZG2 mirror arguments");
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
        ds41_mzg2_file_header hdr0{}, hdr1{};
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
            set_error(error, error_size, "DS41 MZG2 mirror %s missing or mismatch", path2);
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

extern "C" bool ds41_mzg2_store_has_mirror(const ds41_mzg2_store *store)
{
    return store ? store->has_mirror : false;
}

extern "C" uint32_t ds41_mzg2_store_max_block_bytes(const ds41_mzg2_store *store)
{
    return store ? store->max_block_bytes : 0u;
}

extern "C" uint64_t ds41_mzg2_store_expert_count(const ds41_mzg2_store *store)
{
    return store ? store->present_experts : 0u;
}

extern "C" bool ds41_mzg2_store_span(const ds41_mzg2_store *store,
                                     uint32_t               layer,
                                     uint32_t               expert,
                                     ds41_mzg2_span        *span)
{
    if (span) {
        memset(span, 0, sizeof *span);
        span->direct_fd = -1;
        span->mirror_fd = -1;
    }
    if (!store || !span || layer >= kMoeLayers || expert >= kExperts) return false;
    const MapEntry &m = store->map[static_cast<uint64_t>(layer) * kExperts + expert];
    if (!m.present || m.file >= store->file_count) return false;
    span->direct_fd = store->files[m.file].direct_fd;
    span->mirror_fd = store->files[m.file].mirror_direct_fd;
    span->offset = m.offset;
    span->bytes = m.bytes;
    if (span->mirror_fd >= 0 && m.bytes >= 2u * DS41_MZG2_ALIGNMENT) {
        uint32_t sp = static_cast<uint32_t>((static_cast<uint64_t>(m.bytes) * store->drive0_pct) / 100u);
        sp &= ~(DS41_MZG2_ALIGNMENT - 1u);
        if (sp < DS41_MZG2_ALIGNMENT) sp = DS41_MZG2_ALIGNMENT;
        if (sp > m.bytes - DS41_MZG2_ALIGNMENT) sp = m.bytes - DS41_MZG2_ALIGNMENT;
        span->split_bytes = sp;
    }
    return true;
}

extern "C" bool ds41_mzg2_decode_block_launch(uint32_t    layer,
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
    if (layer >= kMoeLayers || expert >= kExperts ||
        !block_host || !block_device || !destination || !error_device ||
        block_bytes < sizeof(ds41_mzg2_block_header)) {
        set_error(error, error_size, "invalid DS41 MZG2 launch arguments");
        return false;
    }
    const auto *hdr = static_cast<const ds41_mzg2_block_header *>(block_host);
    if (memcmp(hdr->magic, "D4M2BLK\0", 8u) != 0 ||
        hdr->version != DS41_MZG2_VERSION ||
        hdr->header_bytes != sizeof(*hdr) ||
        hdr->layer != layer ||
        hdr->expert != expert ||
        hdr->tile_bytes != DS41_MZG2_TILE_BYTES ||
        hdr->tile_count != DS41_MZG2_TILE_COUNT ||
        hdr->output_bytes != DS41_MZG2_EXPERT_BYTES ||
        hdr->flags != 0u ||
        hdr->block_bytes != block_bytes ||
        hdr->model_offset < hdr->header_bytes ||
        hdr->model_offset % alignof(ds41_mzg2_model_entry) != 0u ||
        hdr->model_bytes != sizeof(ds41_mzg2_model_entry) ||
        hdr->model_offset > block_bytes ||
        hdr->model_bytes > block_bytes - hdr->model_offset ||
        hdr->descriptor_offset < hdr->model_offset + hdr->model_bytes ||
        hdr->descriptor_offset % alignof(ds41_mzg2_tile_descriptor) != 0u ||
        hdr->descriptor_bytes != hdr->tile_count * sizeof(ds41_mzg2_tile_descriptor) ||
        hdr->descriptor_offset > block_bytes ||
        hdr->descriptor_bytes > block_bytes - hdr->descriptor_offset ||
        hdr->payload_offset < hdr->descriptor_offset + hdr->descriptor_bytes ||
        hdr->payload_offset % 4u != 0u ||
        hdr->payload_offset > block_bytes) {
        set_error(error, error_size,
                  "DS41 MZG2 block header mismatch layer %u expert %u",
                  layer, expert);
        return false;
    }
    const auto *host_models = reinterpret_cast<const ds41_mzg2_model_entry *>(
        static_cast<const uint8_t *>(block_host) + hdr->model_offset);
    if (!quick_check_model_entry(*host_models)) {
        set_error(error, error_size,
                  "DS41 MZG2 model header check failed layer %u expert %u",
                  layer, expert);
        return false;
    }

    hipStream_t stream = static_cast<hipStream_t>(stream_opaque);
    hipError_t status = hipMemsetAsync(error_device, 0, sizeof(*error_device), stream);
    if (status != hipSuccess) {
        set_error(error, error_size, "clear DS41 MZG2 error flag: %s",
                  hipGetErrorString(status));
        return false;
    }
    const auto *dev_bytes = static_cast<const uint8_t *>(block_device);
    const auto *dev_models = reinterpret_cast<const ds41_mzg2_model_entry *>(
        dev_bytes + hdr->model_offset);
    const auto *dev_descs = reinterpret_cast<const ds41_mzg2_tile_descriptor *>(
        dev_bytes + hdr->descriptor_offset);
    hipLaunchKernelGGL(
        ds41_mzg2_decode_tiles_kernel,
        dim3(DS41_MZG2_GRID_BLOCKS), dim3(kThreads), 0, stream,
        dev_bytes, block_bytes, dev_descs, hdr->tile_count, dev_models,
        static_cast<uint8_t *>(destination), error_device);
    status = hipGetLastError();
    if (status != hipSuccess) {
        set_error(error, error_size, "launch DS41 MZG2 decode: %s",
                  hipGetErrorString(status));
        return false;
    }
    return true;
}

extern "C" bool ds41_mzg2_store_launch(ds41_mzg2_store *store,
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
        set_error(error, error_size, "invalid DS41 MZG2 store");
        return false;
    }
    return ds41_mzg2_decode_block_launch(layer, expert, block_host, block_device,
                                         block_bytes, destination, error_device,
                                         stream_opaque, error, error_size);
}

extern "C" bool ds41_mzg2_store_launch_batch(ds41_mzg2_store            *store,
                                             const ds41_mzg2_batch_item *items,
                                             uint32_t                    count,
                                             void                       *stream_opaque,
                                             char                       *error,
                                             size_t                      error_size)
{
    if (error && error_size) error[0] = '\0';
    if (!store || !items || count == 0u || count > DS41_MZG2_MAX_BATCH) {
        set_error(error, error_size, "invalid DS41 MZG2 batch launch arguments");
        return false;
    }
    Mzg2BatchArgs args{};
    for (uint32_t i = 0u; i < count; ++i) {
        const ds41_mzg2_batch_item &it = items[i];
        if (it.layer >= kMoeLayers || it.expert >= kExperts ||
            !it.block_host || !it.block_device || !it.destination || !it.error_device ||
            it.block_bytes < sizeof(ds41_mzg2_block_header)) {
            set_error(error, error_size, "invalid DS41 MZG2 batch item %u", i);
            return false;
        }
        const auto *hdr = static_cast<const ds41_mzg2_block_header *>(it.block_host);
        if (memcmp(hdr->magic, "D4M2BLK\0", 8u) != 0 ||
            hdr->version != DS41_MZG2_VERSION ||
            hdr->header_bytes != sizeof(*hdr) ||
            hdr->layer != it.layer ||
            hdr->expert != it.expert ||
            hdr->tile_bytes != DS41_MZG2_TILE_BYTES ||
            hdr->tile_count != DS41_MZG2_TILE_COUNT ||
            hdr->output_bytes != DS41_MZG2_EXPERT_BYTES ||
            hdr->flags != 0u ||
            hdr->block_bytes != it.block_bytes ||
            hdr->model_offset < hdr->header_bytes ||
            hdr->model_offset % alignof(ds41_mzg2_model_entry) != 0u ||
            hdr->model_bytes != sizeof(ds41_mzg2_model_entry) ||
            hdr->model_offset > it.block_bytes ||
            hdr->model_bytes > it.block_bytes - hdr->model_offset ||
            hdr->descriptor_offset < hdr->model_offset + hdr->model_bytes ||
            hdr->descriptor_offset % alignof(ds41_mzg2_tile_descriptor) != 0u ||
            hdr->descriptor_bytes != hdr->tile_count * sizeof(ds41_mzg2_tile_descriptor) ||
            hdr->descriptor_offset > it.block_bytes ||
            hdr->descriptor_bytes > it.block_bytes - hdr->descriptor_offset ||
            hdr->payload_offset < hdr->descriptor_offset + hdr->descriptor_bytes ||
            hdr->payload_offset % 4u != 0u ||
            hdr->payload_offset > it.block_bytes) {
            set_error(error, error_size, "DS41 MZG2 batch header mismatch L%u E%u", it.layer, it.expert);
            return false;
        }
        const auto *host_models = reinterpret_cast<const ds41_mzg2_model_entry *>(
            static_cast<const uint8_t *>(it.block_host) + hdr->model_offset);
        if (!quick_check_model_entry(*host_models)) {
            set_error(error, error_size, "DS41 MZG2 batch model check failed L%u E%u", it.layer, it.expert);
            return false;
        }
        const auto *dev_bytes = static_cast<const uint8_t *>(it.block_device);
        args.block[i] = dev_bytes;
        args.block_bytes[i] = it.block_bytes;
        args.descs[i] = reinterpret_cast<const ds41_mzg2_tile_descriptor *>(dev_bytes + hdr->descriptor_offset);
        args.entry[i] = reinterpret_cast<const ds41_mzg2_model_entry *>(dev_bytes + hdr->model_offset);
        args.output[i] = static_cast<uint8_t *>(it.destination);
        args.err[i] = it.error_device;
    }

    hipStream_t stream = static_cast<hipStream_t>(stream_opaque);
    hipLaunchKernelGGL(ds41_mzg2_decode_tiles_batch_kernel,
                       dim3(DS41_MZG2_GRID_BLOCKS, count), dim3(kThreads), 0, stream, args);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        set_error(error, error_size, "launch DS41 MZG2 batch decode: %s", hipGetErrorString(status));
        return false;
    }
    return true;
}

static_assert(sizeof(ds41_mzg2_file_header) == 108u, "DS41 MZG2 file header ABI");
static_assert(sizeof(ds41_mzg2_index_entry) == 16u, "DS41 MZG2 index ABI");
static_assert(sizeof(ds41_mzg2_block_header) == 64u, "DS41 MZG2 block header ABI");
static_assert(sizeof(ds41_mzg2_tile_descriptor) == 32u, "DS41 MZG2 tile descriptor ABI");
static_assert(sizeof(ds41_mzg2_model) == 5384u, "DS41 MZG2 model ABI");
static_assert(sizeof(ds41_mzg2_model_entry) == 32304u, "DS41 MZG2 model entry ABI");
