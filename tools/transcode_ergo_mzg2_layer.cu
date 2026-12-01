#include "ergo_architecture.h"
#include "ergo_manifest.h"
#include "ergo_mzg2.h"
#include "k3_safetensors.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr uint32_t kScaleBits = 12u;
constexpr uint32_t kRansLowerBound = 1u << 16u;
constexpr uint32_t kWaveSize = 32u;
constexpr uint32_t kTileBytes = ERGO_MZG2_TILE_BYTES;

struct PlaneSpec {
    uint32_t offset;
    uint32_t bytes;
    uint32_t model;
    bool     is_packed;
};

constexpr PlaneSpec kPlanes[ERGO_MZG2_MODEL_COUNT] = {
    { 0u,
      (uint32_t)ERGO_EXPERT_UP_PACKED_BYTES,
      ERGO_MZG2_MODEL_UP_PACKED,
      true },
    { (uint32_t)ERGO_EXPERT_UP_PACKED_BYTES,
      (uint32_t)ERGO_EXPERT_UP_SCALE_BYTES,
      ERGO_MZG2_MODEL_UP_SCALE,
      false },
    { (uint32_t)(ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES),
      (uint32_t)ERGO_EXPERT_DOWN_PACKED_BYTES,
      ERGO_MZG2_MODEL_DOWN_PACKED,
      true },
    { (uint32_t)(ERGO_EXPERT_UP_PACKED_BYTES + ERGO_EXPERT_UP_SCALE_BYTES +
                 ERGO_EXPERT_DOWN_PACKED_BYTES),
      (uint32_t)ERGO_EXPERT_DOWN_SCALE_BYTES,
      ERGO_MZG2_MODEL_DOWN_SCALE,
      false },
};

struct HostModel {
    ergo_mzg2_model          disk{};
    std::array<uint16_t, 256> symbol_for_value{};
};

struct EncodedTile {
    ergo_mzg2_tile_descriptor desc{};
    std::vector<uint8_t>      payload;
};

struct EncodedExpert {
    std::vector<uint8_t> bytes;
    uint64_t             plane_payload_bytes[ERGO_MZG2_MODEL_COUNT]{};
    uint32_t             zero_tiles = 0u;
    uint32_t             raw_tiles = 0u;
    uint16_t             sym_counts[ERGO_MZG2_MODEL_COUNT]{};
    bool                 ok = false;
    std::string          error;
};

uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1u) / a * a;
}

double elapsed_sec(struct timespec a, struct timespec b)
{
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}

uint32_t word_checksum(uint32_t word, uint32_t dword_index)
{
    const uint32_t rot = dword_index & 31u;
    const uint32_t rotated = rot ? ((word << rot) | (word >> (32u - rot))) : word;
    return rotated ^ (dword_index * UINT32_C(0x9e3779b9));
}

uint32_t tile_checksum(const uint8_t *data, uint32_t bytes)
{
    uint32_t cs = 0u;
    for (uint32_t off = 0u; off < bytes; off += 4u) {
        uint32_t word;
        std::memcpy(&word, data + off, sizeof word);
        cs ^= word_checksum(word, off / 4u);
    }
    return cs;
}

bool is_all_zero(const uint8_t *data, uint32_t bytes)
{
    const uint64_t *p = reinterpret_cast<const uint64_t *>(data);
    const uint32_t n = bytes / 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (p[i] != 0u) return false;
    }
    return true;
}

bool parse_sha256_hex(const char *text, uint8_t out[32])
{
    if (!text || strlen(text) != 64u) return false;
    for (uint32_t i = 0u; i < 32u; ++i) {
        for (uint32_t n = 0u; n < 2u; ++n) {
            const char c = text[i * 2u + n];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        char buf[3] = { text[i * 2u], text[i * 2u + 1u], '\0' };
        char *end = nullptr;
        unsigned long v = strtoul(buf, &end, 16);
        if (end != buf + 2 || v > 0xffu) return false;
        out[i] = static_cast<uint8_t>(v);
    }
    return true;
}

bool build_model(const std::array<uint64_t, 256> &counts,
                 bool                             is_packed,
                 HostModel                       *out,
                 std::string                     *err)
{
    std::vector<uint8_t> values;
    values.reserve(256u);
    uint64_t total = 0u;
    for (uint32_t v = 0u; v < 256u; ++v) {
        if (counts[v] == 0u) continue;
        if (is_packed && (v > 15u || v == 8u)) {
            if (err) *err = "packed plane contains illegal nibble value (e.g. -0.0 = 0x8)";
            return false;
        }
        values.push_back(static_cast<uint8_t>(v));
        total += counts[v];
    }
    if (values.empty() || total == 0u || values.size() > ERGO_MZG2_MAX_SYMBOLS ||
        (is_packed && values.size() > 15u)) {
        if (err) *err = "invalid symbol count for rANS model";
        return false;
    }

    out->symbol_for_value.fill(0xffffu);
    std::memset(&out->disk, 0, sizeof out->disk);
    out->disk.is_packed = is_packed ? 1u : 0u;
    out->disk.symbol_count = static_cast<uint16_t>(values.size());

    std::vector<uint64_t> rem(values.size(), 0u);
    uint32_t freq_sum = 0u;
    for (size_t s = 0u; s < values.size(); ++s) {
        const uint8_t v = values[s];
        uint32_t f = static_cast<uint32_t>((counts[v] * ERGO_MZG2_MODEL_TOTAL) / total);
        if (f == 0u) f = 1u;
        out->disk.frequency[s] = static_cast<uint16_t>(f);
        rem[s] = (counts[v] * ERGO_MZG2_MODEL_TOTAL) % total;
        freq_sum += f;
        out->disk.values[s] = v;
        out->symbol_for_value[v] = static_cast<uint16_t>(s);
    }
    while (freq_sum < ERGO_MZG2_MODEL_TOTAL) {
        size_t best = 0u;
        for (size_t s = 1u; s < values.size(); ++s) {
            if (rem[s] > rem[best]) best = s;
        }
        out->disk.frequency[best]++;
        rem[best] = 0u;
        freq_sum++;
    }
    while (freq_sum > ERGO_MZG2_MODEL_TOTAL) {
        size_t best = values.size();
        for (size_t s = 0u; s < values.size(); ++s) {
            if (out->disk.frequency[s] > 1u &&
                (best == values.size() || rem[s] < rem[best])) {
                best = s;
            }
        }
        if (best == values.size()) {
            if (err) *err = "cannot normalize rANS frequencies";
            return false;
        }
        out->disk.frequency[best]--;
        freq_sum--;
    }

    uint32_t cum = 0u;
    for (size_t s = 0u; s < values.size(); ++s) {
        out->disk.cumulative[s] = static_cast<uint16_t>(cum);
        const uint32_t end = cum + out->disk.frequency[s];
        if (end > ERGO_MZG2_MODEL_TOTAL) return false;
        std::fill(out->disk.decode + cum, out->disk.decode + end,
                  static_cast<uint8_t>(s));
        cum = end;
    }
    return cum == ERGO_MZG2_MODEL_TOTAL;
}

uint8_t tile_value(const uint8_t *data, bool is_packed, uint32_t round, uint32_t lane)
{
    if (is_packed) {
        const uint32_t dword = round / 8u;
        const uint32_t nibble = round % 8u;
        const uint32_t byte_idx = (dword * kWaveSize + lane) * 4u + nibble / 2u;
        return static_cast<uint8_t>((data[byte_idx] >> ((nibble & 1u) * 4u)) & 0x0fu);
    }
    const uint32_t dword = round / 4u;
    const uint32_t byte = round % 4u;
    return data[(dword * kWaveSize + lane) * 4u + byte];
}

bool encode_tile(const uint8_t    *data,
                 uint32_t          output_offset,
                 uint32_t          model_index,
                 bool              is_packed,
                 const HostModel  &model,
                 EncodedTile      *tile)
{
    tile->desc = {};
    tile->desc.output_offset = output_offset;
    tile->desc.output_bytes = kTileBytes;
    tile->desc.kind = model_index;
    tile->desc.checksum = tile_checksum(data, kTileBytes);

    if (is_all_zero(data, kTileBytes)) {
        tile->desc.kind |= ERGO_MZG2_TILE_ZERO;
        tile->payload.clear();
        return true;
    }

    std::array<uint32_t, kWaveSize> states{};
    states.fill(kRansLowerBound);
    std::vector<uint16_t> words;
    words.reserve(kTileBytes / 2u);
    const uint32_t symbols_per_byte = is_packed ? 2u : 1u;
    const uint32_t rounds = kTileBytes * symbols_per_byte / kWaveSize;

    for (uint32_t rr = rounds; rr > 0u; --rr) {
        const uint32_t round = rr - 1u;
        for (uint32_t rl = kWaveSize; rl > 0u; --rl) {
            const uint32_t lane = rl - 1u;
            const uint8_t val = tile_value(data, is_packed, round, lane);
            const uint16_t sym = model.symbol_for_value[val];
            if (sym >= model.disk.symbol_count) return false;
            const uint32_t freq = model.disk.frequency[sym];
            const uint32_t cum = model.disk.cumulative[sym];
            uint32_t state = states[lane];
            const uint64_t maximum = static_cast<uint64_t>(freq) << 20u;
            while (state >= maximum) {
                words.push_back(static_cast<uint16_t>(state));
                state >>= 16u;
            }
            const uint64_t encoded =
                (static_cast<uint64_t>(state / freq) << kScaleBits) +
                (state % freq) + cum;
            if (encoded > UINT32_MAX) return false;
            states[lane] = static_cast<uint32_t>(encoded);
        }
    }
    std::reverse(words.begin(), words.end());
    const uint32_t encoded_bytes =
        kWaveSize * sizeof(uint32_t) +
        static_cast<uint32_t>(words.size() * sizeof(uint16_t));
    if (encoded_bytes >= kTileBytes) {
        tile->desc.kind |= ERGO_MZG2_TILE_RAW;
        tile->payload.assign(data, data + kTileBytes);
    } else {
        tile->payload.resize(encoded_bytes);
        std::memcpy(tile->payload.data(), states.data(), kWaveSize * sizeof(uint32_t));
        if (!words.empty()) {
            std::memcpy(tile->payload.data() + kWaveSize * sizeof(uint32_t),
                        words.data(), words.size() * sizeof(uint16_t));
        }
    }
    return true;
}

bool verify_block_cpu(const std::vector<uint8_t> &block,
                      const std::vector<uint8_t> &expected)
{
    if (block.size() < sizeof(ergo_mzg2_block_header)) return false;
    const auto *hdr = reinterpret_cast<const ergo_mzg2_block_header *>(block.data());
    if (std::memcmp(hdr->magic, "EM2BLOCK", 8u) != 0 ||
        hdr->tile_count != ERGO_MZG2_TILE_COUNT ||
        hdr->output_bytes != ERGO_MZG2_EXPERT_BYTES) {
        return false;
    }
    const auto *models = reinterpret_cast<const ergo_mzg2_model_entry *>(
        block.data() + hdr->model_offset);
    const auto *descs = reinterpret_cast<const ergo_mzg2_tile_descriptor *>(
        block.data() + hdr->descriptor_offset);
    std::vector<uint8_t> decoded(ERGO_MZG2_EXPERT_BYTES, 0u);

    for (uint32_t t = 0u; t < hdr->tile_count; ++t) {
        const auto &d = descs[t];
        const uint32_t mi = d.kind & ERGO_MZG2_MODEL_MASK;
        const uint32_t flags = d.kind & ~ERGO_MZG2_MODEL_MASK;
        const uint8_t *payload = block.data() + d.payload_offset;
        uint8_t *dst = decoded.data() + d.output_offset;
        if (flags & ERGO_MZG2_TILE_ZERO) {
            std::memset(dst, 0, d.output_bytes);
        } else if (flags & ERGO_MZG2_TILE_RAW) {
            std::memcpy(dst, payload, d.output_bytes);
        } else {
            const auto &m = models->model[mi];
            const bool packed = (m.is_packed != 0u);
            std::array<uint32_t, kWaveSize> states{};
            std::memcpy(states.data(), payload, kWaveSize * sizeof(uint32_t));
            const uint16_t *words = reinterpret_cast<const uint16_t *>(
                payload + kWaveSize * sizeof(uint32_t));
            const uint32_t word_count =
                (d.payload_bytes - kWaveSize * sizeof(uint32_t)) / 2u;
            uint32_t cursor = 0u;
            const uint32_t rounds = d.output_bytes * (packed ? 2u : 1u) / kWaveSize;
            for (uint32_t round = 0u; round < rounds; ++round) {
                for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
                    uint32_t st = states[lane];
                    if (st < kRansLowerBound) return false;
                    const uint32_t slot = st & (ERGO_MZG2_MODEL_TOTAL - 1u);
                    const uint32_t sym = m.decode[slot];
                    if (sym >= m.symbol_count) return false;
                    st = static_cast<uint32_t>(m.frequency[sym]) * (st >> kScaleBits) +
                         slot - static_cast<uint32_t>(m.cumulative[sym]);
                    if (st < kRansLowerBound) {
                        if (cursor >= word_count) return false;
                        st = (st << 16u) | words[cursor++];
                    }
                    states[lane] = st;
                    const uint8_t val = m.values[sym];
                    if (packed) {
                        const uint32_t dw = round / 8u;
                        const uint32_t nb = round % 8u;
                        const uint32_t bi = (dw * kWaveSize + lane) * 4u + nb / 2u;
                        dst[bi] |= static_cast<uint8_t>(val << ((nb & 1u) * 4u));
                    } else {
                        const uint32_t dw = round / 4u;
                        const uint32_t by = round % 4u;
                        dst[(dw * kWaveSize + lane) * 4u + by] = val;
                    }
                }
            }
            if (cursor != word_count) return false;
            for (uint32_t st : states) {
                if (st != kRansLowerBound) return false;
            }
        }
        if (tile_checksum(dst, d.output_bytes) != static_cast<uint32_t>(d.checksum)) {
            return false;
        }
    }
    return std::memcmp(decoded.data(), expected.data(), ERGO_MZG2_EXPERT_BYTES) == 0;
}

bool load_expert_canonical(const k3_st_model     *model,
                           uint32_t               layer,
                           uint32_t               expert,
                           std::vector<uint8_t>  *out,
                           std::string           *err)
{
    ergo_expert_spans sp;
    char ebuf[256];
    if (!ergo_resolve_expert_spans(model, layer, expert, &sp, ebuf, sizeof ebuf)) {
        if (err) *err = ebuf;
        return false;
    }
    out->resize(ERGO_MZG2_EXPERT_BYTES);
    const uint64_t offs[4] = {
        sp.up_packed_offset, sp.up_scale_offset,
        sp.down_packed_offset, sp.down_scale_offset
    };
    const uint64_t lens[4] = {
        sp.up_packed_bytes, sp.up_scale_bytes,
        sp.down_packed_bytes, sp.down_scale_bytes
    };
    const int fd = model->shards[sp.shard].fd;
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint8_t *dst = out->data() + kPlanes[p].offset;
        uint64_t rem = lens[p];
        uint64_t off = offs[p];
        while (rem > 0u) {
            ssize_t r = pread(fd, dst, static_cast<size_t>(rem), static_cast<off_t>(off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                if (err) *err = "pread failed reading raw expert";
                return false;
            }
            dst += r;
            off += static_cast<uint64_t>(r);
            rem -= static_cast<uint64_t>(r);
        }
    }
    return true;
}

void encode_one_expert(const k3_st_model *model,
                       uint32_t           layer,
                       uint32_t           expert,
                       EncodedExpert     *res)
{
    std::vector<uint8_t> raw;
    if (!load_expert_canonical(model, layer, expert, &raw, &res->error)) {
        res->ok = false;
        return;
    }

    HostModel models[ERGO_MZG2_MODEL_COUNT];
    ergo_mzg2_model_entry entry{};

    for (uint32_t p = 0u; p < ERGO_MZG2_MODEL_COUNT; ++p) {
        std::array<uint64_t, 256> counts{};
        const uint8_t *src = raw.data() + kPlanes[p].offset;
        const uint32_t len = kPlanes[p].bytes;
        if (kPlanes[p].is_packed) {
            for (uint32_t i = 0u; i < len; ++i) {
                counts[src[i] & 0x0fu]++;
                counts[src[i] >> 4u]++;
            }
        } else {
            for (uint32_t i = 0u; i < len; ++i) {
                counts[src[i]]++;
            }
        }
        if (!build_model(counts, kPlanes[p].is_packed, &models[p], &res->error)) {
            res->ok = false;
            return;
        }
        entry.model[p] = models[p].disk;
        res->sym_counts[p] = models[p].disk.symbol_count;
    }

    std::vector<EncodedTile> tiles;
    tiles.reserve(ERGO_MZG2_TILE_COUNT);
    for (uint32_t p = 0u; p < ERGO_MZG2_MODEL_COUNT; ++p) {
        for (uint32_t pos = 0u; pos < kPlanes[p].bytes; pos += kTileBytes) {
            EncodedTile tile;
            if (!encode_tile(raw.data() + kPlanes[p].offset + pos,
                             kPlanes[p].offset + pos, p, kPlanes[p].is_packed,
                             models[p], &tile)) {
                res->error = "encode_tile failed";
                res->ok = false;
                return;
            }
            if (tile.desc.kind & ERGO_MZG2_TILE_ZERO) res->zero_tiles++;
            if (tile.desc.kind & ERGO_MZG2_TILE_RAW) res->raw_tiles++;
            res->plane_payload_bytes[p] += tile.payload.size();
            tiles.push_back(std::move(tile));
        }
    }

    const uint32_t model_offset = static_cast<uint32_t>(
        align_up(sizeof(ergo_mzg2_block_header), alignof(ergo_mzg2_model_entry)));
    const uint32_t model_bytes = sizeof(ergo_mzg2_model_entry);
    const uint32_t desc_offset = static_cast<uint32_t>(
        align_up(model_offset + model_bytes, alignof(ergo_mzg2_tile_descriptor)));
    const uint32_t desc_bytes =
        static_cast<uint32_t>(tiles.size() * sizeof(ergo_mzg2_tile_descriptor));
    const uint32_t payload_offset =
        static_cast<uint32_t>(align_up(desc_offset + desc_bytes, ERGO_MZG2_ALIGNMENT));
    uint32_t cursor = payload_offset;
    for (auto &t : tiles) {
        cursor = static_cast<uint32_t>(align_up(cursor, 4u));
        t.desc.payload_offset = cursor;
        t.desc.payload_bytes = static_cast<uint32_t>(t.payload.size());
        cursor += t.desc.payload_bytes;
    }
    const uint32_t block_bytes =
        static_cast<uint32_t>(align_up(cursor, ERGO_MZG2_ALIGNMENT));
    res->bytes.assign(block_bytes, 0u);

    auto *hdr = reinterpret_cast<ergo_mzg2_block_header *>(res->bytes.data());
    std::memcpy(hdr->magic, "EM2BLOCK", 8u);
    hdr->version = ERGO_MZG2_VERSION;
    hdr->header_bytes = sizeof(*hdr);
    hdr->layer = layer;
    hdr->expert = expert;
    hdr->tile_bytes = kTileBytes;
    hdr->tile_count = static_cast<uint32_t>(tiles.size());
    hdr->output_bytes = ERGO_MZG2_EXPERT_BYTES;
    hdr->model_offset = model_offset;
    hdr->model_bytes = model_bytes;
    hdr->descriptor_offset = desc_offset;
    hdr->descriptor_bytes = desc_bytes;
    hdr->payload_offset = payload_offset;
    hdr->block_bytes = block_bytes;
    hdr->flags = 0u;

    std::memcpy(res->bytes.data() + model_offset, &entry, sizeof entry);
    auto *descs = reinterpret_cast<ergo_mzg2_tile_descriptor *>(
        res->bytes.data() + desc_offset);
    for (size_t i = 0u; i < tiles.size(); ++i) {
        descs[i] = tiles[i].desc;
        if (!tiles[i].payload.empty()) {
            std::memcpy(res->bytes.data() + tiles[i].desc.payload_offset,
                        tiles[i].payload.data(), tiles[i].payload.size());
        }
    }

    if (!verify_block_cpu(res->bytes, raw)) {
        res->error = "CPU self-verification mismatch";
        res->ok = false;
        return;
    }
    res->ok = true;
}

bool write_all(int fd, const void *buf, size_t bytes)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    while (bytes > 0u) {
        ssize_t w = write(fd, p, bytes);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        p += w;
        bytes -= static_cast<size_t>(w);
    }
    return true;
}

bool verify_file_on_gpu(const k3_st_model *model,
                        const char        *mzg2_path,
                        const char        *manifest_sha256,
                        uint32_t           layer,
                        uint32_t           expert_count,
                        std::string       *err)
{
    char ebuf[512];
    ergo_mzg2_store *store = nullptr;
    if (!ergo_mzg2_store_open_path(&store, mzg2_path, manifest_sha256, false,
                                   ebuf, sizeof ebuf)) {
        *err = ebuf;
        return false;
    }
    const uint32_t max_blk = ergo_mzg2_store_max_block_bytes(store);
    void *blk_host = nullptr, *blk_dev = nullptr;
    uint32_t *err_host = nullptr, *err_dev = nullptr;
    uint8_t *dst_dev = nullptr;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess ||
        hipHostMalloc(&blk_host, max_blk, hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(&blk_dev, blk_host, 0) != hipSuccess ||
        hipHostMalloc(&err_host, sizeof(uint32_t), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer((void **)&err_dev, err_host, 0) != hipSuccess ||
        hipMalloc(&dst_dev, ERGO_MZG2_EXPERT_BYTES) != hipSuccess) {
        *err = "GPU verify allocation failed";
        ergo_mzg2_store_destroy(store);
        return false;
    }

    std::vector<uint8_t> gpu_out(ERGO_MZG2_EXPERT_BYTES);
    std::vector<uint8_t> src_raw;
    bool ok = true;

    for (uint32_t e = 0u; e < expert_count; ++e) {
        ergo_mzg2_span sp{};
        if (!ergo_mzg2_store_span(store, layer, e, &sp)) {
            *err = "missing MZG2 span during GPU verify";
            ok = false;
            break;
        }
        /* Read O_DIRECT block directly into HIP-mapped host buffer. */
        uint64_t rem = sp.bytes;
        uint64_t off = sp.offset;
        uint8_t *p = static_cast<uint8_t *>(blk_host);
        while (rem > 0u) {
            ssize_t r = pread(sp.direct_fd, p, static_cast<size_t>(rem), static_cast<off_t>(off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                *err = "O_DIRECT pread failed during GPU verify";
                ok = false;
                break;
            }
            p += r;
            off += static_cast<uint64_t>(r);
            rem -= static_cast<uint64_t>(r);
        }
        if (!ok) break;

        if (!ergo_mzg2_store_launch(store, layer, e, blk_host, blk_dev, sp.bytes,
                                    dst_dev, err_dev, stream, ebuf, sizeof ebuf) ||
            hipStreamSynchronize(stream) != hipSuccess) {
            *err = ebuf[0] ? ebuf : "GPU decode sync failed";
            ok = false;
            break;
        }
        if (*err_host != 0u) {
            char msg[128];
            snprintf(msg, sizeof msg, "GPU decode error_flags=0x%x expert=%u", *err_host, e);
            *err = msg;
            ok = false;
            break;
        }
        if (hipMemcpy(gpu_out.data(), dst_dev, ERGO_MZG2_EXPERT_BYTES,
                      hipMemcpyDeviceToHost) != hipSuccess) {
            *err = "GPU verify D2H copy failed";
            ok = false;
            break;
        }
        if (!load_expert_canonical(model, layer, e, &src_raw, err)) {
            ok = false;
            break;
        }
        if (std::memcmp(gpu_out.data(), src_raw.data(), ERGO_MZG2_EXPERT_BYTES) != 0) {
            char msg[128];
            snprintf(msg, sizeof msg, "GPU decoded bytes != source SafeTensors at expert %u", e);
            *err = msg;
            ok = false;
            break;
        }
    }

    (void)hipFree(dst_dev);
    (void)hipHostFree(err_host);
    (void)hipHostFree(blk_host);
    (void)hipStreamDestroy(stream);
    ergo_mzg2_store_destroy(store);
    return ok;
}

}  // namespace

int main(int argc, char **argv)
{
    const char *root = nullptr;
    const char *index_path = nullptr;
    const char *out_path = nullptr;
    const char *manifest_sha256 = nullptr;
    uint32_t layer = 0u;
    uint32_t partial_shards = 0u;
    uint32_t threads = 16u;
    bool verify_gpu = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--root") == 0 && i + 1 < argc) {
            root = argv[++i];
        } else if (strcmp(argv[i], "--index") == 0 && i + 1 < argc) {
            index_path = argv[++i];
        } else if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
            layer = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--manifest-sha256") == 0 && i + 1 < argc) {
            manifest_sha256 = argv[++i];
        } else if (strcmp(argv[i], "--partial") == 0 && i + 1 < argc) {
            partial_shards = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--verify-gpu") == 0) {
            verify_gpu = true;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }
    uint8_t sha_bytes[32];
    if (!root || !out_path || !manifest_sha256 || layer == 0u ||
        layer > ERGO_MOE_LAYER_COUNT || !parse_sha256_hex(manifest_sha256, sha_bytes)) {
        fprintf(stderr,
                "usage: %s --root <dir> [--index <path>] [--partial <N>] "
                "--layer <1..63> --out <layer-NNN.mzg2> --manifest-sha256 <64hex> "
                "[--threads <T>] [--verify-gpu]\n",
                argv[0]);
        return 2;
    }
    if (threads == 0u) threads = 1u;
    if (threads > 64u) threads = 64u;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    char err[512];
    ergo_manifest manifest;
    const bool mok = index_path ? ergo_manifest_load_file(&manifest, index_path, err, sizeof err)
                                : ergo_manifest_load(&manifest, root, err, sizeof err);
    if (!mok) {
        fprintf(stderr, "manifest load failed: %s\n", err);
        return 1;
    }
    k3_st_model model;
    const uint32_t need_shards = partial_shards > 0u ? partial_shards : ERGO_SHARD_COUNT;
    const bool ook = partial_shards > 0u
                         ? ergo_manifest_open_shard_prefix(&manifest, root, need_shards,
                                                           &model, err, sizeof err)
                         : ergo_manifest_open_model(&manifest, root, &model, err, sizeof err);
    if (!ook) {
        fprintf(stderr, "open model failed: %s\n", err);
        ergo_manifest_free(&manifest);
        return 1;
    }

    const uint32_t num_experts = ERGO_ROUTED_EXPERTS_PER_LAYER;
    std::vector<EncodedExpert> results(num_experts);
    std::atomic<uint32_t> next_expert{0u};
    std::atomic<bool> any_failed{false};

    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t ti = 0u; ti < threads; ++ti) {
        workers.emplace_back([&]() {
            while (!any_failed.load(std::memory_order_relaxed)) {
                const uint32_t e = next_expert.fetch_add(1u, std::memory_order_relaxed);
                if (e >= num_experts) break;
                encode_one_expert(&model, layer, e, &results[e]);
                if (!results[e].ok) {
                    any_failed.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (auto &th : workers) th.join();

    for (uint32_t e = 0u; e < num_experts; ++e) {
        if (!results[e].ok) {
            fprintf(stderr, "layer %u expert %u encode failed: %s\n",
                    layer, e, results[e].error.c_str());
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
    }

    /* Assemble atomic output file. */
    const uint64_t index_offset = ERGO_MZG2_FILE_HEADER_BYTES;
    const uint64_t index_bytes =
        static_cast<uint64_t>(num_experts) * sizeof(ergo_mzg2_index_entry);
    const uint64_t data_offset = align_up(index_offset + index_bytes, ERGO_MZG2_ALIGNMENT);
    std::vector<ergo_mzg2_index_entry> index(num_experts);
    uint64_t cursor = data_offset;
    uint64_t max_block = 0u;
    uint64_t total_plane_bytes[ERGO_MZG2_MODEL_COUNT]{};
    uint64_t total_zero_tiles = 0u, total_raw_tiles = 0u;
    uint16_t max_syms[ERGO_MZG2_MODEL_COUNT]{};

    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t blk_bytes = static_cast<uint32_t>(results[e].bytes.size());
        index[e].layer = static_cast<uint16_t>(layer);
        index[e].expert = static_cast<uint16_t>(e);
        index[e].block_bytes = blk_bytes;
        index[e].block_offset = cursor;
        cursor += blk_bytes;
        if (blk_bytes > max_block) max_block = blk_bytes;
        total_zero_tiles += results[e].zero_tiles;
        total_raw_tiles += results[e].raw_tiles;
        for (uint32_t p = 0u; p < ERGO_MZG2_MODEL_COUNT; ++p) {
            total_plane_bytes[p] += results[e].plane_payload_bytes[p];
            if (results[e].sym_counts[p] > max_syms[p]) {
                max_syms[p] = results[e].sym_counts[p];
            }
        }
    }

    std::vector<uint8_t> header_page(ERGO_MZG2_FILE_HEADER_BYTES, 0u);
    auto *fh = reinterpret_cast<ergo_mzg2_file_header *>(header_page.data());
    std::memcpy(fh->magic, "ERMZG2\0\0", 8u);
    fh->version = ERGO_MZG2_VERSION;
    fh->header_bytes = ERGO_MZG2_FILE_HEADER_BYTES;
    fh->alignment = ERGO_MZG2_ALIGNMENT;
    fh->layer = layer;
    fh->expert_count = num_experts;
    fh->index_entry_bytes = sizeof(ergo_mzg2_index_entry);
    fh->model_entry_bytes = sizeof(ergo_mzg2_model_entry);
    fh->tile_bytes = kTileBytes;
    fh->flags = 0u;
    fh->index_offset = index_offset;
    fh->index_bytes = index_bytes;
    fh->data_offset = data_offset;
    fh->max_block_bytes = max_block;
    std::memcpy(fh->source_manifest_sha256, sha_bytes, 32u);

    std::string tmp_path = std::string(out_path) + ".tmp";
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        fprintf(stderr, "open %s failed: %s\n", tmp_path.c_str(), strerror(errno));
        k3_st_model_close(&model);
        ergo_manifest_free(&manifest);
        return 1;
    }
    bool w_ok = write_all(fd, header_page.data(), header_page.size()) &&
                write_all(fd, index.data(), index_bytes);
    const uint64_t pad_bytes = data_offset - (index_offset + index_bytes);
    if (w_ok && pad_bytes > 0u) {
        std::vector<uint8_t> zeros(pad_bytes, 0u);
        w_ok = write_all(fd, zeros.data(), zeros.size());
    }
    for (uint32_t e = 0u; w_ok && e < num_experts; ++e) {
        w_ok = write_all(fd, results[e].bytes.data(), results[e].bytes.size());
    }
    if (w_ok) w_ok = (fsync(fd) == 0);
    close(fd);
    if (!w_ok || rename(tmp_path.c_str(), out_path) != 0) {
        fprintf(stderr, "atomic write %s failed: %s\n", out_path, strerror(errno));
        (void)unlink(tmp_path.c_str());
        k3_st_model_close(&model);
        ergo_manifest_free(&manifest);
        return 1;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double enc_s = elapsed_sec(t0, t1);
    const uint64_t raw_total = static_cast<uint64_t>(num_experts) * ERGO_MZG2_EXPERT_BYTES;
    const double ratio = static_cast<double>(cursor) / static_cast<double>(raw_total);
    printf("layer-%03u transcoded in %.2fs: %.2f MiB -> %.2f MiB (%.2f%%, saved %.2f%%)\n"
           "  planes: up_pk=%.1f%%(maxSym=%u) up_sc=%.1f%%(maxSym=%u) "
           "dn_pk=%.1f%%(maxSym=%u) dn_sc=%.1f%%(maxSym=%u)\n"
           "  tiles: zero=%llu raw=%llu / %llu  max_block=%llu B\n",
           layer, enc_s,
           (double)raw_total / (1024.0 * 1024.0),
           (double)cursor / (1024.0 * 1024.0),
           ratio * 100.0, (1.0 - ratio) * 100.0,
           100.0 * (double)total_plane_bytes[0] / ((double)num_experts * ERGO_EXPERT_UP_PACKED_BYTES),
           max_syms[0],
           100.0 * (double)total_plane_bytes[1] / ((double)num_experts * ERGO_EXPERT_UP_SCALE_BYTES),
           max_syms[1],
           100.0 * (double)total_plane_bytes[2] / ((double)num_experts * ERGO_EXPERT_DOWN_PACKED_BYTES),
           max_syms[2],
           100.0 * (double)total_plane_bytes[3] / ((double)num_experts * ERGO_EXPERT_DOWN_SCALE_BYTES),
           max_syms[3],
           (unsigned long long)total_zero_tiles,
           (unsigned long long)total_raw_tiles,
           (unsigned long long)((uint64_t)num_experts * ERGO_MZG2_TILE_COUNT),
           (unsigned long long)max_block);

    if (verify_gpu) {
        struct timespec v0, v1;
        clock_gettime(CLOCK_MONOTONIC, &v0);
        std::string verr;
        if (!verify_file_on_gpu(&model, out_path, manifest_sha256, layer,
                                num_experts, &verr)) {
            fprintf(stderr, "GPU VERIFY FAILED layer %u: %s\n", layer, verr.c_str());
            k3_st_model_close(&model);
            ergo_manifest_free(&manifest);
            return 1;
        }
        clock_gettime(CLOCK_MONOTONIC, &v1);
        printf("layer-%03u GPU verify: 256/256 experts BIT-EXACT in %.2fs\n",
               layer, elapsed_sec(v0, v1));
    }

    k3_st_model_close(&model);
    ergo_manifest_free(&manifest);
    return 0;
}
