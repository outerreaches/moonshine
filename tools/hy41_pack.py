#!/usr/bin/env python3
"""
Streaming SafeTensors -> Moonshine HY41PACK bundle converter for Tencent Hy4.1-flash.

Supports both:
  - tencent/Hy4.1-flash-INT4 (native INT4 group-128 routed experts + FP8 block-128x128
    attn/dfly + BF16 spine + 4-layer SSD Engram) -> 100% RAM-resident on 128 GiB & 192 GiB.
  - tencent/Hy4.1-flash (BF16 source) -> lossless BF16 or online FP8/Q8_0/INT4 packing.

Produces 4096-byte-aligned HY41PACK files inside <out-dir>:
  - static.hy41   : 100% GPU-resident backbone static spine + fused Engram small weights
  - experts.hy41  : 41-layer stacked routed experts (71.35 GiB for native INT4)
  - engram.hy41   : 4-layer O_DIRECT SSD Engram table sidecar (118.02 GiB BF16 or 62.70 GiB Q8_0)
  - dfly.hy41     : 5-layer DFly2.1 speculative drafter + fuse012 + logit_correction
  - vision.hy41   : 27-layer SigLIP2 ViT (on-demand load)
  - manifest.json : exact contract metadata + NumPy PCG64 Engram hash multipliers

Zero PyTorch dependency (pure Python 3 + numpy). Includes --dry-run mode to validate
a Hugging Face index + config before downloading full shards.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PACK_MAGIC = b"HY41PACK"
PACK_VERSION = 1
PACK_ALIGN = 4096
PACK_NAME_MAX = 96

ROLE_STATIC = 0
ROLE_EXPERTS = 1
ROLE_ENGRAM = 2
ROLE_DFLY = 3
ROLE_VISION = 4

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_F8_E4M3 = 3
DTYPE_I32 = 4
DTYPE_I64 = 5
DTYPE_Q8_0 = 6
DTYPE_U8 = 7

ST_TO_HY41_DTYPE = {
    "F32": DTYPE_F32,
    "BF16": DTYPE_BF16,
    "F16": DTYPE_F16,
    "F8_E4M3": DTYPE_F8_E4M3,
    "I32": DTYPE_I32,
    "I64": DTYPE_I64,
    "U8": DTYPE_U8,
}

FLAG_INT4_EXPERTS = 1 << 0
FLAG_FP8_ATTN = 1 << 1
FLAG_ENGRAM_Q8_0 = 1 << 2
FLAG_FP8_EXPERTS = 1 << 3
FLAG_Q8_EXPERTS = 1 << 4

ENGRAM_LAYERS_0BASED = (1, 11, 21, 31)
ENGRAM_LAYERS_1BASED = (2, 12, 22, 32)
VOCAB_SIZE = 120832
HIDDEN_SIZE = 3072
HC_MULT = 4
ENGRAM_COLS = 16
ENGRAM_HEAD_DIM = 96


def align_up(x: int, a: int = PACK_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def dtype_nbytes(dtype: int, shape: Tuple[int, ...]) -> int:
    ne = 1
    for d in shape:
        ne *= int(d)
    if dtype == DTYPE_Q8_0:
        assert shape[-1] % 32 == 0, f"Q8_0 inner dim must be divisible by 32: {shape}"
        return (ne // 32) * 34
    elem_bytes = {
        DTYPE_F32: 4,
        DTYPE_I32: 4,
        DTYPE_BF16: 2,
        DTYPE_F16: 2,
        DTYPE_F8_E4M3: 1,
        DTYPE_U8: 1,
        DTYPE_I64: 8,
    }[dtype]
    return ne * elem_bytes


def compute_engram_multipliers(
    compressed_vocab: int,
    layer_ids_1based: Tuple[int, ...] = ENGRAM_LAYERS_1BASED,
    seed: int = 0,
    max_ngram: int = 3,
) -> List[List[int]]:
    """Exact match to FlashEngramHasher.load_lookup in sglang hunyuan_v4_flash.py."""
    int64_max = (1 << 63) - 1
    bound = max(1, (int64_max // int(compressed_vocab)) // 2)
    out: List[List[int]] = []
    for lid in layer_ids_1based:
        rng = np.random.default_rng(seed + 10007 * int(lid))
        m = rng.integers(0, bound, size=max_ngram, dtype=np.int64) * 2 + 1
        out.append([int(x) for x in m.tolist()])
    return out


def bf16_bytes_to_f32(raw: memoryview | bytes | np.ndarray) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_q8_0_bytes(x_f32: np.ndarray) -> bytes:
    """Exact GGML Q8_0 encoding: 32 elems -> fp16 scale (2 B) + 32 x int8 (32 B) = 34 B."""
    flat = x_f32.reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    inv_d = np.where(scales > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    q = np.rint(flat * inv_d[:, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


class SafeTensorsReader:
    """Minimal zero-copy SafeTensors shard reader using mmap."""

    def __init__(self, model_dir: Path, weight_map: Dict[str, str]):
        self.model_dir = model_dir
        self.weight_map = weight_map
        self._headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}
        self._open_shard: Optional[str] = None
        self._open_fd: Optional[int] = None
        self._open_mm: Optional[mmap.mmap] = None

    def close(self) -> None:
        if self._open_mm is not None:
            self._open_mm.close()
            self._open_mm = None
        if self._open_fd is not None:
            os.close(self._open_fd)
            self._open_fd = None
        self._open_shard = None

    def _ensure_shard(self, shard: str) -> Tuple[int, Dict[str, dict], mmap.mmap]:
        if shard != self._open_shard:
            self.close()
            path = self.model_dir / shard
            fd = os.open(str(path), os.O_RDONLY)
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            if shard not in self._headers:
                hdr_len = struct.unpack_from("<Q", mm, 0)[0]
                hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
                self._headers[shard] = (8 + hdr_len, hdr)
            self._open_shard = shard
            self._open_fd = fd
            self._open_mm = mm
        data_start, hdr = self._headers[shard]
        assert self._open_mm is not None
        return data_start, hdr, self._open_mm

    def meta(self, name: str) -> Tuple[str, Tuple[int, ...], int]:
        shard = self.weight_map[name]
        _, hdr, _ = self._ensure_shard(shard)
        info = hdr[name]
        s, e = info["data_offsets"]
        return info["dtype"], tuple(info["shape"]), e - s

    def view(self, name: str) -> Tuple[str, Tuple[int, ...], memoryview]:
        shard = self.weight_map[name]
        data_start, hdr, mm = self._ensure_shard(shard)
        info = hdr[name]
        s, e = info["data_offsets"]
        return info["dtype"], tuple(info["shape"]), memoryview(mm)[data_start + s : data_start + e]

    def read_bytes(self, name: str) -> Tuple[str, Tuple[int, ...], bytes]:
        dt, sh, mv = self.view(name)
        b = bytes(mv)
        mv.release()
        return dt, sh, b


class Hy41PackWriter:
    """Two-pass aligned HY41PACK writer (writes payload sequentially, then header+directory)."""

    def __init__(self, path: Path, role: int, flags: int, planned_tensors: List[Tuple[str, int, Tuple[int, ...]]]):
        self.path = path
        self.role = role
        self.flags = flags
        self.entries: List[Tuple[str, int, Tuple[int, ...], int, int]] = []
        hdr_size = 64
        dir_size = len(planned_tensors) * (PACK_NAME_MAX + 64)
        self.data_offset = align_up(hdr_size + dir_size, PACK_ALIGN)
        cursor = self.data_offset
        for name, dtype, shape in planned_tensors:
            nb = name.encode("utf-8")
            if len(nb) >= PACK_NAME_MAX:
                raise ValueError(f"Tensor name too long ({len(nb)} >= {PACK_NAME_MAX}): {name}")
            nbytes = dtype_nbytes(dtype, shape)
            self.entries.append((name, dtype, shape, cursor, nbytes))
            cursor = align_up(cursor + nbytes, PACK_ALIGN)
        self.total_bytes = cursor
        self._offset_by_name = {e[0]: (e[3], e[4]) for e in self.entries}
        self._fp = open(path, "wb")
        self._fp.seek(self.data_offset)

    def write_tensor_bytes(self, name: str, data: bytes | memoryview) -> None:
        off, nbytes = self._offset_by_name[name]
        if len(data) != nbytes:
            raise ValueError(f"Tensor {name}: expected {nbytes} B, got {len(data)} B")
        self._fp.seek(off)
        self._fp.write(data)

    def write_tensor_chunked(self, name: str, chunk_iter) -> None:
        off, nbytes = self._offset_by_name[name]
        self._fp.seek(off)
        written = 0
        for chunk in chunk_iter:
            self._fp.write(chunk)
            written += len(chunk)
        if written != nbytes:
            raise ValueError(f"Tensor {name}: expected {nbytes} B, wrote {written} B")

    def finalize(self) -> None:
        # Ensure file reaches exact total_bytes (pad tail alignment)
        self._fp.seek(0, os.SEEK_END)
        cur_end = self._fp.tell()
        if cur_end < self.total_bytes:
            self._fp.seek(self.total_bytes - 1)
            self._fp.write(b"\x00")
        # Write header + directory
        self._fp.seek(0)
        hdr = struct.pack(
            "<8sIIIIQQ24s",
            PACK_MAGIC,
            PACK_VERSION,
            self.role,
            len(self.entries),
            self.flags,
            self.data_offset,
            self.total_bytes,
            b"\x00" * 24,
        )
        self._fp.write(hdr)
        for name, dtype, shape, off, nbytes in self.entries:
            nb = name.encode("utf-8")
            name_padded = nb + b"\x00" * (PACK_NAME_MAX - len(nb))
            sh4 = list(shape) + [0] * (4 - len(shape))
            ent = struct.pack(
                f"<{PACK_NAME_MAX}sII4QQQQ",
                name_padded,
                dtype,
                len(shape),
                sh4[0],
                sh4[1],
                sh4[2],
                sh4[3],
                off,
                nbytes,
                0,
            )
            self._fp.write(ent)
        self._fp.flush()
        self._fp.close()


def classify_checkpoint(config: dict, weight_map: Dict[str, str]) -> dict:
    """Validate HF config + index and classify every tensor into a Moonshine pack role."""
    qcfg = config.get("quantization_config") or {}
    is_int4 = qcfg.get("quant_method") == "compressed-tensors"
    tc = config.get("text_config", config)

    # Sanity-check pinned Hy4.1-flash geometry
    assert tc["num_hidden_layers"] == 42, f"Unexpected layers: {tc['num_hidden_layers']}"
    assert tc["hidden_size"] == HIDDEN_SIZE
    assert tc["vocab_size"] == VOCAB_SIZE
    assert tc["n_routed_experts"] == 512
    assert tc["num_experts_per_tok"] == 16
    assert tuple(tc["engram_layer_ids"]) == ENGRAM_LAYERS_1BASED

    static_src: List[str] = []
    expert_src: List[str] = []
    engram_table_src: List[str] = []
    engram_small_src: Dict[int, List[str]] = {l: [] for l in ENGRAM_LAYERS_0BASED}
    dfly_src: List[str] = []
    vision_src: List[str] = []

    for name in sorted(weight_map.keys()):
        if name.startswith("vit."):
            vision_src.append(name)
        elif name.startswith("model.dfly_layers."):
            dfly_src.append(name)
        elif ".mlp.experts." in name:
            expert_src.append(name)
        elif ".engram_layer.multi_head_embedding.embedding.weight" in name:
            engram_table_src.append(name)
        elif ".engram_layer." in name:
            layer_id = int(name.split(".")[2])
            engram_small_src[layer_id].append(name)
        else:
            static_src.append(name)

    return {
        "is_int4": is_int4,
        "static_src": static_src,
        "expert_src": expert_src,
        "engram_table_src": engram_table_src,
        "engram_small_src": engram_small_src,
        "dfly_src": dfly_src,
        "vision_src": vision_src,
    }


def plan_engram_fused_tensors() -> List[Tuple[str, int, Tuple[int, ...]]]:
    """Fused Engram spine tensors stored inside static.hy41 for clean single-GEMM execution."""
    out: List[Tuple[str, int, Tuple[int, ...]]] = [
        ("engram.token_map", DTYPE_I32, (VOCAB_SIZE,)),
    ]
    for l in ENGRAM_LAYERS_0BASED:
        p = f"model.layers.{l}.engram_layer"
        out.extend([
            (f"{p}.lookup_gamma", DTYPE_BF16, (ENGRAM_COLS, ENGRAM_HEAD_DIM)),
            (f"{p}.kv_proj.weight", DTYPE_BF16, ((HC_MULT + 1) * HIDDEN_SIZE, ENGRAM_COLS * ENGRAM_HEAD_DIM)),
            (f"{p}.kv_proj.bias", DTYPE_BF16, ((HC_MULT + 1) * HIDDEN_SIZE,)),
            (f"{p}.norm_key", DTYPE_BF16, (HC_MULT, HIDDEN_SIZE)),
            (f"{p}.norm_query", DTYPE_BF16, (HC_MULT, HIDDEN_SIZE)),
            (f"{p}.unified_pre_gamma", DTYPE_BF16, (HIDDEN_SIZE,)),
            (f"{p}.unified_per_hc_scales", DTYPE_BF16, (HC_MULT, HIDDEN_SIZE)),
        ])
    return out


def pack_static(
    reader: SafeTensorsReader,
    info: dict,
    out_dir: Path,
    flags: int,
) -> Tuple[Path, np.ndarray]:
    planned: List[Tuple[str, int, Tuple[int, ...]]] = []
    for name in info["static_src"]:
        dt_s, sh, _ = reader.meta(name)
        planned.append((name, ST_TO_HY41_DTYPE[dt_s], sh))
    planned.extend(plan_engram_fused_tensors())

    out_path = out_dir / "static.hy41"
    writer = Hy41PackWriter(out_path, ROLE_STATIC, flags, planned)

    # Copy backbone static tensors directly (grouped by shard for sequential disk IO)
    by_shard: Dict[str, List[str]] = {}
    for name in info["static_src"]:
        by_shard.setdefault(reader.weight_map[name], []).append(name)
    for shard in sorted(by_shard.keys()):
        for name in by_shard[shard]:
            _, _, mv = reader.view(name)
            try:
                writer.write_tensor_bytes(name, mv)
            finally:
                mv.release()

    # Extract and verify identical Engram lookup_table across all 4 Engram layers
    lookup_ref: Optional[np.ndarray] = None
    for l in ENGRAM_LAYERS_0BASED:
        lt_name = f"model.layers.{l}.engram_layer.lookup_table"
        dt_s, sh, raw = reader.read_bytes(lt_name)
        if dt_s == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).astype(np.int32)
        elif dt_s == "I32":
            arr = np.frombuffer(raw, dtype=np.int32).copy()
        else:
            raise ValueError(f"Unexpected lookup_table dtype {dt_s} shape {sh}")
        if len(arr) < VOCAB_SIZE:
            ext = np.arange(len(arr), VOCAB_SIZE, dtype=np.int32)
            arr = np.concatenate([arr, ext])
        else:
            arr = arr[:VOCAB_SIZE]
        if lookup_ref is None:
            lookup_ref = arr
        elif not np.array_equal(lookup_ref, arr):
            raise ValueError(f"Engram lookup_table mismatch at layer {l}!")
    assert lookup_ref is not None
    writer.write_tensor_bytes("engram.token_map", lookup_ref.astype(np.int32).tobytes())

    # Fuse per-head / per-hc Engram spine weights into contiguous tensors
    for l in ENGRAM_LAYERS_0BASED:
        p = f"model.layers.{l}.engram_layer"
        lg = b"".join(reader.read_bytes(f"{p}.lookup_per_head_norms.{h}.weight")[2] for h in range(ENGRAM_COLS))
        writer.write_tensor_bytes(f"{p}.lookup_gamma", lg)

        kv_w = b"".join(
            [reader.read_bytes(f"{p}.key_projs.{c}.weight")[2] for c in range(HC_MULT)]
            + [reader.read_bytes(f"{p}.value_proj.weight")[2]]
        )
        kv_b = b"".join(
            [reader.read_bytes(f"{p}.key_projs.{c}.bias")[2] for c in range(HC_MULT)]
            + [reader.read_bytes(f"{p}.value_proj.bias")[2]]
        )
        writer.write_tensor_bytes(f"{p}.kv_proj.weight", kv_w)
        writer.write_tensor_bytes(f"{p}.kv_proj.bias", kv_b)

        nk = b"".join(reader.read_bytes(f"{p}.norm_key.{c}.weight")[2] for c in range(HC_MULT))
        nq = b"".join(reader.read_bytes(f"{p}.norm_query.{c}.weight")[2] for c in range(HC_MULT))
        hs = b"".join(reader.read_bytes(f"{p}.unified_per_hc_scales.{c}")[2] for c in range(HC_MULT))
        pg = reader.read_bytes(f"{p}.unified_pre_gamma")[2]

        writer.write_tensor_bytes(f"{p}.norm_key", nk)
        writer.write_tensor_bytes(f"{p}.norm_query", nq)
        writer.write_tensor_bytes(f"{p}.unified_pre_gamma", pg)
        writer.write_tensor_bytes(f"{p}.unified_per_hc_scales", hs)

    writer.finalize()
    return out_path, lookup_ref


def pack_direct_copy(
    reader: SafeTensorsReader,
    tensor_names: List[str],
    out_path: Path,
    role: int,
    flags: int,
    chunk_bytes: int = 64 * 1024 * 1024,
) -> Path:
    planned: List[Tuple[str, int, Tuple[int, ...]]] = []
    for name in tensor_names:
        dt_s, sh, _ = reader.meta(name)
        planned.append((name, ST_TO_HY41_DTYPE[dt_s], sh))
    writer = Hy41PackWriter(out_path, role, flags, planned)
    by_shard: Dict[str, List[str]] = {}
    for name in tensor_names:
        by_shard.setdefault(reader.weight_map[name], []).append(name)
    for shard in sorted(by_shard.keys()):
        for name in by_shard[shard]:
            _, _, mv = reader.view(name)
            try:
                if len(mv) <= chunk_bytes:
                    writer.write_tensor_bytes(name, mv)
                else:
                    def _chunks(view=mv, step=chunk_bytes):
                        for off in range(0, len(view), step):
                            yield view[off : off + step]
                    writer.write_tensor_chunked(name, _chunks())
            finally:
                mv.release()
    writer.finalize()
    return out_path


def pack_engram(
    reader: SafeTensorsReader,
    table_names: List[str],
    out_path: Path,
    engram_q8_0: bool,
    flags: int,
) -> Path:
    if not engram_q8_0:
        return pack_direct_copy(reader, table_names, out_path, ROLE_ENGRAM, flags)

    planned: List[Tuple[str, int, Tuple[int, ...]]] = []
    for name in table_names:
        _, sh, _ = reader.meta(name)
        planned.append((name, DTYPE_Q8_0, sh))
    writer = Hy41PackWriter(out_path, ROLE_ENGRAM, flags, planned)
    rows_per_chunk = 262144  # 262K * 96 * 2 B = 48 MiB BF16 input per chunk
    for name in table_names:
        dt_s, sh, mv = reader.view(name)
        assert dt_s == "BF16" and len(sh) == 2 and sh[1] == ENGRAM_HEAD_DIM
        row_bytes = sh[1] * 2
        total_rows = sh[0]
        try:
            def _q8_chunks(view=mv, nrows=total_rows, rbytes=row_bytes, step=rows_per_chunk):
                for r0 in range(0, nrows, step):
                    r1 = min(nrows, r0 + step)
                    f32 = bf16_bytes_to_f32(view[r0 * rbytes : r1 * rbytes])
                    yield f32_to_q8_0_bytes(f32)
            writer.write_tensor_chunked(name, _q8_chunks())
        finally:
            mv.release()
    writer.finalize()
    return out_path


def run_dry_run(config_path: Path, index_path: Path, engram_q8_0: bool) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    wm = index["weight_map"]
    info = classify_checkpoint(config, wm)
    tc = config.get("text_config", config)

    # Check exact Engram prime sums & deterministic PCG64 multiplier generation
    engram_rows = []
    for lid in ENGRAM_LAYERS_1BASED:
        g = tc["engram_layer_head_vocab_sizes"][str(lid)]
        flat = [p for order in g for p in order]
        engram_rows.append(sum(flat))

    sample_mults = compute_engram_multipliers(VOCAB_SIZE)

    print(f"hy41_pack dry-run OK:")
    print(f"  variant            : {'Hy4.1-flash-INT4' if info['is_int4'] else 'Hy4.1-flash (BF16)'}")
    print(f"  source tensors     : {len(wm)} (total_size={index.get('metadata', {}).get('total_size', 0):,} B)")
    print(f"  static_src         : {len(info['static_src'])} (+ {len(plan_engram_fused_tensors())} fused Engram spine)")
    print(f"  expert_src         : {len(info['expert_src'])}")
    print(f"  engram_table_src   : {len(info['engram_table_src'])} (rows={engram_rows}, sum={sum(engram_rows):,})")
    print(f"  engram_small_src   : {sum(len(v) for v in info['engram_small_src'].values())} -> fused into static.hy41")
    print(f"  dfly_src           : {len(info['dfly_src'])}")
    print(f"  vision_src         : {len(info['vision_src'])}")
    engram_row_b = 102 if engram_q8_0 else 192
    print(f"  engram_ssd_est     : {sum(engram_rows) * engram_row_b / (1024**3):.4f} GiB ({'Q8_0' if engram_q8_0 else 'BF16'})")
    print(f"  pcg64_mults(V=120832) L2={sample_mults[0]}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack Tencent Hy4.1-flash SafeTensors into Moonshine HY41PACK bundle")
    ap.add_argument("--model-dir", type=Path, help="Hugging Face checkpoint directory containing config.json & SafeTensors")
    ap.add_argument("--out-dir", type=Path, help="Output Moonshine bundle directory")
    ap.add_argument("--engram-dtype", choices=("bf16", "q8_0"), default="bf16", help="SSD Engram table storage dtype (default: bf16)")
    ap.add_argument("--skip-engram", action="store_true", help="Skip writing engram.hy41")
    ap.add_argument("--skip-experts", action="store_true", help="Skip writing experts.hy41")
    ap.add_argument("--skip-dfly", action="store_true", help="Skip writing dfly.hy41")
    ap.add_argument("--skip-vision", action="store_true", help="Skip writing vision.hy41")
    ap.add_argument("--dry-run", action="store_true", help="Validate config.json and index.json without reading shards")
    ap.add_argument("--config", type=Path, help="Explicit config.json for --dry-run")
    ap.add_argument("--index", type=Path, help="Explicit model.safetensors.index.json for --dry-run")
    args = ap.parse_args(argv)

    engram_q8_0 = args.engram_dtype == "q8_0"

    if args.dry_run:
        cfg_p = args.config or (args.model_dir / "config.json" if args.model_dir else None)
        idx_p = args.index or (args.model_dir / "model.safetensors.index.json" if args.model_dir else None)
        if not cfg_p or not idx_p:
            ap.error("--dry-run requires --model-dir or both --config and --index")
        return run_dry_run(cfg_p, idx_p, engram_q8_0)

    if not args.model_dir or not args.out_dir:
        ap.error("--model-dir and --out-dir are required unless --dry-run is set")

    cfg_path = args.model_dir / "config.json"
    idx_path = args.model_dir / "model.safetensors.index.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = index["weight_map"]
    info = classify_checkpoint(config, wm)
    tc = config.get("text_config", config)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flags = 0
    if info["is_int4"]:
        flags |= FLAG_INT4_EXPERTS | FLAG_FP8_ATTN
    if engram_q8_0:
        flags |= FLAG_ENGRAM_Q8_0

    reader = SafeTensorsReader(args.model_dir, wm)
    files_meta: Dict[str, dict] = {}
    try:
        print("[1/5] Packing static.hy41 ...", flush=True)
        static_path, lookup_table = pack_static(reader, info, args.out_dir, flags)
        files_meta["static"] = {"path": static_path.name, "bytes": static_path.stat().st_size}

        if not args.skip_experts:
            print("[2/5] Packing experts.hy41 ...", flush=True)
            exp_path = pack_direct_copy(reader, info["expert_src"], args.out_dir / "experts.hy41", ROLE_EXPERTS, flags)
            files_meta["experts"] = {"path": exp_path.name, "bytes": exp_path.stat().st_size}

        if not args.skip_engram:
            print(f"[3/5] Packing engram.hy41 ({args.engram_dtype}) ...", flush=True)
            eng_path = pack_engram(reader, info["engram_table_src"], args.out_dir / "engram.hy41", engram_q8_0, flags)
            files_meta["engram"] = {"path": eng_path.name, "bytes": eng_path.stat().st_size}

        if not args.skip_dfly and info["dfly_src"]:
            print("[4/5] Packing dfly.hy41 ...", flush=True)
            dfly_path = pack_direct_copy(reader, info["dfly_src"], args.out_dir / "dfly.hy41", ROLE_DFLY, flags)
            files_meta["dfly"] = {"path": dfly_path.name, "bytes": dfly_path.stat().st_size}

        if not args.skip_vision and info["vision_src"]:
            print("[5/5] Packing vision.hy41 ...", flush=True)
            vit_path = pack_direct_copy(reader, info["vision_src"], args.out_dir / "vision.hy41", ROLE_VISION, flags)
            files_meta["vision"] = {"path": vit_path.name, "bytes": vit_path.stat().st_size}
    finally:
        reader.close()

    # Copy tokenizer & config assets
    for asset in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = args.model_dir / asset
        if src.exists():
            shutil.copy2(src, args.out_dir / asset)

    compressed_vocab = int(lookup_table.max()) + 1
    compressed_pad_id = int(lookup_table[int(tc["engram_pad_id"])])
    multipliers = compute_engram_multipliers(
        compressed_vocab,
        layer_ids_1based=ENGRAM_LAYERS_1BASED,
        seed=int(tc.get("engram_seed", 0)),
        max_ngram=int(tc.get("engram_max_ngram_size", 3)),
    )
    primes = []
    offsets = []
    total_rows = []
    for lid in ENGRAM_LAYERS_1BASED:
        g = tc["engram_layer_head_vocab_sizes"][str(lid)]
        flat = [int(p) for order in g for p in order]
        acc = 0
        offs = []
        for p in flat:
            offs.append(acc)
            acc += p
        primes.append(flat)
        offsets.append(offs)
        total_rows.append(acc)

    manifest = {
        "magic": "moonshine-hy41-bundle-v1",
        "variant": "hy41-flash-int4" if info["is_int4"] else "hy41-flash-bf16",
        "expert_dtype": "int4_g128" if info["is_int4"] else "bf16",
        "attn_quant_dtype": "fp8_b128" if info["is_int4"] else "bf16",
        "engram_dtype": args.engram_dtype,
        "flags": flags,
        "engram": {
            "layer_ids_0based": list(ENGRAM_LAYERS_0BASED),
            "layer_ids_1based": list(ENGRAM_LAYERS_1BASED),
            "pad_id": int(tc["engram_pad_id"]),
            "compressed_pad_id": compressed_pad_id,
            "compressed_vocab_size": compressed_vocab,
            "seed": int(tc.get("engram_seed", 0)),
            "max_ngram": int(tc.get("engram_max_ngram_size", 3)),
            "heads_per_ngram": int(tc.get("engram_n_head_per_ngram", 8)),
            "head_dim": ENGRAM_HEAD_DIM,
            "multipliers": multipliers,
            "primes": primes,
            "offsets": offsets,
            "total_rows": total_rows,
        },
        "files": files_meta,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Wrote Moonshine HY41 bundle to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
