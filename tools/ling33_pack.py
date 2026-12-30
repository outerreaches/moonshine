#!/usr/bin/env python3
"""
Streaming SafeTensors -> Moonshine LING33PACK converter for inclusionAI/Ling-3.3-flash.

Supports BOTH local SafeTensors directories (--model-dir) and zero-double-disk
shard-by-shard SSH streaming (--ssh-target + --remote-dir, keeping only 1 shard in RAM).

Outputs inside <out-dir>:
  - static.ling33              : 2,092 static backbone tensors (17.04 GiB, native FP8+F32/BF16)
  - vision.ling33              : 333 Qwen3-VL ViT + projector tensors (0.83 GiB, optional)
  - experts/layer-004..071.ling33 : 68 per-layer O_DIRECT slabs (512 experts each):
      * fp8   (default, lossless): 15,732,736 B/expert (7.502 GiB/layer, 510.13 GiB total)
      * mxfp4 (Phase 2 KLD gate) :  8,355,840 B/expert (3.984 GiB/layer, 270.94 GiB total)
  - manifest.json              : pinned contract + per-file SHA-256 digests
  - config.json / tokenizer* / chat_template.jinja / generation_config.json

Zero PyTorch dependency (pure Python 3 + NumPy).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # Pure-stdlib fallback enabled (zero external dependencies)

PACK_MAGIC = b"LNG33PK1"
PACK_VERSION = 1
PACK_ALIGN = 4096
PACK_NAME_MAX = 96

ROLE_STATIC = 0
ROLE_EXPERT_LAYER = 1
ROLE_VISION = 2
ROLE_DSPARK = 3

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_F8_E4M3 = 3
DTYPE_MXFP4 = 4
DTYPE_U8 = 5
DTYPE_I32 = 6

ST_TO_DTYPE = {
    "F32": DTYPE_F32,
    "BF16": DTYPE_BF16,
    "F16": DTYPE_F16,
    "F8_E4M3": DTYPE_F8_E4M3,
    "U8": DTYPE_U8,
    "I32": DTYPE_I32,
}

EXPERT_FMT_FP8 = 0
EXPERT_FMT_MXFP4 = 1

FLAG_EXPERTS_FP8 = 1 << 0
FLAG_EXPERTS_MXFP4 = 1 << 1
FLAG_STATIC_FP8 = 1 << 2

FP8_PROJ_W_BYTES = 1280 * 4096
FP8_PROJ_S_BYTES = 10 * 32 * 4
FP8_EXPERT_SLOT_BYTES = 15732736  # 3,841 * 4096 (256 B zero tail)

MXFP4_PROJ_BYTES = (1280 * 4096 // 32) * 17  # 2,785,280
MXFP4_EXPERT_SLOT_BYTES = 8355840            # 2,040 * 4096 (0 B tail)

NUM_LAYERS = 72
MOE_FIRST_LAYER = 4
NUM_EXPERTS = 512

ROUTED_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)

# OCP FP8 E4M3FN LUT (256 entries, NaN for 0x7F and 0xFF)
def _build_fp8_e4m3_lut_list() -> List[float]:
    lut = [0.0] * 256
    for code in range(256):
        s = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[code] = float("nan")
        elif exp == 0:
            lut[code] = s * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[code] = s * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT_LIST = _build_fp8_e4m3_lut_list()
FP8_E4M3_LUT = np.array(FP8_E4M3_LUT_LIST, dtype=np.float32) if np is not None else FP8_E4M3_LUT_LIST

# OCP MXFP4 (E2M1) positive magnitudes & midpoints for round-to-nearest-even quantization
MXFP4_MAGS_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MXFP4_MIDS_LIST = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
MXFP4_MAGS = np.array(MXFP4_MAGS_LIST, dtype=np.float32) if np is not None else MXFP4_MAGS_LIST
MXFP4_MIDS = np.array(MXFP4_MIDS_LIST, dtype=np.float32) if np is not None else MXFP4_MIDS_LIST


def align_up(x: int, a: int = PACK_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def fp8_block128_to_mxfp4_bytes(
    w_bytes: bytes | memoryview,
    scale_bytes: bytes | memoryview,
    rows: int,
    cols: int,
) -> bytes:
    """Dequantize OCP FP8 E4M3FN [R, C] + F32 scale [R/128, C/128] -> OCP MXFP4 (E8M0 + 16 B nibbles)."""
    assert rows % 128 == 0 and cols % 128 == 0
    if np is not None:
        w_u8 = np.frombuffer(w_bytes, dtype=np.uint8).reshape(rows, cols)
        scale_f32 = np.frombuffer(scale_bytes, dtype=np.float32).reshape(rows // 128, cols // 128)
        return fp8_block128_to_mxfp4(w_u8, scale_f32)

    # Pure-stdlib fallback (portable for minimal Python environments without NumPy)
    sc_cols = cols // 128
    scales = struct.unpack(f"<{(rows // 128) * sc_cols}f", scale_bytes)
    for sv in scales:
        if not math.isfinite(sv):
            raise ValueError("non-finite FP8 weight_scale_inv")
    lut = FP8_E4M3_LUT_LIST
    out = bytearray((rows * cols // 32) * 17)
    o = 0
    for r in range(rows):
        sr = (r >> 7) * sc_cols
        row_off = r * cols
        for b in range(cols >> 5):
            sc = scales[sr + (b >> 2)]
            base = row_off + (b << 5)
            vals = [0.0] * 32
            amax = 0.0
            for j in range(32):
                code = w_bytes[base + j]
                if (code & 0x7F) == 0x7F:
                    raise ValueError("NaN FP8 E4M3FN code in expert weight")
                v = lut[code] * sc
                vals[j] = v
                av = abs(v)
                if av > amax:
                    amax = av
            if amax > 0.0:
                exp = math.ceil(math.log2(amax / 6.0))
                if exp < -126:
                    exp = -126
                elif exp > 127:
                    exp = 127
                e8m0 = exp + 127
                inv_sc = math.ldexp(1.0, -exp)
            else:
                e8m0 = 0
                inv_sc = 0.0
            out[o] = e8m0
            codes = [0] * 32
            for j in range(32):
                sv = vals[j] * inv_sc
                sgn = 8 if sv < 0.0 else 0
                av = -sv if sv < 0.0 else sv
                idx = 0
                for mid in MXFP4_MIDS_LIST:
                    if av >= mid:
                        idx += 1
                    else:
                        break
                codes[j] = sgn | idx
            for j in range(16):
                out[o + 1 + j] = (codes[j] & 0x0F) | ((codes[16 + j] & 0x0F) << 4)
            o += 17
    return bytes(out)


def fp8_block128_to_mxfp4(w_u8, scale_f32) -> bytes:
    """NumPy-accelerated FP8 E4M3FN [R, C] + F32 scale [R/128, C/128] -> OCP MXFP4."""
    if np is None:
        raise RuntimeError("fp8_block128_to_mxfp4 requires NumPy; use fp8_block128_to_mxfp4_bytes")
    rows, cols = w_u8.shape
    assert rows % 128 == 0 and cols % 128 == 0
    if not np.all(np.isfinite(scale_f32)):
        raise ValueError("non-finite FP8 weight_scale_inv")
    w_f32 = FP8_E4M3_LUT[w_u8]
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("NaN FP8 E4M3FN code in expert weight")
    sc = np.repeat(np.repeat(scale_f32, 128, axis=0), 128, axis=1)
    vals = (w_f32 * sc).reshape(-1, 32)

    amax = np.max(np.abs(vals), axis=1)
    e8m0 = np.zeros(vals.shape[0], dtype=np.uint8)
    nz = amax > 0.0
    if np.any(nz):
        exp = np.ceil(np.log2(amax[nz] / 6.0)).astype(np.int32)
        exp = np.clip(exp, -126, 127)
        e8m0[nz] = (exp + 127).astype(np.uint8)
    inv_scale = np.zeros(vals.shape[0], dtype=np.float32)
    inv_scale[nz] = np.ldexp(1.0, -(e8m0[nz].astype(np.int32) - 127)).astype(np.float32)

    scaled = vals * inv_scale[:, None]
    signs = (scaled < 0.0).astype(np.uint8) << 3
    mags = np.abs(scaled)
    idx = np.searchsorted(MXFP4_MIDS, mags, side="right").astype(np.uint8)
    codes = signs | idx
    packed = (codes[:, :16] & 0x0F) | ((codes[:, 16:] & 0x0F) << 4)
    out = np.empty((vals.shape[0], 17), dtype=np.uint8)
    out[:, 0] = e8m0
    out[:, 1:] = packed
    return out.tobytes()


def write_pack_file(
    dst_path: Path,
    role: int,
    flags: int,
    entries: List[Tuple[str, int, Tuple[int, ...], bytes | memoryview]],
    layer_index: int = 0,
    expert_format: int = 0,
    expert_stride: int = 0,
) -> Tuple[int, str]:
    """Write a 4096-B aligned LING33PACK file atomically and return (total_bytes, sha256)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")

    header_size = 64
    dir_entry_size = PACK_NAME_MAX + 4 + 4 + 32 + 8 + 8 + 8  # 160 B
    assert dir_entry_size == 160
    data_offset = align_up(header_size + len(entries) * dir_entry_size, PACK_ALIGN)

    cur = data_offset
    meta_rows = []
    for name, dtype, shape, payload in entries:
        nb = name.encode("utf-8")
        if len(nb) >= PACK_NAME_MAX:
            raise ValueError(f"tensor name too long ({len(nb)}): {name}")
        if len(shape) == 0:
            shape = (1,)
        elif len(shape) > 4:
            # Fold trailing dims (e.g. 5D ViT Conv3D patch_embed [1152, 3, 2, 16, 16] -> [1152, 1536])
            tail = 1
            for d in shape[1:]:
                tail *= d
            shape = (shape[0], tail)
        nbytes = len(payload)
        meta_rows.append((nb, dtype, shape, cur, nbytes, payload))
        cur = align_up(cur + nbytes, PACK_ALIGN)
    total_bytes = cur

    hdr = struct.pack(
        "<8sIIIIQQIIQ8s",
        PACK_MAGIC,
        PACK_VERSION,
        role,
        len(entries),
        flags,
        data_offset,
        total_bytes,
        layer_index,
        expert_format,
        expert_stride,
        b"\x00" * 8,
    )
    assert len(hdr) == header_size

    h = hashlib.sha256()
    with tmp_path.open("wb") as f:
        def _write(b: bytes | memoryview) -> None:
            f.write(b)
            h.update(b)

        _write(hdr)
        for nb, dtype, shape, off, nbytes, _ in meta_rows:
            s4 = list(shape) + [0] * (4 - len(shape))
            ent = struct.pack(
                f"<{PACK_NAME_MAX}sII4QQQQ",
                nb,
                dtype,
                len(shape),
                s4[0], s4[1], s4[2], s4[3],
                off,
                nbytes,
                0,
            )
            _write(ent)
        pos = header_size + len(entries) * dir_entry_size
        if data_offset > pos:
            _write(b"\x00" * (data_offset - pos))
        for _, _, _, off, nbytes, payload in meta_rows:
            _write(payload)
            pad = align_up(off + nbytes, PACK_ALIGN) - (off + nbytes)
            if pad:
                _write(b"\x00" * pad)
        f.flush()
        os.fsync(f.fileno())

    assert tmp_path.stat().st_size == total_bytes
    os.replace(tmp_path, dst_path)
    return total_bytes, h.hexdigest()


class ShardSource:
    """Abstracts local SafeTensors dir or streaming SSH shard fetch into RAM."""

    def __init__(
        self,
        model_dir: Optional[Path],
        ssh_target: Optional[str],
        ssh_key: Optional[str],
        remote_dir: Optional[str],
    ):
        self.model_dir = model_dir
        self.ssh_target = ssh_target
        self.ssh_key = ssh_key
        self.remote_dir = remote_dir
        if model_dir is None and not (ssh_target and remote_dir):
            raise ValueError("must provide either --model-dir or (--ssh-target and --remote-dir)")

    def _ssh_base(self) -> List[str]:
        cmd = ["ssh", "-o", "Compression=no", "-c", "aes128-gcm@openssh.com", "-o", "BatchMode=yes"]
        if self.ssh_key:
            cmd += ["-i", os.path.expanduser(self.ssh_key)]
        cmd.append(self.ssh_target)
        return cmd

    def _run_remote_py(self, script: str) -> bytes:
        b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
        remote_cmd = f'python -c "import base64;exec(base64.b64decode(\'{b64}\').decode())"'
        return subprocess.check_output(self._ssh_base() + [remote_cmd])

    def read_small_file(self, rel: str) -> bytes:
        if self.model_dir is not None:
            return (self.model_dir / rel).read_bytes()
        rpath = f"{self.remote_dir}/{rel}"
        return self._run_remote_py(f"import sys\nsys.stdout.buffer.write(open({rpath!r}, 'rb').read())\n")

    def load_shard_bytes(self, shard_name: str) -> Tuple[Dict[str, dict], memoryview]:
        """Load one SafeTensors shard into memory (zero raw shard SSD writes on target)."""
        t0 = time.monotonic()
        if self.model_dir is not None:
            raw = (self.model_dir / shard_name).read_bytes()
        else:
            rpath = f"{self.remote_dir}/{shard_name}"
            script = (
                f"import sys\n"
                f"with open({rpath!r}, 'rb') as f:\n"
                f"    out = sys.stdout.buffer\n"
                f"    while True:\n"
                f"        b = f.read(4 << 20)\n"
                f"        if not b:\n"
                f"            break\n"
                f"        out.write(b)\n"
            )
            raw = self._run_remote_py(script)
        hdr_len = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        data_view = memoryview(raw)[8 + hdr_len :]
        dt = time.monotonic() - t0
        print(
            f"[shard] loaded {shard_name} ({len(raw)/(1<<30):.2f} GiB) in {dt:.1f}s "
            f"({len(raw)/(1<<20)/max(dt,1e-6):.1f} MiB/s)",
            flush=True,
        )
        return hdr, data_view


def parse_layer_range(spec: Optional[str]) -> set[int]:
    if not spec:
        return set(range(MOE_FIRST_LAYER, NUM_LAYERS))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    for L in out:
        if L < MOE_FIRST_LAYER or L >= NUM_LAYERS:
            raise ValueError(f"invalid MoE layer {L} (expected 4..71)")
    return out


def validate_index_contract(cfg: dict, wm: Dict[str, str]) -> Tuple[List[str], List[str], Dict[int, List[str]]]:
    tc = cfg["text_config"]
    assert tc["num_hidden_layers"] == 72
    assert tc["hidden_size"] == 4096
    assert tc["vocab_size"] == 157184
    assert tc["first_k_dense_replace"] == 4
    assert tc["num_experts"] == 512
    assert tc["num_experts_per_tok"] == 8

    static_keys: List[str] = []
    vision_keys: List[str] = []
    routed_by_layer: Dict[int, List[str]] = defaultdict(list)
    for k in sorted(wm):
        m = ROUTED_RE.match(k)
        if m:
            routed_by_layer[int(m.group(1))].append(k)
        elif k.startswith(("model.visual.", "linear_proj.")):
            vision_keys.append(k)
        else:
            static_keys.append(k)

    assert len(static_keys) == 2092, f"expected 2092 static tensors, got {len(static_keys)}"
    assert len(vision_keys) == 333, f"expected 333 vision tensors, got {len(vision_keys)}"
    assert len(routed_by_layer) == 68, f"expected 68 MoE layers, got {len(routed_by_layer)}"
    for L in range(MOE_FIRST_LAYER, NUM_LAYERS):
        assert len(routed_by_layer[L]) == 512 * 6, f"layer {L} routed tensor count {len(routed_by_layer[L])}"
    return static_keys, vision_keys, routed_by_layer


def pack_expert_into_slab(
    slab: bytearray,
    expert_id: int,
    proj: str,
    kind: str,
    payload: memoryview,
    fmt: int,
    pending_mxfp4: Dict[Tuple[int, str], Dict[str, bytes]],
) -> None:
    if fmt == EXPERT_FMT_FP8:
        base = expert_id * FP8_EXPERT_SLOT_BYTES
        if kind == "weight":
            off = {"gate_proj": 0, "up_proj": FP8_PROJ_W_BYTES, "down_proj": 2 * FP8_PROJ_W_BYTES}[proj]
            assert len(payload) == FP8_PROJ_W_BYTES
            slab[base + off : base + off + FP8_PROJ_W_BYTES] = payload
        else:
            off = {
                "gate_proj": 3 * FP8_PROJ_W_BYTES,
                "up_proj": 3 * FP8_PROJ_W_BYTES + FP8_PROJ_S_BYTES,
                "down_proj": 3 * FP8_PROJ_W_BYTES + 2 * FP8_PROJ_S_BYTES,
            }[proj]
            assert len(payload) == FP8_PROJ_S_BYTES
            slab[base + off : base + off + FP8_PROJ_S_BYTES] = payload
    else:
        key = (expert_id, proj)
        slot = pending_mxfp4.setdefault(key, {})
        slot[kind] = bytes(payload)
        if "weight" in slot and "weight_scale_inv" in slot:
            rows, cols = (1280, 4096) if proj in ("gate_proj", "up_proj") else (4096, 1280)
            qbytes = fp8_block128_to_mxfp4_bytes(slot["weight"], slot["weight_scale_inv"], rows, cols)
            base = expert_id * MXFP4_EXPERT_SLOT_BYTES
            off = {"gate_proj": 0, "up_proj": MXFP4_PROJ_BYTES, "down_proj": 2 * MXFP4_PROJ_BYTES}[proj]
            slab[base + off : base + off + MXFP4_PROJ_BYTES] = qbytes
            del pending_mxfp4[key]


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream-pack inclusionAI/Ling-3.3-flash into LING33PACK")
    ap.add_argument("--model-dir", type=Path, help="Local Ling-3.3-flash SafeTensors directory")
    ap.add_argument("--ssh-target", help="Remote SSH target (e.g. alex@192.168.2.124) for streaming pack")
    ap.add_argument("--ssh-key", help="SSH private key for --ssh-target")
    ap.add_argument("--remote-dir", help="Remote Ling-3.3-flash directory on --ssh-target")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination LING33PACK bundle directory")
    ap.add_argument("--expert-format", choices=("fp8", "mxfp4"), default="fp8", help="Routed expert format")
    ap.add_argument("--layers", help="Optional MoE layer subset (e.g. '4-7' or '4,7,71')")
    ap.add_argument("--static-only", action="store_true", help="Pack static (+ vision) only; skip routed layers")
    ap.add_argument("--skip-vision", action="store_true", help="Skip vision.ling33")
    ap.add_argument("--resume", action="store_true", help="Skip existing complete output files")
    ap.add_argument("--dry-run", action="store_true", help="Validate contract & shard plan without writing")
    args = ap.parse_args()

    src = ShardSource(args.model_dir, args.ssh_target, args.ssh_key, args.remote_dir)
    cfg = json.loads(src.read_small_file("config.json").decode("utf-8"))
    idx = json.loads(src.read_small_file("model.safetensors.index.json").decode("utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    static_keys, vision_keys, routed_by_layer = validate_index_contract(cfg, wm)

    target_layers = set() if args.static_only else parse_layer_range(args.layers)
    fmt = EXPERT_FMT_FP8 if args.expert_format == "fp8" else EXPERT_FMT_MXFP4
    slot_bytes = FP8_EXPERT_SLOT_BYTES if fmt == EXPERT_FMT_FP8 else MXFP4_EXPERT_SLOT_BYTES

    # Determine which shards are needed
    need_static = not (args.resume and (args.out_dir / "static.ling33").exists())
    need_vision = (not args.skip_vision) and not (args.resume and (args.out_dir / "vision.ling33").exists())
    need_layers = set()
    exp_layer_file_size = align_up(64 + 160, PACK_ALIGN) + NUM_EXPERTS * slot_bytes
    for L in sorted(target_layers):
        lp = args.out_dir / "experts" / f"layer-{L:03d}.ling33"
        if args.resume and lp.exists() and lp.stat().st_size == exp_layer_file_size:
            continue
        need_layers.add(L)

    needed_shards = set()
    if need_static:
        needed_shards.update(wm[k] for k in static_keys)
    if need_vision:
        needed_shards.update(wm[k] for k in vision_keys)
    for L in need_layers:
        needed_shards.update(wm[k] for k in routed_by_layer[L])

    print(
        f"Contract OK: 2092 static, 333 vision, 68 MoE layers (format={args.expert_format}, "
        f"slot={slot_bytes} B). Need static={need_static}, vision={need_vision}, "
        f"layers={len(need_layers)}, shards={len(needed_shards)}."
    )
    if args.dry_run:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Copy lightweight metadata/tokenizer files
    for meta_file in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
    ):
        dst = args.out_dir / meta_file
        if not (args.resume and dst.exists()):
            dst.write_bytes(src.read_small_file(meta_file))

    manifest_path = args.out_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if args.resume and manifest_path.exists()
        else {
            "magic": "moonshine-ling33-bundle-v1",
            "model": "Ling-3.3-flash",
            "expert_format": args.expert_format,
            "expert_slot_bytes": slot_bytes,
            "files": {},
        }
    )

    static_buf: List[Tuple[str, int, Tuple[int, ...], bytes]] = []
    vision_buf: List[Tuple[str, int, Tuple[int, ...], bytes]] = []
    static_rem = set(static_keys) if need_static else set()
    vision_rem = set(vision_keys) if need_vision else set()

    layer_slabs: Dict[int, bytearray] = {}
    layer_counts: Dict[int, int] = defaultdict(int)
    layer_pending_mxfp4: Dict[int, Dict[Tuple[int, str], Dict[str, bytes]]] = defaultdict(dict)

    # Pre-group tensor names by shard for O(1) lookup per shard
    shard_tensors: Dict[str, List[str]] = defaultdict(list)
    for k, sh in wm.items():
        if sh in needed_shards:
            shard_tensors[sh].append(k)

    def save_manifest() -> None:
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, manifest_path)

    for sh in sorted(needed_shards):
        hdr, data_view = src.load_shard_bytes(sh)
        for k in shard_tensors[sh]:
            info = hdr[k]
            s, e = info["data_offsets"]
            view = data_view[s:e]
            dtype = ST_TO_DTYPE[info["dtype"]]
            shape = tuple(int(x) for x in info["shape"])

            if k in static_rem:
                static_buf.append((k, dtype, shape, bytes(view)))
                static_rem.remove(k)
            elif k in vision_rem:
                vision_buf.append((k, dtype, shape, bytes(view)))
                vision_rem.remove(k)
            else:
                m = ROUTED_RE.match(k)
                if m:
                    L = int(m.group(1))
                    if L not in need_layers:
                        continue
                    E = int(m.group(2))
                    proj = m.group(3)
                    kind = m.group(4)
                    if L not in layer_slabs:
                        layer_slabs[L] = bytearray(NUM_EXPERTS * slot_bytes)
                    pack_expert_into_slab(
                        layer_slabs[L], E, proj, kind, view, fmt, layer_pending_mxfp4[L]
                    )
                    layer_counts[L] += 1
                    if layer_counts[L] == NUM_EXPERTS * 6:
                        assert not layer_pending_mxfp4[L], f"unfinished mxfp4 pairs in L{L}"
                        rel = f"experts/layer-{L:03d}.ling33"
                        lp = args.out_dir / rel
                        t_wr = time.monotonic()
                        sz, sha = write_pack_file(
                            lp,
                            role=ROLE_EXPERT_LAYER,
                            flags=FLAG_EXPERTS_FP8 if fmt == EXPERT_FMT_FP8 else FLAG_EXPERTS_MXFP4,
                            entries=[(f"experts.layer.{L}.slab", DTYPE_U8, (NUM_EXPERTS, slot_bytes), memoryview(layer_slabs[L]))],
                            layer_index=L,
                            expert_format=fmt,
                            expert_stride=slot_bytes,
                        )
                        del layer_slabs[L]
                        layer_pending_mxfp4.pop(L, None)
                        need_layers.remove(L)
                        manifest["files"][rel] = {"bytes": sz, "sha256": sha, "layer": L, "format": args.expert_format}
                        save_manifest()
                        print(
                            f"[pack] wrote {rel} ({sz/(1<<30):.2f} GiB) in {time.monotonic()-t_wr:.1f}s "
                            f"sha256={sha[:16]}... (remaining layers={len(need_layers)})",
                            flush=True,
                        )

        # Flush vision / static as soon as their final shard is consumed
        if need_vision and not vision_rem:
            t_wr = time.monotonic()
            sz, sha = write_pack_file(args.out_dir / "vision.ling33", ROLE_VISION, 0, vision_buf)
            vision_buf.clear()
            need_vision = False
            manifest["files"]["vision.ling33"] = {"bytes": sz, "sha256": sha}
            save_manifest()
            print(f"[pack] wrote vision.ling33 ({sz/(1<<30):.2f} GiB) in {time.monotonic()-t_wr:.1f}s sha256={sha[:16]}...", flush=True)

        if need_static and not static_rem:
            t_wr = time.monotonic()
            sz, sha = write_pack_file(args.out_dir / "static.ling33", ROLE_STATIC, FLAG_STATIC_FP8, static_buf)
            static_buf.clear()
            need_static = False
            manifest["files"]["static.ling33"] = {"bytes": sz, "sha256": sha}
            save_manifest()
            print(f"[pack] wrote static.ling33 ({sz/(1<<30):.2f} GiB) in {time.monotonic()-t_wr:.1f}s sha256={sha[:16]}...", flush=True)

    assert not static_rem and not vision_rem and not need_layers, (
        f"unfinished pack: static={len(static_rem)} vision={len(vision_rem)} layers={sorted(need_layers)}"
    )
    print("=== LING33PACK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
