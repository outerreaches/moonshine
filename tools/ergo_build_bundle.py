#!/usr/bin/env python3
"""Build and verify a standalone Moonshine Ergo MZG2 bundle.

Output directory structure:
  <out>/
    moonshine-bundle.json          (schema: moonshine-ergo-mzg2-bundle-v1)
    model-static.safetensors       (1,023 non-routed static tensors, ~47.50 GiB)
    expert-store-mzg2/
      layer-001.mzg2 .. layer-063.mzg2
    config.json, generation_config.json, tokenizer.json,
    tokenizer_config.json, chat_template.jinja, LICENSE,
    model.safetensors.index.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

BUNDLE_SCHEMA = "moonshine-ergo-mzg2-bundle-v1"
EXPECTED_STATIC_TENSORS = 1023
EXPECTED_MOE_LAYERS = 63
EXPECTED_EXPERTS_PER_LAYER = 256
CHUNK_BYTES = 16 * 1024 * 1024
HEADER_ALIGN = 4096

ROUTED_SUFFIXES = (
    ".feed_forward.up_proj",
    ".feed_forward.up_proj_scale",
    ".feed_forward.down_proj",
    ".feed_forward.down_proj_scale",
)

AUX_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    "LICENSE",
)


def align_up(v: int, a: int = HEADER_ALIGN) -> int:
    return (v + a - 1) // a * a


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def read_st_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return 8 + hdr_len, hdr


def is_routed_tensor(name: str) -> bool:
    return any(name.endswith(s) for s in ROUTED_SUFFIXES)


def pack_static_safetensors(src_root: Path, out_file: Path) -> tuple[str, int, int]:
    """Stream all 1,023 static tensors into one deterministic SafeTensors file."""
    index_path = src_root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]

    static_names = sorted(n for n in weight_map if not is_routed_tensor(n))
    if len(static_names) != EXPECTED_STATIC_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_STATIC_TENSORS} static tensors, found {len(static_names)}"
        )

    # Read metadata from each referenced shard once.
    shard_headers: dict[str, tuple[int, dict]] = {}
    for name in static_names:
        shard = weight_map[name]
        if shard not in shard_headers:
            shard_headers[shard] = read_st_header(src_root / shard)

    # Build deterministic header with 64-byte aligned tensor payloads.
    out_header: dict[str, object] = {
        "__metadata__": {
            "format": "pt",
            "moonshine_bundle_schema": BUNDLE_SCHEMA,
        }
    }
    copy_plan: list[tuple[str, str, int, int, int]] = []  # name, shard, src_off, length, dst_off
    cursor = 0
    for name in static_names:
        shard = weight_map[name]
        data_off, hdr = shard_headers[shard]
        meta = hdr[name]
        s0, s1 = meta["data_offsets"]
        length = s1 - s0
        cursor = align_up(cursor, 64)
        out_header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cursor, cursor + length],
        }
        copy_plan.append((name, shard, data_off + s0, length, cursor))
        cursor += length

    header_bytes = json.dumps(out_header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    # Pad header with spaces so data starts on a 4096-byte page boundary.
    padded_hdr_len = align_up(8 + len(header_bytes), HEADER_ALIGN) - 8
    header_bytes = header_bytes + b" " * (padded_hdr_len - len(header_bytes))

    tmp_path = out_file.with_suffix(".safetensors.tmp")
    digest = hashlib.sha256()
    total_written = 0

    with tmp_path.open("wb") as out_f:
        prefix = struct.pack("<Q", len(header_bytes))
        out_f.write(prefix)
        out_f.write(header_bytes)
        digest.update(prefix)
        digest.update(header_bytes)
        total_written += 8 + len(header_bytes)

        # Open each source shard once as needed (sorted plan groups naturally by tensor name).
        open_shards: dict[str, object] = {}
        try:
            data_pos = 0
            for _name, shard, src_off, length, dst_off in copy_plan:
                if dst_off > data_pos:
                    pad = b"\x00" * (dst_off - data_pos)
                    out_f.write(pad)
                    digest.update(pad)
                    total_written += len(pad)
                    data_pos = dst_off
                if shard not in open_shards:
                    open_shards[shard] = (src_root / shard).open("rb")
                sf = open_shards[shard]
                sf.seek(src_off)
                rem = length
                while rem > 0:
                    chunk = sf.read(min(CHUNK_BYTES, rem))
                    if not chunk:
                        raise RuntimeError(f"Unexpected EOF reading {shard}")
                    out_f.write(chunk)
                    digest.update(chunk)
                    rem -= len(chunk)
                    total_written += len(chunk)
                data_pos += length
        finally:
            for sf in open_shards.values():
                sf.close()
        out_f.flush()
        os.fsync(out_f.fileno())

    os.replace(tmp_path, out_file)
    return digest.hexdigest(), total_written, len(static_names)


def verify_bundle(bundle_dir: Path, verify_sha256: bool = True) -> None:
    manifest_path = bundle_dir / "moonshine-bundle.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing {manifest_path}")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m.get("schema") != BUNDLE_SCHEMA:
        raise RuntimeError(f"Bad schema: {m.get('schema')}")
    static_path = bundle_dir / m["static_file"]
    if not static_path.is_file():
        raise RuntimeError(f"Missing {static_path}")
    if static_path.stat().st_size != m["static_file_bytes"]:
        raise RuntimeError("static_file_bytes mismatch")
    if verify_sha256:
        got = sha256_file(static_path)
        if got != m["static_sha256"]:
            raise RuntimeError(f"static_sha256 mismatch: {got} != {m['static_sha256']}")

    mzg2_dir = bundle_dir / m["mzg2_dir"]
    src_sha_bytes = bytes.fromhex(m["source_manifest_sha256"])
    total_mzg2_bytes = 0
    for layer in range(1, EXPECTED_MOE_LAYERS + 1):
        lf = mzg2_dir / f"layer-{layer:03d}.mzg2"
        if not lf.is_file():
            raise RuntimeError(f"Missing {lf}")
        total_mzg2_bytes += lf.stat().st_size
        with lf.open("rb") as f:
            hdr = f.read(108)
        magic, ver, hbytes, align, flayer, ecnt = struct.unpack_from("<8sIIIII", hdr, 0)
        sha = hdr[76:108]
        if magic != b"ERMZG2\x00\x00" or ver != 1 or flayer != layer or ecnt != EXPECTED_EXPERTS_PER_LAYER:
            raise RuntimeError(f"Invalid MZG2 header in {lf}")
        if sha != src_sha_bytes:
            raise RuntimeError(f"Manifest SHA-256 mismatch in {lf}")

    for aux in ("config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"):
        if not (bundle_dir / aux).is_file():
            raise RuntimeError(f"Missing auxiliary file {aux}")

    print(
        f"Bundle verified OK: {bundle_dir}\n"
        f"  static: {m['static_file_bytes'] / (1024**3):.2f} GiB ({m['static_tensor_count']} tensors)\n"
        f"  mzg2:   {total_mzg2_bytes / (1024**3):.2f} GiB (63 layers x 256 experts)\n"
        f"  total:  {(m['static_file_bytes'] + total_mzg2_bytes) / (1024**3):.2f} GiB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Build/verify standalone Moonshine Ergo MZG2 bundle")
    ap.add_argument("--src", type=Path, help="Source 65-shard Amazon-FMR/Ergo directory")
    ap.add_argument("--out", type=Path, required=True, help="Output standalone bundle directory")
    ap.add_argument("--transcoder", type=Path, default=Path("tools/transcode_ergo_mzg2_layer"))
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--verify-gpu", action="store_true", help="GPU-verify every transcoded layer")
    ap.add_argument("--skip-static", action="store_true", help="Reuse existing model-static.safetensors")
    ap.add_argument("--verify-only", action="store_true", help="Only verify an existing bundle")
    args = ap.parse_args()

    if args.verify_only:
        verify_bundle(args.out, verify_sha256=True)
        return 0

    if not args.src:
        ap.error("--src is required unless --verify-only is set")

    args.out.mkdir(parents=True, exist_ok=True)
    mzg2_dir = args.out / "expert-store-mzg2"
    mzg2_dir.mkdir(parents=True, exist_ok=True)

    index_path = args.src / "model.safetensors.index.json"
    if not index_path.is_file():
        raise RuntimeError(f"Missing {index_path} (is download complete?)")
    src_manifest_sha = sha256_file(index_path)
    print(f"source_manifest_sha256: {src_manifest_sha}")

    # 1. Copy auxiliary config/tokenizer/license files.
    for rel in AUX_FILES:
        src_f = args.src / rel
        if src_f.is_file():
            shutil.copy2(src_f, args.out / rel)

    # 2. Pack model-static.safetensors (resumable).
    static_path = args.out / "model-static.safetensors"
    if args.skip_static and static_path.is_file():
        print(f"Reusing existing {static_path}, computing SHA-256...")
        static_sha = sha256_file(static_path)
        static_bytes = static_path.stat().st_size
        static_count = EXPECTED_STATIC_TENSORS
    else:
        print(f"Packing {EXPECTED_STATIC_TENSORS} static tensors -> {static_path} ...")
        static_sha, static_bytes, static_count = pack_static_safetensors(args.src, static_path)
        print(f"Packed {static_path}: {static_bytes / (1024**3):.2f} GiB sha256={static_sha}")

    # 3. Transcode all 63 MoE layers (resumable: skip existing complete files).
    for layer in range(1, EXPECTED_MOE_LAYERS + 1):
        out_layer = mzg2_dir / f"layer-{layer:03d}.mzg2"
        if out_layer.is_file() and out_layer.stat().st_size > 1024 * 1024:
            print(f"[layer {layer:02d}/63] already present ({out_layer.stat().st_size / (1024**2):.1f} MiB), skipping")
            continue
        cmd = [
            str(args.transcoder),
            "--root", str(args.src),
            "--layer", str(layer),
            "--out", str(out_layer),
            "--manifest-sha256", src_manifest_sha,
            "--threads", str(args.threads),
        ]
        if args.verify_gpu:
            cmd.append("--verify-gpu")
        print(f"[layer {layer:02d}/63] transcoding...", flush=True)
        subprocess.run(cmd, check=True)

    # 4. Write atomic moonshine-bundle.json.
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "upstream_id": "Amazon-FMR/Ergo",
        "upstream_revision": "5700ec7df58ec686f71aff5705e640c03aa530f9",
        "static_file": "model-static.safetensors",
        "static_sha256": static_sha,
        "static_file_bytes": static_bytes,
        "static_tensor_count": static_count,
        "mzg2_dir": "expert-store-mzg2",
        "source_manifest_sha256": src_manifest_sha,
        "moe_layers": EXPECTED_MOE_LAYERS,
        "experts_per_layer": EXPECTED_EXPERTS_PER_LAYER,
    }
    tmp_m = args.out / "moonshine-bundle.json.tmp"
    with tmp_m.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_m, args.out / "moonshine-bundle.json")

    verify_bundle(args.out, verify_sha256=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
