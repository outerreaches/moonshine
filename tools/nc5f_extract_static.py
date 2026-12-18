#!/usr/bin/env python3
"""
Extract a compact static-only GGUF (~30.7 GiB) from the 6-shard Mistral 5 Flash
(NemoChonk-Flash-422B-A24B-Preview) trunk GGUF directory.

Drops the 72 routed MoE expert tensors (blk.{L}.ffn_{up,down}_exps.weight,
200.81 GiB total) while preserving:
  - All shard-1 GGUF KV metadata (including tokenizer.* and tokenizer.chat_template)
  - Custom KV `moonshine.source_manifest_sha256` bound to the original 6-shard
    manifest so MZG2 verification stays cryptographically anchored
  - All 1,276 static tensors (embeddings, output head, norms, GDP/DSA attention,
    Lightning Indexer, shared experts, routers, residual connections)

Once the output static-only GGUF is verified alongside a complete 18,432-expert
MZG2 store (`nc5f_server --model-dir <static-dir> --mzg2-dir <mzg2-dir>`), the
operator may optionally reclaim ~200.8 GiB of NVMe by removing the 6 raw shards.
"""
import argparse
import glob
import hashlib
import os
import struct
import sys
import time
from pathlib import Path

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8

GGML_TYPE_SIZES = {
    0:  (1, 4),    # F32
    1:  (1, 2),    # F16
    8:  (32, 34),  # Q8_0
    12: (256, 144),# Q4_K
    30: (1, 2),    # BF16
    39: (32, 17),  # MXFP4
}

def tensor_bytes(gtype: int, ne: list[int]) -> int:
    bs, tsz = GGML_TYPE_SIZES[gtype]
    n = 1
    for d in ne:
        n *= d
    assert n % bs == 0
    return (n // bs) * tsz

def read_str(f) -> bytes:
    (ln,) = struct.unpack("<Q", f.read(8))
    return f.read(ln)

def skip_val(f, vtype: int):
    if vtype in (0, 1, 7): f.seek(1, 1)
    elif vtype in (2, 3):  f.seek(2, 1)
    elif vtype in (4, 5, 6): f.seek(4, 1)
    elif vtype in (10, 11, 12): f.seek(8, 1)
    elif vtype == 8:
        (ln,) = struct.unpack("<Q", f.read(8))
        f.seek(ln, 1)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(ln):
                (sl,) = struct.unpack("<Q", f.read(8))
                f.seek(sl, 1)
        else:
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[et]
            f.seek(sz * ln, 1)
    else:
        raise ValueError(f"unsupported GGUF vtype={vtype}")

def parse_shard(path: str, shard_idx: int):
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"bad GGUF header in {path}"
        kv_start = f.tell()
        align = 32
        for _ in range(n_kv):
            key = read_str(f).decode("utf-8")
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vtype == GGUF_TYPE_UINT32:
                (align,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(f, vtype)
        kv_end = f.tell()
        f.seek(kv_start)
        raw_kv = f.read(kv_end - kv_start) if shard_idx == 0 else b""
        f.seek(kv_end)

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f).decode("utf-8")
            (ndims,) = struct.unpack("<I", f.read(4))
            ne = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            blen = tensor_bytes(gtype, ne)
            tensors.append({
                "name": name, "shard": shard_idx, "path": path,
                "ndims": ndims, "ne": ne, "gtype": gtype,
                "rel_off": rel_off, "byte_length": blen,
            })
        data_off = ((f.tell() + align - 1) // align) * align
        for t in tensors:
            t["abs_off"] = data_off + t["rel_off"]
    return n_kv, raw_kv, align, tensors

def compute_manifest_sha256(all_tensors: list[dict]) -> str:
    """Matches nc5f_gguf.c compute_manifest_sha256 bit-for-bit."""
    h = hashlib.sha256()
    for t in sorted(all_tensors, key=lambda x: x["name"]):
        ne4 = (t["ne"] + [1, 1, 1, 1])[:4]
        line = (f"{t['name']}|{t['gtype']}|{t['ndims']}|"
                f"{ne4[0]},{ne4[1]},{ne4[2]},{ne4[3]}|{t['byte_length']}\n")
        h.update(line.encode("utf-8"))
    return h.hexdigest()

def is_routed_expert_tensor(name: str) -> bool:
    return name.endswith(".ffn_up_exps.weight") or name.endswith(".ffn_down_exps.weight")

def main():
    ap = argparse.ArgumentParser(description="Build 30.7 GiB static-only GGUF for Moonshine nc5f")
    ap.add_argument("--src", required=True, help="Directory with 6-shard Mistral 5 Flash GGUF")
    ap.add_argument("--dst", required=True, help="Output static-only .gguf file path")
    ap.add_argument("--dry-run", action="store_true", help="Inspect shards & compute SHA-256 without writing")
    args = ap.parse_args()

    shards = sorted(
        p for p in glob.glob(os.path.join(args.src, "*.gguf"))
        if not os.path.basename(p).startswith(("mtp-", "mmproj-"))
    )
    if not shards:
        sys.exit(f"No trunk .gguf files found in {args.src}")

    all_tensors = []
    n_kv0 = 0
    raw_kv0 = b""
    align = 32
    for idx, sp in enumerate(shards):
        nkv, rkv, al, ts = parse_shard(sp, idx)
        if idx == 0:
            n_kv0, raw_kv0, align = nkv, rkv, al
        all_tensors.extend(ts)

    manifest_sha = compute_manifest_sha256(all_tensors)
    static_tensors = [t for t in all_tensors if not is_routed_expert_tensor(t["name"])]
    routed_tensors = [t for t in all_tensors if is_routed_expert_tensor(t["name"])]
    static_bytes = sum(t["byte_length"] for t in static_tensors)
    routed_bytes = sum(t["byte_length"] for t in routed_tensors)

    print(f"Source shards:       {len(shards)} ({len(all_tensors)} total tensors)")
    print(f"Manifest SHA-256:    {manifest_sha}")
    print(f"Static tensors kept: {len(static_tensors)} ({static_bytes / (1<<30):.2f} GiB)")
    print(f"Routed tensors drop: {len(routed_tensors)} ({routed_bytes / (1<<30):.2f} GiB reclaimed)")

    if args.dry_run:
        return

    out_path = Path(args.dst)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    kv_key = b"moonshine.source_manifest_sha256"
    kv_val = manifest_sha.encode("ascii")
    extra_kv = (
        struct.pack("<Q", len(kv_key)) + kv_key +
        struct.pack("<I", GGUF_TYPE_STRING) +
        struct.pack("<Q", len(kv_val)) + kv_val
    )

    cur_off = 0
    for t in static_tensors:
        cur_off = ((cur_off + align - 1) // align) * align
        t["out_rel_off"] = cur_off
        cur_off += t["byte_length"]

    t0 = time.monotonic()
    with open(tmp_path, "wb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(static_tensors), n_kv0 + 1))
        out.write(raw_kv0)
        out.write(extra_kv)
        for t in static_tensors:
            nb = t["name"].encode("utf-8")
            out.write(struct.pack("<Q", len(nb)) + nb)
            out.write(struct.pack("<I", t["ndims"]))
            for d in t["ne"]:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<IQ", t["gtype"], t["out_rel_off"]))
        hdr_end = out.tell()
        data_off = ((hdr_end + align - 1) // align) * align
        if data_off > hdr_end:
            out.write(b"\x00" * (data_off - hdr_end))

        in_fds = [open(sp, "rb") for sp in shards]
        try:
            buf_sz = 64 * 1024 * 1024
            for t in static_tensors:
                target_pos = data_off + t["out_rel_off"]
                cur_pos = out.tell()
                if target_pos > cur_pos:
                    out.write(b"\x00" * (target_pos - cur_pos))
                inf = in_fds[t["shard"]]
                inf.seek(t["abs_off"])
                rem = t["byte_length"]
                while rem > 0:
                    chunk = inf.read(min(rem, buf_sz))
                    if not chunk:
                        raise IOError(f"short read on {t['name']}")
                    out.write(chunk)
                    rem -= len(chunk)
        finally:
            for inf in in_fds:
                inf.close()

    os.replace(tmp_path, out_path)
    dt = time.monotonic() - t0
    print(f"Wrote {out_path} ({out_path.stat().st_size / (1<<30):.2f} GiB) in {dt:.1f}s "
          f"({static_bytes / (1<<30) / max(dt, 1e-6):.2f} GiB/s)")

if __name__ == "__main__":
    main()
