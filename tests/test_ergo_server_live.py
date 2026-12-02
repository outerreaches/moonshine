#!/usr/bin/env python3
"""Live end-to-end M5 server qualification test against tools/ergo_server.

Verifies:
  1. Supervisor startup + /health profile + zero-swap (vm_swap_mib == 0)
  2. GET /v1/models
  3. Non-streaming POST /v1/chat/completions
  4. Streaming SSE POST /v1/chat/completions + in-RAM exact prefix reuse
  5. Control-thread responsiveness (/health < 200ms) + 503 slot_busy during GPU work
  6. Prompt-boundary disk prefix checkpoint reuse (prefix_disk_hits >= 1)
  7. HTTP error contracts (400 / 404 / 405)
  8. Clean SIGTERM shutdown via ergo_supervise.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


def http_json(port: int, method: str, path: str, body: dict | str | None = None, timeout: float = 60.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    payload = None
    if body is not None:
        payload = body.encode("utf-8") if isinstance(body, str) else json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        parsed = raw
    return resp.status, parsed


def http_sse(port: int, body: dict, timeout: float = 120.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = json.dumps(body).encode("utf-8")
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, f"expected 200 SSE, got {resp.status}"
    chunks = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s or s.startswith(":"):
            continue
        if s == "data: [DONE]":
            saw_done = True
            break
        if s.startswith("data: "):
            chunks.append(json.loads(s[6:]))
    conn.close()
    return chunks, saw_done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--supervisor", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--index", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--mzg2", default=None)
    ap.add_argument("--manifest-sha256", default=None)
    ap.add_argument("--partial", type=int, default=5)
    ap.add_argument("--port", type=int, default=18089)
    args = ap.parse_args()

    prefix_dir = tempfile.mkdtemp(prefix="ergo_srv_prefix_")
    srv_cmd = [
        args.server,
        "--root", args.root,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--context", "4096",
        "--chunk", "16",
        "--cache-slots", "32",
        "--prefix-dir", prefix_dir,
        "--no-pre-touch",
    ]
    if args.partial > 0:
        srv_cmd += ["--partial", str(args.partial)]
    if args.index:
        srv_cmd += ["--index", args.index]
    if args.tokenizer:
        srv_cmd += ["--tokenizer", args.tokenizer]
    if args.mzg2:
        srv_cmd += ["--mzg2", args.mzg2, "--manifest-sha256", args.manifest_sha256]

    expect = "mzg2=true,cache_slots=32" if args.mzg2 else "cache_slots=32"
    sup_cmd = [
        sys.executable,
        args.supervisor,
        "--port", str(args.port),
        "--restarts", "0",
        "--max-swap-mib", "0.0",
        "--expect-profile", expect,
        "--",
    ] + srv_cmd

    proc = subprocess.Popen(sup_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # 1. Wait for /health ready.
        deadline = time.monotonic() + 120.0
        health = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"supervisor exited early ({proc.returncode}):\n{out}")
            try:
                st, data = http_json(args.port, "GET", "/health", timeout=2.0)
                if st == 200 and isinstance(data, dict) and data.get("ready") is True:
                    health = data
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert health is not None, "server did not become ready"
        assert health["vm_swap_mib"] == 0.0, f"nonzero swap: {health['vm_swap_mib']}"
        print(f"[1] /health ready OK: layers={health['active_layers']} mzg2={health['mzg2']} swap={health['vm_swap_mib']} MiB")

        # 2. GET /v1/models
        st, models = http_json(args.port, "GET", "/v1/models")
        assert st == 200 and models["data"][0]["id"] == "Amazon-FMR/Ergo", f"bad /v1/models: {st} {models}"
        print("[2] GET /v1/models OK")

        # 3. Non-streaming completion (> 64 tokens so prompt-boundary disk checkpoint is saved!)
        long_sys = "You are a precise systems engineer working on ROCm unified memory inference. " * 6
        base_msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Summarize how io_uring QD2 overlaps with GPU decode."},
        ]
        st, comp = http_json(args.port, "POST", "/v1/chat/completions", {
            "model": "Amazon-FMR/Ergo",
            "messages": base_msgs,
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": False,
        })
        assert st == 200, f"non-stream failed: {st} {comp}"
        assert comp["object"] == "chat.completion"
        assert comp["choices"][0]["finish_reason"] in ("stop", "length", "tool_calls")
        p_toks = comp["usage"]["prompt_tokens"]
        assert p_toks >= 64, f"expected >=64 prompt tokens, got {p_toks}"
        assert comp["usage"]["completion_tokens"] == 6
        print(f"[3] Non-stream completion OK: prompt={p_toks} comp={comp['usage']['completion_tokens']} cached={comp['usage']['prompt_tokens_details']['cached_tokens']}")

        # 4. Streaming SSE on same prompt -> MUST trigger in-RAM prefix reuse!
        chunks, saw_done = http_sse(args.port, {
            "model": "Amazon-FMR/Ergo",
            "messages": base_msgs,
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": True,
        })
        assert saw_done and len(chunks) >= 2, f"incomplete SSE: done={saw_done} len={len(chunks)}"
        final_chunk = chunks[-1]
        assert final_chunk["choices"][0]["finish_reason"] in ("stop", "length", "tool_calls")
        cached_ram = final_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert cached_ram == p_toks - 1, f"expected in-RAM reuse {p_toks - 1}, got {cached_ram}"
        print(f"[4] Streaming SSE + in-RAM prefix reuse OK: frames={len(chunks)} cached={cached_ram}/{p_toks}")

        # 5. Concurrent 503 slot_busy + non-blocking /health during active inference
        slow_res = {}
        def run_slow():
            slow_res["val"] = http_json(args.port, "POST", "/v1/chat/completions", {
                "model": "Amazon-FMR/Ergo",
                "messages": [{"role": "user", "content": "Count from 1 to 20."}],
                "max_tokens": 14,
                "temperature": 0.0,
                "stream": False,
            })

        th = threading.Thread(target=run_slow)
        th.start()
        # Wait until /health reports inflight=true.
        saw_inflight = False
        busy_status = None
        busy_body = None
        for _ in range(40):
            t0 = time.monotonic()
            hst, hdata = http_json(args.port, "GET", "/health", timeout=2.0)
            lat_ms = (time.monotonic() - t0) * 1000.0
            assert hst == 200 and lat_ms < 200.0, f"/health blocked: {hst} {lat_ms:.1f}ms"
            if hdata.get("inflight"):
                saw_inflight = True
                busy_status, busy_body = http_json(args.port, "POST", "/v1/chat/completions", {
                    "model": "Amazon-FMR/Ergo",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2,
                }, timeout=5.0)
                break
            time.sleep(0.05)
        th.join(timeout=60.0)
        assert saw_inflight, "did not observe inflight=true"
        assert busy_status == 503 and busy_body["error"]["code"] == "slot_busy", \
            f"expected 503 slot_busy, got {busy_status} {busy_body}"
        assert slow_res["val"][0] == 200, f"slow request failed: {slow_res}"
        print("[5] Concurrent control-thread /health + 503 slot_busy OK")

        # 6. Disk prompt-boundary prefix checkpoint reuse!
        # Live KV now holds the short "Count from 1 to 20." prompt (0 overlap with base_msgs).
        # Extending base_msgs MUST hit the disk checkpoint saved in step [3]!
        followup_msgs = base_msgs + [
            {"role": "assistant", "content": "Sure."},
            {"role": "user", "content": "Now explain MZG2."},
        ]
        st, comp2 = http_json(args.port, "POST", "/v1/chat/completions", {
            "model": "Amazon-FMR/Ergo",
            "messages": followup_msgs,
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
        })
        assert st == 200, f"disk-prefix request failed: {st} {comp2}"
        _, h2 = http_json(args.port, "GET", "/health")
        assert h2["prefix_disk_hits"] >= 1, f"expected prefix_disk_hits >= 1, got {h2}"
        assert comp2["usage"]["prompt_tokens_details"]["cached_tokens"] == p_toks, \
            f"expected disk cached_tokens == {p_toks}, got {comp2['usage']}"
        print(f"[6] Disk prompt-boundary prefix reuse OK: disk_hits={h2['prefix_disk_hits']} cached={comp2['usage']['prompt_tokens_details']['cached_tokens']}/{comp2['usage']['prompt_tokens']}")

        # 7. HTTP error contracts (400 / 404 / 405)
        st400, _ = http_json(args.port, "POST", "/v1/chat/completions", "{bad json")
        st404, _ = http_json(args.port, "GET", "/v1/nonexistent")
        st405, _ = http_json(args.port, "GET", "/v1/chat/completions")
        assert st400 == 400 and st404 == 404 and st405 == 405, \
            f"bad error statuses: {st400}, {st404}, {st405}"
        print("[7] HTTP 400/404/405 contracts OK")

        # 8. Clean SIGTERM shutdown via supervisor
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=30.0)
        assert rc == 0, f"expected clean exit 0, got {rc}"
        print("[8] Clean supervisor SIGTERM shutdown OK (rc=0, zero swap)")
        print("test_ergo_server_live: ALL 8 GATES PASSED")
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        shutil.rmtree(prefix_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
