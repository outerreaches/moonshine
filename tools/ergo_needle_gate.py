#!/usr/bin/env python3
"""Progressive long-context needle-in-a-haystack gate against live ergo_server.

Places a unique verbatim secret code well outside the 512-token SWA window
(at ~25% prompt depth) to verify both SWA-512 ring wrap and Global NoPE
long-range retrieval across 2K -> 8K -> 16K -> 32K -> 60K contexts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

HAYSTACK_SENTENCES = [
    "The coastal observatory logged steady barometric pressure across the northern ridge throughout the autumn survey.",
    "Archival ledgers from the municipal waterworks describe three limestone aqueducts renovated during the late nineteenth century.",
    "Botanical field notes catalogued forty-two alpine lichens thriving on granite outcrops above the timberline.",
    "Quarterly freight manifests recorded shipments of copper wire, optical glass, and kiln-dried cedar departing every Tuesday.",
    "Seismographs along the volcanic peninsula detected minor harmonic tremors consistent with seasonal groundwater recharge.",
    "The restoration committee commissioned hand-forged bronze hinges to match the original cathedral doors.",
    "Astronomical almanacs predicted clear viewing conditions for the occultation of Jupiter's easternmost moon.",
    "Hydrologists measured dissolved oxygen levels at twelve tributaries feeding the upper reservoir.",
]


def http_json(url: str, payload: dict | None = None, api_key: str = "", timeout: int = 1800) -> dict:
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is None:
        req = urllib.request.Request(url, headers=headers, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_haystack(approx_tokens: int, needle: str, depth_frac: float = 0.25) -> str:
    # ~18-20 tokens per sentence; build a deterministic varied haystack.
    n_sents = max(40, int(approx_tokens / 19))
    insert_idx = max(10, int(n_sents * depth_frac))
    lines = []
    for i in range(n_sents):
        if i == insert_idx:
            lines.append(
                f"IMPORTANT ARCHIVE RECORD: The verified vault access code for project Ergo is {needle}. "
                f"Remember this exact code: {needle}."
            )
        sent = HAYSTACK_SENTENCES[i % len(HAYSTACK_SENTENCES)]
        lines.append(f"[Entry {i + 1:05d}] {sent}")
    lines.append(
        "\nQuestion: What is the exact verified vault access code for project Ergo "
        "mentioned in the archive entries above? Reply with ONLY the code."
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Progressive context needle gate for ergo_server")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--targets", default="2048,8192,16384,32768,58000")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--enable-thinking", action="store_true")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    targets = [int(x.strip()) for x in args.targets.split(",") if x.strip()]

    health = http_json(f"{base}/health", api_key=args.api_key, timeout=30)
    print(f"[health] ready={health.get('ready')} layers={health.get('active_layers')} "
          f"context={health.get('context')} chunk={health.get('prefill_chunk')} swap_mib={health.get('vm_swap_mib')}")

    all_ok = True
    for idx, tgt in enumerate(targets):
        needle = f"ERGO-{3107 + idx * 173}-KESTREL-{904 + idx * 37}"
        prompt = build_haystack(tgt, needle, depth_frac=0.25)
        payload = {
            "model": "Amazon-FMR/Ergo",
            "messages": [
                {"role": "system", "content": "You are a precise assistant. Answer concisely and verbatim."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": args.enable_thinking},
        }
        t0 = time.monotonic()
        resp = http_json(f"{base}/v1/chat/completions", payload, api_key=args.api_key, timeout=3600)
        dt = time.monotonic() - t0
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
        usage = resp.get("usage", {})
        ptoks = usage.get("prompt_tokens", 0)
        ctoks = usage.get("completion_tokens", 0)
        hit = needle in content
        h2 = http_json(f"{base}/health", api_key=args.api_key, timeout=30)
        swap = h2.get("vm_swap_mib", -1.0)
        status = "PASS" if (hit and swap == 0.0) else "FAIL"
        print(f"[needle target={tgt:6d}] prompt_toks={ptoks:6d} gen={ctoks:3d} "
              f"wall={dt:6.2f}s swap={swap:.2f}MiB found={hit} => {status} | "
              f"reply={content.strip()[:120]!r}")
        if status != "PASS":
            all_ok = False
            break

    print(f"ergo_needle_gate: {'ALL PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
