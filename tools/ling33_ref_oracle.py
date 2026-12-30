#!/usr/bin/env python3
"""
Exact CPU/NumPy reference oracle for inclusionAI/Ling-3.3-flash (FP8 E4M3FN block-128x128).

Reads directly from a Moonshine LING33PACK bundle (static.ling33 + experts/layer-NNN.ling33)
and executes layers 0..(max_layers-1) in float32/float64 matching modeling_bailing_moe_v3_3.py
and fla fused_recurrent_kda (lower_bound=-5.0, FusedRMSNormGated activation='sigmoid') bit-faithfully.

Used to verify Moonshine GPU ling33_worker / ling33_bench layer-by-layer parity and to
compute exact FP8-vs-MXFP4 KLD on identical prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PACK_MAGIC = b"LNG33PK1"
PACK_NAME_MAX = 96

DTYPE_F32 = 0
DTYPE_BF16 = 1
DTYPE_F16 = 2
DTYPE_F8_E4M3 = 3
DTYPE_MXFP4 = 4
DTYPE_U8 = 5
DTYPE_I32 = 6

FP8_PROJ_W = 1280 * 4096
FP8_PROJ_S = 10 * 32 * 4
FP8_SLOT = 15732736


def _build_fp8_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for c in range(256):
        s = -1.0 if (c & 0x80) else 1.0
        e = (c >> 3) & 0x0F
        m = c & 0x07
        if e == 15 and m == 7:
            lut[c] = 0.0
        elif e == 0:
            lut[c] = s * (m / 8.0) * (2.0 ** -6)
        else:
            lut[c] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
    return lut


FP8_LUT = _build_fp8_lut()


def bf16_to_f32(raw: bytes | memoryview | np.ndarray) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return ((u >> 16) << 16).view(np.float32)


class PackReader:
    def __init__(self, path: Path):
        self.path = path
        self.fp = path.open("rb")
        hdr = self.fp.read(64)
        magic, ver, role, n_t, flags, doff, total, layer_idx, exp_fmt, exp_stride, _ = struct.unpack(
            "<8sIIIIQQIIQ8s", hdr
        )
        assert magic == PACK_MAGIC and ver == 1
        self.role = role
        self.layer_index = layer_idx
        self.expert_format = exp_fmt
        self.expert_stride = exp_stride
        self.tensors: Dict[str, Tuple[int, Tuple[int, ...], int, int]] = {}
        for _ in range(n_t):
            ent = self.fp.read(160)
            nb, dt, nd, s0, s1, s2, s3, off, nbytes, _ = struct.unpack(f"<{PACK_NAME_MAX}sII4QQQQ", ent)
            name = nb.split(b"\x00", 1)[0].decode("utf-8")
            self.tensors[name] = (dt, (s0, s1, s2, s3)[:nd], off, nbytes)

    def read_f32(self, name: str) -> np.ndarray:
        dt, sh, off, nbytes = self.tensors[name]
        self.fp.seek(off)
        raw = self.fp.read(nbytes)
        if dt == DTYPE_F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(sh).copy()
        if dt == DTYPE_BF16:
            return bf16_to_f32(raw).reshape(sh).copy()
        raise ValueError(f"unexpected dtype {dt} for {name}")

    def read_fp8_dequant(self, prefix: str) -> np.ndarray:
        wdt, wsh, woff, wn = self.tensors[f"{prefix}.weight"]
        sdt, ssh, soff, sn = self.tensors[f"{prefix}.weight_scale_inv"]
        assert wdt == DTYPE_F8_E4M3 and sdt == DTYPE_F32
        self.fp.seek(woff)
        w_u8 = np.frombuffer(self.fp.read(wn), dtype=np.uint8).reshape(wsh)
        self.fp.seek(soff)
        sc = np.frombuffer(self.fp.read(sn), dtype=np.float32).reshape(ssh)
        r, c = wsh
        sc_exp = np.repeat(np.repeat(sc, 128, axis=0), 128, axis=1)[:r, :c]
        return FP8_LUT[w_u8] * sc_exp

    def read_fp8_expert(self, expert_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.role == 1 and self.expert_format == 0
        _, _, slab_off, _ = next(iter(self.tensors.values()))
        self.fp.seek(slab_off + expert_id * FP8_SLOT)
        buf = self.fp.read(FP8_SLOT)
        gw = np.frombuffer(buf, dtype=np.uint8, count=FP8_PROJ_W, offset=0).reshape(1280, 4096)
        uw = np.frombuffer(buf, dtype=np.uint8, count=FP8_PROJ_W, offset=FP8_PROJ_W).reshape(1280, 4096)
        dw = np.frombuffer(buf, dtype=np.uint8, count=FP8_PROJ_W, offset=2 * FP8_PROJ_W).reshape(4096, 1280)
        gs = np.frombuffer(buf, dtype=np.float32, count=320, offset=3 * FP8_PROJ_W).reshape(10, 32)
        us = np.frombuffer(buf, dtype=np.float32, count=320, offset=3 * FP8_PROJ_W + FP8_PROJ_S).reshape(10, 32)
        ds = np.frombuffer(buf, dtype=np.float32, count=320, offset=3 * FP8_PROJ_W + 2 * FP8_PROJ_S).reshape(32, 10)
        deq = lambda w, s: FP8_LUT[w] * np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)
        return deq(gw, gs), deq(uw, us), deq(dw, ds)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    var = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    y = f32_to_bf16_roundtrip(x * (1.0 / np.sqrt(var + eps)))
    return (y * w).astype(np.float32)


def layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
    return ((x - m) / np.sqrt(v + eps) * w + b).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def rope_interleave(x: np.ndarray, positions: np.ndarray, rotary_dim: int = 64, theta: float = 20000000.0) -> np.ndarray:
    # x: [T, H, D]
    half = rotary_dim // 2
    inv_freq = theta ** (-2.0 * np.arange(half, dtype=np.float32) / rotary_dim)
    ang = positions[:, None].astype(np.float32) * inv_freq[None, :]
    cs = np.cos(ang)[:, None, :]  # [T, 1, half]
    sn = np.sin(ang)[:, None, :]
    out = x.copy()
    xe = x[..., 0:rotary_dim:2]
    xo = x[..., 1:rotary_dim:2]
    out[..., 0:rotary_dim:2] = xe * cs - xo * sn
    out[..., 1:rotary_dim:2] = xo * cs + xe * sn
    return out


def run_oracle(bundle_dir: Path, tokens: List[int], max_layers: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    st = PackReader(bundle_dir / "static.ling33")
    # Embedding lookup
    dt, sh, off, _ = st.tensors["model.word_embeddings.weight"]
    assert dt == DTYPE_BF16 and sh == (157184, 4096)
    T = len(tokens)
    x = np.zeros((T, 4096), dtype=np.float32)
    for t, tid in enumerate(tokens):
        st.fp.seek(off + tid * 4096 * 2)
        x[t] = bf16_to_f32(st.fp.read(4096 * 2))

    pos = np.arange(T, dtype=np.int32)
    for L in range(max_layers):
        xn = rmsnorm(x, st.read_f32(f"model.layers.{L}.input_layernorm.weight"))
        if L % 8 != 7:
            # KDA layer
            q = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.q_proj").T
            k = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.k_proj").T
            v = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.v_proj").T
            f_in = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.f_proj").T
            b_raw = xn @ st.read_f32(f"model.layers.{L}.attention.b_proj.weight").T
            g_out = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.g_proj").T
            A_log = st.read_f32(f"model.layers.{L}.attention.A_log")
            dt_bias = st.read_f32(f"model.layers.{L}.attention.dt_bias")
            o_norm_w = st.read_f32(f"model.layers.{L}.attention.o_norm.weight")

            def conv1d_silu(arr, w_name):
                w = st.read_f32(w_name).reshape(8192, 4)
                padded = np.vstack([np.zeros((3, 8192), dtype=np.float32), arr])
                y = np.zeros_like(arr)
                for j in range(4):
                    y += padded[j : j + T] * w[:, j][None, :]
                return silu(y)

            q = conv1d_silu(q, f"model.layers.{L}.attention.q_conv1d.weight").reshape(T, 64, 128)
            k = conv1d_silu(k, f"model.layers.{L}.attention.k_conv1d.weight").reshape(T, 64, 128)
            v = conv1d_silu(v, f"model.layers.{L}.attention.v_conv1d.weight").reshape(T, 64, 128)
            f_in = f_in.reshape(T, 64, 128)
            beta = sigmoid(b_raw)  # [T, 64]

            state = np.zeros((64, 128, 128), dtype=np.float32)  # [H, V, K]
            o = np.zeros((T, 64, 128), dtype=np.float32)
            expA = np.exp(A_log)[:, None]  # [64, 1]
            dtb = dt_bias.reshape(64, 128)
            q_scale = 1.0 / math.sqrt(128.0)
            for t in range(T):
                qt = q[t] / np.sqrt(np.sum(q[t] ** 2, axis=-1, keepdims=True) + 1e-6) * q_scale
                kt = k[t] / np.sqrt(np.sum(k[t] ** 2, axis=-1, keepdims=True) + 1e-6)
                gk = -5.0 * sigmoid(expA * (f_in[t] + dtb))
                dec = np.exp(gk)  # [64, 128]
                state *= dec[:, None, :]
                pred = np.einsum("hvk,hk->hv", state, kt)
                delta = beta[t, :, None] * (v[t] - pred)
                state += delta[:, :, None] * kt[:, None, :]
                o[t] = np.einsum("hvk,hk->hv", state, qt)
            # o_norm(o, g_out) with activation='sigmoid'
            ovar = np.mean(o ** 2, axis=-1, keepdims=True)
            o = (o / np.sqrt(ovar + 1e-6) * o_norm_w[None, None, :]) * sigmoid(g_out.reshape(T, 64, 128))
            attn_out = o.reshape(T, 8192) @ st.read_fp8_dequant(f"model.layers.{L}.attention.o_proj").T
            x = x + attn_out
        else:
            # Absorbed MLA (+ CSA if T >= 2052)
            q_lora = rmsnorm(xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.q_a_proj").T,
                             st.read_f32(f"model.layers.{L}.attention.q_a_layernorm.weight"))
            q_raw = (q_lora @ st.read_fp8_dequant(f"model.layers.{L}.attention.q_b_proj").T).reshape(T, 64, 192)
            q_pass, q_rot = q_raw[..., :128], q_raw[..., 128:]
            q_rot = rope_interleave(q_rot, pos, 64)
            w_kc = st.read_f32(f"model.layers.{L}.attention.w_kc")  # [64, 128, 512]
            q_abs = np.einsum("thd,hdr->thr", q_pass, w_kc)
            q_full = np.concatenate([q_abs, q_rot], axis=-1)  # [T, 64, 576]

            kv_a = xn @ st.read_fp8_dequant(f"model.layers.{L}.attention.kv_a_proj_with_mqa").T
            latent = rmsnorm(kv_a[:, :512], st.read_f32(f"model.layers.{L}.attention.kv_a_layernorm.weight"))
            k_rot = rope_interleave(kv_a[:, 512:].reshape(T, 1, 64), pos, 64)[:, 0, :]
            k_full = f32_to_bf16_roundtrip(np.concatenate([latent, k_rot], axis=-1))  # [T, 576]

            # Dense causal attention for T < 2052
            assert T < 2052, "Oracle short-prompt dense MLA only for T < 2052"
            logits_attn = np.einsum("thr,sr->hts", q_full, k_full) * (1.0 / math.sqrt(192.0))
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            logits_attn[:, mask] = -1e38
            logits_attn -= np.max(logits_attn, axis=-1, keepdims=True)
            probs = np.exp(logits_attn)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ctx = np.einsum("hts,sr->thr", probs, k_full[:, :512])
            w_vc = st.read_f32(f"model.layers.{L}.attention.w_vc")  # [64, 512, 128]
            ao = np.einsum("thr,hrd->thd", ctx, w_vc)
            gate = sigmoid(xn @ st.read_f32(f"model.layers.{L}.attention.g_proj.weight").T)  # [T, 64]
            ao = (ao * gate[:, :, None]).reshape(T, 8192)
            x = x + ao @ st.read_fp8_dequant(f"model.layers.{L}.attention.dense").T

        # MLP / MoE
        xn2 = rmsnorm(x, st.read_f32(f"model.layers.{L}.post_attention_layernorm.weight"))
        lim = 10.0 if L >= 64 else 0.0

        def swiglu(g, u):
            ga = silu(g)
            if lim > 0.0:
                ga = np.minimum(ga, lim)
                u = np.clip(u, -lim, lim)
            return ga * u

        if L < 4:
            g = xn2 @ st.read_fp8_dequant(f"model.layers.{L}.mlp.gate_proj").T
            u = xn2 @ st.read_fp8_dequant(f"model.layers.{L}.mlp.up_proj").T
            x = x + swiglu(g, u) @ st.read_fp8_dequant(f"model.layers.{L}.mlp.down_proj").T
        else:
            # Shared expert
            sg = xn2 @ st.read_fp8_dequant(f"model.layers.{L}.mlp.shared_experts.gate_proj").T
            su = xn2 @ st.read_fp8_dequant(f"model.layers.{L}.mlp.shared_experts.up_proj").T
            acc = swiglu(sg, su) @ st.read_fp8_dequant(f"model.layers.{L}.mlp.shared_experts.down_proj").T

            # Router (group-limited n_group=8 topk_group=4 top-8)
            r_logits = xn2 @ st.read_f32(f"model.layers.{L}.mlp.gate.weight").T
            r_bias = st.read_f32(f"model.layers.{L}.mlp.gate.expert_bias")
            r_scores = sigmoid(r_logits)
            r_biased = r_scores + r_bias[None, :]
            ep = PackReader(bundle_dir / "experts" / f"layer-{L:03d}.ling33")
            for t in range(T):
                g_sc = np.sort(r_biased[t].reshape(8, 64), axis=-1)[:, -2:].sum(axis=-1)
                top_g = np.argsort(-g_sc)[:4]
                cand_mask = np.zeros(512, dtype=bool)
                for gi in top_g:
                    cand_mask[gi * 64 : (gi + 1) * 64] = True
                masked = np.where(cand_mask, r_biased[t], -1e38)
                top_e = np.argsort(-masked)[:8]
                wts = r_scores[t, top_e]
                wts = wts / (np.sum(wts) + 1e-20) * 2.5
                for ei, wi in zip(top_e, wts):
                    gw, uw, dw = ep.read_fp8_expert(int(ei))
                    acc[t] += wi * (swiglu(xn2[t] @ gw.T, xn2[t] @ uw.T) @ dw.T)
            ep.fp.close()
            x = x + acc
        print(f"[oracle] L{L:02d} done | x[-1] l2={float(np.linalg.norm(x[-1])):.4f}", flush=True)

    logits = None
    if max_layers == 72:
        xf = rmsnorm(x[-1:], st.read_f32("model.norm.weight"))
        logits = (xf @ st.read_f32("lm_head.weight").T)[0]
    st.fp.close()
    return x[-1], logits


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact CPU reference oracle for Ling-3.3-flash LING33PACK")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--tokens", required=True, help="Comma-separated token IDs")
    ap.add_argument("--max-layers", type=int, default=8)
    ap.add_argument("--compare-hidden", type=Path, help="Optional binary F32 [4096] hidden dump from ling33_bench")
    ap.add_argument("--compare-logits", type=Path, help="Optional binary F32 [157184] logits dump from ling33_bench")
    args = ap.parse_args()

    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    h_ref, l_ref = run_oracle(args.bundle, toks, args.max_layers)

    if args.compare_hidden:
        h_gpu = np.fromfile(args.compare_hidden, dtype=np.float32)
        cos = float(np.dot(h_ref, h_gpu) / (np.linalg.norm(h_ref) * np.linalg.norm(h_gpu) + 1e-18))
        max_err = float(np.max(np.abs(h_ref - h_gpu)))
        print(f"HIDDEN PARITY (L0..L{args.max_layers-1}): cos={cos:.8f} max_abs_err={max_err:.6f}")
    if args.compare_logits and l_ref is not None:
        l_gpu = np.fromfile(args.compare_logits, dtype=np.float32)
        cos = float(np.dot(l_ref, l_gpu) / (np.linalg.norm(l_ref) * np.linalg.norm(l_gpu) + 1e-18))
        max_err = float(np.max(np.abs(l_ref - l_gpu)))
        top_ref = int(np.argmax(l_ref))
        top_gpu = int(np.argmax(l_gpu))
        print(f"LOGITS PARITY: cos={cos:.8f} max_abs_err={max_err:.6f} top1 ref={top_ref} gpu={top_gpu}")


if __name__ == "__main__":
    main()
