#!/usr/bin/env python3
"""Independent PyTorch reference for Amazon-FMR/Ergo M3 single-layer parity.

Transcribed directly from HuggingFace transformers src/transformers/models/ergo/
modeling_ergo.py + conversion_mapping.py, with exact OCP MXFP4 dequantization
(low nibble = even index, high nibble = odd index, UE8M0 group-32).
"""

import argparse
import json
import math
import os
import struct
import numpy as np
import torch
import torch.nn.functional as F

MXFP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def read_st_header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        return 8 + n, hdr


def load_tensor(path: str, base: int, hdr: dict, name: str) -> torch.Tensor:
    meta = hdr[name]
    off0, off1 = meta["data_offsets"]
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    with open(path, "rb") as f:
        f.seek(base + off0)
        raw = f.read(off1 - off0)
    if dtype == "F32":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(u16).view(torch.bfloat16).reshape(shape)
    if dtype == "U8":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(shape)
    raise ValueError(f"unsupported dtype {dtype}")


def load_expert_mxfp4_bf16(path: str, base: int, hdr: dict,
                           w_name: str, s_name: str, expert: int) -> torch.Tensor:
    """Dequantize one routed expert [out, in/2] + [out, in/32] -> BF16 [out, in]."""
    wm = hdr[w_name]
    sm = hdr[s_name]
    _, out_dim, in_half = wm["shape"]
    _, _, groups = sm["shape"]
    w_eb = out_dim * in_half
    s_eb = out_dim * groups
    with open(path, "rb") as f:
        f.seek(base + wm["data_offsets"][0] + expert * w_eb)
        packed = np.frombuffer(f.read(w_eb), dtype=np.uint8).reshape(out_dim, in_half)
        f.seek(base + sm["data_offsets"][0] + expert * s_eb)
        scales = np.frombuffer(f.read(s_eb), dtype=np.uint8).reshape(out_dim, groups)

    lo = torch.from_numpy((packed & 0x0F).copy()).long()
    hi = torch.from_numpy((packed >> 4).copy()).long()
    nib = torch.empty((out_dim, in_half * 2), dtype=torch.long)
    nib[:, 0::2] = lo
    nib[:, 1::2] = hi
    vals = MXFP4_LUT[nib]

    s_u32 = np.where(scales == 0, np.uint32(0x00400000), scales.astype(np.uint32) << 23)
    s_f32 = torch.from_numpy(s_u32.view(np.float32).copy()).repeat_interleave(32, dim=1)
    return (vals * s_f32).to(torch.bfloat16)


def ergo_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    out = F.rms_norm(x.float(), w.shape, w.float(), eps)
    return out.to(x.dtype)


def ergo_residual_gate(normed_branch: torch.Tensor, residual: torch.Tensor,
                       scale: torch.Tensor) -> torch.Tensor:
    w = scale.float()
    b = w.sigmoid()
    r = torch.sqrt(1.0 + b) * torch.exp(-0.5 * F.softplus(w))
    return b * normed_branch + r * residual


def apply_gptj_rope(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor,
                    theta: float = 1_000_000.0):
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions[:, None].double() * inv_freq[None, :].double()
    emb = torch.repeat_interleave(freqs, 2, dim=-1)
    cos = emb.cos().float()[:, None, :]  # [T, 1, D]
    sin = emb.sin().float()[:, None, :]

    def rot_half(x):
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack([-x2, x1], dim=-1).flatten(-2)

    q_out = (q.float() * cos + rot_half(q.float()) * sin).to(q.dtype)
    k_out = (k.float() * cos + rot_half(k.float()) * sin).to(k.dtype)
    return q_out, k_out


def run_layer(root: str, layer: int, hidden_f32: torch.Tensor, positions: torch.Tensor):
    shard = os.path.join(root, f"model-{layer + 2:05d}-of-00065.safetensors")
    base, hdr = read_st_header(shard)
    p = f"layers.{layer}"
    is_global = ((layer + 1) % 4) == 0
    is_dense = (layer == 0)

    attn_norm_w = load_tensor(shard, base, hdr, f"{p}.attention_norm.weight")
    q_norm_w = load_tensor(shard, base, hdr, f"{p}.attention.q_norm.weight")
    k_norm_w = load_tensor(shard, base, hdr, f"{p}.attention.k_norm.weight")
    wqkv = load_tensor(shard, base, hdr, f"{p}.attention.wqkv.weight")
    wo = load_tensor(shard, base, hdr, f"{p}.attention.wo.weight")
    post_attn_norm_w = load_tensor(shard, base, hdr, f"{p}.post_attention_norm.weight")
    post_attn_res = load_tensor(shard, base, hdr, f"{p}.post_attention_residual.scale")
    ffn_norm_w = load_tensor(shard, base, hdr, f"{p}.ffn_norm.weight")
    post_ffn_norm_w = load_tensor(shard, base, hdr, f"{p}.post_ffn_norm.weight")
    post_ffn_res = load_tensor(shard, base, hdr, f"{p}.post_ffn_residual.scale")

    T = hidden_f32.shape[0]
    residual = hidden_f32
    x_bf16 = ergo_rms_norm(hidden_f32, attn_norm_w).to(torch.bfloat16)

    qkv = F.linear(x_bf16, wqkv).view(T, 80, 128)
    q, k, v = qkv.split((64, 8, 8), dim=1)
    q = ergo_rms_norm(q, q_norm_w)
    k = ergo_rms_norm(k, k_norm_w)
    if not is_global:
        q, k = apply_gptj_rope(q, k, positions)

    # Eager causal GQA attention (T <= 512 so SWA == causal)
    q_t = q.transpose(0, 1)  # [64, T, 128]
    k_t = k.transpose(0, 1).repeat_interleave(8, dim=0)  # [64, T, 128]
    v_t = v.transpose(0, 1).repeat_interleave(8, dim=0)
    scores = torch.matmul(q_t.float(), k_t.float().transpose(-1, -2)) * (128.0 ** -0.5)
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    probs = F.softmax(scores + mask, dim=-1, dtype=torch.float32).to(torch.bfloat16)
    attn_out = torch.matmul(probs.float(), v_t.float()).to(torch.bfloat16)
    attn_out = attn_out.transpose(0, 1).contiguous().view(T, 8192)
    attn_out = F.linear(attn_out, wo)

    post_a = ergo_rms_norm(attn_out.float(), post_attn_norm_w)
    hidden = ergo_residual_gate(post_a, residual, post_attn_res)

    residual = hidden
    x_ffn = ergo_rms_norm(hidden, ffn_norm_w).to(torch.bfloat16)

    route_info = None
    if is_dense:
        up_w = load_tensor(shard, base, hdr, f"{p}.feed_forward.up.weight")
        down_w = load_tensor(shard, base, hdr, f"{p}.feed_forward.down.weight")
        mid = F.relu(F.linear(x_ffn, up_w).float()).square().to(torch.bfloat16)
        ffn_out = F.linear(mid, down_w)
    else:
        gate_k = load_tensor(shard, base, hdr, f"{p}.feed_forward.gate_kernel")  # [8192, 256]
        rbias = load_tensor(shard, base, hdr, f"{p}.feed_forward.router_bias")   # [256]
        exp_norm = load_tensor(shard, base, hdr, f"{p}.feed_forward.expert_output_norm.scale")
        sh_up = load_tensor(shard, base, hdr, f"{p}.feed_forward.shared_up_proj")     # [in, out]
        sh_dn = load_tensor(shard, base, hdr, f"{p}.feed_forward.shared_down_proj")   # [in, out]
        sh_norm = load_tensor(shard, base, hdr, f"{p}.feed_forward.shared_expert_output_norm.scale")

        # Router logits in F32 (matching modeling_ergo.py ErgoLinearWithFP32Output)
        rlogits = F.linear(x_ffn.float(), gate_k.T.float())  # [T, 256]
        rscores = rlogits.sigmoid()
        topk_idx = (rscores + rbias[None, :]).topk(8, dim=-1, sorted=True).indices
        topk_w = rscores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * (8.0 ** 0.5)
        topk_w = topk_w.to(torch.bfloat16).float()

        # Sort per token by ascending expert ID for reporting parity
        routed_out = torch.zeros((T, 8192), dtype=torch.float32)
        unique_e = sorted(set(topk_idx.reshape(-1).tolist()))
        up_cache = {}
        dn_cache = {}
        for e in unique_e:
            up_cache[e] = load_expert_mxfp4_bf16(
                shard, base, hdr, f"{p}.feed_forward.up_proj",
                f"{p}.feed_forward.up_proj_scale", e)
            dn_cache[e] = load_expert_mxfp4_bf16(
                shard, base, hdr, f"{p}.feed_forward.down_proj",
                f"{p}.feed_forward.down_proj_scale", e)

        route_info = []
        for t in range(T):
            pairs = sorted(zip(topk_idx[t].tolist(), topk_w[t].tolist()))
            route_info.append(pairs)
            xt = x_ffn[t:t + 1]
            for e, w in pairs:
                h_e = F.relu(F.linear(xt, up_cache[e]).float()).square().to(torch.bfloat16)
                o_e = F.linear(h_e, dn_cache[e])
                o_e = ergo_rms_norm(o_e, exp_norm[e])
                routed_out[t] += o_e[0].float() * w

        routed_bf16 = routed_out.to(torch.bfloat16)
        # Shared expert: checkpoint weights are [in, out], so transpose for F.linear
        sh_h = F.relu(F.linear(x_ffn, sh_up.T).float()).square().to(torch.bfloat16)
        sh_o = ergo_rms_norm(F.linear(sh_h, sh_dn.T), sh_norm)
        ffn_out = (routed_bf16.float() + sh_o.float()).to(torch.bfloat16)

    post_f = ergo_rms_norm(ffn_out.float(), post_ffn_norm_w)
    out = ergo_residual_gate(post_f, residual, post_ffn_res)
    return out, route_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Fixed 4-token prompt ("System<ctrl0>You are")
    tokens = [4536, 7, 3630, 711]
    s1 = os.path.join(args.root, "model-00001-of-00065.safetensors")
    b1, h1 = read_st_header(s1)
    # Read just the 4 embedding rows (avoid loading 8 GB into Python!)
    emb_off = b1 + h1["tok_embeddings.weight"]["data_offsets"][0]
    embs = []
    with open(s1, "rb") as f:
        for tid in tokens:
            f.seek(emb_off + tid * 8192 * 4)
            embs.append(np.frombuffer(f.read(8192 * 4), dtype=np.float32).copy())
    hidden = torch.from_numpy(np.stack(embs, axis=0))  # [4, 8192] F32
    pos = torch.arange(len(tokens), dtype=torch.long)

    print("Running HF PyTorch reference: L0 (dense SWA) -> L1 (MoE SWA) -> L3 (MoE Global NoPE)...")
    h0, _ = run_layer(args.root, 0, hidden, pos)
    h1_out, r1 = run_layer(args.root, 1, h0, pos)
    h3_out, r3 = run_layer(args.root, 3, h1_out, pos)

    # Final norm + small slice of lm_head (first 256 vocab rows) to verify norm+output.weight
    norm_w = load_tensor(s1, b1, h1, "norm.weight")
    h_final = ergo_rms_norm(h3_out, norm_w).to(torch.bfloat16)
    out_off = b1 + h1["output.weight"]["data_offsets"][0]
    with open(s1, "rb") as f:
        f.seek(out_off)
        head256 = torch.from_numpy(
            np.frombuffer(f.read(256 * 8192 * 2), dtype=np.uint16).copy()
        ).view(torch.bfloat16).reshape(256, 8192)
    logits256 = F.linear(h_final.float(), head256.float())

    np.savez(
        args.out,
        tokens=np.array(tokens, dtype=np.int64),
        h0=h0.numpy(),
        h1=h1_out.numpy(),
        h3=h3_out.numpy(),
        logits256=logits256.numpy(),
        r1_ids=np.array([[e for e, _ in row] for row in r1], dtype=np.int32),
        r1_w=np.array([[w for _, w in row] for row in r1], dtype=np.float32),
        r3_ids=np.array([[e for e, _ in row] for row in r3], dtype=np.int32),
        r3_w=np.array([[w for _, w in row] for row in r3], dtype=np.float32),
    )
    print("Reference saved to", args.out)
    print("  L0 norm:", float(h0[-1].norm()), "L1 norm:", float(h1_out[-1].norm()),
          "L3 norm:", float(h3_out[-1].norm()))
    print("  L1 routes tok[-1]:", r1[-1])
    print("  L3 routes tok[-1]:", r3[-1])


if __name__ == "__main__":
    main()
