#!/usr/bin/env python3
"""
moe_stage1d_codecs.py — Modified Stage 1d (Expert Adjudication 20) Zero-Pickle Full-Rank Wire Codecs.

Exact byte accounting convention (`d_model = 2048`, `8 B` `!HHBBH` frame header, all `g512` modes
carry `4 x 2 B = 8 B` FP16 dynamic group-512 scales on the wire; static per-channel RMS scales,
static zero-preserving symmetric non-uniform Lloyd-Max LUTs, and 0-byte Markov combine feedback live
on device in `.safetensors` and add `0 B` on the wire):
  - `fp16`                 : `4,096 B` payload / `4,104 B` framed
  - `int8_pktgain`         : `2,050 B` payload / `2,058 B` framed (`8 B` hdr + `2 B` FP16 gain + `2,048 B` INT8)
  - `int6_{uni,lut}_g512`  : `1,544 B` payload / `1,552 B` framed (`8 B` hdr + `8 B` g512 + `1,536 B` packed 6-bit)
  - `int5_{uni,lut}_g512`  : `1,288 B` payload / `1,296 B` framed (`8 B` hdr + `8 B` g512 + `1,280 B` packed 5-bit)
  - `int4_{amax,uni,lut}_g512`: `1,032 B` payload / `1,040 B` framed (`8 B` hdr + `8 B` g512 + `1,024 B` packed 4-bit)
  - `int3_{uni,lut}_g512`  :   `776 B` payload /   `784 B` framed (`8 B` hdr + `8 B` g512 +   `768 B` packed 3-bit)
  - `int2_{uni,lut}_g512`  :   `520 B` payload /   `528 B` framed (`8 B` hdr + `8 B` g512 +   `512 B` packed 2-bit)

Both uniform `[-M..0..+M]` (`M = 2^(b-1) - 1`) and symmetric non-uniform Lloyd-Max LUTs
(`[-c_{M}, ..., -c_1, 0.0, 0.0, +c_1, ..., +c_{M}]`) preserve exact `0.0` (preventing additive dither
noise across summed top-8 sparse SwiGLU expert outputs) and anchor per-group `fp16` `g512` scale
selection to `amax_g` (preventing SwiGLU outlier clipping while strictly minimizing group L2 error).
"""

from __future__ import annotations

import math
import os
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from moe_packet_codec import FRAME_HEADER_BYTES, FRAME_HEADER_FMT, file_stat_md5
from moe_stage1c_codecs import (
    CombineErrorFeedbackState,
    custom_packet_wire_accounting,
    pack_framed_perchannel_int8_packet,
    quantize_int4_group_tensor,
    unpack_framed_perchannel_int8_packet,
)

GROUP_SIZE_STAGE1D: int = 512

# L2-optimal FP16 group-scale clipping multipliers relative to (amax_g / max_level)
UNI_AMAX_CLIP_MULTS: Tuple[float, ...] = (0.52, 0.64, 0.75, 0.84, 0.91, 0.96, 1.00)
LUT_AMAX_CLIP_MULTS: Tuple[float, ...] = (0.68, 0.78, 0.87, 0.94, 1.00, 1.06, 1.14)


# ===========================================================================
# 1. Zero-Preserving Symmetric 1D Lloyd-Max Codebook Fitter (< 0.05 s)
# ===========================================================================

def make_default_uniform_lut(bits: int) -> torch.Tensor:
    """
    Construct a zero-preserving symmetric `2^bits`-entry codebook in `[-1, +1]`:
    `[-1.0, ..., -1/M, 0.0, 0.0, +1/M, ..., +1.0]` where `M = 2^(bits - 1) - 1`.
    """
    M = (1 << (int(bits) - 1)) - 1
    pos = torch.arange(1, M + 1, dtype=torch.float32) / float(max(1, M))
    lut = torch.cat([-pos.flip(0), torch.zeros(2, dtype=torch.float32), pos], dim=0)
    return lut.to(torch.float16).float()


@torch.no_grad()
def fit_symmetric_lloyd_max_lut(
    abs_amax_norm_samples_1d: torch.Tensor,  # 1D non-negative |w_g| / amax(w_g) in [0, 1]
    bits: int,
    n_iters: int = 60,
    tail_power: float = 2.4,
) -> torch.Tensor:
    """
    Fit a zero-preserving symmetric `2^bits`-entry non-uniform Lloyd-Max codebook
    `[-c_M, ..., -c_1, 0.0, 0.0, +c_1, ..., +c_M]` (`M = 2^(bits - 1) - 1`, centroid `0` pinned at `0.0`)
    on held-out calibration peak-normalized group magnitudes `|w_g| / amax(w_g) in [0, 1]`.
    Uses sorted prefix-sums (`O(M log N)` per iteration) for exact convergence in `< 1 ms`.
    """
    M = (1 << (int(bits) - 1)) - 1
    if M <= 1:
        return make_default_uniform_lut(bits)

    z = abs_amax_norm_samples_1d.detach().float().reshape(-1)
    z = z[torch.isfinite(z) & (z >= 0.0)]
    if z.numel() < M * 16:
        return make_default_uniform_lut(bits)

    z_sorted, _ = torch.sort(z)
    n = int(z_sorted.numel())
    z_cum = torch.zeros(n + 1, dtype=torch.float64)
    z_cum[1:] = torch.cumsum(z_sorted.double(), dim=0)

    # Tail-aware quantile initialization on [0, 1]
    ks = torch.arange(M, dtype=torch.float64)
    q_fracs = 1.0 - torch.pow(1.0 - (ks + 0.65) / (float(M) + 0.15), float(tail_power))
    q_idx = torch.clamp((q_fracs * (n - 1)).long(), 0, n - 1)
    pos = z_sorted[q_idx].double().clone()
    for j in range(M):
        floor_j = 1e-3 * (j + 1)
        if pos[j] < floor_j:
            pos[j] = floor_j
        if j > 0 and pos[j] <= pos[j - 1]:
            pos[j] = pos[j - 1] + 1e-3

    for _ in range(int(n_iters)):
        # Pinned centroid 0 at 0.0 -> first decision threshold is 0.5 * pos[0]
        all_c = torch.cat([torch.zeros(1, dtype=torch.float64), pos], dim=0)
        thresh = (0.5 * (all_c[:-1] + all_c[1:])).float()  # [M] thresholds
        splits = torch.searchsorted(z_sorted, thresh)      # [M] indices; < splits[0] maps to 0.0
        lo_ix = splits
        hi_ix = torch.cat([splits[1:], torch.tensor([n], dtype=torch.long)])
        counts = (hi_ix - lo_ix).double()
        sums = z_cum[hi_ix] - z_cum[lo_ix]
        valid = counts > 0
        pos_new = pos.clone()
        pos_new[valid] = sums[valid] / counts[valid]
        pos_new, _ = torch.sort(pos_new)
        if float((pos_new - pos).abs().max().item()) < 1e-7:
            pos = pos_new
            break
        pos = pos_new

    pos_f32 = pos.float().clamp(min=1e-4)
    lut = torch.cat([-pos_f32.flip(0), torch.zeros(2, dtype=torch.float32), pos_f32], dim=0)
    return lut.to(torch.float16).float()


# ===========================================================================
# 2. Bit-Exact Vectorized Zero-Preserving Uniform & LUT `g512` Quantizers
# ===========================================================================

def _quantize_uniform_g512_block(
    wg_3d: torch.Tensor,         # [N, n_g, g] float32 whitened
    bits: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-preserving uniform symmetric integer grid `q in [-M, ..., 0, ..., +M]` (`M = 2^(bits-1) - 1`,
    wire index `idx = q + M in [0 .. 2M]`) with L2-optimal `fp16` per-group dynamic scale `s_g`
    searched over `UNI_AMAX_CLIP_MULTS * (amax_g / M)`. Includes `1.00 * (amax_g / M)` so group L2
    error is guaranteed `<=` naive `amax` (`armA4`) on every single group!
    Returns `(w_deq [N, n_g, g] float32, idx_u8 [N, n_g, g] uint8, s_best_f16 [N, n_g] float16)`.
    """
    M = float((1 << (int(bits) - 1)) - 1)
    amax_g = wg_3d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)         # [N, n_g, 1]
    base_s = amax_g / M
    mult_t = torch.tensor(list(UNI_AMAX_CLIP_MULTS), dtype=torch.float32, device=wg_3d.device).reshape(1, 1, -1, 1)
    s_cands_f16 = (base_s.unsqueeze(2) * mult_t).to(torch.float16)          # [N, n_g, K_m, 1]
    s_cands = s_cands_f16.float().clamp(min=1e-7)

    w_exp = wg_3d.unsqueeze(2)                                              # [N, n_g, 1, g]
    q_c = torch.clamp(torch.round(w_exp / s_cands), -M, M)                  # [N, n_g, K_m, g]
    wh_c = q_c * s_cands
    errs = (w_exp - wh_c).pow(2).sum(dim=-1)                                # [N, n_g, K_m]
    best_m = errs.argmin(dim=-1)                                            # [N, n_g]

    N, n_g, g = wg_3d.shape
    flat_n = N * n_g
    K_m = len(UNI_AMAX_CLIP_MULTS)
    row_ix = torch.arange(flat_n, device=wg_3d.device)
    bm_flat = best_m.reshape(flat_n)
    s_best_f16 = s_cands_f16.reshape(flat_n, K_m)[row_ix, bm_flat].reshape(N, n_g)
    q_best = q_c.reshape(flat_n, K_m, g)[row_ix, bm_flat].reshape(N, n_g, g)
    w_deq = wh_c.reshape(flat_n, K_m, g)[row_ix, bm_flat].reshape(N, n_g, g)
    idx_u8 = (q_best + M).to(torch.uint8)
    return w_deq, idx_u8, s_best_f16


def _quantize_lut_g512_block(
    wg_3d: torch.Tensor,         # [N, n_g, g] float32 whitened
    lut_1d: torch.Tensor,        # [2^bits] sorted zero-preserving symmetric float32 LUT
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-preserving static symmetric non-uniform `2^bits`-entry LUT quantizer with L2-optimal
    `fp16` per-group dynamic scale `s_g` searched over `LUT_AMAX_CLIP_MULTS * (amax_g / c_max)`.
    Uses pure elementwise threshold comparisons (`(zn.unsqueeze(-1) > thresh).sum(-1)`) for 100%
    native MPS execution (zero CPU fallback). Note: `lut_1d` has `[..., -c_1, 0.0, 0.0, +c_1, ...]`,
    so `thresh` between `0.0` and `0.0` is `0.0`, mapping the entire deadzone `[-0.5*c_1, +0.5*c_1]`
    to exact `0.0`!
    """
    N, n_g, g = wg_3d.shape
    thresh = 0.5 * (lut_1d[:-1] + lut_1d[1:])                               # [2^bits - 1]
    c_max = float(lut_1d[-1].clamp(min=1e-4).item())
    amax_g = wg_3d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)         # [N, n_g, 1]
    base_s = amax_g / c_max

    best_err = torch.full((N, n_g), float("inf"), dtype=torch.float32, device=wg_3d.device)
    best_w = torch.empty_like(wg_3d)
    best_idx = torch.zeros((N, n_g, g), dtype=torch.uint8, device=wg_3d.device)
    best_s = torch.zeros((N, n_g), dtype=torch.float16, device=wg_3d.device)

    for gm in LUT_AMAX_CLIP_MULTS:
        sg_f16 = (base_s * float(gm)).to(torch.float16)                     # [N, n_g, 1]
        sg = sg_f16.float().clamp(min=1e-7)
        zn = wg_3d / sg                                                     # [N, n_g, g]
        idx = (zn.unsqueeze(-1) > thresh).sum(dim=-1)                       # [N, n_g, g] int64
        wh = lut_1d[idx] * sg                                               # [N, n_g, g]
        err = (wg_3d - wh).pow(2).sum(dim=-1)                               # [N, n_g]
        imp = err < best_err
        if bool(imp.any().item()):
            best_err = torch.where(imp, err, best_err)
            best_s = torch.where(imp, sg_f16.squeeze(-1), best_s)
            imp3 = imp.unsqueeze(-1)
            best_w = torch.where(imp3, wh, best_w)
            best_idx = torch.where(imp3, idx.to(torch.uint8), best_idx)

    return best_w, best_idx, best_s


# ===========================================================================
# 3. Bit-Packed Wire Framing (`8 B` `!HHBBH` Header + `8 B` `g512` Scales + Packed Bits)
# ===========================================================================

def _pack_bits_u8(idx_1d: np.ndarray, bits: int) -> bytes:
    dim = int(idx_1d.size)
    if bits == 2:
        assert dim % 4 == 0
        p = (idx_1d[0::4] | (idx_1d[1::4] << 2) | (idx_1d[2::4] << 4) | (idx_1d[3::4] << 6)).astype(np.uint8)
        return p.tobytes()
    if bits == 3:
        assert dim % 8 == 0
        g8 = idx_1d.astype(np.uint32).reshape(-1, 8)
        w24 = (
            g8[:, 0] | (g8[:, 1] << 3) | (g8[:, 2] << 6) | (g8[:, 3] << 9)
            | (g8[:, 4] << 12) | (g8[:, 5] << 15) | (g8[:, 6] << 18) | (g8[:, 7] << 21)
        )
        out = np.empty((dim // 8, 3), dtype=np.uint8)
        out[:, 0] = w24 & 0xFF
        out[:, 1] = (w24 >> 8) & 0xFF
        out[:, 2] = (w24 >> 16) & 0xFF
        return out.reshape(-1).tobytes()
    if bits == 4:
        assert dim % 2 == 0
        p = ((idx_1d[0::2] & 0x0F) | ((idx_1d[1::2] & 0x0F) << 4)).astype(np.uint8)
        return p.tobytes()
    if bits == 5:
        assert dim % 8 == 0
        g8 = idx_1d.astype(np.uint64).reshape(-1, 8)
        w40 = np.zeros(dim // 8, dtype=np.uint64)
        for j in range(8):
            w40 |= (g8[:, j] & np.uint64(0x1F)) << np.uint64(5 * j)
        out = np.empty((dim // 8, 5), dtype=np.uint8)
        for b_i in range(5):
            out[:, b_i] = ((w40 >> np.uint64(8 * b_i)) & np.uint64(0xFF)).astype(np.uint8)
        return out.reshape(-1).tobytes()
    if bits == 6:
        assert dim % 4 == 0
        g4 = idx_1d.astype(np.uint32).reshape(-1, 4)
        w24 = g4[:, 0] | (g4[:, 1] << 6) | (g4[:, 2] << 12) | (g4[:, 3] << 18)
        out = np.empty((dim // 4, 3), dtype=np.uint8)
        out[:, 0] = w24 & 0xFF
        out[:, 1] = (w24 >> 8) & 0xFF
        out[:, 2] = (w24 >> 16) & 0xFF
        return out.reshape(-1).tobytes()
    raise ValueError(f"Unsupported packed bit-width: {bits}")


def _unpack_bits_u8(buf: bytes, offset: int, dim: int, bits: int) -> np.ndarray:
    if bits == 2:
        packed = np.frombuffer(buf, dtype=np.uint8, count=dim // 4, offset=offset)
        idx = np.empty(dim, dtype=np.uint8)
        idx[0::4] = packed & 0x03
        idx[1::4] = (packed >> 2) & 0x03
        idx[2::4] = (packed >> 4) & 0x03
        idx[3::4] = (packed >> 6) & 0x03
        return idx
    if bits == 3:
        packed = np.frombuffer(buf, dtype=np.uint8, count=(dim // 8) * 3, offset=offset).reshape(-1, 3)
        w24 = packed[:, 0].astype(np.uint32) | (packed[:, 1].astype(np.uint32) << 8) | (packed[:, 2].astype(np.uint32) << 16)
        idx = np.empty((dim // 8, 8), dtype=np.uint8)
        for j in range(8):
            idx[:, j] = ((w24 >> (3 * j)) & 0x07).astype(np.uint8)
        return idx.reshape(dim)
    if bits == 4:
        packed = np.frombuffer(buf, dtype=np.uint8, count=dim // 2, offset=offset)
        idx = np.empty(dim, dtype=np.uint8)
        idx[0::2] = packed & 0x0F
        idx[1::2] = (packed >> 4) & 0x0F
        return idx
    if bits == 5:
        packed = np.frombuffer(buf, dtype=np.uint8, count=(dim // 8) * 5, offset=offset).reshape(-1, 5)
        w40 = np.zeros(dim // 8, dtype=np.uint64)
        for b_i in range(5):
            w40 |= packed[:, b_i].astype(np.uint64) << np.uint64(8 * b_i)
        idx = np.empty((dim // 8, 8), dtype=np.uint8)
        for j in range(8):
            idx[:, j] = ((w40 >> np.uint64(5 * j)) & np.uint64(0x1F)).astype(np.uint8)
        return idx.reshape(dim)
    if bits == 6:
        packed = np.frombuffer(buf, dtype=np.uint8, count=(dim // 4) * 3, offset=offset).reshape(-1, 3)
        w24 = packed[:, 0].astype(np.uint32) | (packed[:, 1].astype(np.uint32) << 8) | (packed[:, 2].astype(np.uint32) << 16)
        idx = np.empty((dim // 4, 4), dtype=np.uint8)
        for j in range(4):
            idx[:, j] = ((w24 >> (6 * j)) & 0x3F).astype(np.uint8)
        return idx.reshape(dim)
    raise ValueError(f"Unsupported packed bit-width: {bits}")


def pack_framed_g512_packet(
    v_1d: torch.Tensor,
    inv_rms_1d: torch.Tensor,
    bits: int,
    use_lut: bool,
    lut_1d: Optional[torch.Tensor] = None,
    group_size: int = GROUP_SIZE_STAGE1D,
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
) -> bytes:
    """
    Serialize a `[dim]` vector into an exact `8 B`-framed `b`-bit `g512` packet:
      `8 B header` + `(dim // group_size) * 2 B FP16 group scales` + `(dim * bits // 8) B packed indices`.
      At `dim = 2048, group_size = 512`:
        `bits=6` -> `1,552 B`; `bits=5` -> `1,296 B`; `bits=4` -> `1,040 B`; `bits=3` -> `784 B`; `bits=2` -> `528 B`.
    """
    w = (v_1d.detach().float() * inv_rms_1d.detach().float()).reshape(-1)
    dim = int(w.numel())
    g = min(int(group_size), dim)
    assert dim % g == 0
    n_g = dim // g
    wg = w.reshape(1, n_g, g)
    if use_lut:
        assert lut_1d is not None
        _, idx_u8, s_f16 = _quantize_lut_g512_block(wg, lut_1d)
    else:
        _, idx_u8, s_f16 = _quantize_uniform_g512_block(wg, bits=bits)

    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(
        FRAME_HEADER_FMT,
        int(req_id) & 0xFFFF,
        int(tok_pos) & 0xFFFF,
        layer_dir,
        int(expert_id) & 0xFF,
        dim,
    )
    scales_bytes = s_f16[0].detach().cpu().numpy().tobytes()
    payload_bits = _pack_bits_u8(idx_u8[0].detach().cpu().numpy().reshape(dim), bits=bits)
    return hdr + scales_bytes + payload_bits


def unpack_framed_g512_packet(
    pkt: bytes,
    rms_1d: torch.Tensor,
    bits: int,
    use_lut: bool,
    lut_1d: Optional[torch.Tensor] = None,
    group_size: int = GROUP_SIZE_STAGE1D,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, int], torch.Tensor]:
    """Deserialize an `8 B`-framed `b`-bit `g512` packet back into `(meta, v_hat [dim])`."""
    req_id, tok_pos, layer_dir, expert_id, dim = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    is_combine = bool(layer_dir & 0x80)
    layer_idx = int(layer_dir & 0x7F)
    g = min(int(group_size), dim)
    n_g = dim // g
    s_bytes = 2 * n_g
    scales_np = np.frombuffer(pkt, dtype=np.float16, count=n_g, offset=FRAME_HEADER_BYTES).astype(np.float32)
    idx_np = _unpack_bits_u8(pkt, offset=FRAME_HEADER_BYTES + s_bytes, dim=dim, bits=bits)

    scales_t = torch.from_numpy(scales_np).reshape(n_g, 1)
    idx_t = torch.from_numpy(idx_np.astype(np.int64)).reshape(n_g, g)
    if device is not None:
        scales_t = scales_t.to(device)
        idx_t = idx_t.to(device)

    if use_lut:
        assert lut_1d is not None
        vals = lut_1d[idx_t]
    else:
        M = float((1 << (int(bits) - 1)) - 1)
        vals = torch.clamp(idx_t.float() - M, -M, M)

    w_rec = (vals * scales_t).reshape(dim)
    v_rec = (w_rec * rms_1d.float()).to(dtype)
    meta = dict(req_id=req_id, tok_pos=tok_pos, layer_idx=layer_idx, expert_id=expert_id, is_combine=int(is_combine), dim=dim)
    return meta, v_rec


# ===========================================================================
# 4. Per-Layer Stage 1d Full-Rank Quantization & LUT Codec Module (Zero Pickle)
# ===========================================================================

class LayerStage1dQuantCodec(nn.Module):
    SUPPORTED_BITS: Tuple[int, ...] = (2, 3, 4, 5, 6)

    PAYLOAD_BYTES_BY_MODE: Dict[str, int] = {
        "int8_pktgain": 2050,
        "int6_uni_g512": 1544,
        "int6_lut_g512": 1544,
        "int5_uni_g512": 1288,
        "int5_lut_g512": 1288,
        "int4_amax_g512": 1032,
        "int4_uni_g512": 1032,
        "int4_lut_g512": 1032,
        "int3_uni_g512": 776,
        "int3_lut_g512": 776,
        "int2_uni_g512": 520,
        "int2_lut_g512": 520,
    }

    BITS_BY_MODE: Dict[str, int] = {
        "fp16": 16,
        "int8_pktgain": 8,
        "int6_uni_g512": 6,
        "int6_lut_g512": 6,
        "int5_uni_g512": 5,
        "int5_lut_g512": 5,
        "int4_amax_g512": 4,
        "int4_uni_g512": 4,
        "int4_lut_g512": 4,
        "int3_uni_g512": 3,
        "int3_lut_g512": 3,
        "int2_uni_g512": 2,
        "int2_lut_g512": 2,
    }

    CODEC_CODE_BY_MODE: Dict[str, int] = {
        "fp16": 0,
        "int8_pktgain": 80,
        "int6_uni_g512": 60,
        "int6_lut_g512": 61,
        "int5_uni_g512": 50,
        "int5_lut_g512": 51,
        "int4_amax_g512": 40,
        "int4_uni_g512": 41,
        "int4_lut_g512": 42,
        "int3_uni_g512": 30,
        "int3_lut_g512": 31,
        "int2_uni_g512": 20,
        "int2_lut_g512": 21,
    }

    def __init__(self, d_model: int, group_size: int = GROUP_SIZE_STAGE1D):
        super().__init__()
        self.d_model = int(d_model)
        self.group_size = min(int(group_size), int(d_model))
        assert self.d_model % self.group_size == 0
        self.register_buffer("disp_rms_scale", torch.ones(self.d_model, dtype=torch.float32))
        self.register_buffer("comb_rms_scale", torch.ones(self.d_model, dtype=torch.float32))
        for b in self.SUPPORTED_BITS:
            init_lut = make_default_uniform_lut(b)
            self.register_buffer(f"disp_lut_{b}b", init_lut.clone())
            self.register_buffer(f"comb_lut_{b}b", init_lut.clone())

    def payload_bytes_for_mode(self, mode: str) -> int:
        if mode == "fp16":
            return self.d_model * 2
        if mode == "int8_pktgain":
            return 2 + self.d_model
        bits = self.BITS_BY_MODE[mode]
        n_g = self.d_model // self.group_size
        return (2 * n_g) + ((self.d_model * bits) // 8)

    def set_calibrated_rms(self, disp_rms: torch.Tensor, comb_rms: torch.Tensor) -> None:
        self.disp_rms_scale.copy_(disp_rms.float().clamp(min=1e-5).to(torch.float16).float().clamp(min=1e-5))
        self.comb_rms_scale.copy_(comb_rms.float().clamp(min=1e-5).to(torch.float16).float().clamp(min=1e-5))

    def set_calibrated_lut(self, bits: int, disp_lut: torch.Tensor, comb_lut: torch.Tensor) -> None:
        getattr(self, f"disp_lut_{bits}b").copy_(disp_lut.float().to(torch.float16).float())
        getattr(self, f"comb_lut_{bits}b").copy_(comb_lut.float().to(torch.float16).float())

    def get_lut(self, bits: int, is_combine: bool) -> torch.Tensor:
        return getattr(self, f"{'comb' if is_combine else 'disp'}_lut_{bits}b")

    def _quantize_uni_g512_chunked(
        self,
        v: torch.Tensor,
        rms: torch.Tensor,
        bits: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = v.shape
        orig_dtype = v.dtype
        d = orig_shape[-1]
        n_g = d // self.group_size
        vf = v.reshape(-1, d).float()
        n_rows = int(vf.shape[0])
        chunk_rows = 128 if bits >= 5 else 512

        if n_rows <= chunk_rows:
            wg = (vf / rms).reshape(n_rows, n_g, self.group_size)
            w_deq, _, _ = _quantize_uniform_g512_block(wg, bits=bits)
            w_flat = w_deq.reshape(n_rows, d)
            return (w_flat * rms).reshape(orig_shape).to(orig_dtype), w_flat.reshape(orig_shape)

        v_out = torch.empty_like(vf, dtype=orig_dtype)
        w_out = torch.empty_like(vf, dtype=torch.float32)
        for s in range(0, n_rows, chunk_rows):
            e = min(n_rows, s + chunk_rows)
            wg = (vf[s:e] / rms).reshape(e - s, n_g, self.group_size)
            w_deq, _, _ = _quantize_uniform_g512_block(wg, bits=bits)
            w_flat = w_deq.reshape(e - s, d)
            v_out[s:e] = (w_flat * rms).to(orig_dtype)
            w_out[s:e] = w_flat
        return v_out.reshape(orig_shape), w_out.reshape(orig_shape)

    def _quantize_lut_g512_chunked(
        self,
        v: torch.Tensor,
        rms: torch.Tensor,
        bits: int,
        lut_1d: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = v.shape
        orig_dtype = v.dtype
        d = orig_shape[-1]
        n_g = d // self.group_size
        vf = v.reshape(-1, d).float()
        n_rows = int(vf.shape[0])
        chunk_rows = 128 if bits >= 5 else 512

        if n_rows <= chunk_rows:
            wg = (vf / rms).reshape(n_rows, n_g, self.group_size)
            w_deq, _, _ = _quantize_lut_g512_block(wg, lut_1d)
            w_flat = w_deq.reshape(n_rows, d)
            return (w_flat * rms).reshape(orig_shape).to(orig_dtype), w_flat.reshape(orig_shape)

        v_out = torch.empty_like(vf, dtype=orig_dtype)
        w_out = torch.empty_like(vf, dtype=torch.float32)
        for s in range(0, n_rows, chunk_rows):
            e = min(n_rows, s + chunk_rows)
            wg = (vf[s:e] / rms).reshape(e - s, n_g, self.group_size)
            w_deq, _, _ = _quantize_lut_g512_block(wg, lut_1d)
            w_flat = w_deq.reshape(e - s, d)
            v_out[s:e] = (w_flat * rms).to(orig_dtype)
            w_out[s:e] = w_flat
        return v_out.reshape(orig_shape), w_out.reshape(orig_shape)

    def _quant_dequant(self, v: torch.Tensor, mode: str, is_combine: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        rms = (self.comb_rms_scale if is_combine else self.disp_rms_scale).float()
        orig_dtype = v.dtype
        if mode == "int8_pktgain":
            vw = v.float() / rms
            gain = (vw.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0).to(torch.float16).float().clamp(min=1e-7)
            q = torch.clamp(torch.round(vw / gain), -127.0, 127.0)
            pkt_repr = q * gain
            return (pkt_repr * rms).to(orig_dtype), pkt_repr
        if mode == "int4_amax_g512":
            vw = v.float() / rms
            vw_q = quantize_int4_group_tensor(vw, group_size=self.group_size, ste=False)
            return (vw_q * rms).to(orig_dtype), vw_q
        if mode.endswith("_uni_g512"):
            bits = self.BITS_BY_MODE[mode]
            return self._quantize_uni_g512_chunked(v, rms=rms, bits=bits)
        if mode.endswith("_lut_g512"):
            bits = self.BITS_BY_MODE[mode]
            lut = self.get_lut(bits, is_combine=is_combine)
            return self._quantize_lut_g512_chunked(v, rms=rms, bits=bits, lut_1d=lut)
        raise ValueError(f"Unknown Stage 1d mode: {mode}")

    def forward_dispatch(self, x: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._quant_dequant(x, mode=mode, is_combine=False)

    def forward_combine(self, u: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._quant_dequant(u, mode=mode, is_combine=True)


# ===========================================================================
# 5. SafeTensors Persistence & On-Device Latency Benchmark (Zero Pickle)
# ===========================================================================

def save_stage1d_safetensors(
    path: str,
    codecs: Sequence[LayerStage1dQuantCodec],
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    tensors: Dict[str, torch.Tensor] = {}
    for li, cd in enumerate(codecs):
        p = f"stage1d.layer{li}"
        tensors[f"{p}.disp_rms_scale"] = cd.disp_rms_scale.detach().to(torch.float16).cpu().contiguous()
        tensors[f"{p}.comb_rms_scale"] = cd.comb_rms_scale.detach().to(torch.float16).cpu().contiguous()
        for b in LayerStage1dQuantCodec.SUPPORTED_BITS:
            tensors[f"{p}.disp_lut_{b}b"] = getattr(cd, f"disp_lut_{b}b").detach().to(torch.float16).cpu().contiguous()
            tensors[f"{p}.comb_lut_{b}b"] = getattr(cd, f"comb_lut_{b}b").detach().to(torch.float16).cpu().contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta_clean = {str(k): str(v) for k, v in (metadata or {}).items()}
    safetensors_save_file(tensors, path, metadata=meta_clean)
    return file_stat_md5(path)


def load_stage1d_safetensors(
    path: str,
    num_layers: int,
    d_model: int,
    device: torch.device,
    group_size: int = GROUP_SIZE_STAGE1D,
) -> nn.ModuleList:
    flat = safetensors_load_file(path, device="cpu")
    codecs = nn.ModuleList([LayerStage1dQuantCodec(d_model, group_size=group_size) for _ in range(num_layers)])
    for li in range(num_layers):
        p = f"stage1d.layer{li}"
        codecs[li].disp_rms_scale.data.copy_(flat[f"{p}.disp_rms_scale"].float())
        codecs[li].comb_rms_scale.data.copy_(flat[f"{p}.comb_rms_scale"].float())
        for b in LayerStage1dQuantCodec.SUPPORTED_BITS:
            dk = f"{p}.disp_lut_{b}b"
            ck = f"{p}.comb_lut_{b}b"
            if dk in flat and ck in flat:
                getattr(codecs[li], f"disp_lut_{b}b").data.copy_(flat[dk].float())
                getattr(codecs[li], f"comb_lut_{b}b").data.copy_(flat[ck].float())
    return codecs.to(device).eval()


def _sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _pct(vals: Sequence[float], q: float) -> float:
    s = sorted(float(v) for v in vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * (q / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return s[lo] if lo == hi else (s[lo] + (s[hi] - s[lo]) * (idx - lo))


@torch.no_grad()
def benchmark_stage1d_latency(
    codec_layer0: LayerStage1dQuantCodec,
    device: torch.device,
    n_warmup: int = 40,
    n_iters: int = 400,
) -> Dict[str, Any]:
    d_model = codec_layer0.d_model
    g_sz = codec_layer0.group_size
    x1 = torch.randn((1, d_model), dtype=torch.float16, device=device)
    u8 = torch.randn((8, d_model), dtype=torch.float16, device=device)
    inv_disp_rms = (1.0 / codec_layer0.disp_rms_scale).to(device)
    disp_rms = codec_layer0.disp_rms_scale.to(device)
    inv_comb_rms = (1.0 / codec_layer0.comb_rms_scale).to(device)
    comb_rms = codec_layer0.comb_rms_scale.to(device)

    lut4_d = codec_layer0.get_lut(4, is_combine=False).to(device)
    lut5_d = codec_layer0.get_lut(5, is_combine=False).to(device)
    lut6_d = codec_layer0.get_lut(6, is_combine=False).to(device)
    lut3_c = codec_layer0.get_lut(3, is_combine=True).to(device)

    specs: List[Tuple[str, int, Any, Any, Any]] = [
        (
            "int8_pktgain_2058B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int8_pktgain"),
            lambda it: pack_framed_perchannel_int8_packet(x1[0], inv_disp_rms, with_pkt_gain=True, tok_pos=it),
            lambda pkt: unpack_framed_perchannel_int8_packet(pkt, disp_rms, with_pkt_gain=True, device=device)[1],
            lambda: codec_layer0.forward_dispatch(u8, mode="int8_pktgain")[0],
        ),
        (
            "int6_lut_g512_1552B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int6_lut_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_disp_rms, bits=6, use_lut=True, lut_1d=lut6_d, group_size=g_sz, tok_pos=it),
            lambda pkt: unpack_framed_g512_packet(pkt, disp_rms, bits=6, use_lut=True, lut_1d=lut6_d, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_dispatch(u8, mode="int6_lut_g512")[0],
        ),
        (
            "int5_lut_g512_1296B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int5_lut_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_disp_rms, bits=5, use_lut=True, lut_1d=lut5_d, group_size=g_sz, tok_pos=it),
            lambda pkt: unpack_framed_g512_packet(pkt, disp_rms, bits=5, use_lut=True, lut_1d=lut5_d, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_dispatch(u8, mode="int5_lut_g512")[0],
        ),
        (
            "int4_lut_g512_1040B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int4_lut_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_disp_rms, bits=4, use_lut=True, lut_1d=lut4_d, group_size=g_sz, tok_pos=it),
            lambda pkt: unpack_framed_g512_packet(pkt, disp_rms, bits=4, use_lut=True, lut_1d=lut4_d, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_dispatch(u8, mode="int4_lut_g512")[0],
        ),
        (
            "int4_uni_g512_1040B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int4_uni_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_disp_rms, bits=4, use_lut=False, group_size=g_sz, tok_pos=it),
            lambda pkt: unpack_framed_g512_packet(pkt, disp_rms, bits=4, use_lut=False, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_dispatch(u8, mode="int4_uni_g512")[0],
        ),
        (
            "int3_lut_g512_784B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int3_lut_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_comb_rms, bits=3, use_lut=True, lut_1d=lut3_c, group_size=g_sz, tok_pos=it, is_combine=True),
            lambda pkt: unpack_framed_g512_packet(pkt, comb_rms, bits=3, use_lut=True, lut_1d=lut3_c, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_combine(u8, mode="int3_lut_g512")[0],
        ),
        (
            "int3_uni_g512_784B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int3_uni_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_comb_rms, bits=3, use_lut=False, group_size=g_sz, tok_pos=it, is_combine=True),
            lambda pkt: unpack_framed_g512_packet(pkt, comb_rms, bits=3, use_lut=False, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_combine(u8, mode="int3_uni_g512")[0],
        ),
        (
            "int2_uni_g512_528B",
            FRAME_HEADER_BYTES + codec_layer0.payload_bytes_for_mode("int2_uni_g512"),
            lambda it: pack_framed_g512_packet(x1[0], inv_comb_rms, bits=2, use_lut=False, group_size=g_sz, tok_pos=it, is_combine=True),
            lambda pkt: unpack_framed_g512_packet(pkt, comb_rms, bits=2, use_lut=False, group_size=g_sz, device=device)[1],
            lambda: codec_layer0.forward_combine(u8, mode="int2_uni_g512")[0],
        ),
    ]

    out: Dict[str, Any] = {}
    for name, frm_b, enc_fn, dec_fn, batch8_fn in specs:
        for w_it in range(n_warmup):
            pkt = enc_fn(w_it)
            _ = dec_fn(pkt)
            _ = batch8_fn()
        _sync_dev(device)

        enc_us: List[float] = []
        dec_us: List[float] = []
        b8_us: List[float] = []
        for it in range(n_iters):
            _sync_dev(device)
            t0 = time.perf_counter()
            pkt = enc_fn(it)
            _sync_dev(device)
            enc_us.append((time.perf_counter() - t0) * 1e6)

            t1 = time.perf_counter()
            _ = dec_fn(pkt)
            _sync_dev(device)
            dec_us.append((time.perf_counter() - t1) * 1e6)

            t2 = time.perf_counter()
            _ = batch8_fn()
            _sync_dev(device)
            b8_us.append((time.perf_counter() - t2) * 1e6)

        out[name] = dict(
            framed_bytes=int(frm_b),
            payload_bytes=int(frm_b - FRAME_HEADER_BYTES),
            n_iters=int(n_iters),
            single_packet_encode_wire=dict(
                median_us=round(_pct(enc_us, 50.0), 2),
                p95_us=round(_pct(enc_us, 95.0), 2),
                median_ms=round(_pct(enc_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(enc_us, 95.0) / 1000.0, 4),
            ),
            single_packet_decode_wire=dict(
                median_us=round(_pct(dec_us, 50.0), 2),
                p95_us=round(_pct(dec_us, 95.0), 2),
                median_ms=round(_pct(dec_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(dec_us, 95.0) / 1000.0, 4),
            ),
            batched_top8_roundtrip_on_device=dict(
                median_us=round(_pct(b8_us, 50.0), 2),
                p95_us=round(_pct(b8_us, 95.0), 2),
                median_ms=round(_pct(b8_us, 50.0) / 1000.0, 4),
                p95_ms=round(_pct(b8_us, 95.0) / 1000.0, 4),
            ),
        )
    return out


def run_self_test() -> None:
    import tempfile

    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261213)
    d = 2048
    cd = LayerStage1dQuantCodec(d, group_size=512)
    d_rms = torch.rand(d, generator=gen) * 1.5 + 0.25
    c_rms = torch.rand(d, generator=gen) * 1.2 + 0.20
    cd.set_calibrated_rms(d_rms, c_rms)

    # Sparse + heavy-tailed SwiGLU calibration samples normalized by amax_g
    u_cal = torch.empty((512, d)).exponential_(1.0, generator=gen)
    s_cal = (torch.randint(0, 2, (512, d), generator=gen).float() * 2.0 - 1.0)
    mask_cal = (torch.rand((512, d), generator=gen) > 0.55).float()
    w_cal = u_cal * s_cal * mask_cal
    w_cal[0, 17] = 18.0
    wg_cal = w_cal.reshape(-1, 512)
    z_cal = (wg_cal.abs() / wg_cal.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)).reshape(-1)
    for b in LayerStage1dQuantCodec.SUPPORTED_BITS:
        lut_b = fit_symmetric_lloyd_max_lut(z_cal, bits=b)
        assert lut_b.shape == (1 << b,)
        assert float((lut_b + lut_b.flip(0)).abs().max().item()) == 0.0
        # Verify exact 0.0 is present at center
        mid_k = 1 << (b - 1)
        assert float(lut_b[mid_k - 1].item()) == 0.0 and float(lut_b[mid_k].item()) == 0.0
        cd.set_calibrated_lut(b, lut_b, lut_b)

    # 1. Verify exact zero preservation on zero/tiny vectors + exact framed byte sizes & bit-exact wire roundtrip
    v_zero = torch.zeros((1, d), dtype=torch.float32)
    for b in (2, 3, 4, 5, 6):
        assert float(cd.forward_combine(v_zero, mode=f"int{b}_uni_g512")[0].abs().max().item()) == 0.0
        assert float(cd.forward_combine(v_zero, mode=f"int{b}_lut_g512")[0].abs().max().item()) == 0.0

    expected_framed = {2: 528, 3: 784, 4: 1040, 5: 1296, 6: 1552}
    v = (torch.empty(d).exponential_(1.0, generator=gen) * (torch.randint(0, 2, (d,), generator=gen).float() * 2.0 - 1.0)) * d_rms
    v[:900] = 0.0  # sparse dead channels must stay exact 0.0!
    v[919] = 15.0 * float(d_rms[919].item())
    for b, exp_b in expected_framed.items():
        for use_lut in (False, True):
            lut_arg = cd.get_lut(b, is_combine=False) if use_lut else None
            pkt = pack_framed_g512_packet(
                v, 1.0 / cd.disp_rms_scale, bits=b, use_lut=use_lut, lut_1d=lut_arg,
                req_id=11, tok_pos=23, layer_idx=14, expert_id=52, is_combine=False,
            )
            assert len(pkt) == exp_b, f"bits={b} use_lut={use_lut}: expected {exp_b} B, got {len(pkt)} B"
            meta, v_wire = unpack_framed_g512_packet(
                pkt, cd.disp_rms_scale, bits=b, use_lut=use_lut, lut_1d=lut_arg, dtype=torch.float32,
            )
            assert meta["req_id"] == 11 and meta["layer_idx"] == 14 and meta["expert_id"] == 52
            assert float(v_wire[:900].abs().max().item()) == 0.0, f"Dead channels failed exact zero at bits={b} use_lut={use_lut}"
            mode_str = f"int{b}_{'lut' if use_lut else 'uni'}_g512"
            v_tens, _ = cd.forward_dispatch(v.unsqueeze(0), mode=mode_str)
            assert float((v_wire - v_tens[0]).abs().max().item()) < 1e-5, f"{mode_str} wire vs tensor mismatch!"

    # 2. Verify monotonic distortion ordering & LUT < UNI < AMAX on sparse+spike test batch
    mask_te = (torch.rand((600, d), generator=gen) > 0.55).float()
    v_test = (torch.empty((600, d)).exponential_(1.0, generator=gen) * (torch.randint(0, 2, (600, d), generator=gen).float() * 2.0 - 1.0) * mask_te) * c_rms
    denom = v_test.norm(dim=-1).mean()
    h4_am, _ = cd.forward_combine(v_test, mode="int4_amax_g512")
    e4_am = float(((h4_am - v_test).norm(dim=-1).mean() / denom).item())
    errs_lut, errs_uni = {}, {}
    for b in (3, 4, 5, 6):
        hl, _ = cd.forward_combine(v_test, mode=f"int{b}_lut_g512")
        hu, _ = cd.forward_combine(v_test, mode=f"int{b}_uni_g512")
        errs_lut[b] = float(((hl - v_test).norm(dim=-1).mean() / denom).item())
        errs_uni[b] = float(((hu - v_test).norm(dim=-1).mean() / denom).item())
    assert errs_lut[6] < errs_lut[5] < errs_lut[4] < errs_lut[3]
    assert errs_lut[4] < errs_uni[4] <= e4_am + 1e-5, f"Expected LUT4 ({errs_lut[4]:.4f}) < UNI4 ({errs_uni[4]:.4f}) <= AMAX4 ({e4_am:.4f})"
    assert errs_lut[3] < errs_uni[3], f"Expected LUT3 ({errs_lut[3]:.4f}) < UNI3 ({errs_uni[3]:.4f})"

    # 3. SafeTensors roundtrip
    with tempfile.TemporaryDirectory() as tmpd:
        st_p = os.path.join(tmpd, "s1d_adj20_z.safetensors")
        info = save_stage1d_safetensors(st_p, [cd, cd], metadata={"adj": "20_zero_preserving"})
        assert info["size_bytes"] > 0
        ld = load_stage1d_safetensors(st_p, 2, d, torch.device("cpu"))
        assert float((ld[0].get_lut(4, False) - cd.get_lut(4, False)).abs().max().item()) == 0.0

    print("MOE_STAGE1D_ADJ20_CODECS_SELFTEST_OK")


if __name__ == "__main__":
    run_self_test()
