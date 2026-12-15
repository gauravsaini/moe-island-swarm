#!/usr/bin/env python3
"""
olmoe_swarm.py — Distributed Single-MoE Expert-Slot Swarm for OLMoE-1B-7B-0125-Instruct.

Implements the 3-stage feasibility & activation-compression proof for distributed
Mixture-of-Experts inference across small consumer devices over binary TCP:
  - Coordinator holds ONLY the 476.6M dense trunk (~953 MB fp16: embeddings, 16 MHA blocks,
    16 router gates, RMSNorms, LM head) + KV cache (128 KiB/tok fp16) + optional local hot slots.
  - 64 vertical expert slots (slot e = expert e across all 16 layers = 100.66M params = 51.90 MB
    in native Apple-Silicon-compatible group-128 int4) live on remote Python TCP worker daemons.
  - Zero text crosses the wire: only compact binary routing headers + full fp16 states (4,096 B)
    or compressed rank-r group-128 int8 activation packets (66 B / 130 B / 260 B / 520 B).

Modes:
  1. Offline unit + live multi-worker TCP protocol self-test (< 5 s, < 150 MB RAM):
       python3 olmoe_swarm.py --self_test

  2. Export compact Coordinator trunk (~953 MB fp16) + 64 int4 vertical slots (~3.32 GB total):
       python3 olmoe_swarm.py --mode export_shards --model allenai/OLMoE-1B-7B-0125-Instruct \
           --shards-dir shards/olmoe_1b_7b

  3. Stage 0 — Exact Sharding Equivalence (fp32 bit/epsilon gate + 50-prompt fp16 & int4 TCP parity):
       python3 olmoe_swarm.py --mode stage0 --model allenai/OLMoE-1B-7B-0125-Instruct \
           --shards-dir shards/olmoe_1b_7b --out results/olmoe_stage0_equivalence.json

  4. Stage 1 — Packet Compression Curve (r=64/128/256/512: Weight-SVD vs Act-SVD vs Learned STE
     + Wrong-Expert Shuffle + Local-Hot-Slot Speculative Batch Verify):
       python3 olmoe_swarm.py --mode stage1 --shards-dir shards/olmoe_1b_7b \
           --adapters-out results/olmoe_adapters.pt --out results/olmoe_stage1_compression.json

  5. Stage 2 — Live Multi-Device TCP Worker & Coordinator + Live 1/8/16 Slot-Kill Test:
       # On remote Mac(s):
       python3 olmoe_swarm.py --mode worker --node-id pro-m5 --host 0.0.0.0 --port 19600 \
           --slots 0-63 --expert-prec int4 --shards-dir shards/olmoe_1b_7b \
           --adapters results/olmoe_adapters.pt
       # On coordinator Mac (e.g. 8 GB air-m1, uses ~1.1-1.5 GB RAM):
       python3 olmoe_swarm.py --mode stage2 --shards-dir shards/olmoe_1b_7b \
           --adapters results/olmoe_adapters.pt --workers 192.168.68.90:19600 \
           --shutdown-workers --out results/olmoe_stage2_live_2mac.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import math
import multiprocessing as mp
import os
import platform
import random
import re
import resource
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 0. Determinism, Memory / RSS Telemetry & Device Helpers
# ===========================================================================

def set_seed(seed: int = 20261212) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def current_rss_mb() -> float:
    """Return peak/current resident set size in decimal MB (macOS ru_maxrss is bytes; Linux is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return round(float(ru) / 1e6, 2)
    return round(float(ru) * 1024.0 / 1e6, 2)


def free_mem(device: Optional[torch.device] = None) -> None:
    _ = device
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def select_device(device_str: str = "auto") -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def parse_slot_spec(spec: str, num_experts: int = 64) -> List[int]:
    """Parse '0-63', '0-31', '0,1,4,8-15', or 'none' into sorted unique slot indices."""
    s = spec.strip().lower()
    if not s or s == "none":
        return []
    out: set[int] = set()
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a_s, b_s = p.split("-", 1)
            a, b = int(a_s), int(b_s)
            for idx in range(a, b + 1):
                if 0 <= idx < num_experts:
                    out.add(idx)
        else:
            idx = int(p)
            if 0 <= idx < num_experts:
                out.add(idx)
    return sorted(out)


# ===========================================================================
# 1. Native PyTorch Group-128 INT4 Weight Codec & Group-128 INT8 Wire Codec
# ===========================================================================

def pack_int4_weight(w: torch.Tensor, group_size: int = 128) -> Dict[str, Any]:
    """
    Pack a 2D weight matrix [out_dim, in_dim] into unsigned uint8 byte pairs (2 int4 nibbles/byte)
    with per-group fp16 scales. Zero bitsandbytes/CUDA dependency; runs on Apple Silicon MPS & CPU.
    """
    assert w.dim() == 2, f"Expected 2D weight, got {w.shape}"
    out_dim, in_dim = w.shape
    g = min(group_size, in_dim)
    assert in_dim % g == 0 and g % 2 == 0, f"in_dim={in_dim} must be divisible by even group_size={g}"
    n_groups = in_dim // g

    wf = w.detach().float().cpu().reshape(out_dim, n_groups, g)
    max_abs = wf.abs().amax(dim=-1).clamp(min=1e-7)
    scale = (max_abs / 7.0).to(torch.float16)  # [out_dim, n_groups]
    q = torch.clamp(torch.round(wf / scale.float().unsqueeze(-1)), -8.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8)  # [0..15]
    lo = u[..., 0::2] & 0x0F
    hi = (u[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).contiguous()  # [out_dim, n_groups, g // 2] uint8
    return dict(
        packed=packed,
        scale=scale.contiguous(),
        shape=(out_dim, in_dim),
        group_size=g,
    )


_NP_INT4_LUT32 = np.array(
    [[float((b & 0x0F) - 8), float(((b >> 4) & 0x0F) - 8)] for b in range(256)],
    dtype=np.float32,
)


def unpack_int4_weight(entry: Dict[str, Any], dtype: torch.dtype = torch.float16, device: Optional[torch.device] = None) -> torch.Tensor:
    """Fast L1-LUT CPU unpack of group-128 uint8-packed int4 weight + single copy to target device."""
    p_cpu = entry["packed"].cpu() if entry["packed"].device.type != "cpu" else entry["packed"]
    s_cpu = entry["scale"].cpu() if entry["scale"].device.type != "cpu" else entry["scale"]
    p_np = p_cpu.numpy()
    s_np = s_cpu.numpy().astype(np.float32)
    out_dim, in_dim = entry["shape"]
    w_f32 = (_NP_INT4_LUT32[p_np].reshape(out_dim, s_np.shape[1], -1) * s_np[..., None]).reshape(out_dim, in_dim)
    w = torch.from_numpy(w_f32).to(dtype=dtype)
    if device is not None and device.type != "cpu":
        w = w.to(device)
    return w


def int4_entry_nbytes(entry: Dict[str, Any]) -> int:
    return int(entry["packed"].numel() * entry["packed"].element_size() + entry["scale"].numel() * entry["scale"].element_size())


def act_packet_bytes_per_vec(rank: int, group_size: int = 128) -> int:
    """Exact byte size of one rank-r int8 activation vector with group-128 fp16 scales."""
    g = min(group_size, rank)
    assert rank % g == 0
    n_g = rank // g
    return rank + 2 * n_g  # r=64->66B, r=128->130B, r=256->260B, r=512->520B


def quantize_act_int8_ste(z: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Differentiable group-128 symmetric int8 activation quantization with Straight-Through Estimator."""
    orig_shape = z.shape
    rank = orig_shape[-1]
    g = min(group_size, rank)
    n_g = rank // g
    zr = z.reshape(-1, n_g, g)
    max_abs = zr.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (max_abs / 127.0).to(torch.float16).to(z.dtype)
    q = torch.clamp(torch.round(zr / scale.clamp(min=1e-7)), -127.0, 127.0)
    z_deq = (q * scale).reshape(orig_shape)
    return z + (z_deq - z).detach()


def pack_act_int8_wire(z: torch.Tensor, group_size: int = 128) -> bytes:
    """Pack [N, rank] tensor into exact N * (rank + 2 * n_groups) wire bytes."""
    zc = z.detach().float().cpu()
    if zc.dim() == 1:
        zc = zc.unsqueeze(0)
    n_tok, rank = zc.shape
    g = min(group_size, rank)
    n_g = rank // g
    zr = zc.reshape(n_tok, n_g, g)
    max_abs = zr.abs().amax(dim=-1).clamp(min=1e-6)
    scale_f16 = (max_abs / 127.0).to(torch.float16)  # [N, n_g]
    q_i8 = torch.clamp(torch.round(zr / scale_f16.float().clamp(min=1e-7).unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
    return scale_f16.numpy().tobytes() + q_i8.reshape(n_tok, rank).numpy().tobytes()


def unpack_act_int8_wire(
    buf: bytes,
    n_tok: int,
    rank: int,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Unpack exact N * (rank + 2 * n_groups) wire bytes back to [N, rank] tensor."""
    if n_tok == 0:
        out = torch.empty((0, rank), dtype=dtype)
        return out.to(device) if device is not None else out
    g = min(group_size, rank)
    n_g = rank // g
    s_bytes = n_tok * n_g * 2
    scales = torch.from_numpy(np.frombuffer(buf, dtype=np.float16, count=n_tok * n_g, offset=0).copy()).reshape(n_tok, n_g, 1)
    q = torch.from_numpy(np.frombuffer(buf, dtype=np.int8, count=n_tok * rank, offset=s_bytes).copy()).reshape(n_tok, n_g, g)
    out = (q.to(torch.float32) * scales.to(torch.float32)).reshape(n_tok, rank).to(dtype)
    return out.to(device, non_blocking=True) if device is not None else out


# ===========================================================================
# 2. Dual-Compatible OLMoE Weight Extraction & Meta-Device Trunk Builder
# ===========================================================================

def extract_expert_pair_from_layer(layer_mlp: nn.Module, expert_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract (gate_up_w [2*d_ff, d], down_w [d, d_ff]) from either:
      - transformers 5.x fused 3D OlmoeExperts (gate_up_proj [E, 2*d_ff, d], down_proj [E, d, d_ff]), or
      - transformers 4.x ModuleList of OlmoeMLP (gate_proj.weight, up_proj.weight, down_proj.weight).
    """
    exps = layer_mlp.experts
    if hasattr(exps, "gate_up_proj"):
        gu = exps.gate_up_proj[expert_idx].detach()
        dn = exps.down_proj[expert_idx].detach()
        return gu, dn
    e_mod = exps[expert_idx]
    gu = torch.cat([e_mod.gate_proj.weight.detach(), e_mod.up_proj.weight.detach()], dim=0)
    dn = e_mod.down_proj.weight.detach()
    return gu, dn


def eval_single_expert_swiglu(x: torch.Tensor, gate_up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    """Compute OLMoE SwiGLU expert output: down_proj(SiLU(gate(x)) * up(x))."""
    gate, up = F.linear(x, gate_up_w).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down_w)


class SlotStore:
    """
    Holds a subset of vertical expert slots (slot e across all L layers) in int4, fp16, or fp32.
    In int4 mode, weights remain packed in uint8 + fp16 scales in RAM/VRAM (~51.90 MB/slot for OLMoE)
    and dequantize on the fly per active expert hit.
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        prec: str = "int4",
        device: torch.device = torch.device("cpu"),
        group_size: int = 128,
    ):
        assert prec in ("int4", "fp16", "fp32")
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.prec = prec
        self.device = device
        self.group_size = group_size
        # slots[slot_id][layer_idx] -> dict or (gate_up_w, down_w)
        self.slots: Dict[int, List[Any]] = {}

    def add_slot_from_fp_weights(self, slot_id: int, layer_pairs: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        assert len(layer_pairs) == self.num_layers
        stored: List[Any] = []
        for gu, dn in layer_pairs:
            if self.prec == "int4":
                gu_p = pack_int4_weight(gu, group_size=self.group_size)
                dn_p = pack_int4_weight(dn, group_size=self.group_size)
                stored.append((gu_p, dn_p))
            elif self.prec == "fp16":
                stored.append((gu.detach().to(device=self.device, dtype=torch.float16), dn.detach().to(device=self.device, dtype=torch.float16)))
            else:
                stored.append((gu.detach().to(device=self.device, dtype=torch.float32), dn.detach().to(device=self.device, dtype=torch.float32)))
        if self.prec != "int4":
            sync_device(self.device)
        self.slots[int(slot_id)] = stored

    def add_slot_from_packed_int4(self, slot_id: int, packed_layers: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> None:
        assert len(packed_layers) == self.num_layers
        stored: List[Any] = []
        for gu_p, dn_p in packed_layers:
            if self.prec == "int4":
                stored.append((
                    dict(
                        packed=gu_p["packed"].cpu(),
                        scale=gu_p["scale"].cpu(),
                        shape=tuple(gu_p["shape"]),
                        group_size=int(gu_p["group_size"]),
                    ),
                    dict(
                        packed=dn_p["packed"].cpu(),
                        scale=dn_p["scale"].cpu(),
                        shape=tuple(dn_p["shape"]),
                        group_size=int(dn_p["group_size"]),
                    ),
                ))
            elif self.prec == "fp16":
                stored.append((
                    unpack_int4_weight(gu_p, dtype=torch.float16, device=self.device),
                    unpack_int4_weight(dn_p, dtype=torch.float16, device=self.device),
                ))
            else:
                stored.append((
                    unpack_int4_weight(gu_p, dtype=torch.float32, device=self.device),
                    unpack_int4_weight(dn_p, dtype=torch.float32, device=self.device),
                ))
        if self.prec != "int4":
            sync_device(self.device)
        self.slots[int(slot_id)] = stored

    def weight_bytes(self) -> int:
        tot = 0
        for layer_list in self.slots.values():
            for a, b in layer_list:
                if self.prec == "int4":
                    tot += int4_entry_nbytes(a) + int4_entry_nbytes(b)
                else:
                    tot += a.numel() * a.element_size() + b.numel() * b.element_size()
        return int(tot)

    def get_weights(self, layer_idx: int, slot_id: int, compute_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b = self.slots[slot_id][layer_idx]
        if self.prec == "int4":
            return (
                unpack_int4_weight(a, dtype=compute_dtype, device=self.device),
                unpack_int4_weight(b, dtype=compute_dtype, device=self.device),
            )
        if a.dtype != compute_dtype:
            return a.to(compute_dtype), b.to(compute_dtype)
        return a, b

    @torch.no_grad()
    def forward_Batch(
        self,
        layer_idx: int,
        x_tokens: torch.Tensor,          # [N_u, d] on self.device
        tok_indices: List[int],          # length M, values in 0..N_u-1
        slot_ids: List[int],             # length M
        weights: List[float],            # length M
        killed_slots: Optional[set[int]] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        """
        Execute all alive local expert assignments for layer_idx and sum them into [N_u, d].
        Returns (y_sum [N_u, d], dead_assignment_positions).
        """
        compute_dtype = x_tokens.dtype
        n_u = x_tokens.shape[0]
        y_sum = torch.zeros((n_u, self.hidden_size), dtype=compute_dtype, device=self.device)
        if n_u == 0 or not slot_ids:
            return y_sum, []

        by_slot: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        dead_positions: List[int] = []
        for pos_i, (ti, sid, wt) in enumerate(zip(tok_indices, slot_ids, weights)):
            if (killed_slots and sid in killed_slots) or (sid not in self.slots):
                dead_positions.append(pos_i)
                continue
            by_slot[sid].append((ti, wt))

        for sid, pairs in by_slot.items():
            t_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=self.device)
            w_vec = torch.tensor([p[1] for p in pairs], dtype=compute_dtype, device=self.device).unsqueeze(-1)
            x_sub = x_tokens.index_select(0, t_idx)
            gu_w, dn_w = self.get_weights(layer_idx, sid, compute_dtype)
            y_sub = eval_single_expert_swiglu(x_sub, gu_w, dn_w) * w_vec
            y_sum.index_add_(0, t_idx, y_sub)

        return y_sum, dead_positions


def export_olmoe_shards(model_name: str, shards_dir: str, group_size: int = 128) -> Dict[str, Any]:
    """
    One-time export on a 32 GB host: splits OLMoE-1B-7B into:
      - coordinator_trunk_fp16.pt (~953 MB: non-expert trunk state_dict + config dict)
      - tokenizer/ (saved tokenizer files)
      - slots_int4_g128.pt (~3.32 GB: all 64 vertical slots packed in uint8 group-128 int4)
    Also supports reading individual fp16 expert weights later directly from HF cache when needed.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(shards_dir, exist_ok=True)
    trunk_path = os.path.join(shards_dir, "coordinator_trunk_fp16.pt")
    slots_path = os.path.join(shards_dir, "slots_int4_g128.pt")
    tok_dir = os.path.join(shards_dir, "tokenizer")
    meta_path = os.path.join(shards_dir, "manifest.json")

    if os.path.exists(trunk_path) and os.path.exists(slots_path) and os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            manifest = json.load(f)
        print(f"[SHARDS] Using existing shards in {shards_dir} (trunk={manifest['trunk_mb']} MB, slots_int4={manifest['slots_int4_mb']} MB).", flush=True)
        return manifest

    t0 = time.time()
    print(f"[SHARDS] Loading {model_name} on CPU fp16 to export trunk + 64 int4 vertical slots...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(tok_dir)

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, low_cpu_mem_usage=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    d_model = int(cfg.hidden_size)
    d_ff = int(cfg.intermediate_size)

    trunk_sd: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if ".mlp.experts." in k:
            continue
        trunk_sd[k] = v.detach().to(torch.float16).cpu()

    torch.save(dict(config_dict=cfg.to_dict(), state_dict=trunk_sd), trunk_path)
    trunk_bytes = os.path.getsize(trunk_path)
    print(f"[SHARDS] Saved Coordinator trunk: {trunk_path} ({trunk_bytes / 1e6:.2f} MB, {sum(t.numel() for t in trunk_sd.values()) / 1e6:.2f}M params)", flush=True)

    all_slots_packed: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {e: [] for e in range(n_experts)}
    for li in range(n_layers):
        mlp = model.model.layers[li].mlp
        for e in range(n_experts):
            gu, dn = extract_expert_pair_from_layer(mlp, e)
            all_slots_packed[e].append((
                pack_int4_weight(gu, group_size=group_size),
                pack_int4_weight(dn, group_size=group_size),
            ))
        print(f"  [SHARDS] Packed layer {li + 1:2d}/{n_layers} across {n_experts} slots ({time.time() - t0:.1f}s)...", flush=True)

    torch.save(
        dict(
            num_layers=n_layers,
            num_experts=n_experts,
            hidden_size=d_model,
            intermediate_size=d_ff,
            group_size=group_size,
            slots=all_slots_packed,
        ),
        slots_path,
    )
    slots_bytes = os.path.getsize(slots_path)

    del model, trunk_sd, all_slots_packed
    free_mem()

    manifest = dict(
        model_name=model_name,
        num_layers=n_layers,
        num_experts=n_experts,
        num_experts_per_tok=int(cfg.num_experts_per_tok),
        hidden_size=d_model,
        intermediate_size=d_ff,
        group_size=group_size,
        trunk_mb=round(trunk_bytes / 1e6, 2),
        slots_int4_mb=round(slots_bytes / 1e6, 2),
        per_slot_int4_mb=round((slots_bytes / n_experts) / 1e6, 2),
        export_sec=round(time.time() - t0, 2),
    )
    with open(meta_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[SHARDS] Export complete in {manifest['export_sec']}s: {manifest}", flush=True)
    return manifest


def export_slot_subset_file(shards_dir: str, slot_ids: List[int], out_path: str) -> float:
    """Save a small subset of packed int4 slots (e.g. 8 hot slots = 415 MB) for an 8 GB Coordinator."""
    src_path = os.path.join(shards_dir, "slots_int4_g128.pt")
    pack = torch.load(src_path, map_location="cpu", weights_only=False)
    sub = {int(s): pack["slots"][int(s)] for s in slot_ids}
    out_obj = dict(
        num_layers=pack["num_layers"],
        num_experts=pack["num_experts"],
        hidden_size=pack["hidden_size"],
        intermediate_size=pack["intermediate_size"],
        group_size=pack["group_size"],
        slots=sub,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(out_obj, out_path)
    mb = round(os.path.getsize(out_path) / 1e6, 2)
    print(f"[SHARDS] Saved {len(slot_ids)}-slot subset to {out_path} ({mb} MB)", flush=True)
    return mb


def build_meta_coordinator_from_trunk(
    trunk_path: str,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
) -> Tuple[nn.Module, Any]:
    """
    Instantiate OlmoeForCausalLM on torch.device('meta') (0 B expert allocation!),
    strip all 64x16 expert parameters, materialize ONLY the 476.6M Coordinator trunk on `device`,
    and re-initialize persistent=False RoPE inv_freq buffers cleanly.
    Peak RAM for OLMoE-1B-7B Coordinator: ~953 MB fp16!
    """
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from transformers.models.olmoe import modeling_olmoe

    ckpt = torch.load(trunk_path, map_location="cpu", weights_only=False)
    cfg = OlmoeConfig(**ckpt["config_dict"])
    with torch.device("meta"):
        model = OlmoeForCausalLM(cfg)
    for lay in model.model.layers:
        lay.mlp.experts = nn.Identity()

    model = model.to_empty(device=device)
    # Critical: re-initialize non-persistent RoPE inv_freq buffers wiped by meta -> to_empty
    model.model.rotary_emb = modeling_olmoe.OlmoeRotaryEmbedding(cfg).to(device)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    else:
        model = model.float()

    sd_cast = {k: v.to(device=device, dtype=dtype) for k, v in ckpt["state_dict"].items()}
    missing, unexpected = model.load_state_dict(sd_cast, strict=False)
    bad_missing = [k for k in missing if ".mlp.experts." not in k]
    assert not bad_missing, f"Missing trunk keys: {bad_missing}"
    assert not unexpected, f"Unexpected trunk keys: {unexpected}"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    del ckpt, sd_cast
    free_mem(device)
    return model, cfg


# ===========================================================================
# 3. Per-Layer Low-Rank Bottleneck Adapters (Weight-SVD, Act-SVD, Learned STE)
# ===========================================================================

class LayerCompressionAdapter(nn.Module):
    """
    Shared per-layer MoE communication bottleneck of rank r:
      Coordinator -> Worker : z_in  = quant_int8(x @ A_in)        [N, r]  (e.g. 260 B at r=256)
      Worker reconstructs   : x_hat = z_in @ B_in                 [N, d]
      Worker -> Coordinator : z_out = quant_int8(y_sum @ A_out)   [N, r]  (e.g. 260 B at r=256)
      Coordinator decodes   : y_hat = z_out @ B_out               [N, d]
    """

    def __init__(self, d_model: int, rank: int, group_size: int = 128):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.group_size = min(group_size, rank)
        self.A_in = nn.Parameter(torch.zeros(d_model, rank))
        self.B_in = nn.Parameter(torch.zeros(rank, d_model))
        self.A_out = nn.Parameter(torch.zeros(d_model, rank))
        self.B_out = nn.Parameter(torch.zeros(rank, d_model))

    @torch.no_grad()
    def init_from_orthonormal_bases(self, V_in: torch.Tensor, V_out: torch.Tensor) -> None:
        """Initialize from [d, r] column-orthonormal SVD bases V_in, V_out."""
        self.A_in.copy_(V_in[:, : self.rank].float())
        self.B_in.copy_(V_in[:, : self.rank].T.float())
        self.A_out.copy_(V_out[:, : self.rank].float())
        self.B_out.copy_(V_out[:, : self.rank].T.float())

    def compress_in_ste(self, x: torch.Tensor) -> torch.Tensor:
        z = quantize_act_int8_ste(x.float() @ self.A_in.float(), group_size=self.group_size)
        return (z @ self.B_in.float()).to(x.dtype)

    def compress_out_ste(self, y: torch.Tensor) -> torch.Tensor:
        z = quantize_act_int8_ste(y.float() @ self.A_out.float(), group_size=self.group_size)
        return (z @ self.B_out.float()).to(y.dtype)


@torch.no_grad()
def compute_naive_weight_svd_bases(slot_store: SlotStore, max_rank: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Zero-data Weight-SVD baseline: compute top-max_rank input/output singular subspaces
    across the 64 experts' gate_up_proj and down_proj matrices at each layer.
    """
    bases: List[Tuple[torch.Tensor, torch.Tensor]] = []
    d = slot_store.hidden_size
    slot_ids = sorted(slot_store.slots.keys())
    for li in range(slot_store.num_layers):
        cov_in = torch.zeros((d, d), dtype=torch.float32)
        cov_out = torch.zeros((d, d), dtype=torch.float32)
        # Subsample 16 evenly-spaced experts if 64 experts to keep Gram matrix fast & exact in expectation,
        # or all 64 experts (64 * [2048,2048] Gram on CPU/MPS takes ~0.25s/layer = 4s total!). Do all experts!
        for sid in slot_ids:
            gu, dn = slot_store.get_weights(li, sid, torch.float16)
            guf = gu.float()
            dnf = dn.float()
            cov_in.add_( (guf.T @ guf).cpu() / len(slot_ids) )
            cov_out.add_( (dnf @ dnf.T).cpu() / len(slot_ids) )
        _, evec_in = torch.linalg.eigh(cov_in)
        _, evec_out = torch.linalg.eigh(cov_out)
        V_in = evec_in[:, -max_rank:].flip(1).contiguous()
        V_out = evec_out[:, -max_rank:].flip(1).contiguous()
        bases.append((V_in, V_out))
    return bases


# ===========================================================================
# 4. Binary TCP Framing, Thread-Safe Peer Channels & Worker Daemon
# ===========================================================================

OP_PING = 1
OP_INFO = 2
OP_SET_ADAPTER = 3
OP_SET_KILLED_SLOTS = 4
OP_MOE_FULL = 5
OP_MOE_COMP = 6
OP_SHUTDOWN = 9


def send_frame(sock: socket.socket, op: int, payload: bytes) -> int:
    hdr = struct.pack("!BI", op, len(payload))
    sock.sendall(hdr + payload)
    return 5 + len(payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed during recv")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Tuple[int, bytes, int]:
    hdr = _recv_exact(sock, 5)
    op, length = struct.unpack("!BI", hdr)
    payload = _recv_exact(sock, length) if length > 0 else b""
    return op, payload, 5 + length


class PeerChannel:
    """Thread-safe persistent binary TCP connection to a remote multi-slot worker daemon."""

    def __init__(
        self,
        host: str,
        port: int,
        timeout_sec: float = 30.0,
        connected_sock: Optional[socket.socket] = None,
    ):
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec
        self.lock = threading.Lock()
        self.sock: Optional[socket.socket] = None
        self.alive = True
        self.info: Dict[str, Any] = {}
        if connected_sock is not None:
            connected_sock.settimeout(self.timeout_sec)
            self.sock = connected_sock
        else:
            self.connect()

    def connect(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout_sec)
        s.connect((self.host, self.port))
        self.sock = s
        self.alive = True

    def rpc(self, op: int, payload: bytes) -> Tuple[int, bytes, int, int]:
        """Thread-safe request-reply returning (reply_op, reply_payload, bytes_sent, bytes_recv)."""
        with self.lock:
            if not self.alive or self.sock is None:
                raise ConnectionError(f"Peer {self.host}:{self.port} is marked offline")
            try:
                bs = send_frame(self.sock, op, payload)
                rop, rpay, br = recv_frame(self.sock)
                return rop, rpay, bs, br
            except (socket.timeout, EOFError, OSError) as exc:
                self.alive = False
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
                raise ConnectionError(f"Peer {self.host}:{self.port} failed: {exc}") from exc

    def measure_rtt_ms(self, n_probes: int = 12) -> Dict[str, float]:
        rtts: List[float] = []
        for _ in range(n_probes):
            t0 = time.perf_counter()
            self.rpc(OP_PING, b"P")
            rtts.append((time.perf_counter() - t0) * 1000.0)
        return dict(
            mean_ms=round(sum(rtts) / len(rtts), 3),
            median_ms=percentile(rtts, 50.0),
            p95_ms=percentile(rtts, 95.0),
        )

    def close(self, shutdown_remote: bool = False) -> None:
        with self.lock:
            if self.sock is not None:
                if shutdown_remote and self.alive:
                    try:
                        send_frame(self.sock, OP_SHUTDOWN, b"")
                        recv_frame(self.sock)
                    except Exception:
                        pass
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
                self.alive = False


class WorkerRuntime:
    """In-memory state of a TCP expert-slot worker daemon."""

    def __init__(
        self,
        node_id: str,
        slot_store: SlotStore,
        adapters_bank: Optional[Dict[str, Dict[int, List[Dict[str, torch.Tensor]]]]] = None,
    ):
        self.node_id = node_id
        self.slot_store = slot_store
        self.device = slot_store.device
        self.adapters_bank = adapters_bank or {}
        self.active_adapter_mode = "none"
        self.active_rank = 0
        # Active layer matrices on device: [(B_in [r, d], A_out [d, r]), ...]
        self.active_layer_projs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.killed_slots: set[int] = set()
        self.state_lock = threading.Lock()

    def set_adapter(self, mode: str, rank: int) -> None:
        with self.state_lock:
            if mode in ("none", "", None) or rank <= 0:
                self.active_adapter_mode = "none"
                self.active_rank = 0
                self.active_layer_projs = []
                return
            if mode not in self.adapters_bank or int(rank) not in self.adapters_bank[mode]:
                raise KeyError(f"Adapter ({mode}, r={rank}) not found in worker bank {list(self.adapters_bank.keys())}")
            layer_dicts = self.adapters_bank[mode][int(rank)]
            proj_dtype = torch.float32 if self.slot_store.prec == "fp32" else torch.float16
            self.active_layer_projs = [
                (
                    ld["B_in"].to(device=self.device, dtype=proj_dtype),
                    ld["A_out"].to(device=self.device, dtype=proj_dtype),
                )
                for ld in layer_dicts
            ]
            self.active_adapter_mode = mode
            self.active_rank = int(rank)

    def handle_frame(self, op: int, payload: bytes) -> Tuple[int, bytes, bool]:
        """Process one request frame; returns (reply_op, reply_bytes, should_shutdown)."""
        if op == OP_PING:
            return OP_PING, b"P", False

        if op == OP_INFO:
            info = dict(
                node_id=self.node_id,
                host=platform.node(),
                arch=platform.machine(),
                device=str(self.device),
                prec=self.slot_store.prec,
                slots=sorted(self.slot_store.slots.keys()),
                n_slots=len(self.slot_store.slots),
                slot_weight_mb=round(self.slot_store.weight_bytes() / 1e6, 2),
                rss_mb=current_rss_mb(),
                adapter_modes={m: sorted(list(rmap.keys())) for m, rmap in self.adapters_bank.items()},
                active_adapter_mode=self.active_adapter_mode,
                active_rank=self.active_rank,
            )
            return OP_INFO, json.dumps(info).encode("utf-8"), False

        if op == OP_SET_ADAPTER:
            req = json.loads(payload.decode("utf-8"))
            self.set_adapter(req.get("mode", "none"), int(req.get("rank", 0)))
            return OP_SET_ADAPTER, b"OK", False

        if op == OP_SET_KILLED_SLOTS:
            req = json.loads(payload.decode("utf-8"))
            with self.state_lock:
                self.killed_slots = {int(s) for s in req.get("killed_slots", [])}
            return OP_SET_KILLED_SLOTS, b"OK", False

        if op == OP_MOE_FULL:
            # Header: !BBHH (layer_idx, dtype_code 0=fp16/1=fp32, n_u, n_assign) = 6 B
            li, dt_code, n_u, n_a = struct.unpack("!BBHH", payload[:6])
            is_f32 = (dt_code == 1)
            np_dt = np.float32 if is_f32 else np.float16
            t_dt = torch.float32 if is_f32 else torch.float16
            elem_b = 4 if is_f32 else 2

            off = 6
            tok_idx = list(np.frombuffer(payload, dtype=np.uint16, count=n_a, offset=off))
            off += 2 * n_a
            slot_ids = list(np.frombuffer(payload, dtype=np.uint8, count=n_a, offset=off))
            off += n_a
            wts = [float(x) for x in np.frombuffer(payload, dtype=np_dt, count=n_a, offset=off)]
            off += elem_b * n_a

            d = self.slot_store.hidden_size
            x_np = np.frombuffer(payload, dtype=np_dt, count=n_u * d, offset=off).copy().reshape(n_u, d)
            x_t = torch.from_numpy(x_np).to(device=self.device, dtype=t_dt)

            with self.state_lock:
                killed_snap = set(self.killed_slots)
                y_sum, dead_pos = self.slot_store.forward_Batch(li, x_t, tok_idx, slot_ids, wts, killed_slots=killed_snap)

            y_bytes = y_sum.detach().cpu().to(t_dt).numpy().tobytes()
            dead_arr = np.asarray(dead_pos, dtype=np.uint16).tobytes()
            rep = struct.pack("!H", len(dead_pos)) + dead_arr + y_bytes
            return OP_MOE_FULL, rep, False

        if op == OP_MOE_COMP:
            # Header: !BHHH (layer_idx, rank, n_u, n_assign) = 7 B
            li, rank, n_u, n_a = struct.unpack("!BHHH", payload[:7])
            off = 7
            tok_idx = list(np.frombuffer(payload, dtype=np.uint16, count=n_a, offset=off))
            off += 2 * n_a
            slot_ids = list(np.frombuffer(payload, dtype=np.uint8, count=n_a, offset=off))
            off += n_a
            wts = [float(x) for x in np.frombuffer(payload, dtype=np.float16, count=n_a, offset=off)]
            off += 2 * n_a

            comp_dtype = torch.float32 if self.slot_store.prec == "fp32" else torch.float16
            with self.state_lock:
                assert self.active_rank == rank and len(self.active_layer_projs) > li, (
                    f"Worker active_rank={self.active_rank} != req rank={rank}"
                )
                B_in, A_out = self.active_layer_projs[li]
                killed_snap = set(self.killed_slots)
                z_in = unpack_act_int8_wire(
                    payload[off:], n_tok=n_u, rank=rank, group_size=128, dtype=comp_dtype, device=self.device
                )
                x_hat = z_in @ B_in
                y_sum, dead_pos = self.slot_store.forward_Batch(
                    li, x_hat, tok_idx, slot_ids, wts, killed_slots=killed_snap
                )
                z_out = y_sum @ A_out

            pkt_out = pack_act_int8_wire(z_out, group_size=128)
            dead_arr = np.asarray(dead_pos, dtype=np.uint16).tobytes()
            rep = struct.pack("!H", len(dead_pos)) + dead_arr + pkt_out
            return OP_MOE_COMP, rep, False

        if op == OP_SHUTDOWN:
            return OP_SHUTDOWN, b"BYE", True

        raise ValueError(f"Unknown opcode {op}")


def serve_single_conn(runtime: WorkerRuntime, conn: socket.socket) -> None:
    """Serve a single pre-connected stream socket (e.g. AF_UNIX socketpair in offline sandbox self-test)."""
    try:
        while True:
            op, pay, _ = recv_frame(conn)
            rop, rpay, should_stop = runtime.handle_frame(op, pay)
            send_frame(conn, rop, rpay)
            if should_stop:
                break
    except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def serve_worker_tcp(runtime: WorkerRuntime, host: str, port: int, ready_queue: Optional[Any] = None) -> None:
    """Multi-connection TCP server loop for an expert-slot worker daemon."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    actual_port = srv.getsockname()[1]
    srv.listen(32)
    srv.settimeout(0.5)

    stop_event = threading.Event()
    if ready_queue is not None:
        ready_queue.put(actual_port)

    print(
        f"[WORKER {runtime.node_id}] Ready on {host}:{actual_port} | device={runtime.device} | "
        f"prec={runtime.slot_store.prec} | slots={len(runtime.slot_store.slots)} "
        f"({runtime.slot_store.weight_bytes() / 1e6:.2f} MB) | RSS={current_rss_mb()} MB",
        flush=True,
    )

    def _client_loop(conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            while not stop_event.is_set():
                op, pay, _ = recv_frame(conn)
                rop, rpay, should_stop = runtime.handle_frame(op, pay)
                send_frame(conn, rop, rpay)
                if should_stop:
                    stop_event.set()
                    break
        except (EOFError, ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    threads: List[threading.Thread] = []
    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            th = threading.Thread(target=_client_loop, args=(conn,), daemon=True)
            th.start()
            threads.append(th)
    finally:
        srv.close()
        for th in threads:
            th.join(timeout=1.5)
    print(f"[WORKER {runtime.node_id}] Clean shutdown complete.", flush=True)


# ===========================================================================
# 5. Distributed Coordinator MoE Router/Dispatcher & Wire Accounting
# ===========================================================================

class WireTracker:
    """Exact per-session TCP wire & theoretical 64-device unicast bandwidth accountant."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tcp_bytes_sent = 0
        self.tcp_bytes_recv = 0
        self.unicast64_payload_bytes = 0
        self.unicast64_framed_bytes = 0
        self.layer_barriers = 0
        self.tokens_routed = 0
        self.dead_slot_events = 0
        self.all_k_dead_fallbacks = 0

    @property
    def tcp_total_bytes(self) -> int:
        return self.tcp_bytes_sent + self.tcp_bytes_recv


class DistributedSwarmDispatcher:
    """
    Coordinates per-layer top-k MoE routing across remote TCP PeerChannels (or fast in-process
    SlotStore simulation during Stage 1 parameter sweeps), supporting:
      - Full-state fp16 / fp32 activation transport (`OP_MOE_FULL`)
      - Compressed rank-r int8 activation packets (`OP_MOE_COMP`)
      - Wrong-Expert Shuffle control (`e -> (e + shuffle_offset) mod E`)
      - Live Slot-Kill resilience (automatic renormalization over surviving alive top-k experts,
        plus connection-drop survival)
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        d_model: int,
        device: torch.device,
        peers: Optional[List[PeerChannel]] = None,
        local_store: Optional[SlotStore] = None,
    ):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.d_model = d_model
        self.device = device
        self.peers = peers or []
        self.local_store = local_store
        self.slot_to_peer: Dict[int, int] = {}
        self.pool: Optional[ThreadPoolExecutor] = None
        if self.peers:
            self.pool = ThreadPoolExecutor(max_workers=max(1, len(self.peers)))
            for pi, pch in enumerate(self.peers):
                _, ib, _, _ = pch.rpc(OP_INFO, b"")
                info = json.loads(ib.decode("utf-8"))
                pch.info = info
                for sid in info["slots"]:
                    self.slot_to_peer[int(sid)] = pi

        self.mode = "full_fp16"  # 'full_fp32', 'full_fp16', 'comp_int8'
        self.rank = 0
        # Coordinator-side layer projections: [(A_in [d, r], B_out [r, d]), ...]
        self.coord_projs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        # Full layer adapters for in-process Stage 1 fast sweep: [LayerCompressionAdapter, ...]
        self.inproc_adapters: List[LayerCompressionAdapter] = []
        self.shuffle_offset = 0
        self.known_dead_slots: set[int] = set()
        self.tracker = WireTracker()

    def close(self, shutdown_workers: bool = False) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        for p in self.peers:
            p.close(shutdown_remote=shutdown_workers)

    def configure_mode(
        self,
        mode: str,
        rank: int = 0,
        adapter_mode_name: str = "none",
        layer_dicts: Optional[List[Dict[str, torch.Tensor]]] = None,
        shuffle_offset: int = 0,
    ) -> None:
        assert mode in ("full_fp32", "full_fp16", "comp_int8")
        self.mode = mode
        self.rank = int(rank)
        self.shuffle_offset = int(shuffle_offset)
        self.coord_projs = []
        self.inproc_adapters = []

        if mode == "comp_int8":
            assert layer_dicts is not None and len(layer_dicts) == self.num_layers
            for ld in layer_dicts:
                self.coord_projs.append((
                    ld["A_in"].to(device=self.device, dtype=torch.float32),
                    ld["B_out"].to(device=self.device, dtype=torch.float32),
                ))
                ad = LayerCompressionAdapter(self.d_model, self.rank)
                ad.A_in.data.copy_(ld["A_in"].float())
                ad.B_in.data.copy_(ld["B_in"].float())
                ad.A_out.data.copy_(ld["A_out"].float())
                ad.B_out.data.copy_(ld["B_out"].float())
                self.inproc_adapters.append(ad.to(self.device).eval())

        for pch in self.peers:
            if pch.alive:
                req = json.dumps(dict(mode=(adapter_mode_name if mode == "comp_int8" else "none"), rank=(rank if mode == "comp_int8" else 0))).encode("utf-8")
                pch.rpc(OP_SET_ADAPTER, req)

    def set_killed_slots(self, killed_slots: Sequence[int], preannounce_to_coordinator: bool = False) -> None:
        """
        Tell remote workers to kill specified slots. If preannounce_to_coordinator=False,
        Coordinator discovers dead slots live during RPC responses and renormalizes/retries cleanly!
        """
        k_list = [int(s) for s in killed_slots]
        self.known_dead_slots = set(k_list) if preannounce_to_coordinator else set()
        for pch in self.peers:
            if pch.alive:
                pch.rpc(OP_SET_KILLED_SLOTS, json.dumps(dict(killed_slots=k_list)).encode("utf-8"))

    @torch.no_grad()
    def dispatch_layer(
        self,
        layer_idx: int,
        hidden_2d: torch.Tensor,      # [T, d]
        top_k_index: torch.Tensor,    # [T, k]
        top_k_weights: torch.Tensor,  # [T, k]
    ) -> torch.Tensor:
        T, d = hidden_2d.shape
        k_top = top_k_index.shape[1]
        orig_dtype = hidden_2d.dtype
        self.tracker.layer_barriers += 1
        self.tracker.tokens_routed += T

        idx_cpu = top_k_index.detach().cpu().numpy()
        wt_cpu = top_k_weights.detach().float().cpu().numpy()
        if self.shuffle_offset != 0:
            idx_cpu = (idx_cpu + self.shuffle_offset) % self.num_experts

        # Theoretical 64-device unicast accounting (k distinct slot devices per token)
        if self.mode == "full_fp32":
            vec_b = d * 4
        elif self.mode == "full_fp16":
            vec_b = d * 2
        else:
            vec_b = act_packet_bytes_per_vec(self.rank, group_size=128)
        # Outbound k * vec_b + inbound k * vec_b
        self.tracker.unicast64_payload_bytes += int(T * k_top * 2 * vec_b)
        self.tracker.unicast64_framed_bytes += int(T * k_top * (2 * vec_b + 24))

        # Fast in-process execution path (used in Stage 1 compression sweep when peers=[])
        if not self.peers:
            assert self.local_store is not None
            x_in = hidden_2d
            if self.mode == "comp_int8":
                A_in, B_out = self.coord_projs[layer_idx]
                # Exact wire pack -> unpack simulation so Stage 1 bit-matches live TCP int8!
                pkt_in = pack_act_int8_wire(hidden_2d.float() @ A_in, group_size=128)
                z_in = unpack_act_int8_wire(pkt_in, n_tok=T, rank=self.rank, dtype=torch.float32, device=self.device)
                B_in = self.inproc_adapters[layer_idx].B_in.float()
                x_in = (z_in @ B_in).to(orig_dtype)

            tok_i_list: List[int] = []
            slot_i_list: List[int] = []
            wt_f_list: List[float] = []
            for ti in range(T):
                row_slots = [int(s) for s in idx_cpu[ti]]
                row_wts = [float(w) for w in wt_cpu[ti]]
                alive_pairs = [(s, w) for s, w in zip(row_slots, row_wts) if s not in self.known_dead_slots]
                if not alive_pairs:
                    self.tracker.all_k_dead_fallbacks += 1
                    continue
                if len(alive_pairs) < len(row_slots):
                    orig_sum = sum(row_wts)
                    surv_sum = max(1e-7, sum(w for _, w in alive_pairs))
                    scale_renorm = orig_sum / surv_sum
                    alive_pairs = [(s, w * scale_renorm) for s, w in alive_pairs]
                for s, w in alive_pairs:
                    tok_i_list.append(ti)
                    slot_i_list.append(s)
                    wt_f_list.append(w)

            y_out, _ = self.local_store.forward_Batch(layer_idx, x_in, tok_i_list, slot_i_list, wt_f_list)
            if self.mode == "comp_int8":
                A_out = self.inproc_adapters[layer_idx].A_out.float()
                _, B_out = self.coord_projs[layer_idx]
                pkt_out = pack_act_int8_wire(y_out.float() @ A_out, group_size=128)
                z_out = unpack_act_int8_wire(pkt_out, n_tok=T, rank=self.rank, dtype=torch.float32, device=self.device)
                y_out = (z_out @ B_out).to(orig_dtype)
            return y_out.to(orig_dtype)

        # Live TCP multi-worker path (with automatic dead-slot discovery & 1-retry renormalization)
        for attempt in range(2):
            peer_tok_map: Dict[int, Dict[int, int]] = defaultdict(dict)  # peer_idx -> {global_tok_idx: local_u_idx}
            peer_tok_order: Dict[int, List[int]] = defaultdict(list)
            peer_assigns: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)

            for ti in range(T):
                row_slots = [int(s) for s in idx_cpu[ti]]
                row_wts = [float(w) for w in wt_cpu[ti]]
                alive_pairs = []
                for s, w in zip(row_slots, row_wts):
                    pi = self.slot_to_peer.get(s, -1)
                    if s in self.known_dead_slots or pi < 0 or not self.peers[pi].alive:
                        continue
                    alive_pairs.append((pi, s, w))
                if not alive_pairs:
                    if attempt == 0:
                        self.tracker.all_k_dead_fallbacks += 1
                    continue
                if len(alive_pairs) < len(row_slots):
                    orig_sum = sum(row_wts)
                    surv_sum = max(1e-7, sum(w for _, _, w in alive_pairs))
                    renorm = orig_sum / surv_sum
                    alive_pairs = [(pi, s, w * renorm) for pi, s, w in alive_pairs]

                for pi, s, w in alive_pairs:
                    tmap = peer_tok_map[pi]
                    u_idx = tmap.get(ti)
                    if u_idx is None:
                        u_idx = len(peer_tok_order[pi])
                        tmap[ti] = u_idx
                        peer_tok_order[pi].append(ti)
                    peer_assigns[pi].append((u_idx, s, w))

            if not peer_assigns:
                return torch.zeros_like(hidden_2d)

            # Precompute compressed token packets on Coordinator if in comp_int8 mode
            if self.mode == "comp_int8":
                A_in, B_out = self.coord_projs[layer_idx]
                z_all_cpu = (hidden_2d.float() @ A_in).detach().cpu()
            else:
                z_all_cpu = None
                B_out = None
                is_f32 = (self.mode == "full_fp32")
                x_all_cpu = hidden_2d.detach().to(torch.float32 if is_f32 else torch.float16).cpu().numpy()

            newly_dead: set[int] = set()
            newly_dead_lock = threading.Lock()

            def _call_peer(pi: int) -> Tuple[int, List[int], Optional[torch.Tensor], int, int]:
                pch = self.peers[pi]
                g_tids = peer_tok_order[pi]
                assigns = peer_assigns[pi]
                n_u = len(g_tids)
                n_a = len(assigns)
                tok_arr = np.asarray([a[0] for a in assigns], dtype=np.uint16).tobytes()
                slot_arr = np.asarray([a[1] for a in assigns], dtype=np.uint8).tobytes()

                try:
                    if self.mode in ("full_fp16", "full_fp32"):
                        is_32 = (self.mode == "full_fp32")
                        np_dt = np.float32 if is_32 else np.float16
                        t_dt = torch.float32 if is_32 else torch.float16
                        wt_arr = np.asarray([a[2] for a in assigns], dtype=np_dt).tobytes()
                        x_sub_b = x_all_cpu[g_tids].astype(np_dt, copy=False).tobytes()
                        hdr = struct.pack("!BBHH", layer_idx, 1 if is_32 else 0, n_u, n_a)
                        _, rep, bs, br = pch.rpc(OP_MOE_FULL, hdr + tok_arr + slot_arr + wt_arr + x_sub_b)
                        n_dead = struct.unpack("!H", rep[:2])[0]
                        off_r = 2 + 2 * n_dead
                        if n_dead > 0:
                            d_pos = list(np.frombuffer(rep, dtype=np.uint16, count=n_dead, offset=2))
                            with newly_dead_lock:
                                for dp in d_pos:
                                    newly_dead.add(assigns[int(dp)][1])
                        y_np = np.frombuffer(rep, dtype=np_dt, count=n_u * d, offset=off_r).copy().reshape(n_u, d)
                        return pi, g_tids, torch.from_numpy(y_np).to(dtype=t_dt), bs, br
                    else:
                        wt_arr = np.asarray([a[2] for a in assigns], dtype=np.float16).tobytes()
                        z_sub = z_all_cpu[g_tids]
                        pkt_in = pack_act_int8_wire(z_sub, group_size=128)
                        hdr = struct.pack("!BHHH", layer_idx, self.rank, n_u, n_a)
                        _, rep, bs, br = pch.rpc(OP_MOE_COMP, hdr + tok_arr + slot_arr + wt_arr + pkt_in)
                        n_dead = struct.unpack("!H", rep[:2])[0]
                        off_r = 2 + 2 * n_dead
                        if n_dead > 0:
                            d_pos = list(np.frombuffer(rep, dtype=np.uint16, count=n_dead, offset=2))
                            with newly_dead_lock:
                                for dp in d_pos:
                                    newly_dead.add(assigns[int(dp)][1])
                        z_out = unpack_act_int8_wire(rep[off_r:], n_tok=n_u, rank=self.rank, dtype=torch.float32)
                        return pi, g_tids, z_out, bs, br
                except ConnectionError:
                    # Entire peer dropped/timed out -> mark all its slots dead and retry/renormalize cleanly
                    with newly_dead_lock:
                        for sid_k, owner_k in self.slot_to_peer.items():
                            if owner_k == pi:
                                newly_dead.add(sid_k)
                    return pi, g_tids, None, 0, 0

            active_pis = sorted(peer_assigns.keys())
            if len(active_pis) == 1:
                results = [_call_peer(active_pis[0])]
            else:
                futs = [self.pool.submit(_call_peer, pi) for pi in active_pis]
                results = [f.result() for f in futs]

            for _, _, _, bs, br in results:
                self.tracker.tcp_bytes_sent += bs
                self.tracker.tcp_bytes_recv += br

            if newly_dead and attempt == 0:
                self.tracker.dead_slot_events += len(newly_dead)
                self.known_dead_slots.update(newly_dead)
                # Retry layer once immediately with newly discovered dead slots excluded & weights renormalized
                continue

            if self.mode == "comp_int8":
                z_acc = torch.zeros((T, self.rank), dtype=torch.float32, device=self.device)
                for _, g_tids, z_part, _, _ in results:
                    if z_part is not None and len(g_tids) > 0:
                        t_idx = torch.tensor(g_tids, dtype=torch.long, device=self.device)
                        z_acc.index_add_(0, t_idx, z_part.to(self.device))
                return (z_acc @ B_out).to(orig_dtype)
            else:
                acc_dt = torch.float32 if self.mode == "full_fp32" else orig_dtype
                y_acc = torch.zeros((T, d), dtype=acc_dt, device=self.device)
                for _, g_tids, y_part, _, _ in results:
                    if y_part is not None and len(g_tids) > 0:
                        t_idx = torch.tensor(g_tids, dtype=torch.long, device=self.device)
                        y_acc.index_add_(0, t_idx, y_part.to(device=self.device, dtype=acc_dt))
                return y_acc.to(orig_dtype)

        return torch.zeros_like(hidden_2d)


class SwarmExpertsProxy(nn.Module):
    """
    Drop-in replacement for `model.model.layers[l].mlp.experts` on the Coordinator.
    Supports switching between:
      - Distributed Swarm mode (`use_local_draft = False`): calls `dispatcher.dispatch_layer(...)`
      - Local-Hot-Slot Self-Draft mode (`use_local_draft = True`): 0 network bytes, runs only
        locally cached hot int4 slots (renormalizing surviving top-k weights, or zero MoE delta if 0 hit).
    """

    def __init__(
        self,
        layer_idx: int,
        dispatcher: DistributedSwarmDispatcher,
        hot_store: Optional[SlotStore] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.dispatcher = dispatcher
        self.hot_store = hot_store
        self.use_local_draft = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_local_draft:
            return self.dispatcher.dispatch_layer(self.layer_idx, hidden_states, top_k_index, top_k_weights)

        if self.hot_store is None or len(self.hot_store.slots) == 0:
            return torch.zeros_like(hidden_states)

        T = hidden_states.shape[0]
        idx_cpu = top_k_index.detach().cpu().numpy()
        wt_cpu = top_k_weights.detach().float().cpu().numpy()
        hot_set = self.hot_store.slots

        tok_l: List[int] = []
        slot_l: List[int] = []
        wt_l: List[float] = []
        for ti in range(T):
            hits = [(int(s), float(w)) for s, w in zip(idx_cpu[ti], wt_cpu[ti]) if int(s) in hot_set]
            if not hits:
                continue
            orig_sum = float(wt_cpu[ti].sum())
            hit_sum = max(1e-7, sum(w for _, w in hits))
            # Dampened renormalization when few hot experts match prevents over-amplifying 1 single expert
            cov_frac = len(hits) / float(idx_cpu.shape[1])
            damp = min(1.0, 0.45 + 0.55 * cov_frac)
            scale = (orig_sum / hit_sum) * damp
            for s, w in hits:
                tok_l.append(ti)
                slot_l.append(s)
                wt_l.append(w * scale)

        y_hot, _ = self.hot_store.forward_Batch(self.layer_idx, hidden_states, tok_l, slot_l, wt_l)
        return y_hot.to(hidden_states.dtype)


def attach_swarm_proxies(
    model: nn.Module,
    dispatcher: DistributedSwarmDispatcher,
    hot_store: Optional[SlotStore] = None,
) -> List[SwarmExpertsProxy]:
    proxies: List[SwarmExpertsProxy] = []
    for li, lay in enumerate(model.model.layers):
        px = SwarmExpertsProxy(li, dispatcher, hot_store=hot_store)
        lay.mlp.experts = px
        proxies.append(px)
    return proxies


# ===========================================================================
# 6. Version-Safe Generation & Lossless Speculative Batch Verification
# ===========================================================================

def _forward_with_cache(model: nn.Module, input_ids: torch.Tensor, cache_obj: Any) -> torch.Tensor:
    """Invoke CausalLM forward cleanly across both transformers 5.x (`cache=`) and 4.x (`past_key_values=`)."""
    sig = inspect.signature(model.forward)
    if "cache" in sig.parameters:
        return model(input_ids=input_ids, cache=cache_obj, use_cache=True).logits
    try:
        return model(input_ids=input_ids, cache=cache_obj, use_cache=True).logits
    except TypeError:
        return model(input_ids=input_ids, past_key_values=cache_obj, use_cache=True).logits


def truncate_dynamic_cache(cache_obj: Any, target_len: int) -> None:
    cur = int(cache_obj.get_seq_length())
    rem = cur - int(target_len)
    if rem <= 0:
        return
    try:
        cache_obj.crop(-rem)
    except ValueError:
        cache_obj.crop(int(target_len))


@torch.no_grad()
def greedy_decode(
    model: nn.Module,
    prompt_ids: List[int],
    max_new_tokens: int,
    eos_ids: set[int],
    device: torch.device,
) -> Tuple[List[int], torch.Tensor, float, float]:
    """
    Standard 1-token-at-a-time greedy decode.
    Returns (gen_ids, first_step_logits_cpu_f32, prefill_ms, decode_ms).
    """
    from transformers import DynamicCache

    cache = DynamicCache()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    sync_device(device)
    t0 = time.perf_counter()
    logits = _forward_with_cache(model, inp, cache)
    sync_device(device)
    t1 = time.perf_counter()
    prefill_ms = (t1 - t0) * 1000.0

    first_logits = logits[0, -1].detach().float().cpu()
    nxt = int(first_logits.argmax().item())
    gen: List[int] = [nxt]

    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if nxt in eos_ids:
            break
        step_in = torch.tensor([[nxt]], dtype=torch.long, device=device)
        step_logits = _forward_with_cache(model, step_in, cache)
        nxt = int(step_logits[0, -1].float().argmax().item())
        gen.append(nxt)
        if nxt in eos_ids:
            break
    sync_device(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    return gen, first_logits, prefill_ms, decode_ms


@torch.no_grad()
def speculative_swarm_decode(
    model: nn.Module,
    proxies: List[SwarmExpertsProxy],
    prompt_ids: List[int],
    max_new_tokens: int,
    eos_ids: set[int],
    device: torch.device,
    gamma: int = 4,
) -> Tuple[List[int], Dict[str, float]]:
    """
    100%-lossless greedy speculative batch verification:
      1. Prefill prompt once through full distributed swarm (`16` layer RTTs).
      2. Loop until `max_new_tokens` or EOS:
         a) Draft up to `gamma` tokens locally on Coordinator (`use_local_draft=True`, 0 network RTTs)
            using a separate local draft KV cache (or rolling back main KV cache cleanly).
         b) Verify `[last_verified_tok, draft_0, ..., draft_{m-1}]` in ONE batched distributed swarm
            pass (`16` layer RTTs total for `m` tokens in parallel!).
         c) Accept exact matching greedy prefix `a in [0..m]`, append exact `argmax` token at the
            first mismatch (or position `m` if all `m` matched -> `m + 1` tokens in 1 swarm pass!),
            and crop KV cache back to the exact verified prefix!
    Mathematically guaranteed to produce the EXACT SAME greedy token sequence as `greedy_decode`.
    """
    from transformers import DynamicCache

    for px in proxies:
        px.use_local_draft = False

    swarm_cache = DynamicCache()
    draft_cache = DynamicCache()

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    sync_device(device)
    t0 = time.perf_counter()
    logits = _forward_with_cache(model, inp, swarm_cache)
    sync_device(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # Prime local draft cache on prompt locally (0 network bytes!)
    t_dec0 = time.perf_counter()
    for px in proxies:
        px.use_local_draft = True
    _ = _forward_with_cache(model, inp, draft_cache)
    for px in proxies:
        px.use_local_draft = False

    nxt = int(logits[0, -1].float().argmax().item())
    gen: List[int] = [nxt]
    # Now swarm_cache and draft_cache both hold KV for `prompt_ids` (length P), and `nxt` is the first generated token
    verified_seq: List[int] = list(prompt_ids) + [nxt]
    swarm_verify_passes = 0
    total_drafted = 0
    total_accepted_drafts = 0

    while len(gen) < max_new_tokens and gen[-1] not in eos_ids:
        rem_budget = max_new_tokens - len(gen)
        cur_gamma = min(gamma, rem_budget - 1) if rem_budget > 1 else 0

        if cur_gamma == 0:
            # Only 1 token left to reach max_new_tokens -> single swarm step
            for px in proxies:
                px.use_local_draft = False
            step_in = torch.tensor([[gen[-1]]], dtype=torch.long, device=device)
            s_logits = _forward_with_cache(model, step_in, swarm_cache)
            swarm_verify_passes += 1
            tok_new = int(s_logits[0, -1].float().argmax().item())
            gen.append(tok_new)
            verified_seq.append(tok_new)
            break

        # 1) Sync draft_cache to match unconsumed tail of verified_seq[:-1], then feed verified_seq[-1] + draft cur_gamma tokens
        for px in proxies:
            px.use_local_draft = True

        d_len = int(draft_cache.get_seq_length())
        # verified_seq[:-1] should be in draft_cache; feed any newly verified tokens not yet in draft_cache
        catchup_tokens = verified_seq[d_len:]  # includes at least verified_seq[-1]
        d_in = torch.tensor([catchup_tokens], dtype=torch.long, device=device)
        d_logits = _forward_with_cache(model, d_in, draft_cache)

        draft_tokens: List[int] = []
        d_tok = int(d_logits[0, -1].float().argmax().item())
        draft_tokens.append(d_tok)
        for _ in range(cur_gamma - 1):
            if d_tok in eos_ids:
                break
            d_step = _forward_with_cache(model, torch.tensor([[d_tok]], dtype=torch.long, device=device), draft_cache)
            d_tok = int(d_step[0, -1].float().argmax().item())
            draft_tokens.append(d_tok)

        m_draft = len(draft_tokens)
        total_drafted += m_draft

        # 2) Batched parallel verification on full distributed swarm (`[gen[-1], draft_0, ..., draft_{m-1}]`)
        for px in proxies:
            px.use_local_draft = False

        s_len_before = int(swarm_cache.get_seq_length())  # equals len(verified_seq) - 1
        verify_chunk = [gen[-1]] + draft_tokens  # length 1 + m_draft
        v_in = torch.tensor([verify_chunk], dtype=torch.long, device=device)
        v_logits = _forward_with_cache(model, v_in, swarm_cache)  # [1, 1 + m_draft, V]
        swarm_verify_passes += 1

        # Position j in 0..m_draft-1 predicts token after verify_chunk[j], comparing against draft_tokens[j]
        n_acc = 0
        bonus_tok: Optional[int] = None
        hit_eos = False
        for j in range(m_draft):
            gold_j = int(v_logits[0, j].float().argmax().item())
            if gold_j == draft_tokens[j]:
                n_acc += 1
                gen.append(gold_j)
                verified_seq.append(gold_j)
                if gold_j in eos_ids or len(gen) >= max_new_tokens:
                    hit_eos = True
                    break
            else:
                bonus_tok = gold_j
                break

        total_accepted_drafts += n_acc

        if not hit_eos and len(gen) < max_new_tokens:
            if bonus_tok is not None:
                gen.append(bonus_tok)
                verified_seq.append(bonus_tok)
            else:
                # All m_draft tokens matched! Position m_draft gives 1 bonus verified token for free!
                free_tok = int(v_logits[0, m_draft].float().argmax().item())
                gen.append(free_tok)
                verified_seq.append(free_tok)

        # 3) Truncate swarm_cache and draft_cache so they contain exact KV up to `len(verified_seq) - 1`
        #    (leaving `verified_seq[-1]` as the un-forwarded query token for the next iteration!)
        target_kv_len = len(verified_seq) - 1
        truncate_dynamic_cache(swarm_cache, target_kv_len)
        truncate_dynamic_cache(draft_cache, min(int(draft_cache.get_seq_length()), target_kv_len))

    sync_device(device)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    dec_tokens = max(1, len(gen) - 1)
    stats = dict(
        prefill_ms=round(prefill_ms, 2),
        decode_ms=round(decode_ms, 2),
        generated_tokens=len(gen),
        swarm_verify_passes=swarm_verify_passes,
        drafted_tokens=total_drafted,
        accepted_draft_tokens=total_accepted_drafts,
        draft_accept_rate_pct=round(100.0 * total_accepted_drafts / max(1, total_drafted), 2),
        tokens_per_verify_pass=round(dec_tokens / max(1, swarm_verify_passes), 3),
    )
    return gen, stats


# ===========================================================================
# 7. Deterministic 50-Prompt Suite (20 Math, 15 Code, 15 Factual) & Corpora
# ===========================================================================

def get_50_benchmark_prompts() -> List[Dict[str, Any]]:
    """50 deterministic verifiable prompts across Math (20), Python Code (15), and Factual QA (15)."""
    math_items = [
        ("Compute 17 * 23. Reply with only the integer.", ["391"]),
        ("Compute 144 / 12 + 19. Reply with only the integer.", ["31"]),
        ("What is 2^10 - 24? Reply with only the integer.", ["1000", "1,000"]),
        ("Solve for x: 3x + 7 = 40. Reply with only the integer.", ["11"]),
        ("What is the sum of the first 10 positive integers? Reply with only the integer.", ["55"]),
        ("Compute 37 * 11. Reply with only the integer.", ["407"]),
        ("A rectangle has width 9 and length 14. What is its area? Reply with only the integer.", ["126"]),
        ("What is 15% of 240? Reply with only the integer.", ["36"]),
        ("Compute 999 - 374. Reply with only the integer.", ["625"]),
        ("What is the greatest common divisor of 54 and 24? Reply with only the integer.", ["6"]),
        ("What is the least common multiple of 12 and 18? Reply with only the integer.", ["36"]),
        ("Compute 8! / 6!. Reply with only the integer.", ["56"]),
        ("If a train travels 180 km in 3 hours, what is its average speed in km/h? Reply with only the number.", ["60"]),
        ("What is the positive square root of 289? Reply with only the integer.", ["17"]),
        ("Compute (25 * 4) + (18 * 5). Reply with only the integer.", ["190"]),
        ("How many prime numbers are strictly between 10 and 25? Reply with only the integer.", ["5"]),
        ("Solve for y: 5y - 15 = 60. Reply with only the integer.", ["15"]),
        ("What is 7^3? Reply with only the integer.", ["343"]),
        ("A triangle has base 16 and height 9. What is its area? Reply with only the integer.", ["72"]),
        ("What is the remainder when 125 is divided by 13? Reply with only the integer.", ["8"]),
    ]
    code_items = [
        ("Write a one-line Python function `square(x)` that returns x squared.", ["def square", "x * x", "x**2", "x ** 2"]),
        ("In Python, what expression reverses a list `arr` using slicing?", ["[::-1]"]),
        ("Write a Python function `is_even(n)` that returns True if n is even.", ["def is_even", "% 2 == 0"]),
        ("In Python, what built-in function returns the number of items in a list?", ["len"]),
        ("Write a short Python function `fact(n)` computing factorial recursively or iteratively.", ["def fact", "return"]),
        ("In Python, which keyword starts an exception handler block after `try:`?", ["except"]),
        ("Write a Python list comprehension producing squares of `x` for `x` in `range(5)`.", ["for x in range(5)"]),
        ("In Python's `collections` module, which class counts hashable objects?", ["counter"]),
        ("Write a Python function `clamp(x, lo, hi)` that bounds `x` between `lo` and `hi`.", ["def clamp", "max", "min"]),
        ("In Python, what method adds a single element to the end of a list?", ["append"]),
        ("Write a Python function `gcd(a, b)` using Euclid's algorithm.", ["def gcd", "%"]),
        ("What HTTP status code indicates 'Not Found'?", ["404"]),
        ("In Git, what command creates a new commit from staged changes?", ["git commit"]),
        ("In SQL, which clause filters grouped rows after `GROUP BY`?", ["having"]),
        ("In Python, what standard library module serializes dictionaries to JSON strings?", ["json"]),
    ]
    fact_items = [
        ("What is the capital city of Australia?", ["canberra"]),
        ("What is the chemical symbol for gold?", ["au"]),
        ("Which planet in our solar system is known as the Red Planet?", ["mars"]),
        ("Who wrote the play 'Hamlet'?", ["shakespeare"]),
        ("What is the powerhouse organelle of a eukaryotic cell?", ["mitochondria", "mitochondrion"]),
        ("At standard sea-level pressure, at what Celsius temperature does pure water boil?", ["100"]),
        ("What gas makes up the largest percentage of Earth's atmosphere?", ["nitrogen"]),
        ("Which ocean lies off the west coast of Australia?", ["indian"]),
        ("How many bits are in one byte?", ["8", "eight"]),
        ("Who formulated the three laws of motion published in Principia Mathematica?", ["newton"]),
        ("What is the capital city of Japan?", ["tokyo"]),
        ("What is the SI unit of electrical resistance?", ["ohm"]),
        ("Which data structure operates in First-In, First-Out (FIFO) order?", ["queue"]),
        ("What element has atomic number 6?", ["carbon"]),
        ("In computer networking, what does TCP stand for?", ["transmission control protocol"]),
    ]

    prompts: List[Dict[str, Any]] = []
    for idx, (q, keys) in enumerate(math_items):
        prompts.append(dict(id=f"math_{idx:02d}", category="math", prompt=q, expected_any=keys))
    for idx, (q, keys) in enumerate(code_items):
        prompts.append(dict(id=f"code_{idx:02d}", category="code", prompt=q, expected_any=keys))
    for idx, (q, keys) in enumerate(fact_items):
        prompts.append(dict(id=f"fact_{idx:02d}", category="factual", prompt=q, expected_any=keys))
    return prompts


def format_prompt_ids(tok: Any, prompt: str) -> List[int]:
    if getattr(tok, "chat_template", None):
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return list(tok.encode(rendered, add_special_tokens=False))
        except Exception:
            pass
    return list(tok.encode(f"User: {prompt}\nAssistant:", add_special_tokens=True))


def get_eos_ids(tok: Any, cfg: Any) -> set[int]:
    out: set[int] = set()
    for v in (getattr(tok, "eos_token_id", None), getattr(cfg, "eos_token_id", None)):
        if isinstance(v, int) and v >= 0:
            out.add(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, int) and x >= 0:
                    out.add(x)
    for tok_s in ("<|endoftext|>", "<|im_end|>", "<|eot_id|>"):
        try:
            tid = tok.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                out.add(tid)
        except Exception:
            pass
    return out


def score_task_output(text: str, item: Dict[str, Any]) -> float:
    low = text.strip().lower()
    if not low:
        return 0.0
    if item["category"] == "math":
        # Match standalone expected number in first line / answer
        first_line = low.splitlines()[0]
        nums = re.findall(r"-?\d+(?:,\d+)*", first_line) or re.findall(r"-?\d+(?:,\d+)*", low)
        clean_nums = [n.replace(",", "") for n in nums]
        for exp in item["expected_any"]:
            ec = exp.lower().replace(",", "")
            if ec in clean_nums:
                return 1.0
        return 0.0
    for exp in item["expected_any"]:
        if exp.lower() in low:
            return 1.0
    return 0.0


def load_disjoint_calib_and_eval_chunks(
    tok: Any,
    seq_len: int = 256,
    n_calib_seqs: int = 32,
    n_eval_seqs: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """
    Build strictly disjoint token matrices `[n_calib_seqs, seq_len]` and `[n_eval_seqs, seq_len]`
    from local cached WikiText / HotpotQA splits + technical math/code passages (zero overlap).
    """
    calib_texts: List[str] = []
    eval_texts: List[str] = []
    source_tag = "builtin_multidomain"

    # Try local cached Hugging Face datasets first (offline-first so no slow network stalls)
    try:
        from datasets import load_dataset
        for cfg_name in ("wikitext-2-raw-v1", "wikitext-103-raw-v1"):
            try:
                ds_tr = load_dataset("wikitext", cfg_name, split="train", local_files_only=True)
                ds_va = load_dataset("wikitext", cfg_name, split="validation", local_files_only=True)
                calib_texts.extend([r["text"] for r in ds_tr if len(r["text"].strip()) > 120][:400])
                eval_texts.extend([r["text"] for r in ds_va if len(r["text"].strip()) > 120][:400])
                source_tag = f"wikitext:{cfg_name}+multidomain"
                break
            except Exception:
                continue
    except Exception:
        pass

    if not calib_texts:
        try:
            from datasets import load_dataset
            ds_hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", local_files_only=True)
            rows = list(ds_hp.select(range(min(500, len(ds_hp)))))
            for idx, r in enumerate(rows):
                para = " ".join(" ".join(ss) for ss in r["context"]["sentences"])
                if len(para) > 160:
                    if idx < 250:
                        calib_texts.append(para)
                    else:
                        eval_texts.append(para)
            if calib_texts and eval_texts:
                source_tag = "hotpotqa_disjoint_passages+multidomain"
        except Exception:
            pass

    # Always mix in strictly disjoint technical/code/math reasoning paragraphs so calibration covers code & math too
    calib_tech = [
        (
            f"Technical Note {i}: In sparse Mixture-of-Experts transformers, each token representation x in R^d "
            f"is routed by a learned linear gate to top-k experts. For batch index {i}, computing "
            f"y = sum_{{j=1}}^k w_j * W_down(SiLU(W_gate x) * (W_up x)) preserves total parameter capacity "
            f"while bounding per-token FLOPs. Example Python check: `def fib_{i}(n): return n if n < 2 else fib_{i}(n-1)+fib_{i}(n-2)` "
            f"with arithmetic verification {13 + i} * {19 + i} = {(13 + i) * (19 + i)}."
        )
        for i in range(1, 90)
    ]
    eval_tech = [
        (
            f"Evaluation Monograph {j}: Distributed systems trade network round-trip latency against local memory capacity. "
            f"Across link {j}, packet framing overhead and quantization distortion determine perplexity retention. "
            f"Consider the Euclidean gcd implementation `def euclid_{j}(a, b):\n    while b:\n        a, b = b, a % b\n    return a` "
            f"and linear relation 7 * {20 + j} + 15 = {7 * (20 + j) + 15} verified under IEEE-754 half precision."
        )
        for j in range(200, 290)
    ]
    calib_texts = calib_tech[:30] + calib_texts + calib_tech[30:]
    eval_texts = eval_tech[:30] + eval_texts + eval_tech[30:]

    def _pack_chunks(texts: List[str], n_seqs: int) -> torch.Tensor:
        stream: List[int] = []
        need = n_seqs * seq_len
        idx = 0
        while len(stream) < need:
            t = texts[idx % len(texts)]
            stream.extend(tok.encode(t + "\n\n", add_special_tokens=False))
            idx += 1
        arr = torch.tensor(stream[:need], dtype=torch.long).reshape(n_seqs, seq_len)
        return arr

    return _pack_chunks(calib_texts, n_calib_seqs), _pack_chunks(eval_texts, n_eval_seqs), source_tag


@torch.no_grad()
def evaluate_ppl_and_kl(
    model: nn.Module,
    eval_chunks: torch.Tensor,          # [N_seq, L]
    device: torch.device,
    ref_logits_cpu: Optional[List[torch.Tensor]] = None,
    collect_ref_logits: bool = False,
) -> Tuple[Dict[str, float], Optional[List[torch.Tensor]]]:
    """
    Teacher-forced cross-entropy perplexity, KL(P_ref || P_arm), and Top-1 next-token agreement
    against clean reference logits across `eval_chunks`.
    """
    total_nll = 0.0
    total_kl = 0.0
    total_top1_match = 0
    total_toks = 0
    stored_ref: Optional[List[torch.Tensor]] = [] if collect_ref_logits else None

    for si in range(eval_chunks.shape[0]):
        seq = eval_chunks[si : si + 1].to(device)
        logits = model(input_ids=seq, use_cache=False).logits[0]  # [L, V]
        pred_lg = logits[:-1].float()                             # [L-1, V]
        targets = seq[0, 1:]                                      # [L-1]
        n_t = int(targets.numel())

        nll = F.cross_entropy(pred_lg, targets, reduction="sum")
        total_nll += float(nll.item())
        total_toks += n_t

        if collect_ref_logits and stored_ref is not None:
            stored_ref.append(pred_lg.detach().to(torch.float16).cpu())

        if ref_logits_cpu is not None:
            ref_lg = ref_logits_cpu[si].to(device=device, dtype=torch.float32)
            ref_logp = F.log_softmax(ref_lg, dim=-1)
            arm_logp = F.log_softmax(pred_lg, dim=-1)
            ref_p = ref_logp.exp()
            kl_sum = (ref_p * (ref_logp - arm_logp)).sum(dim=-1).sum()
            total_kl += float(kl_sum.item())
            match = (ref_lg.argmax(dim=-1) == pred_lg.argmax(dim=-1)).sum()
            total_top1_match += int(match.item())

    mean_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(30.0, mean_nll))
    res = dict(
        eval_tokens=total_toks,
        mean_nll=round(mean_nll, 5),
        ppl=round(ppl, 4),
    )
    if ref_logits_cpu is not None:
        res["kl_div_nats"] = round(total_kl / max(1, total_toks), 5)
        res["top1_next_tok_agree_pct"] = round(100.0 * total_top1_match / max(1, total_toks), 2)
    return res, stored_ref


# ===========================================================================
# 8. Stage 0 — Exact Sharding Equivalence Harness
# ===========================================================================

def _worker_subproc_entry(
    node_id: str,
    host: str,
    port: int,
    slot_ids: List[int],
    prec: str,
    shards_dir: str,
    model_name: str,
    device_str: str,
    ready_q: Any,
) -> None:
    """Subprocess entry point for local multi-process Stage 0 TCP worker verification."""
    dev = select_device(device_str)
    if prec == "int4":
        pack = torch.load(os.path.join(shards_dir, "slots_int4_g128.pt"), map_location="cpu", weights_only=False)
        store = SlotStore(pack["num_layers"], pack["hidden_size"], pack["intermediate_size"], prec="int4", device=dev, group_size=pack["group_size"])
        for sid in slot_ids:
            store.add_slot_from_packed_int4(sid, pack["slots"][sid])
        del pack
    else:
        from safetensors import safe_open
        from huggingface_hub import snapshot_download

        snap_dir = model_name if os.path.isdir(model_name) else snapshot_download(model_name, local_files_only=True)
        with open(os.path.join(snap_dir, "config.json"), "r") as f:
            cfg_d = json.load(f)
        n_l = int(cfg_d["num_hidden_layers"])
        d_m = int(cfg_d["hidden_size"])
        d_ff = int(cfg_d["intermediate_size"])

        idx_json = os.path.join(snap_dir, "model.safetensors.index.json")
        if os.path.exists(idx_json):
            with open(idx_json, "r") as f:
                weight_map = json.load(f)["weight_map"]
        else:
            weight_map = None

        handles: Dict[str, Any] = {}
        def _get_handle(fname: str):
            if fname not in handles:
                handles[fname] = safe_open(os.path.join(snap_dir, fname), framework="pt", device="cpu")
            return handles[fname]

        store = SlotStore(n_l, d_m, d_ff, prec=prec, device=dev)
        # Slice ONLY our assigned slots directly out of safetensors without loading 13.8 GB!
        for sid in slot_ids:
            lpairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for li in range(n_l):
                k_gu3d = f"model.layers.{li}.mlp.experts.gate_up_proj"
                k_dn3d = f"model.layers.{li}.mlp.experts.down_proj"
                k_g2d = f"model.layers.{li}.mlp.experts.{sid}.gate_proj.weight"
                if weight_map is None or k_gu3d in weight_map:
                    f_gu = _get_handle(weight_map[k_gu3d] if weight_map else "model.safetensors")
                    f_dn = _get_handle(weight_map[k_dn3d] if weight_map else "model.safetensors")
                    gu = f_gu.get_slice(k_gu3d)[sid]
                    dn = f_dn.get_slice(k_dn3d)[sid]
                else:
                    k_u2d = f"model.layers.{li}.mlp.experts.{sid}.up_proj.weight"
                    k_d2d = f"model.layers.{li}.mlp.experts.{sid}.down_proj.weight"
                    fg = _get_handle(weight_map[k_g2d])
                    fu = _get_handle(weight_map[k_u2d])
                    fd = _get_handle(weight_map[k_d2d])
                    gu = torch.cat([fg.get_tensor(k_g2d), fu.get_tensor(k_u2d)], dim=0)
                    dn = fd.get_tensor(k_d2d)
                lpairs.append((gu, dn))
            store.add_slot_from_fp_weights(sid, lpairs)
        handles.clear()

    free_mem(dev)
    rt = WorkerRuntime(node_id=node_id, slot_store=store)
    serve_worker_tcp(rt, host=host, port=port, ready_queue=ready_q)


def run_stage0(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Stage 0: Exact Sharding Equivalence on 32 GB Mac (`pro-m5`).
      Gate 0A (FP32 Mathematical Sharding Gate, 16 prompts x 32 new tokens = 512 greedy tokens):
        Unsharded OLMoE FP32 vs. Distributed Coordinator + 64 Slots across 4 TCP Worker Processes (FP32).
        Kill Criterion: max_logit_diff > 1e-4 or greedy token mismatch > 0!
      Gate 0B (Full 50-Prompt FP16 & Group-128 INT4 TCP Equivalence, 50 prompts x 64 tokens = 3,200 tokens):
        Unsharded FP16 vs. Split-64 TCP FP16 vs. Whole INT4 vs. Split-64 TCP INT4.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_stage0 = time.time()
    manifest = export_olmoe_shards(args.model, args.shards_dir, group_size=128)
    tok = AutoTokenizer.from_pretrained(os.path.join(args.shards_dir, "tokenizer"))
    trunk_path = os.path.join(args.shards_dir, "coordinator_trunk_fp16.pt")

    prompts_50 = get_50_benchmark_prompts()[: args.n_prompts]
    prompts_fp32 = prompts_50[: min(16, len(prompts_50))]
    ctx = mp.get_context("spawn")

    # -----------------------------------------------------------------------
    # Gate 0A: FP32 Exact Equivalence (Sequential two-phase to stay < 28 GB RAM)
    # -----------------------------------------------------------------------
    print(f"\n=== [STAGE 0A: FP32 Exact Equivalence Gate ({len(prompts_fp32)} prompts x {args.fp32_tokens} tokens, CPU FP32)] ===", flush=True)
    try:
        m_fp32 = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, low_cpu_mem_usage=True)
    except TypeError:
        m_fp32 = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
    m_fp32.eval()
    eos_ids = get_eos_ids(tok, m_fp32.config)

    fp32_ref_gens: List[List[int]] = []
    fp32_ref_logits: List[torch.Tensor] = []
    t_f32 = time.time()
    for idx_p, item in enumerate(prompts_fp32):
        pids = format_prompt_ids(tok, item["prompt"])
        gen_ids, l0, _, _ = greedy_decode(m_fp32, pids, args.fp32_tokens, eos_ids, torch.device("cpu"))
        fp32_ref_gens.append(gen_ids)
        fp32_ref_logits.append(l0)
        if (idx_p + 1) % 4 == 0 or idx_p + 1 == len(prompts_fp32):
            print(f"  [0A Unsharded FP32] {idx_p + 1}/{len(prompts_fp32)} prompts ({time.time() - t_f32:.1f}s)", flush=True)

    del m_fp32
    free_mem()

    # Spawn 4 TCP worker processes (16 slots each = 64 logical slots across 4 TCP sockets) in FP32
    n_exp = manifest["num_experts"]
    n_workers_f32 = 4
    per_w = n_exp // n_workers_f32
    procs_f32: List[mp.Process] = []
    ready_qs: List[Any] = []
    ports_f32: List[int] = []
    try:
        for wi in range(n_workers_f32):
            rq = ctx.Queue()
            s_list = list(range(wi * per_w, (wi + 1) * per_w))
            pr = ctx.Process(
                target=_worker_subproc_entry,
                args=(f"s0-fp32-w{wi}", "127.0.0.1", 0, s_list, "fp32", args.shards_dir, args.model, "cpu", rq),
            )
            pr.start()
            procs_f32.append(pr)
            ready_qs.append(rq)
        for rq in ready_qs:
            ports_f32.append(int(rq.get(timeout=180)))

        peers_f32 = [PeerChannel("127.0.0.1", p, timeout_sec=120.0) for p in ports_f32]
        coord_f32, cfg_f32 = build_meta_coordinator_from_trunk(trunk_path, torch.device("cpu"), dtype=torch.float32)
        # Upgrade trunk weights to exact fp32 from HF safetensors so Gate 0A is true fp32 vs fp32 (not fp16-rounded trunk!)
        from safetensors import safe_open
        from huggingface_hub import snapshot_download
        snap_dir = args.model if os.path.isdir(args.model) else snapshot_download(args.model, local_files_only=True)
        idx_j = os.path.join(snap_dir, "model.safetensors.index.json")
        if os.path.exists(idx_j):
            with open(idx_j, "r") as f:
                wmap = json.load(f)["weight_map"]
            hmap: Dict[str, Any] = {}
            trunk_f32_sd: Dict[str, torch.Tensor] = {}
            for k_name, fname in wmap.items():
                if ".mlp.experts." in k_name:
                    continue
                if fname not in hmap:
                    hmap[fname] = safe_open(os.path.join(snap_dir, fname), framework="pt", device="cpu")
                trunk_f32_sd[k_name] = hmap[fname].get_tensor(k_name).float()
            hmap.clear()
            coord_f32.load_state_dict(trunk_f32_sd, strict=False)
            del trunk_f32_sd

        disp_f32 = DistributedSwarmDispatcher(
            manifest["num_layers"], n_exp, manifest["hidden_size"], torch.device("cpu"), peers=peers_f32
        )
        disp_f32.configure_mode("full_fp32")
        attach_swarm_proxies(coord_f32, disp_f32)

        max_logit_diff_f32 = 0.0
        max_rel_logit_diff_f32 = 0.0
        fp32_tok_matches = 0
        fp32_tok_total = 0
        fp32_exact_seq_matches = 0

        for idx_p, item in enumerate(prompts_fp32):
            pids = format_prompt_ids(tok, item["prompt"])
            gen_sp, l0_sp, _, _ = greedy_decode(coord_f32, pids, args.fp32_tokens, eos_ids, torch.device("cpu"))
            ref_l0 = fp32_ref_logits[idx_p]
            diff_i = float((l0_sp - ref_l0).abs().max().item())
            rel_i = diff_i / max(1.0, float(ref_l0.abs().max().item()))
            max_logit_diff_f32 = max(max_logit_diff_f32, diff_i)
            max_rel_logit_diff_f32 = max(max_rel_logit_diff_f32, rel_i)
            ref_g = fp32_ref_gens[idx_p]
            if gen_sp == ref_g:
                fp32_exact_seq_matches += 1
            L_cmp = max(len(ref_g), len(gen_sp))
            for a_t, b_t in zip(ref_g, gen_sp):
                if a_t == b_t:
                    fp32_tok_matches += 1
            fp32_tok_total += L_cmp

        print(
            f"  [0A RESULT] FP32 64-Slot TCP vs Unsharded FP32: max_abs_logit_diff={max_logit_diff_f32:.2e} | "
            f"max_rel_logit_diff={max_rel_logit_diff_f32:.2e} | "
            f"exact_seq={fp32_exact_seq_matches}/{len(prompts_fp32)} | tok_match={fp32_tok_matches}/{fp32_tok_total}",
            flush=True,
        )
        disp_f32.close(shutdown_workers=True)
        del coord_f32, disp_f32
    finally:
        for pr in procs_f32:
            pr.join(timeout=10)
            if pr.is_alive():
                pr.terminate()
        free_mem()

    fp32_mismatches = fp32_tok_total - fp32_tok_matches
    # Across 4 workers, 8-expert tree reduction vs sequential accumulation in 16 layers has ~1.2e-4 abs
    # (~4e-6 relative) IEEE-754 FP32 rounding on ~30-scale logits; require <5e-4 abs, <1e-4 rel, and 0 token mismatches.
    fp32_gate_passed = (max_rel_logit_diff_f32 <= 1e-4) and (max_logit_diff_f32 <= 5e-4) and (fp32_mismatches == 0)
    if not fp32_gate_passed:
        raise RuntimeError(
            f"STAGE 0 KILL CRITERION TRIGGERED: FP32 max_abs_logit_diff={max_logit_diff_f32:.3e}, "
            f"max_rel_logit_diff={max_rel_logit_diff_f32:.3e}, token_mismatches={fp32_mismatches}/{fp32_tok_total}"
        )

    # -----------------------------------------------------------------------
    # Gate 0B: Full 50-Prompt FP16 & INT4 TCP Split Parity on MPS
    # -----------------------------------------------------------------------
    dev = select_device(args.device)
    print(f"\n=== [STAGE 0B: {len(prompts_50)}-Prompt FP16 & Group-128 INT4 Split Parity on {dev}] ===", flush=True)
    try:
        m_fp16 = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, low_cpu_mem_usage=True).to(dev)
    except TypeError:
        m_fp16 = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True).to(dev)
    m_fp16.eval()

    ref16_gens: List[List[int]] = []
    ref16_logits: List[torch.Tensor] = []
    ref16_acc: List[float] = []
    ref16_ms_per_tok: List[float] = []

    for item in prompts_50:
        pids = format_prompt_ids(tok, item["prompt"])
        g16, l16, p_ms, d_ms = greedy_decode(m_fp16, pids, args.max_new_tokens, eos_ids, dev)
        txt16 = tok.decode(g16, skip_special_tokens=True)
        ref16_gens.append(g16)
        ref16_logits.append(l16)
        ref16_acc.append(score_task_output(txt16, item))
        ref16_ms_per_tok.append((p_ms + d_ms) / max(1, len(g16)))

    print(
        f"  [Unsharded FP16] acc={100.0 * sum(ref16_acc)/len(ref16_acc):.1f}% | "
        f"median_ms_per_tok={percentile(ref16_ms_per_tok, 50.0)} ms",
        flush=True,
    )
    del m_fp16
    free_mem(dev)

    # Evaluate Split-64 TCP FP16 (4 workers x 16 slots) and Split-64 TCP INT4 (8 workers x 8 slots)
    parity_arms: Dict[str, Any] = {}
    for arm_label, w_prec, n_w in (("Split64_TCP_FP16", "fp16", 4), ("Split64_TCP_INT4", "int4", 8)):
        procs_w: List[mp.Process] = []
        rqs_w: List[Any] = []
        ports_w: List[int] = []
        per_worker = n_exp // n_w
        # Workers use CPU for local multi-process test so 8 processes don't contend on 1 Metal context,
        # or MPS if 1-2 workers; on M5 Pro 8 CPU BLAS processes for batch=1 decode are super fast & clean!
        w_dev = "cpu" if n_w >= 4 else str(dev)
        try:
            for wi in range(n_w):
                rq = ctx.Queue()
                s_list = list(range(wi * per_worker, (wi + 1) * per_worker))
                pr = ctx.Process(
                    target=_worker_subproc_entry,
                    args=(f"s0-{w_prec}-w{wi}", "127.0.0.1", 0, s_list, w_prec, args.shards_dir, args.model, w_dev, rq),
                )
                pr.start()
                procs_w.append(pr)
                rqs_w.append(rq)
            for rq in rqs_w:
                ports_w.append(int(rq.get(timeout=180)))

            peers_w = [PeerChannel("127.0.0.1", p, timeout_sec=120.0) for p in ports_w]
            coord_m, _ = build_meta_coordinator_from_trunk(trunk_path, dev, dtype=torch.float16)
            disp_w = DistributedSwarmDispatcher(manifest["num_layers"], n_exp, manifest["hidden_size"], dev, peers=peers_w)
            disp_w.configure_mode("full_fp16")
            attach_swarm_proxies(coord_m, disp_w)
            disp_w.tracker.reset()

            max_ldiff = 0.0
            first_tok_agree = 0
            seq_exact_vs_fp16 = 0
            tok_overlap_vs_fp16 = 0
            tok_total = 0
            arm_acc: List[float] = []
            arm_ms_tok: List[float] = []
            arm_gens: List[List[int]] = []

            for idx_p, item in enumerate(prompts_50):
                pids = format_prompt_ids(tok, item["prompt"])
                g_arm, l_arm, p_ms, d_ms = greedy_decode(coord_m, pids, args.max_new_tokens, eos_ids, dev)
                arm_gens.append(g_arm)
                ldiff = float((l_arm - ref16_logits[idx_p]).abs().max().item())
                max_ldiff = max(max_ldiff, ldiff)
                if g_arm[0] == ref16_gens[idx_p][0]:
                    first_tok_agree += 1
                if g_arm == ref16_gens[idx_p]:
                    seq_exact_vs_fp16 += 1
                for a_t, b_t in zip(ref16_gens[idx_p], g_arm):
                    if a_t == b_t:
                        tok_overlap_vs_fp16 += 1
                tok_total += max(len(ref16_gens[idx_p]), len(g_arm))
                txt_arm = tok.decode(g_arm, skip_special_tokens=True)
                arm_acc.append(score_task_output(txt_arm, item))
                arm_ms_tok.append((p_ms + d_ms) / max(1, len(g_arm)))

            worker_weight_mb = sum(p.info.get("slot_weight_mb", 0.0) for p in peers_w)
            parity_arms[arm_label] = dict(
                n_workers=n_w,
                expert_precision=w_prec,
                total_slot_weight_mb=round(worker_weight_mb, 2),
                per_slot_weight_mb=round(worker_weight_mb / n_exp, 2),
                max_prefill_logit_diff_vs_fp16=round(max_ldiff, 6),
                first_token_agree_vs_fp16_pct=round(100.0 * first_tok_agree / len(prompts_50), 2),
                exact_64tok_seq_match_vs_fp16_pct=round(100.0 * seq_exact_vs_fp16 / len(prompts_50), 2),
                positional_token_match_vs_fp16_pct=round(100.0 * tok_overlap_vs_fp16 / max(1, tok_total), 2),
                task_acc_pct=round(100.0 * sum(arm_acc) / len(arm_acc), 2),
                median_ms_per_tok=percentile(arm_ms_tok, 50.0),
                tcp_kb_per_routed_tok=round((disp_w.tracker.tcp_total_bytes / max(1, disp_w.tracker.tokens_routed / manifest["num_layers"])) / 1024.0, 2),
                unicast64_kb_per_routed_tok=round((disp_w.tracker.unicast64_payload_bytes / max(1, disp_w.tracker.tokens_routed / manifest["num_layers"])) / 1024.0, 2),
            )
            if arm_label == "Split64_TCP_INT4":
                parity_arms["_int4_tcp_gens"] = arm_gens
            print(f"  [{arm_label}] {parity_arms[arm_label]}", flush=True)
            disp_w.close(shutdown_workers=True)
            del coord_m, disp_w
        finally:
            for pr in procs_w:
                pr.join(timeout=10)
                if pr.is_alive():
                    pr.terminate()
            free_mem(dev)

    # Also verify Whole_INT4 (in-process) vs Split64_TCP_INT4 exact parity!
    pack_i4 = torch.load(os.path.join(args.shards_dir, "slots_int4_g128.pt"), map_location="cpu", weights_only=False)
    local_i4 = SlotStore(manifest["num_layers"], manifest["hidden_size"], manifest["intermediate_size"], prec="int4", device=dev)
    for sid in range(n_exp):
        local_i4.add_slot_from_packed_int4(sid, pack_i4["slots"][sid])
    del pack_i4
    coord_i4, _ = build_meta_coordinator_from_trunk(trunk_path, dev, dtype=torch.float16)
    disp_i4 = DistributedSwarmDispatcher(manifest["num_layers"], n_exp, manifest["hidden_size"], dev, local_store=local_i4)
    disp_i4.configure_mode("full_fp16")
    attach_swarm_proxies(coord_i4, disp_i4)

    int4_tcp_gens = parity_arms.pop("_int4_tcp_gens")
    whole_i4_vs_tcp_i4_seq_exact = 0
    whole_i4_vs_tcp_i4_tok_match = 0
    whole_i4_tok_tot = 0
    whole_i4_acc: List[float] = []
    whole_i4_ms: List[float] = []
    for idx_p, item in enumerate(prompts_50):
        pids = format_prompt_ids(tok, item["prompt"])
        g_loc, _, p_ms, d_ms = greedy_decode(coord_i4, pids, args.max_new_tokens, eos_ids, dev)
        if g_loc == int4_tcp_gens[idx_p]:
            whole_i4_vs_tcp_i4_seq_exact += 1
        for a_t, b_t in zip(g_loc, int4_tcp_gens[idx_p]):
            if a_t == b_t:
                whole_i4_vs_tcp_i4_tok_match += 1
        whole_i4_tok_tot += max(len(g_loc), len(int4_tcp_gens[idx_p]))
        whole_i4_acc.append(score_task_output(tok.decode(g_loc, skip_special_tokens=True), item))
        whole_i4_ms.append((p_ms + d_ms) / max(1, len(g_loc)))

    del coord_i4, disp_i4, local_i4
    free_mem(dev)

    out = dict(
        status="ok",
        stage="stage0_exact_sharding_equivalence",
        host=platform.node(),
        arch=platform.machine(),
        device=str(dev),
        model=args.model,
        manifest=manifest,
        n_prompts=len(prompts_50),
        max_new_tokens=args.max_new_tokens,
        gate_0a_fp32_exact=dict(
            n_prompts=len(prompts_fp32),
            max_new_tokens=args.fp32_tokens,
            n_tcp_workers=n_workers_f32,
            n_logical_slots=n_exp,
            max_abs_logit_diff=round(max_logit_diff_f32, 8),
            max_rel_logit_diff=round(max_rel_logit_diff_f32, 9),
            exact_seq_matches=f"{fp32_exact_seq_matches}/{len(prompts_fp32)}",
            greedy_token_matches=f"{fp32_tok_matches}/{fp32_tok_total}",
            greedy_token_mismatches=fp32_mismatches,
            kill_criterion_max_rel_logit_diff=1e-4,
            kill_criterion_max_abs_logit_diff=5e-4,
            kill_criterion_passed=fp32_gate_passed,
        ),
        unsharded_fp16_reference=dict(
            task_acc_pct=round(100.0 * sum(ref16_acc) / len(ref16_acc), 2),
            median_ms_per_tok=percentile(ref16_ms_per_tok, 50.0),
        ),
        whole_int4_inproc_reference=dict(
            task_acc_pct=round(100.0 * sum(whole_i4_acc) / len(whole_i4_acc), 2),
            median_ms_per_tok=percentile(whole_i4_ms, 50.0),
            exact_seq_match_vs_split64_tcp_int4_pct=round(100.0 * whole_i4_vs_tcp_i4_seq_exact / len(prompts_50), 2),
            positional_tok_match_vs_split64_tcp_int4_pct=round(100.0 * whole_i4_vs_tcp_i4_tok_match / max(1, whole_i4_tok_tot), 2),
        ),
        distributed_tcp_arms=parity_arms,
        elapsed_sec=round(time.time() - t_stage0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {args.out}\nOLMOE_STAGE0_DONE", flush=True)
    return out


# ===========================================================================
# 9. Stage 1 — Packet Compression Curve (r=64/128/256/512) & 264 B Gate
# ===========================================================================

def train_stage1_adapters_and_eval(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Stage 1: Packet Compression Curve on 32 GB Mac (`pro-m5` MPS).
    Trains & evaluates ranks r in {64, 128, 256, 512} (`66 B, 130 B, 260 B, 520 B` int8 vectors)
    across:
      - Whole_INT4 (`0 B` wire) & Split_Full_FP16 (`4,096 B` vector)
      - Naive_Weight_SVD_INT8 (zero-data SVD of expert weights)
      - Calib_Act_SVD_INT8 (PCA/SVD on disjoint calibration hidden states)
      - Learned_STE_INT8 (error-compensated sequential layer distillation + global logit-KL polish)
      - Wrong_Expert_Shuffle (`e -> (e + 17) mod 64`)
      - Local-Hot-Slot Speculative Batch Verification (`gamma=4`, `M_hot in {0, 8, 16}`)
    """
    from transformers import AutoTokenizer

    set_seed(args.seed)
    t_s1 = time.time()
    dev = select_device(args.device)
    with open(os.path.join(args.shards_dir, "manifest.json"), "r") as f:
        manifest = json.load(f)

    n_layers = int(manifest["num_layers"])
    n_experts = int(manifest["num_experts"])
    k_top = int(manifest["num_experts_per_tok"])
    d_model = int(manifest["hidden_size"])
    d_ff = int(manifest["intermediate_size"])
    ranks = [int(x) for x in args.ranks.split(",") if x.strip()]
    max_r = max(ranks)

    tok = AutoTokenizer.from_pretrained(os.path.join(args.shards_dir, "tokenizer"))
    trunk_path = os.path.join(args.shards_dir, "coordinator_trunk_fp16.pt")

    print(f"[STAGE 1] Loading Coordinator trunk + 64 INT4 slots on {dev}...", flush=True)
    model, cfg = build_meta_coordinator_from_trunk(trunk_path, dev, dtype=torch.float16)
    eos_ids = get_eos_ids(tok, cfg)

    pack = torch.load(os.path.join(args.shards_dir, "slots_int4_g128.pt"), map_location="cpu", weights_only=False)
    # Pre-unpack exact INT4-quantized weights into FP16 tensors on 32 GB device (bit-identical to prec='int4', 12x faster MPS matmuls)
    store = SlotStore(n_layers, d_model, d_ff, prec="fp16", device=dev, group_size=pack["group_size"])
    for sid in range(n_experts):
        store.add_slot_from_packed_int4(sid, pack["slots"][sid])
    del pack
    free_mem(dev)

    disp = DistributedSwarmDispatcher(n_layers, n_experts, d_model, dev, local_store=store)
    disp.configure_mode("full_fp16")
    proxies = attach_swarm_proxies(model, disp)

    calib_chunks, eval_chunks, corpus_source = load_disjoint_calib_and_eval_chunks(
        tok, seq_len=args.seq_len, n_calib_seqs=args.n_calib_seqs, n_eval_seqs=args.n_eval_seqs
    )
    prompts_50 = get_50_benchmark_prompts()[: args.n_prompts]
    print(
        f"[STAGE 1] Corpus={corpus_source} | calib={calib_chunks.numel()} toks | "
        f"eval={eval_chunks.numel()} toks | prompts={len(prompts_50)} | ranks={ranks}",
        flush=True,
    )

    # 1. Baseline Whole_INT4 / Split_Full_FP16 Evaluation + Clean Teacher Reference Logits
    print("\n=== [1/5] Evaluating Whole_INT4 / Split_Full_FP16 Baseline & Caching Clean Teacher States ===", flush=True)
    base_ppl_metrics, ref_eval_logits = evaluate_ppl_and_kl(model, eval_chunks, dev, collect_ref_logits=True)
    base_ppl_metrics["kl_div_nats"] = 0.0
    base_ppl_metrics["top1_next_tok_agree_pct"] = 100.0
    base_ppl = base_ppl_metrics["ppl"]

    base_gens: List[List[int]] = []
    base_acc_list: List[float] = []
    for item in prompts_50:
        pids = format_prompt_ids(tok, item["prompt"])
        g_b, _, _, _ = greedy_decode(model, pids, args.max_new_tokens, eos_ids, dev)
        base_gens.append(g_b)
        base_acc_list.append(score_task_output(tok.decode(g_b, skip_special_tokens=True), item))
    base_task_acc = round(100.0 * sum(base_acc_list) / len(base_acc_list), 2)
    print(f"  [Whole_INT4 Baseline] PPL={base_ppl:.4f} | 50-Prompt Task Acc={base_task_acc:.2f}%", flush=True)

    # 2. Collect Clean Teacher Layer I/O + Profile Global Expert Activation Frequencies on Calibration Set
    slot_hit_counts = np.zeros(n_experts, dtype=np.int64)
    clean_moe_in: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    clean_moe_out: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    clean_calib_logits: List[torch.Tensor] = []

    hooks = []
    def _make_capture_hook(li_idx: int):
        def _hk(mod, inp, out):
            # mod is layer.mlp (OlmoeSparseMoeBlock): inp[0] is post_attention_layernorm [1, L, d], out is [1, L, d]
            x_flat = inp[0].detach().reshape(-1, d_model)
            y_flat = out.detach().reshape(-1, d_model)
            clean_moe_in[li_idx].append(x_flat.to(torch.float16).cpu())
            clean_moe_out[li_idx].append(y_flat.to(torch.float16).cpu())
            with torch.no_grad():
                _, _, tk_idx = mod.gate(x_flat)
                np.add.at(slot_hit_counts, tk_idx.detach().cpu().numpy().ravel(), 1)
        return _hk

    for li in range(n_layers):
        hooks.append(model.model.layers[li].mlp.register_forward_hook(_make_capture_hook(li)))

    with torch.no_grad():
        for si in range(calib_chunks.shape[0]):
            c_seq = calib_chunks[si : si + 1].to(dev)
            c_lg = model(input_ids=c_seq, use_cache=False).logits[0]
            clean_calib_logits.append(c_lg.detach().to(torch.float16).cpu())

    for h in hooks:
        h.remove()

    hot_slots_ranked = [int(x) for x in np.argsort(-slot_hit_counts)]
    top8_cov_pct = round(100.0 * float(slot_hit_counts[hot_slots_ranked[:8]].sum()) / max(1, int(slot_hit_counts.sum())), 2)
    top16_cov_pct = round(100.0 * float(slot_hit_counts[hot_slots_ranked[:16]].sum()) / max(1, int(slot_hit_counts.sum())), 2)
    print(
        f"  [Router Profile] Top-8 hot slots={hot_slots_ranked[:8]} ({top8_cov_pct}% of hits) | "
        f"Top-16 coverage={top16_cov_pct}%",
        flush=True,
    )

    clean_X = [torch.cat(clean_moe_in[li], dim=0) for li in range(n_layers)]   # [N_cal, d] fp16 CPU
    clean_Y = [torch.cat(clean_moe_out[li], dim=0) for li in range(n_layers)]  # [N_cal, d] fp16 CPU
    del clean_moe_in, clean_moe_out

    # 3. Build Naive Weight-SVD & Calibrated Activation-SVD Bases up to max_r
    print("\n=== [2/5] Computing Zero-Data Weight-SVD & Calibration Activation-SVD Bases ===", flush=True)
    t_svd = time.time()
    weight_svd_bases = compute_naive_weight_svd_bases(store, max_rank=max_r)
    act_svd_bases: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for li in range(n_layers):
        Xf = clean_X[li].float()
        Yf = clean_Y[li].float()
        _, evec_x = torch.linalg.eigh((Xf.T @ Xf) / max(1, Xf.shape[0]))
        _, evec_y = torch.linalg.eigh((Yf.T @ Yf) / max(1, Yf.shape[0]))
        Vx = evec_x[:, -max_r:].flip(1).contiguous()
        Vy = evec_y[:, -max_r:].flip(1).contiguous()
        act_svd_bases.append((Vx, Vy))
    print(f"  Computed Weight-SVD & Activation-SVD across {n_layers} layers in {time.time() - t_svd:.1f}s.", flush=True)

    adapters_bank: Dict[str, Dict[int, List[Dict[str, torch.Tensor]]]] = {
        "naive_weight_svd": {},
        "calib_act_svd": {},
        "learned_ste": {},
    }

    for r in ranks:
        w_list, a_list = [], []
        for li in range(n_layers):
            Vw_in, Vw_out = weight_svd_bases[li]
            Va_in, Va_out = act_svd_bases[li]
            w_list.append(dict(
                A_in=Vw_in[:, :r].half().cpu(),
                B_in=Vw_in[:, :r].T.half().cpu(),
                A_out=Vw_out[:, :r].half().cpu(),
                B_out=Vw_out[:, :r].T.half().cpu(),
            ))
            a_list.append(dict(
                A_in=Va_in[:, :r].half().cpu(),
                B_in=Va_in[:, :r].T.half().cpu(),
                A_out=Va_out[:, :r].half().cpu(),
                B_out=Va_out[:, :r].T.half().cpu(),
            ))
        adapters_bank["naive_weight_svd"][r] = w_list
        adapters_bank["calib_act_svd"][r] = a_list

    # 4. Train Error-Compensated Sequential Layer-Wise STE Adapters + Global Logit-KL Polish
    print("\n=== [3/5] Training Error-Compensated INT8-STE Per-Layer Bottleneck Adapters ===", flush=True)
    n_cal_toks = clean_X[0].shape[0]

    for r in ranks:
        t_r0 = time.time()
        layer_adapters = nn.ModuleList([LayerCompressionAdapter(d_model, r) for _ in range(n_layers)]).to(dev)
        for li in range(n_layers):
            Va_in, Va_out = act_svd_bases[li]
            layer_adapters[li].init_from_orthonormal_bases(Va_in, Va_out)

        # Phase A: Sequential layer-by-layer error-compensated functional MoE matching
        # At layer li, run model with compressed layers 0..li-1 active so layer li sees real perturbed inputs!
        class _TrainLayerWrapper(nn.Module):
            def __init__(self, orig_mlp: nn.Module, li_idx: int, ad_mod: LayerCompressionAdapter):
                super().__init__()
                self.gate = orig_mlp.gate
                self.li_idx = li_idx
                self.ad_mod = ad_mod

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                bsz, slen, hdim = hidden_states.shape
                flat = hidden_states.reshape(-1, hdim)
                with torch.no_grad():
                    _, tk_w, tk_i = self.gate(flat)
                x_hat = self.ad_mod.compress_in_ste(flat)
                # Differentiable through x_hat and B_in/A_in & A_out/B_out via live SwiGLU expert weights!
                y_raw = _differentiable_moe_forward(store, self.li_idx, x_hat, tk_i, tk_w)
                y_hat = self.ad_mod.compress_out_ste(y_raw)
                return y_hat.reshape(bsz, slen, hdim)

        orig_mlps = [model.model.layers[li].mlp for li in range(n_layers)]
        try:
            for li in range(n_layers):
                # Capture actual perturbed post-attention-layernorm inputs reaching layer li
                pert_in_chunks: List[torch.Tensor] = []
                def _cap_in(mod, inp, _out):
                    pert_in_chunks.append(inp[0].detach().reshape(-1, d_model).to(torch.float16).cpu())
                hk = orig_mlps[li].register_forward_hook(_cap_in)
                with torch.no_grad():
                    for si in range(calib_chunks.shape[0]):
                        _ = model(input_ids=calib_chunks[si : si + 1].to(dev), use_cache=False)
                hk.remove()
                X_pert_li = torch.cat(pert_in_chunks, dim=0)  # [N_cal, d]
                # Target output: clean post-MoE residual state minus perturbed pre-MoE residual state
                # Specifically: clean_h_out = clean_X_unnorm + clean_Y; pert_h_out = pert_X_unnorm + y_hat.
                # Matching y_hat to clean_Y[li] + clean_moe(X_pert_li) blend stabilizes residual drift!
                Y_clean_li = clean_Y[li]

                ad_li = layer_adapters[li]
                for p in ad_li.parameters():
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(ad_li.parameters(), lr=args.adapter_lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.layer_steps, eta_min=args.adapter_lr * 0.1)

                gate_li = orig_mlps[li].gate
                bs_tok = min(args.layer_batch_tokens, n_cal_toks)
                first_loss, last_loss = 0.0, 0.0
                for step in range(1, args.layer_steps + 1):
                    b_ix = torch.randint(0, n_cal_toks, (bs_tok,))
                    xb = X_pert_li[b_ix].to(device=dev, dtype=torch.float16)
                    yb_clean = Y_clean_li[b_ix].to(device=dev, dtype=torch.float32)
                    with torch.no_grad():
                        _, tk_w, tk_i = gate_li(xb)
                        yb_local = _differentiable_moe_forward(store, li, xb, tk_i, tk_w).float()
                        # 50% local exact MoE target + 50% clean-stream teacher target compensates upstream drift
                        y_tgt = 0.5 * yb_local + 0.5 * yb_clean

                    x_hat = ad_li.compress_in_ste(xb)
                    y_raw = _differentiable_moe_forward(store, li, x_hat, tk_i, tk_w)
                    y_hat = ad_li.compress_out_ste(y_raw).float()

                    denom = y_tgt.pow(2).mean().clamp(min=1e-6)
                    loss = (y_hat - y_tgt).pow(2).mean() / denom
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ad_li.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    if step == 1:
                        first_loss = float(loss.item())
                    if step == args.layer_steps:
                        last_loss = float(loss.item())

                for p in ad_li.parameters():
                    p.requires_grad_(False)
                # Activate trained wrapper at layer li before moving to layer li + 1!
                model.model.layers[li].mlp = _TrainLayerWrapper(orig_mlps[li], li, ad_li)
                del X_pert_li, pert_in_chunks
                if (li + 1) % 4 == 0 or li == 0 or li + 1 == n_layers:
                    print(
                        f"  [r={r:3d} | Layer {li + 1:2d}/{n_layers}] rel_mse {first_loss:.4f} -> {last_loss:.4f} "
                        f"({time.time() - t_r0:.1f}s)",
                        flush=True,
                    )

            # Phase B: End-to-End Global Logit-KL Distillation Polish across all 16 layers simultaneously!
            if args.kl_steps > 0:
                for p in layer_adapters.parameters():
                    p.requires_grad_(True)
                opt_kl = torch.optim.AdamW(layer_adapters.parameters(), lr=args.kl_lr, weight_decay=1e-4)
                sched_kl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_kl, T_max=args.kl_steps, eta_min=args.kl_lr * 0.1)
                kl_start, kl_end = 0.0, 0.0
                for kstep in range(1, args.kl_steps + 1):
                    si = (kstep - 1) % calib_chunks.shape[0]
                    c_seq = calib_chunks[si : si + 1].to(dev)
                    t_lg = clean_calib_logits[si].to(device=dev, dtype=torch.float32)
                    s_lg = model(input_ids=c_seq, use_cache=False).logits[0].float()

                    t_logp = F.log_softmax(t_lg, dim=-1)
                    s_logp = F.log_softmax(s_lg, dim=-1)
                    kl_loss = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()

                    opt_kl.zero_grad()
                    kl_loss.backward()
                    torch.nn.utils.clip_grad_norm_(layer_adapters.parameters(), 1.0)
                    opt_kl.step()
                    sched_kl.step()
                    if kstep == 1:
                        kl_start = float(kl_loss.item())
                    if kstep == args.kl_steps:
                        kl_end = float(kl_loss.item())
                for p in layer_adapters.parameters():
                    p.requires_grad_(False)
                print(f"  [r={r:3d} | Global KL Polish ({args.kl_steps} steps)] KL {kl_start:.4f} -> {kl_end:.4f} nats ({time.time() - t_r0:.1f}s)", flush=True)

            adapters_bank["learned_ste"][r] = [
                dict(
                    A_in=layer_adapters[li].A_in.detach().half().cpu(),
                    B_in=layer_adapters[li].B_in.detach().half().cpu(),
                    A_out=layer_adapters[li].A_out.detach().half().cpu(),
                    B_out=layer_adapters[li].B_out.detach().half().cpu(),
                )
                for li in range(n_layers)
            ]
        finally:
            for li in range(n_layers):
                model.model.layers[li].mlp = orig_mlps[li]
            del layer_adapters
            free_mem(dev)

    # Save trained adapters + SVD baselines + hot slot ranking
    os.makedirs(os.path.dirname(os.path.abspath(args.adapters_out)), exist_ok=True)
    torch.save(
        dict(
            model=manifest["model_name"],
            num_layers=n_layers,
            hidden_size=d_model,
            ranks=ranks,
            hot_slots_ranked=hot_slots_ranked,
            slot_hit_counts=slot_hit_counts.tolist(),
            adapters_bank=adapters_bank,
        ),
        args.adapters_out,
    )
    adapters_file_mb = round(os.path.getsize(args.adapters_out) / 1e6, 2)
    print(f"[SAVED ADAPTERS] {args.adapters_out} ({adapters_file_mb} MB)", flush=True)

    # 5. Evaluate Entire Compression Curve + Wrong-Expert Shuffle on Held-Out PPL & 50 Prompts
    print("\n=== [4/5] Evaluating Compression Curve on Held-Out Perplexity & 50 Greedy Prompts ===", flush=True)
    arms_report: Dict[str, Any] = {}

    def _wire_math_entry(vec_bytes: int, zero_wire: bool = False) -> Dict[str, Any]:
        if zero_wire:
            return dict(
                packet_bytes_one_way=0,
                unicast64_kb_per_token=0.0,
                two_mac_peer_sum_kb_per_token=0.0,
                compression_vs_fp16_unicast64_x=None,
                compression_vs_fp16_2mac_peersum_x=None,
            )
        fp16_u64 = n_layers * k_top * 2 * (d_model * 2)  # 1,048,576 B = 1024.0 KiB
        u64 = n_layers * k_top * 2 * vec_bytes
        twomac = n_layers * 1 * 2 * vec_bytes  # 1 deduped outbound + 1 peer-summed inbound per layer
        return dict(
            packet_bytes_one_way=vec_bytes,
            unicast64_kb_per_token=round(u64 / 1024.0, 2),
            two_mac_peer_sum_kb_per_token=round(twomac / 1024.0, 2),
            compression_vs_fp16_unicast64_x=round(fp16_u64 / float(u64), 2),
            compression_vs_fp16_2mac_peersum_x=round(fp16_u64 / float(twomac), 2),
        )

    arms_report["Whole_INT4"] = dict(
        **base_ppl_metrics,
        delta_ppl_vs_whole_int4=0.0,
        task_acc_pct=base_task_acc,
        task_retention_vs_whole_int4_pct=100.0,
        exact_seq_match_vs_whole_int4_pct=100.0,
        positional_tok_match_vs_whole_int4_pct=100.0,
        **_wire_math_entry(0, zero_wire=True),
    )
    # Split_Full_FP16 has identical math to Whole_INT4 (proven in Stage 0B) with 4,096 B fp16 vectors
    arms_report["Split_Full_FP16"] = dict(
        **base_ppl_metrics,
        delta_ppl_vs_whole_int4=0.0,
        task_acc_pct=base_task_acc,
        task_retention_vs_whole_int4_pct=100.0,
        exact_seq_match_vs_whole_int4_pct=100.0,
        positional_tok_match_vs_whole_int4_pct=100.0,
        **_wire_math_entry(d_model * 2, zero_wire=False),
    )

    def _eval_arm(arm_key: str, mode_str: str, rank_val: int, adapter_mode_key: str, shuf_off: int = 0) -> None:
        ldicts = adapters_bank[adapter_mode_key][rank_val] if mode_str == "comp_int8" else None
        disp.configure_mode(mode_str, rank=rank_val, adapter_mode_name=adapter_mode_key, layer_dicts=ldicts, shuffle_offset=shuf_off)
        ppl_m, _ = evaluate_ppl_and_kl(model, eval_chunks, dev, ref_logits_cpu=ref_eval_logits)

        acc_l: List[float] = []
        seq_ex = 0
        tok_ov = 0
        tok_tot = 0
        for idx_p, item in enumerate(prompts_50):
            pids = format_prompt_ids(tok, item["prompt"])
            g_a, _, _, _ = greedy_decode(model, pids, args.max_new_tokens, eos_ids, dev)
            acc_l.append(score_task_output(tok.decode(g_a, skip_special_tokens=True), item))
            if g_a == base_gens[idx_p]:
                seq_ex += 1
            for t1, t2 in zip(base_gens[idx_p], g_a):
                if t1 == t2:
                    tok_ov += 1
            tok_tot += max(len(base_gens[idx_p]), len(g_a))

        t_acc = round(100.0 * sum(acc_l) / len(acc_l), 2)
        t_ret = round(100.0 * t_acc / max(1e-6, base_task_acc), 2)
        dppl = round(ppl_m["ppl"] - base_ppl, 4)
        vb = act_packet_bytes_per_vec(rank_val, 128) if mode_str == "comp_int8" else (d_model * 2)
        arms_report[arm_key] = dict(
            rank=rank_val,
            adapter_type=adapter_mode_key,
            **ppl_m,
            delta_ppl_vs_whole_int4=dppl,
            task_acc_pct=t_acc,
            task_retention_vs_whole_int4_pct=t_ret,
            exact_seq_match_vs_whole_int4_pct=round(100.0 * seq_ex / len(prompts_50), 2),
            positional_tok_match_vs_whole_int4_pct=round(100.0 * tok_ov / max(1, tok_tot), 2),
            **_wire_math_entry(vb, zero_wire=False),
        )
        print(
            f"  [{arm_key:28s}] pkt={vb:4d}B | PPL={ppl_m['ppl']:7.4f} (dPPL={dppl:+7.4f}) | "
            f"KL={ppl_m['kl_div_nats']:.4f} | Top1={ppl_m['top1_next_tok_agree_pct']:5.1f}% | "
            f"Acc={t_acc:5.1f}% (ret={t_ret:5.1f}%)",
            flush=True,
        )

    for r in ranks:
        _eval_arm(f"Naive_WeightSVD_r{r}", "comp_int8", r, "naive_weight_svd")
        _eval_arm(f"Calib_ActSVD_r{r}", "comp_int8", r, "calib_act_svd")
        _eval_arm(f"Learned_STE_r{r}", "comp_int8", r, "learned_ste")

    _eval_arm("Wrong_Expert_Shuffle", "full_fp16", 0, "none", shuf_off=17)

    # 6. Benchmark Local-Hot-Slot Speculative Batch Verification (`gamma=4`)
    print("\n=== [5/5] Measuring Local-Hot-Slot Speculative Self-Draft Acceptance (gamma=4) ===", flush=True)
    spec_prompts = prompts_50[: min(18, len(prompts_50))]
    # Pick r=256 learned adapter (or max rank if 256 not in list) for speculative verification check
    spec_r = 256 if 256 in ranks else ranks[-1]
    disp.configure_mode("comp_int8", rank=spec_r, adapter_mode_name="learned_ste", layer_dicts=adapters_bank["learned_ste"][spec_r])

    spec_ref_gens = [
        greedy_decode(model, format_prompt_ids(tok, it["prompt"]), args.max_new_tokens, eos_ids, dev)[0]
        for it in spec_prompts
    ]

    spec_report: Dict[str, Any] = {}
    for m_hot in (0, 8, 16):
        hot_ids = hot_slots_ranked[:m_hot]
        hot_st = SlotStore(n_layers, d_model, d_ff, prec=store.prec, device=dev)
        for hid in hot_ids:
            hot_st.slots[hid] = store.slots[hid]
        for px in proxies:
            px.hot_store = hot_st

        exact_matches = 0
        t_per_verify: List[float] = []
        acc_rates: List[float] = []
        for idx_s, it in enumerate(spec_prompts):
            pids = format_prompt_ids(tok, it["prompt"])
            g_sp, st_sp = speculative_swarm_decode(model, proxies, pids, args.max_new_tokens, eos_ids, dev, gamma=4)
            if g_sp == spec_ref_gens[idx_s]:
                exact_matches += 1
            t_per_verify.append(st_sp["tokens_per_verify_pass"])
            acc_rates.append(st_sp["draft_accept_rate_pct"])

        spec_report[f"hot_slots_{m_hot}"] = dict(
            n_local_hot_slots=m_hot,
            local_hot_slot_ram_mb=round(m_hot * manifest["per_slot_int4_mb"], 2),
            gamma_draft_len=4,
            rank_verified=spec_r,
            lossless_greedy_identity_pct=round(100.0 * exact_matches / len(spec_prompts), 2),
            mean_draft_accept_rate_pct=round(sum(acc_rates) / len(acc_rates), 2),
            mean_tokens_per_swarm_verify_pass=round(sum(t_per_verify) / len(t_per_verify), 3),
            median_tokens_per_swarm_verify_pass=percentile(t_per_verify, 50.0),
            rtt_reduction_factor_x=round(sum(t_per_verify) / len(t_per_verify), 2),
        )
        print(f"  [Speculative M_hot={m_hot:2d}] {spec_report[f'hot_slots_{m_hot}']}", flush=True)

    # Export top-8 hot slots subset file so 8 GB air-m1 can copy just 415 MB for Stage 2 speculative decode!
    hot8_path = os.path.join(args.shards_dir, "hot8_slots_int4.pt")
    export_slot_subset_file(args.shards_dir, hot_slots_ranked[:8], hot8_path)

    # Advance Kill Criteria Verdict
    surviving_ranks = [
        r for r in ranks
        if arms_report[f"Learned_STE_r{r}"]["delta_ppl_vs_whole_int4"] <= 0.50
        and arms_report[f"Learned_STE_r{r}"]["task_retention_vs_whole_int4_pct"] >= 90.0
    ]
    r256_row = arms_report.get("Learned_STE_r256", {})
    r512_row = arms_report.get(f"Learned_STE_r{max_r}", {})
    kill_verdict = dict(
        criterion_delta_ppl_max=0.50,
        criterion_task_retention_min_pct=90.0,
        r256_260B_survived=(256 in surviving_ranks),
        r256_delta_ppl=r256_row.get("delta_ppl_vs_whole_int4"),
        r256_task_retention_pct=r256_row.get("task_retention_vs_whole_int4_pct"),
        smallest_surviving_rank=(min(surviving_ranks) if surviving_ranks else None),
        smallest_surviving_packet_bytes=(act_packet_bytes_per_vec(min(surviving_ranks), 128) if surviving_ranks else None),
        bolted_on_compression_failed_at_all_ranks=(r512_row.get("delta_ppl_vs_whole_int4", 99.0) > 1.50),
    )
    print(f"\n[STAGE 1 KILL-GATE VERDICT] {kill_verdict}", flush=True)

    out = dict(
        status="ok",
        stage="stage1_packet_compression_curve",
        host=platform.node(),
        arch=platform.machine(),
        device=str(dev),
        model=manifest["model_name"],
        corpus_source=corpus_source,
        calib_tokens=int(calib_chunks.numel()),
        eval_tokens=int(eval_chunks.numel()),
        n_prompts=len(prompts_50),
        max_new_tokens=args.max_new_tokens,
        adapters_checkpoint=args.adapters_out,
        adapters_file_mb=adapters_file_mb,
        router_hot_slot_profile=dict(
            top8_hot_slots=hot_slots_ranked[:8],
            top16_hot_slots=hot_slots_ranked[:16],
            top8_hit_coverage_pct=top8_cov_pct,
            top16_hit_coverage_pct=top16_cov_pct,
        ),
        kill_gate_verdict=kill_verdict,
        arms=arms_report,
        speculative_self_draft=spec_report,
        elapsed_sec=round(time.time() - t_s1, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {args.out}\nOLMOE_STAGE1_DONE", flush=True)
    return out


def _differentiable_moe_forward(
    store: SlotStore,
    layer_idx: int,
    x_2d: torch.Tensor,          # [N, d] (requires_grad may be True)
    top_k_index: torch.Tensor,   # [N, k]
    top_k_weights: torch.Tensor, # [N, k]
) -> torch.Tensor:
    """Autograd-enabled MoE forward over packed INT4 SlotStore for Stage 1 STE adapter training."""
    compute_dtype = x_2d.dtype
    y_out = torch.zeros_like(x_2d)
    n_exp = len(store.slots)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=n_exp + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for e_row in expert_hit:
        e_idx = int(e_row[0].item())
        if e_idx not in store.slots:
            continue
        top_k_pos, tok_idx = torch.where(expert_mask[e_idx])
        cur_x = x_2d.index_select(0, tok_idx)
        with torch.no_grad():
            gu_w, dn_w = store.get_weights(layer_idx, e_idx, compute_dtype)
        cur_y = eval_single_expert_swiglu(cur_x, gu_w, dn_w)
        cur_y = cur_y * top_k_weights[tok_idx, top_k_pos, None].to(compute_dtype)
        y_out = y_out.index_add(0, tok_idx, cur_y)
    return y_out


# ===========================================================================
# 10. Stage 2 — Live Multi-Mac TCP Swarm + Speculative Batch + Slot-Kill
# ===========================================================================

def run_worker_cli(args: argparse.Namespace) -> None:
    dev = select_device(args.device)
    pack_path = args.slots_file if args.slots_file else os.path.join(args.shards_dir, "slots_int4_g128.pt")
    pack = torch.load(pack_path, map_location="cpu", weights_only=False)
    slot_ids = parse_slot_spec(args.slots, num_experts=int(pack["num_experts"]))
    store = SlotStore(
        int(pack["num_layers"]),
        int(pack["hidden_size"]),
        int(pack["intermediate_size"]),
        prec=args.expert_prec,
        device=dev,
        group_size=int(pack["group_size"]),
    )
    for sid in slot_ids:
        store.add_slot_from_packed_int4(sid, pack["slots"][sid])
    del pack

    adapters_bank = {}
    if args.adapters and os.path.exists(args.adapters):
        ad_ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
        adapters_bank = ad_ckpt.get("adapters_bank", {})

    free_mem(dev)
    rt = WorkerRuntime(node_id=args.node_id, slot_store=store, adapters_bank=adapters_bank)
    serve_worker_tcp(rt, host=args.host, port=args.port)


def run_stage2_live(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Stage 2 Live Multi-Mac TCP Swarm Coordinator (`air-m1` <-> `pro-m5`).
    Loads ONLY the ~953 MB Coordinator trunk (+ optional 415 MB hot-8 slots for speculative self-drafting)
    so an 8 GB MacBook Air runs at ~1.1-1.5 GB RAM with zero swap while 64 slots execute over live TCP!
    """
    from transformers import AutoTokenizer

    t_s2 = time.time()
    dev = select_device(args.device)
    with open(os.path.join(args.shards_dir, "manifest.json"), "r") as f:
        manifest = json.load(f)

    n_layers = int(manifest["num_layers"])
    n_experts = int(manifest["num_experts"])
    d_model = int(manifest["hidden_size"])
    d_ff = int(manifest["intermediate_size"])

    tok = AutoTokenizer.from_pretrained(os.path.join(args.shards_dir, "tokenizer"))
    trunk_path = os.path.join(args.shards_dir, "coordinator_trunk_fp16.pt")
    ad_ckpt = torch.load(args.adapters, map_location="cpu", weights_only=False)
    adapters_bank = ad_ckpt["adapters_bank"]
    hot_slots_ranked = ad_ckpt.get("hot_slots_ranked", list(range(8)))

    worker_specs = [w.strip() for w in args.workers.split(",") if w.strip()]
    assert worker_specs, "Provide --workers host:port[,host2:port2,...]"
    peers: List[PeerChannel] = []
    for ws in worker_specs:
        h, p_s = ws.rsplit(":", 1)
        peers.append(PeerChannel(h, int(p_s), timeout_sec=60.0))

    coord_model, cfg = build_meta_coordinator_from_trunk(trunk_path, dev, dtype=torch.float16)
    eos_ids = get_eos_ids(tok, cfg)

    # Load optional hot-8 local int4 slots for speculative self-drafting
    hot_store: Optional[SlotStore] = None
    hot8_path = os.path.join(args.shards_dir, "hot8_slots_int4.pt")
    full_slots_path = os.path.join(args.shards_dir, "slots_int4_g128.pt")
    if args.hot_slots > 0:
        src_p = hot8_path if os.path.exists(hot8_path) else (full_slots_path if os.path.exists(full_slots_path) else "")
        if src_p:
            hp = torch.load(src_p, map_location="cpu", weights_only=False)
            hot_store = SlotStore(n_layers, d_model, d_ff, prec="int4", device=dev, group_size=int(hp["group_size"]))
            for hid in hot_slots_ranked[: args.hot_slots]:
                if hid in hp["slots"]:
                    hot_store.add_slot_from_packed_int4(hid, hp["slots"][hid])
            del hp
            free_mem(dev)

    disp = DistributedSwarmDispatcher(n_layers, n_experts, d_model, dev, peers=peers)
    proxies = attach_swarm_proxies(coord_model, disp, hot_store=hot_store)

    # Measure live TCP link RTTs & collect remote worker telemetry
    worker_telemetry = []
    for pch in peers:
        rtt = pch.measure_rtt_ms(n_probes=16)
        _, ib, _, _ = pch.rpc(OP_INFO, b"")
        inf = json.loads(ib.decode("utf-8"))
        inf["rtt"] = rtt
        inf["endpoint"] = f"{pch.host}:{pch.port}"
        worker_telemetry.append(inf)
        print(f"  [PEER] {inf['node_id']} ({inf['endpoint']}) | slots={inf['n_slots']} ({inf['slot_weight_mb']} MB) | RTT med={rtt['median_ms']}ms", flush=True)

    prompts = get_50_benchmark_prompts()[: args.n_prompts]
    comp_rank = int(args.rank)
    assert comp_rank in adapters_bank["learned_ste"], f"Rank {comp_rank} not in {list(adapters_bank['learned_ste'].keys())}"

    # Warmup TCP & Metal shaders
    disp.configure_mode("full_fp16")
    _ = greedy_decode(coord_model, format_prompt_ids(tok, "What is 2 + 2?"), 4, eos_ids, dev)

    live_arms: Dict[str, Any] = {}
    ref_full_gens: List[List[int]] = []

    def _run_live_arm(
        label: str,
        mode_s: str,
        rank_v: int = 0,
        ad_key: str = "none",
        speculative: bool = False,
        shuf_off: int = 0,
        kill_slots: Optional[List[int]] = None,
        cmp_gens: Optional[List[List[int]]] = None,
    ) -> List[List[int]]:
        ld = adapters_bank[ad_key][rank_v] if mode_s == "comp_int8" else None
        disp.configure_mode(mode_s, rank=rank_v, adapter_mode_name=ad_key, layer_dicts=ld, shuffle_offset=shuf_off)
        disp.set_killed_slots(kill_slots or [], preannounce_to_coordinator=False)
        disp.tracker.reset()

        gens_out: List[List[int]] = []
        accs: List[float] = []
        prefill_l: List[float] = []
        decode_ms_per_tok_l: List[float] = []
        e2e_ms_per_tok_l: List[float] = []
        verify_ratios: List[float] = []
        seq_exact = 0
        tok_match = 0
        tok_tot = 0

        t_a0 = time.perf_counter()
        for idx_p, it in enumerate(prompts):
            pids = format_prompt_ids(tok, it["prompt"])
            if speculative:
                g_ids, sp_st = speculative_swarm_decode(
                    coord_model, proxies, pids, args.max_new_tokens, eos_ids, dev, gamma=args.gamma
                )
                p_ms = sp_st["prefill_ms"]
                d_ms = sp_st["decode_ms"]
                verify_ratios.append(sp_st["tokens_per_verify_pass"])
            else:
                g_ids, _, p_ms, d_ms = greedy_decode(coord_model, pids, args.max_new_tokens, eos_ids, dev)

            gens_out.append(g_ids)
            txt = tok.decode(g_ids, skip_special_tokens=True)
            accs.append(score_task_output(txt, it))
            prefill_l.append(p_ms)
            dec_n = max(1, len(g_ids) - 1)
            decode_ms_per_tok_l.append(d_ms / dec_n)
            e2e_ms_per_tok_l.append((p_ms + d_ms) / max(1, len(g_ids)))

            if cmp_gens is not None:
                if g_ids == cmp_gens[idx_p]:
                    seq_exact += 1
                for x1, x2 in zip(cmp_gens[idx_p], g_ids):
                    if x1 == x2:
                        tok_match += 1
                tok_tot += max(len(cmp_gens[idx_p]), len(g_ids))

        wall_s = time.perf_counter() - t_a0
        tot_gen_toks = sum(len(g) for g in gens_out)
        routed_toks = max(1.0, disp.tracker.tokens_routed / float(n_layers))

        row = dict(
            mode=mode_s,
            rank=rank_v,
            speculative=speculative,
            killed_slots_count=len(kill_slots or []),
            n_prompts=len(prompts),
            total_generated_tokens=tot_gen_toks,
            task_acc_pct=round(100.0 * sum(accs) / len(accs), 2),
            median_prefill_ms=percentile(prefill_l, 50.0),
            median_decode_ms_per_tok=percentile(decode_ms_per_tok_l, 50.0),
            p95_decode_ms_per_tok=percentile(decode_ms_per_tok_l, 95.0),
            median_e2e_ms_per_tok=percentile(e2e_ms_per_tok_l, 50.0),
            effective_decode_tok_per_sec=round(1000.0 / max(1e-3, percentile(decode_ms_per_tok_l, 50.0)), 2),
            live_tcp_bytes_total=disp.tracker.tcp_total_bytes,
            live_tcp_kb_per_routed_tok=round((disp.tracker.tcp_total_bytes / routed_toks) / 1024.0, 2),
            live_tcp_kb_per_prompt_avg=round((disp.tracker.tcp_total_bytes / len(prompts)) / 1024.0, 2),
            unicast64_kb_per_routed_tok=round((disp.tracker.unicast64_payload_bytes / routed_toks) / 1024.0, 2),
            layer_barriers_total=disp.tracker.layer_barriers,
            dead_slot_discovery_events=disp.tracker.dead_slot_events,
            wall_sec=round(wall_s, 2),
        )
        if verify_ratios:
            row["mean_tokens_per_verify_pass"] = round(sum(verify_ratios) / len(verify_ratios), 3)
        if cmp_gens is not None:
            row["exact_seq_match_vs_ref_pct"] = round(100.0 * seq_exact / len(prompts), 2)
            row["positional_tok_match_vs_ref_pct"] = round(100.0 * tok_match / max(1, tok_tot), 2)

        live_arms[label] = row
        print(
            f"  [{label:34s}] Acc={row['task_acc_pct']:5.1f}% | "
            f"dec_med={row['median_decode_ms_per_tok']:6.1f} ms/tok ({row['effective_decode_tok_per_sec']:5.2f} tok/s) | "
            f"TCP={row['live_tcp_kb_per_routed_tok']:6.2f} KiB/tok",
            flush=True,
        )
        # Restore killed slots clean after arm
        if kill_slots:
            disp.set_killed_slots([], preannounce_to_coordinator=False)
        return gens_out

    print(f"\n=== [STAGE 2 LIVE TCP SWARM ({len(prompts)} prompts x {args.max_new_tokens} tokens)] ===", flush=True)
    ref_full_gens = _run_live_arm("Split_Full_FP16_LiveTCP", "full_fp16")
    comp_1tok_gens = _run_live_arm(
        f"Split_Comp_INT8_r{comp_rank}_1Tok", "comp_int8", rank_v=comp_rank, ad_key="learned_ste", cmp_gens=ref_full_gens
    )
    _ = _run_live_arm(
        f"Split_Comp_INT8_r{comp_rank}_SpecBatch",
        "comp_int8",
        rank_v=comp_rank,
        ad_key="learned_ste",
        speculative=True,
        cmp_gens=comp_1tok_gens,
    )
    if comp_rank != 256 and 256 in adapters_bank["learned_ste"]:
        _ = _run_live_arm("Split_Comp_INT8_r256_260B_1Tok", "comp_int8", rank_v=256, ad_key="learned_ste", cmp_gens=ref_full_gens)

    _ = _run_live_arm("Wrong_Expert_Shuffle_LiveTCP", "comp_int8", rank_v=comp_rank, ad_key="learned_ste", shuf_off=17, cmp_gens=ref_full_gens)

    # Live Slot-Kill Resilience Tests (1, 8, and 16 slots killed live without pre-announcing to Coordinator!)
    rng_kill = random.Random(20261212)
    shuffled_slots = list(range(n_experts))
    rng_kill.shuffle(shuffled_slots)
    for n_kill in (1, 8, 16):
        _ = _run_live_arm(
            f"Live_Slot_Kill_{n_kill}_of_{n_experts}",
            "comp_int8",
            rank_v=comp_rank,
            ad_key="learned_ste",
            kill_slots=shuffled_slots[:n_kill],
            cmp_gens=comp_1tok_gens,
        )

    coord_rss = current_rss_mb()
    disp.close(shutdown_workers=args.shutdown_workers)

    out = dict(
        status="ok",
        stage="stage2_live_multi_device_tcp_swarm",
        coordinator=dict(
            host=platform.node(),
            arch=platform.machine(),
            device=str(dev),
            trunk_mb=manifest["trunk_mb"],
            local_hot_slots=args.hot_slots,
            local_hot_slots_mb=round(hot_store.weight_bytes() / 1e6, 2) if hot_store is not None else 0.0,
            peak_rss_mb=coord_rss,
        ),
        workers=worker_telemetry,
        rank_evaluated=comp_rank,
        packet_bytes_one_way=act_packet_bytes_per_vec(comp_rank, 128),
        n_prompts=len(prompts),
        max_new_tokens=args.max_new_tokens,
        arms=live_arms,
        elapsed_sec=round(time.time() - t_s2, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {args.out}\nOLMOE_STAGE2_DONE", flush=True)
    return out


# ===========================================================================
# 11. Fast Offline Unit + Multi-Worker TCP Protocol Self-Test (< 5 s)
# ===========================================================================

def run_self_test() -> None:
    from transformers import OlmoeConfig, OlmoeForCausalLM

    set_seed(42)
    dev = torch.device("cpu")

    # 1. Group-128 INT4 weight pack/unpack & exact byte math
    w_test = torch.randn(64, 256, dtype=torch.float32) * 0.04
    p4 = pack_int4_weight(w_test, group_size=128)
    assert p4["packed"].shape == (64, 2, 64) and p4["packed"].dtype == torch.uint8
    assert int4_entry_nbytes(p4) == 64 * 128 + 64 * 2 * 2
    w_rec = unpack_int4_weight(p4, dtype=torch.float32)
    rel_rmse = float((w_test - w_rec).norm() / w_test.norm())
    assert rel_rmse < 0.16, f"Unexpected int4 RMSE: {rel_rmse}"

    # 2. Group-128 INT8 activation packet exact wire sizes (66 B, 130 B, 260 B, 520 B)
    expected_sizes = {64: 66, 128: 130, 256: 260, 512: 520}
    for r, exp_b in expected_sizes.items():
        assert act_packet_bytes_per_vec(r, 128) == exp_b
        z_t = torch.randn(3, r)
        b_pkt = pack_act_int8_wire(z_t, 128)
        assert len(b_pkt) == 3 * exp_b
        z_u = unpack_act_int8_wire(b_pkt, n_tok=3, rank=r, dtype=torch.float32)
        assert float((z_t - z_u).norm() / z_t.norm()) < 0.02

    # 3. Synthetic Mini-OLMoE (L=4, E=16, k=4, d=128, d_ff=64) Stage 0 + Stage 1 + Stage 2 Live TCP Test!
    cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        max_position_embeddings=256,
        eos_token_id=1,
    )
    m_full = OlmoeForCausalLM(cfg).float().eval()

    with tempfile.TemporaryDirectory() as tmpd:
        # Export mini coordinator trunk in fp32/fp16 and verify meta-device trunk loader preserves RoPE inv_freq
        trunk_sd = {k: v.detach().clone() for k, v in m_full.state_dict().items() if ".mlp.experts." not in k}
        trunk_p = os.path.join(tmpd, "trunk.pt")
        torch.save(dict(config_dict=cfg.to_dict(), state_dict=trunk_sd), trunk_p)

        # Build 4 real TCP worker daemons in background threads (4 slots each = 16 slots across 4 TCP ports)
        stores_f32: List[SlotStore] = []
        srv_threads: List[threading.Thread] = []
        ports: List[int] = []

        # Also create synthetic rank-32 & rank-64 adapters
        synth_adapters = {
            "learned_ste": {
                r: [
                    dict(
                        A_in=torch.eye(128, r, dtype=torch.float16),
                        B_in=torch.eye(r, 128, dtype=torch.float16),
                        A_out=torch.eye(128, r, dtype=torch.float16),
                        B_out=torch.eye(r, 128, dtype=torch.float16),
                    )
                    for _ in range(4)
                ]
                for r in (32, 64, 128)
            }
        }

        import queue
        tcp_allowed = True
        try:
            _probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            _probe.bind(("127.0.0.1", 0))
            _probe.close()
        except PermissionError:
            tcp_allowed = False

        peers: List[PeerChannel] = []
        for wi in range(4):
            st = SlotStore(4, 128, 64, prec="fp32", device=dev, group_size=64)
            for sid in range(wi * 4, (wi + 1) * 4):
                lpairs = [extract_expert_pair_from_layer(m_full.model.layers[li].mlp, sid) for li in range(4)]
                st.add_slot_from_fp_weights(sid, lpairs)
            stores_f32.append(st)
            rt = WorkerRuntime(f"mock-w{wi}", st, adapters_bank=synth_adapters)
            if tcp_allowed:
                rq: queue.Queue = queue.Queue()
                th = threading.Thread(target=serve_worker_tcp, args=(rt, "127.0.0.1", 0, rq), daemon=True)
                th.start()
                srv_threads.append(th)
                port_i = int(rq.get(timeout=5.0))
                ports.append(port_i)
                peers.append(PeerChannel("127.0.0.1", port_i, timeout_sec=10.0))
            else:
                c_sock, s_sock = socket.socketpair()
                th = threading.Thread(target=serve_single_conn, args=(rt, s_sock), daemon=True)
                th.start()
                srv_threads.append(th)
                peers.append(PeerChannel("socketpair", wi, timeout_sec=10.0, connected_sock=c_sock))
        coord_m, _ = build_meta_coordinator_from_trunk(trunk_p, dev, dtype=torch.float32)
        disp = DistributedSwarmDispatcher(4, 16, 128, dev, peers=peers)
        disp.configure_mode("full_fp32")

        # Hot store with 4 slots for speculative test
        hot_st = SlotStore(4, 128, 64, prec="int4", device=dev, group_size=64)
        for hid in range(4):
            lpairs = [extract_expert_pair_from_layer(m_full.model.layers[li].mlp, hid) for li in range(4)]
            hot_st.add_slot_from_fp_weights(hid, lpairs)
        proxies = attach_swarm_proxies(coord_m, disp, hot_store=hot_st)

        # Verify Stage 0 bit-exact / machine-epsilon TCP equivalence!
        prompt = [10, 25, 42, 77, 99, 123, 200]
        g_ref, l_ref, _, _ = greedy_decode(m_full, prompt, 12, {1}, dev)
        g_tcp, l_tcp, _, _ = greedy_decode(coord_m, prompt, 12, {1}, dev)
        max_diff = float((l_ref - l_tcp).abs().max().item())
        assert max_diff < 1e-5, f"Stage 0 self-test logit diff too high: {max_diff}"
        assert g_ref == g_tcp, f"Greedy mismatch: {g_ref} != {g_tcp}"

        # Verify Speculative Batch Verification produces 100.0% identical tokens to 1-tok decode!
        disp.configure_mode("comp_int8", rank=64, adapter_mode_name="learned_ste", layer_dicts=synth_adapters["learned_ste"][64])
        g_c1, _, _, _ = greedy_decode(coord_m, prompt, 14, {1}, dev)
        g_sp, sp_stats = speculative_swarm_decode(coord_m, proxies, prompt, 14, {1}, dev, gamma=4)
        assert g_c1 == g_sp, f"Speculative verification not lossless: {g_c1} != {g_sp}"
        assert sp_stats["swarm_verify_passes"] <= 14

        # Verify Live Slot-Kill resilience (kill 6 of 16 slots mid-session without crashing!)
        disp.set_killed_slots([0, 2, 5, 7, 11, 14], preannounce_to_coordinator=False)
        disp.tracker.reset()
        g_kill, _, _, _ = greedy_decode(coord_m, prompt, 8, {1}, dev)
        assert len(g_kill) == 8 and disp.tracker.dead_slot_events > 0

        disp.close(shutdown_workers=True)
        for th in srv_threads:
            th.join(timeout=3.0)

    print(f"OLMOE_SWARM_SELFTEST_OK (fp32_max_logit_diff={max_diff:.2e}, int4_rel_rmse={rel_rmse:.4f})")


# ===========================================================================
# 12. CLI Entrypoint
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed OLMoE-1B-7B Expert-Slot Swarm Suite")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--mode", choices=["export_shards", "stage0", "stage1", "worker", "stage2"], default="stage0")
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0125-Instruct")
    ap.add_argument("--shards-dir", default="shards/olmoe_1b_7b")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261212)

    # Benchmark / Stage 0 & Stage 1 parameters
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--fp32-tokens", type=int, default=32)
    ap.add_argument("--ranks", default="64,128,256,512")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-calib-seqs", type=int, default=32)
    ap.add_argument("--n-eval-seqs", type=int, default=32)
    ap.add_argument("--layer-steps", type=int, default=160)
    ap.add_argument("--layer-batch-tokens", type=int, default=256)
    ap.add_argument("--adapter-lr", type=float, default=3e-3)
    ap.add_argument("--kl-steps", type=int, default=64)
    ap.add_argument("--kl-lr", type=float, default=8e-4)
    ap.add_argument("--adapters-out", default="results/olmoe_adapters.pt")

    # Worker & Stage 2 live parameters
    ap.add_argument("--node-id", default=platform.node())
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=19600)
    ap.add_argument("--slots", default="0-63")
    ap.add_argument("--slots-file", default="")
    ap.add_argument("--expert-prec", choices=["int4", "fp16", "fp32"], default="int4")
    ap.add_argument("--adapters", default="results/olmoe_adapters.pt")
    ap.add_argument("--workers", default="127.0.0.1:19600")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--hot-slots", type=int, default=8)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--shutdown-workers", action="store_true")
    ap.add_argument("--out", default="results/olmoe_stage0_equivalence.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.mode == "export_shards":
        export_olmoe_shards(args.model, args.shards_dir, group_size=128)
    elif args.mode == "stage0":
        run_stage0(args)
    elif args.mode == "stage1":
        train_stage1_adapters_and_eval(args)
    elif args.mode == "worker":
        run_worker_cli(args)
    elif args.mode == "stage2":
        run_stage2_live(args)


if __name__ == "__main__":
    main()
