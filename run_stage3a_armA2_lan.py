#!/usr/bin/env python3
"""
run_stage3a_armA2_lan.py — Stage 3a Zero-Pickle `armA2` (2,058 B INT8+gain, 514.5 KiB/tok) Live Swarm Driver.

Executes the live Stage 3a concept-proof sequence for distributed single-MoE expert sharding
(`allenai/OLMoE-1B-7B-0125-Instruct`, `16` layers x `64` vertical slots, top-`8`, `d_model=2048`)
with STRICT ZERO-PICKLE serialization (`.safetensors` + `.json` only; zero `pickle`, zero `torch.load`,
verified programmatically by `verify_zero_pickle_ast` on every run):

  - Step A (`--mode export_shards`, `--mode export_slot_subset`):
      Exports `coordinator_trunk_fp16.safetensors` (~953 MB), `slots_int4_g128.safetensors` (~3.32 GB),
      `air_slots_0_15_int4.safetensors` (~831 MB), and `box_slots_48_63_int4.safetensors` (~831 MB).
  - Step B (`--mode stage3a_local4 --expert-prec fp16`):
      4 local TCP workers x 16 FP16 slots = 64 slots on `pro-m5`. Enforces all 4 pre-fixed Step 3a gates,
      reports `unicast64` and `peer_dedup` separately alongside raw TCP KiB/tok, and runs 1/8/16 slot kills.
  - Step C (`--mode stage3a_lan --expert-prec int4`):
      Live 2-Mac LAN swarm (`air-m1` slots 0-15 INT4 + `pro-m5` slots 16-63 INT4 + `pro-m5` coordinator).
      Enforces the exact same pre-fixed Step 3a gates without tuning, flagging INT4 slot precision explicitly.
  - Step D (`--mode stage3a_hotjoin --expert-prec int4`):
      Live mid-run `box` hot-join (`OP_ADMIN_ADD_WORKER`, `migrate-slots 48-63` + `OP_SET_ACTIVE_SLOTS`
      offloading 48-63 from `pro-m5`), measuring before-vs-after `ms/token` and `tok/s` on identical prompts,
      followed by 1/8/16 unannounced slot kills and one live unannounced peer drop (`box` disconnect).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import resource
import socket
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Wire Packet & Framing Constants (Exact Stage 1 / 1c / 1d `!HHBBH` Convention)
FRAME_HEADER_FMT = "!HHBBH"  # (req_id:u16, tok_pos:u16, layer_dir:u8, expert_id:u8, dim_or_code:u16) = 8 B
FRAME_HEADER_BYTES = 8
ARMA2_GAIN_BYTES = 2
OLMOE_D_MODEL = 2048
ARMA2_FRAMED_BYTES_2048 = FRAME_HEADER_BYTES + ARMA2_GAIN_BYTES + OLMOE_D_MODEL  # 2,058 B exact
FP16_FRAMED_BYTES_2048 = FRAME_HEADER_BYTES + (2 * OLMOE_D_MODEL)                # 4,104 B exact

# Pre-Fixed Adjudication 20 Step 3a Gate Constants (ZERO TUNING PERMITTED)
STAGE0_FP16_TASK_ACC_PCT = 74.0
STAGE0_FP16_MEDIAN_MS_PER_TOK = 69.53
STEP3A_MIN_TASK_ACC_PCT = 73.0             # >= 73.0% (within 1.0 pt of Stage 0 FP16 74.0%)
STEP3A_MAX_FRAMED_KIB_PER_TOK = 515.0      # <= 515.0 KiB/tok (exact armA2 = 514.500 KiB/tok)
STEP3A_MAX_LATENCY_OVERHEAD_PCT = 15.0     # < +15.0% vs 69.53 ms/tok (< 79.9595 ms/tok)
STEP3A_MAX_MS_PER_TOK = round(STAGE0_FP16_MEDIAN_MS_PER_TOK * (1.0 + STEP3A_MAX_LATENCY_OVERHEAD_PCT / 100.0), 4)

# Binary TCP Opcodes
OP_PING = 1
OP_INFO = 2
OP_SET_KILLED_SLOTS = 4
OP_MOE_FP16 = 5
OP_MOE_ARMA2 = 7
OP_SET_ACTIVE_SLOTS = 8
OP_SHUTDOWN = 9
OP_ADMIN_STATUS = 20
OP_ADMIN_ADD_WORKER = 21


# ===========================================================================
# 0. Zero-Pickle Audit, Checksums, RSS, Stage Timer & Heartbeat (<= 30 s)
# ===========================================================================

def verify_zero_pickle_ast(source_path: str) -> Dict[str, Any]:
    """Programmatically verify this module imports zero pickle APIs and never calls torch.load/save."""
    src = open(source_path, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=source_path)
    forbidden_imports = {"pickle", "cPickle", "dill", "shelve", "joblib"}
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    violations.append(f"forbidden import: {alias.name} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in forbidden_imports:
                violations.append(f"forbidden from-import: {node.module} (line {node.lineno})")
        elif isinstance(node, ast.Attribute) and node.attr in ("load", "save"):
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                violations.append(f"forbidden torch.{node.attr} call (line {node.lineno})")
    if violations:
        raise RuntimeError(f"Zero-pickle policy violation in {source_path}: {violations}")
    return {"path": source_path, "zero_pickle_verified": True, "violations": []}


def file_stat_md5(path: str) -> Dict[str, Any]:
    h = hashlib.md5()
    sz = 0
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            sz += len(blk)
            h.update(blk)
    return {
        "path": path,
        "size_bytes": sz,
        "size_mb": round(sz / 1e6, 3),
        "md5": h.hexdigest(),
    }


def current_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return round(float(ru) / 1e6, 2)
    return round(float(ru) * 1024.0 / 1e6, 2)


def percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(x) for x in vals)
    idx = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 3)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)


def parse_slot_spec(spec: str, num_experts: int = 64) -> List[int]:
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
            for idx in range(int(a_s), int(b_s) + 1):
                if 0 <= idx < num_experts:
                    out.add(idx)
        else:
            idx = int(p)
            if 0 <= idx < num_experts:
                out.add(idx)
    return sorted(out)


class Stage3aHeartbeatMonitor:
    """Background JSON status heartbeat + per-stage wall-clock timer updating every <= 15 s (<= 30 s)."""

    def __init__(self, path: str, total_steps: int, interval_sec: float = 15.0):
        self.path = path
        self.total_steps = max(1, int(total_steps))
        self.interval_sec = min(30.0, max(1.0, float(interval_sec)))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t0 = time.time()
        self._cur_stage_name: Optional[str] = None
        self._cur_stage_t0: float = self._t0
        self.stage_timings_sec: Dict[str, float] = {}
        self._state: Dict[str, Any] = {
            "status": "starting",
            "stage": "init",
            "step_x": 0,
            "of_y": self.total_steps,
            "step_label": f"0/{self.total_steps}",
            "detail": "initializing",
            "active_workers": 0,
            "mapped_slots": 0,
            "rss_mb": current_rss_mb(),
            "elapsed_sec": 0.0,
            "stage_timings_sec": {},
            "updated_unix": time.time(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._flush_locked()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _flush_locked(self) -> None:
        now = time.time()
        if self._cur_stage_name is not None:
            self.stage_timings_sec[self._cur_stage_name] = round(now - self._cur_stage_t0, 3)
        self._state["stage_timings_sec"] = dict(self.stage_timings_sec)
        self._state["rss_mb"] = current_rss_mb()
        self._state["elapsed_sec"] = round(now - self._t0, 2)
        self._state["updated_unix"] = round(now, 2)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2)
        os.replace(tmp, self.path)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            with self._lock:
                self._flush_locked()

    def begin_stage(self, stage: str, step_x: int, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        with self._lock:
            if self._cur_stage_name is not None:
                self.stage_timings_sec[self._cur_stage_name] = round(now - self._cur_stage_t0, 3)
            self._cur_stage_name = stage
            self._cur_stage_t0 = now
            self._state["status"] = "running"
            self._state["stage"] = stage
            self._state["step_x"] = int(step_x)
            self._state["step_label"] = f"{int(step_x)}/{self.total_steps}"
            self._state["detail"] = detail
            if extra:
                self._state.update(extra)
            self._flush_locked()
        print(f"[STAGE3A {step_x}/{self.total_steps} | {stage}] {detail}", flush=True)

    def update(
        self,
        stage: Optional[str] = None,
        step_x: Optional[int] = None,
        detail: Optional[str] = None,
        status: str = "running",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._state["status"] = status
            if stage is not None and stage != self._cur_stage_name:
                now = time.time()
                if self._cur_stage_name is not None:
                    self.stage_timings_sec[self._cur_stage_name] = round(now - self._cur_stage_t0, 3)
                self._cur_stage_name = stage
                self._cur_stage_t0 = now
                self._state["stage"] = stage
            if step_x is not None:
                self._state["step_x"] = int(step_x)
                self._state["step_label"] = f"{int(step_x)}/{self.total_steps}"
            if detail is not None:
                self._state["detail"] = detail
            if extra:
                self._state.update(extra)
            self._flush_locked()
        if detail is not None:
            print(f"  [PROGRESS {self._state['step_label']}] {detail}", flush=True)

    def finish(self, status: str = "completed", detail: str = "done") -> Dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        with self._lock:
            now = time.time()
            if self._cur_stage_name is not None:
                self.stage_timings_sec[self._cur_stage_name] = round(now - self._cur_stage_t0, 3)
                self._cur_stage_name = None
            self._state["status"] = status
            self._state["step_x"] = self.total_steps
            self._state["step_label"] = f"{self.total_steps}/{self.total_steps}"
            self._state["detail"] = detail
            self._flush_locked()
            return dict(self._state)


# ===========================================================================
# 1. Pure-Binary SafeTensors Reader for Calibrated `armA2` RMS Scales (Zero Pickle)
# ===========================================================================

def load_armA2_rms_scales_binary_safetensors(
    safetensors_path: str,
    num_layers: int = 16,
    d_model: int = 2048,
) -> Dict[str, Any]:
    raw = open(safetensors_path, "rb").read()
    if len(raw) < 16:
        raise ValueError(f"Invalid safetensors file (too short): {safetensors_path}")
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_off_base = 8 + hdr_len
    meta = hdr.get("__metadata__", {})

    def _read_1d_floats(key: str) -> List[float]:
        if key not in hdr:
            raise KeyError(f"Key {key} missing from {safetensors_path}")
        entry = hdr[key]
        dt = entry["dtype"]
        shape = entry["shape"]
        s_off, e_off = entry["data_offsets"]
        buf = raw[data_off_base + s_off : data_off_base + e_off]
        n_el = 1
        for dim_v in shape:
            n_el *= int(dim_v)
        if dt == "F16":
            vals = [float(x) for x in struct.unpack(f"<{n_el}e", buf)]
        elif dt == "F32":
            vals = [float(x) for x in struct.unpack(f"<{n_el}f", buf)]
        else:
            raise ValueError(f"Unsupported RMS tensor dtype {dt} for {key}")
        if len(vals) != d_model:
            raise ValueError(f"Expected d_model={d_model} for {key}, got {len(vals)}")
        return [max(1e-5, v) for v in vals]

    disp_rms: List[List[float]] = []
    comb_rms: List[List[float]] = []
    prefix_kind = "stage1d" if "stage1d.layer0.disp_rms_scale" in hdr else "quant"
    for li in range(num_layers):
        if prefix_kind == "stage1d":
            dk = f"stage1d.layer{li}.disp_rms_scale"
            ck = f"stage1d.layer{li}.comb_rms_scale"
        else:
            dk = f"quant.layer{li}.disp_rms_scale"
            ck = f"quant.layer{li}.comb_rms_scale"
        disp_rms.append(_read_1d_floats(dk))
        comb_rms.append(_read_1d_floats(ck))

    return {
        "path": safetensors_path,
        "md5": hashlib.md5(raw).hexdigest(),
        "size_bytes": len(raw),
        "prefix_kind": prefix_kind,
        "num_layers": num_layers,
        "d_model": d_model,
        "metadata": meta,
        "disp_rms": disp_rms,
        "comb_rms": comb_rms,
    }


# ===========================================================================
# 2. Exact `armA2` (`8 B` `!HHBBH` + `2 B` FP16 Gain + `d` B INT8) Codec
# ===========================================================================

def pack_armA2_single_stdlib(
    vec: Sequence[float],
    inv_rms: Sequence[float],
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
) -> bytes:
    d = len(vec)
    whitened = [float(v) * float(ir) for v, ir in zip(vec, inv_rms)]
    amax = max((abs(w) for w in whitened), default=0.0)
    raw_gain = max(1e-6, amax) / 127.0
    gain_bytes = struct.pack("<e", raw_gain)
    gain_f16 = max(1e-7, float(struct.unpack("<e", gain_bytes)[0]))
    inv_gain = 1.0 / gain_f16
    q_i8 = [max(-127, min(127, int(round(w * inv_gain)))) for w in whitened]
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(
        FRAME_HEADER_FMT,
        int(req_id) & 0xFFFF,
        int(tok_pos) & 0xFFFF,
        layer_dir,
        int(expert_id) & 0xFF,
        d,
    )
    return hdr + gain_bytes + struct.pack(f"<{d}b", *q_i8)


def unpack_armA2_single_stdlib(
    pkt: bytes,
    rms: Sequence[float],
) -> Tuple[Dict[str, int], List[float]]:
    req_id, tok_pos, layer_dir, expert_id, d = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    is_combine = 1 if (layer_dir & 0x80) else 0
    layer_idx = int(layer_dir & 0x7F)
    gain = float(struct.unpack("<e", pkt[FRAME_HEADER_BYTES : FRAME_HEADER_BYTES + 2])[0])
    q_i8 = struct.unpack(f"<{d}b", pkt[FRAME_HEADER_BYTES + 2 : FRAME_HEADER_BYTES + 2 + d])
    v_hat = [(float(q) * gain) * float(r) for q, r in zip(q_i8, rms)]
    meta = {
        "req_id": req_id,
        "tok_pos": tok_pos,
        "layer_idx": layer_idx,
        "expert_id": expert_id,
        "is_combine": is_combine,
        "dim": d,
    }
    return meta, v_hat


def pack_fp16_single_stdlib(
    vec: Sequence[float],
    req_id: int = 0,
    tok_pos: int = 0,
    layer_idx: int = 0,
    expert_id: int = 0,
    is_combine: bool = False,
) -> bytes:
    d = len(vec)
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    hdr = struct.pack(FRAME_HEADER_FMT, int(req_id) & 0xFFFF, int(tok_pos) & 0xFFFF, layer_dir, int(expert_id) & 0xFF, d)
    return hdr + struct.pack(f"<{d}e", *[float(x) for x in vec])


def unpack_fp16_single_stdlib(pkt: bytes) -> Tuple[Dict[str, int], List[float]]:
    req_id, tok_pos, layer_dir, expert_id, d = struct.unpack(FRAME_HEADER_FMT, pkt[:FRAME_HEADER_BYTES])
    vals = [float(x) for x in struct.unpack(f"<{d}e", pkt[FRAME_HEADER_BYTES : FRAME_HEADER_BYTES + 2 * d])]
    meta = {
        "req_id": req_id,
        "tok_pos": tok_pos,
        "layer_idx": int(layer_dir & 0x7F),
        "expert_id": expert_id,
        "is_combine": 1 if (layer_dir & 0x80) else 0,
        "dim": d,
    }
    return meta, vals


# ===========================================================================
# 3. Binary TCP Framing + Token-Bucket Bandwidth Shaper (`--bw-limit-mbps`)
# ===========================================================================

class BandwidthLimiter:
    def __init__(self, mbps: float = 0.0):
        self.mbps = float(mbps)
        self.bytes_per_sec = (self.mbps * 1e6) / 8.0 if self.mbps > 0.0 else 0.0
        self._lock = threading.Lock()
        self._next_free_time = time.perf_counter()

    def throttle(self, n_bytes: int) -> float:
        if self.bytes_per_sec <= 0.0 or n_bytes <= 0:
            return 0.0
        tx_sec = float(n_bytes) / self.bytes_per_sec
        with self._lock:
            now = time.perf_counter()
            start = max(now, self._next_free_time)
            self._next_free_time = start + tx_sec
            wait_sec = self._next_free_time - now
        if wait_sec > 0.0:
            time.sleep(wait_sec)
        return wait_sec


def send_frame(sock: socket.socket, op: int, payload: bytes, limiter: Optional[BandwidthLimiter] = None) -> int:
    wire_len = 5 + len(payload)
    if limiter is not None:
        limiter.throttle(wire_len)
    sock.sendall(struct.pack("!BI", op, len(payload)) + payload)
    return wire_len


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed during recv")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket, limiter: Optional[BandwidthLimiter] = None) -> Tuple[int, bytes, int]:
    hdr = _recv_exact(sock, 5)
    op, length = struct.unpack("!BI", hdr)
    payload = _recv_exact(sock, length) if length > 0 else b""
    wire_len = 5 + length
    if limiter is not None:
        limiter.throttle(wire_len)
    return op, payload, wire_len


class PeerChannel:
    def __init__(
        self,
        host: str,
        port: int,
        timeout_sec: float = 45.0,
        connected_sock: Optional[socket.socket] = None,
        limiter: Optional[BandwidthLimiter] = None,
    ):
        self.host = host
        self.port = int(port)
        self.timeout_sec = timeout_sec
        self.limiter = limiter
        self.lock = threading.Lock()
        self.sock: Optional[socket.socket] = None
        self.alive = True
        self.info: Dict[str, Any] = {}
        if connected_sock is not None:
            connected_sock.settimeout(self.timeout_sec)
            self.sock = connected_sock
        else:
            self.connect()

    @property
    def endpoint(self) -> str:
        return f"{self.host}:{self.port}"

    def connect(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout_sec)
        s.connect((self.host, self.port))
        self.sock = s
        self.alive = True

    def rpc(self, op: int, payload: bytes) -> Tuple[int, bytes, int, int]:
        with self.lock:
            if not self.alive or self.sock is None:
                raise ConnectionError(f"Peer {self.endpoint} is offline")
            try:
                bs = send_frame(self.sock, op, payload, limiter=self.limiter)
                rop, rpay, br = recv_frame(self.sock, limiter=self.limiter)
                return rop, rpay, bs, br
            except (socket.timeout, EOFError, OSError) as exc:
                self.alive = False
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
                raise ConnectionError(f"Peer {self.endpoint} failed: {exc}") from exc

    def measure_rtt_ms(self, n_probes: int = 50) -> Dict[str, Any]:
        rtts: List[float] = []
        lost = 0
        total = max(1, int(n_probes))
        for _ in range(total):
            t0 = time.perf_counter()
            try:
                self.rpc(OP_PING, b"P")
                rtts.append((time.perf_counter() - t0) * 1000.0)
            except Exception:
                lost += 1
                if not self.alive:
                    try:
                        self.connect()
                    except Exception:
                        pass
        if not rtts:
            raise ConnectionError(f"100% packet loss on OP_PING to {self.endpoint} ({total} probes)")
        return {
            "sample_count": total,
            "received_count": len(rtts),
            "packet_loss_pct": round(100.0 * lost / float(total), 2),
            "min_ms": round(min(rtts), 3),
            "median_ms": percentile(rtts, 50.0),
            "mean_ms": round(sum(rtts) / len(rtts), 3),
            "p95_ms": percentile(rtts, 95.0),
            "max_ms": round(max(rtts), 3),
        }

    def force_drop_connection(self) -> None:
        """Failure injection: abruptly close underlying TCP socket without preannouncing to Coordinator."""
        with self.lock:
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None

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


# ===========================================================================
# 4. Vectorized NumPy `armA2` & `FP16` Batch Pack/Unpack (Zero Python Loops)
# ===========================================================================

def _fill_headers_be_numpy(
    out_2d: Any,               # np.ndarray [N, pkt_len] uint8
    req_ids: Sequence[int],
    tok_pos_list: Sequence[int],
    layer_dir: int,
    expert_ids: Sequence[int],
    d: int,
) -> None:
    import numpy as np

    n_pkt = out_2d.shape[0]
    hdr_be16 = np.empty((n_pkt, 4), dtype=">u2")
    hdr_be16[:, 0] = np.asarray(req_ids, dtype=np.uint16)
    hdr_be16[:, 1] = np.asarray(tok_pos_list, dtype=np.uint16)
    hdr_be16[:, 2] = ((int(layer_dir) & 0xFF) << 8) | (np.asarray(expert_ids, dtype=np.uint16) & 0xFF)
    hdr_be16[:, 3] = int(d) & 0xFFFF
    out_2d[:, :8] = hdr_be16.view(np.uint8).reshape(n_pkt, 8)


def pack_armA2_batch_numpy(
    vecs_f32: Any,              # np.ndarray [N, d] float32
    inv_rms_f32: Any,           # np.ndarray [d] float32
    req_ids: Sequence[int],
    tok_pos_list: Sequence[int],
    layer_idx: int,
    expert_ids: Sequence[int],
    is_combine: bool,
) -> bytes:
    import numpy as np

    n_pkt, d = vecs_f32.shape
    if n_pkt == 0:
        return b""
    pkt_len = FRAME_HEADER_BYTES + 2 + d
    w = vecs_f32 * inv_rms_f32[None, :]
    amax = np.maximum(np.max(np.abs(w), axis=-1, keepdims=True), 1e-6)
    gains_f16 = (amax / 127.0).astype(np.float16)
    gains_f32 = np.maximum(gains_f16.astype(np.float32), 1e-7)
    q_i8 = np.clip(np.rint(w / gains_f32), -127.0, 127.0).astype(np.int8)

    out = np.empty((n_pkt, pkt_len), dtype=np.uint8)
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    _fill_headers_be_numpy(out, req_ids, tok_pos_list, layer_dir, expert_ids, d)
    out[:, 8:10] = gains_f16.view(np.uint8).reshape(n_pkt, 2)
    out[:, 10:] = q_i8.view(np.uint8)
    return out.tobytes()


def unpack_armA2_batch_numpy(
    buf: bytes,
    offset: int,
    n_pkt: int,
    d: int,
    rms_f32: Any,
) -> Any:
    import numpy as np

    if n_pkt == 0:
        return np.zeros((0, d), dtype=np.float32)
    pkt_len = FRAME_HEADER_BYTES + 2 + d
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_pkt * pkt_len, offset=offset).reshape(n_pkt, pkt_len)
    gains_f32 = np.frombuffer(np.ascontiguousarray(raw[:, 8:10]), dtype=np.float16).astype(np.float32).reshape(n_pkt, 1)
    q_f32 = raw[:, 10:].view(np.int8).astype(np.float32)
    return (q_f32 * gains_f32) * rms_f32[None, :]


def pack_fp16_batch_numpy(
    vecs_f16: Any,              # np.ndarray [N, d] float16
    req_ids: Sequence[int],
    tok_pos_list: Sequence[int],
    layer_idx: int,
    expert_ids: Sequence[int],
    is_combine: bool,
) -> bytes:
    import numpy as np

    n_pkt, d = vecs_f16.shape
    if n_pkt == 0:
        return b""
    pkt_len = FRAME_HEADER_BYTES + 2 * d
    out = np.empty((n_pkt, pkt_len), dtype=np.uint8)
    layer_dir = ((1 << 7) if is_combine else 0) | (int(layer_idx) & 0x7F)
    _fill_headers_be_numpy(out, req_ids, tok_pos_list, layer_dir, expert_ids, d)
    out[:, 8:] = np.ascontiguousarray(vecs_f16, dtype=np.float16).view(np.uint8).reshape(n_pkt, 2 * d)
    return out.tobytes()


def unpack_fp16_batch_numpy(buf: bytes, offset: int, n_pkt: int, d: int) -> Any:
    import numpy as np

    if n_pkt == 0:
        return np.zeros((0, d), dtype=np.float32)
    pkt_len = FRAME_HEADER_BYTES + 2 * d
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_pkt * pkt_len, offset=offset).reshape(n_pkt, pkt_len)
    return np.frombuffer(np.ascontiguousarray(raw[:, 8:]), dtype=np.float16).reshape(n_pkt, d).astype(np.float32)


# ===========================================================================
# 5. Fast Device-Resident SafeTensors SlotStore (`fp16`, `fp32`, On-Device `int4`)
# ===========================================================================

class FastStage3aSlotStore:
    """
    Zero-pickle vertical expert-slot store:
      - In `prec="int4"`, keeps `packed` (`uint8` `[out_dim, n_g, g//2]`, `51.92 MB/slot`) and
        `scale` (`float16` `[out_dim, n_g, 1]`) resident directly on `device` (`mps` or `cpu`),
        dequantizing nibbles on-device in native PyTorch C++/Metal kernels with ZERO `.cpu().numpy()`
        host transfers while strictly preserving the `51.92 MB/slot` (`830.7 MB` for 16 slots) RAM footprint
        and 100% bit-identical group-128 INT4 weights.
      - In `prec="fp16"` / `"fp32"`, stores native dense expert matrices on `device`.
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        prec: str,
        device: Any,
        group_size: int = 128,
    ):
        assert prec in ("int4", "fp16", "fp32")
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.prec = prec
        self.device = device
        self.group_size = int(group_size)
        self.slots: Dict[int, List[Any]] = {}

    def add_slot_from_packed_int4(self, slot_id: int, packed_layers: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> None:
        import torch

        stored: List[Any] = []
        for gu_p, dn_p in packed_layers:
            if self.prec == "int4":
                stored.append((
                    {
                        "packed": gu_p["packed"].to(device=self.device, dtype=torch.uint8).contiguous(),
                        "scale": gu_p["scale"].to(device=self.device, dtype=torch.float16).unsqueeze(-1).contiguous(),
                        "shape": tuple(gu_p["shape"]),
                    },
                    {
                        "packed": dn_p["packed"].to(device=self.device, dtype=torch.uint8).contiguous(),
                        "scale": dn_p["scale"].to(device=self.device, dtype=torch.float16).unsqueeze(-1).contiguous(),
                        "shape": tuple(dn_p["shape"]),
                    },
                ))
            else:
                dt = torch.float16 if self.prec == "fp16" else torch.float32
                stored.append((
                    self._dequant_entry_torch(gu_p["packed"], gu_p["scale"].unsqueeze(-1), tuple(gu_p["shape"]), dt).to(self.device),
                    self._dequant_entry_torch(dn_p["packed"], dn_p["scale"].unsqueeze(-1), tuple(dn_p["shape"]), dt).to(self.device),
                ))
        self.slots[int(slot_id)] = stored

    def add_slot_from_fp_weights(self, slot_id: int, layer_pairs: List[Tuple[Any, Any]]) -> None:
        import torch
        from olmoe_swarm import pack_int4_weight

        stored: List[Any] = []
        for gu, dn in layer_pairs:
            if self.prec == "int4":
                gu_p = pack_int4_weight(gu, group_size=self.group_size)
                dn_p = pack_int4_weight(dn, group_size=self.group_size)
                stored.append((
                    {
                        "packed": gu_p["packed"].to(device=self.device, dtype=torch.uint8).contiguous(),
                        "scale": gu_p["scale"].to(device=self.device, dtype=torch.float16).unsqueeze(-1).contiguous(),
                        "shape": tuple(gu_p["shape"]),
                    },
                    {
                        "packed": dn_p["packed"].to(device=self.device, dtype=torch.uint8).contiguous(),
                        "scale": dn_p["scale"].to(device=self.device, dtype=torch.float16).unsqueeze(-1).contiguous(),
                        "shape": tuple(dn_p["shape"]),
                    },
                ))
            else:
                dt = torch.float16 if self.prec == "fp16" else torch.float32
                stored.append((
                    gu.detach().to(device=self.device, dtype=dt).contiguous(),
                    dn.detach().to(device=self.device, dtype=dt).contiguous(),
                ))
        self.slots[int(slot_id)] = stored

    @staticmethod
    def _dequant_entry_torch(packed_u8: Any, scale_3d: Any, shape: Tuple[int, int], dtype: Any) -> Any:
        import torch

        out_dim, in_dim = shape
        n_g = scale_3d.shape[1]
        lo = (packed_u8 & 0x0F).to(dtype) - 8.0
        hi = (packed_u8 >> 4).to(dtype) - 8.0
        unpacked = torch.stack((lo, hi), dim=-1).reshape(out_dim, n_g, -1)
        return (unpacked * scale_3d.to(dtype)).reshape(out_dim, in_dim)

    def weight_bytes(self) -> int:
        tot = 0
        for layer_list in self.slots.values():
            for a, b in layer_list:
                if self.prec == "int4":
                    tot += int(a["packed"].numel() + a["scale"].numel() * 2)
                    tot += int(b["packed"].numel() + b["scale"].numel() * 2)
                else:
                    tot += int(a.numel() * a.element_size() + b.numel() * b.element_size())
        return tot

    def get_weights(self, layer_idx: int, slot_id: int, compute_dtype: Any) -> Tuple[Any, Any]:
        a, b = self.slots[slot_id][layer_idx]
        if self.prec == "int4":
            return (
                self._dequant_entry_torch(a["packed"], a["scale"], a["shape"], compute_dtype),
                self._dequant_entry_torch(b["packed"], b["scale"], b["shape"], compute_dtype),
            )
        if a.dtype != compute_dtype:
            return a.to(compute_dtype), b.to(compute_dtype)
        return a, b


def export_olmoe_safetensors_shards(
    model_name: str,
    shards_dir: str,
    group_size: int = 128,
) -> Dict[str, Any]:
    import torch
    from safetensors.torch import save_file as safetensors_save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from olmoe_swarm import extract_expert_pair_from_layer, pack_int4_weight

    os.makedirs(shards_dir, exist_ok=True)
    trunk_st = os.path.join(shards_dir, "coordinator_trunk_fp16.safetensors")
    cfg_json = os.path.join(shards_dir, "config.json")
    slots_st = os.path.join(shards_dir, "slots_int4_g128.safetensors")
    tok_dir = os.path.join(shards_dir, "tokenizer")
    meta_json = os.path.join(shards_dir, "manifest.json")

    if os.path.exists(trunk_st) and os.path.exists(slots_st) and os.path.exists(meta_json):
        manifest = json.loads(open(meta_json, "r", encoding="utf-8").read())
        print(f"[STAGE3A SHARDS] Reusing verified safetensors shards in {shards_dir}", flush=True)
        return manifest

    t0 = time.time()
    print(f"[STAGE3A SHARDS] Loading {model_name} via safetensors to export zero-pickle trunk + 64 INT4 slots...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(tok_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True
        )
    model.eval()
    cfg = model.config
    with open(cfg_json, "w", encoding="utf-8") as cf:
        json.dump(cfg.to_dict(), cf, indent=2)

    n_layers = int(cfg.num_hidden_layers)
    n_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 64)))
    d_model = int(cfg.hidden_size)
    d_ff = int(cfg.intermediate_size)

    trunk_tensors: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if ".mlp.experts." in k:
            continue
        trunk_tensors[k] = v.detach().to(torch.float16).cpu().contiguous()
    safetensors_save_file(
        trunk_tensors,
        trunk_st,
        metadata={"format": "olmoe_coordinator_trunk_fp16_v1", "serialization": "safetensors_zero_pickle"},
    )
    del trunk_tensors
    print(f"  [SHARDS] Saved coordinator_trunk_fp16.safetensors ({os.path.getsize(trunk_st)/1e6:.2f} MB)", flush=True)

    slot_tensors: Dict[str, torch.Tensor] = {}
    for li in range(n_layers):
        mlp = model.model.layers[li].mlp
        for e in range(n_experts):
            gu, dn = extract_expert_pair_from_layer(mlp, e)
            gu_p = pack_int4_weight(gu, group_size=group_size)
            dn_p = pack_int4_weight(dn, group_size=group_size)
            pfx = f"slot.{e}.layer.{li}"
            slot_tensors[f"{pfx}.gu.packed"] = gu_p["packed"].contiguous()
            slot_tensors[f"{pfx}.gu.scale"] = gu_p["scale"].contiguous()
            slot_tensors[f"{pfx}.dn.packed"] = dn_p["packed"].contiguous()
            slot_tensors[f"{pfx}.dn.scale"] = dn_p["scale"].contiguous()
        if (li + 1) % 4 == 0 or li == 0 or li + 1 == n_layers:
            print(f"  [SHARDS] Packed layer {li + 1:2d}/{n_layers} ({time.time() - t0:.1f}s)", flush=True)

    safetensors_save_file(
        slot_tensors,
        slots_st,
        metadata={
            "format": "olmoe_slots_int4_g128_v1",
            "serialization": "safetensors_zero_pickle",
            "num_layers": str(n_layers),
            "num_experts": str(n_experts),
            "hidden_size": str(d_model),
            "intermediate_size": str(d_ff),
            "group_size": str(group_size),
        },
    )
    del model, slot_tensors
    gc.collect()

    trunk_info = file_stat_md5(trunk_st)
    slots_info = file_stat_md5(slots_st)
    manifest = {
        "model_name": model_name,
        "serialization_policy": "safetensors_only_zero_pickle",
        "num_layers": n_layers,
        "num_experts": n_experts,
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "hidden_size": d_model,
        "intermediate_size": d_ff,
        "group_size": group_size,
        "trunk_safetensors": trunk_info,
        "slots_int4_safetensors": slots_info,
        "per_slot_int4_mb": round(slots_info["size_mb"] / n_experts, 2),
        "export_sec": round(time.time() - t0, 2),
    }
    with open(meta_json, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    return manifest


def export_slot_subset_safetensors(
    shards_dir: str,
    slot_ids: Sequence[int],
    out_safetensors: str,
) -> Dict[str, Any]:
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save_file

    if os.path.exists(out_safetensors):
        return file_stat_md5(out_safetensors)
    meta = json.loads(open(os.path.join(shards_dir, "manifest.json"), "r", encoding="utf-8").read())
    src_st = os.path.join(shards_dir, "slots_int4_g128.safetensors")
    n_layers = int(meta["num_layers"])
    tensors = {}
    with safe_open(src_st, framework="pt", device="cpu") as f:
        for sid in sorted(set(int(s) for s in slot_ids)):
            for li in range(n_layers):
                pfx = f"slot.{sid}.layer.{li}"
                for sfx in ("gu.packed", "gu.scale", "dn.packed", "dn.scale"):
                    k = f"{pfx}.{sfx}"
                    tensors[k] = f.get_tensor(k).contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(out_safetensors)), exist_ok=True)
    safetensors_save_file(
        tensors,
        out_safetensors,
        metadata={
            "format": "olmoe_slots_subset_int4_g128_v1",
            "serialization": "safetensors_zero_pickle",
            "slots": ",".join(str(int(s)) for s in sorted(set(slot_ids))),
            "num_layers": str(n_layers),
            "hidden_size": str(meta["hidden_size"]),
            "intermediate_size": str(meta["intermediate_size"]),
            "group_size": str(meta["group_size"]),
        },
    )
    return file_stat_md5(out_safetensors)


# ===========================================================================
# 6. Stage 3a Worker Runtime
# ===========================================================================

class Stage3aWorkerRuntime:
    def __init__(
        self,
        node_id: str,
        num_layers: int,
        d_model: int,
        rms_bundle: Dict[str, Any],
        torch_slot_store: Optional[Any] = None,
        stdlib_slots: Optional[Dict[int, List[float]]] = None,
        prec: str = "fp16",
        device_str: str = "cpu",
    ):
        self.node_id = node_id
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.rms_bundle = rms_bundle
        self.torch_slot_store = torch_slot_store
        self.stdlib_slots = stdlib_slots or {}
        self.prec = prec
        self.device_str = device_str

        self.disp_rms = rms_bundle["disp_rms"]
        self.comb_rms = rms_bundle["comb_rms"]
        self.inv_comb_rms = [[1.0 / r for r in row] for row in self.comb_rms]

        self._use_numpy = False
        try:
            import numpy as np
            self._np_disp_rms = [np.asarray(r, dtype=np.float32) for r in self.disp_rms]
            self._np_comb_rms = [np.asarray(r, dtype=np.float32) for r in self.comb_rms]
            self._np_inv_comb_rms = [1.0 / np.asarray(r, dtype=np.float32) for r in self.comb_rms]
            self._use_numpy = True
        except Exception:
            pass

        all_loaded = (
            sorted(self.torch_slot_store.slots.keys())
            if self.torch_slot_store is not None
            else sorted(self.stdlib_slots.keys())
        )
        self.active_slots: set[int] = set(all_loaded)
        self.killed_slots: set[int] = set()
        self.assignments_served: int = 0
        self.state_lock = threading.Lock()

    def _loaded_slots_list(self) -> List[int]:
        if self.torch_slot_store is not None:
            return sorted(self.torch_slot_store.slots.keys())
        return sorted(self.stdlib_slots.keys())

    def _weight_mb(self) -> float:
        if self.torch_slot_store is not None:
            return round(self.torch_slot_store.weight_bytes() / 1e6, 2)
        return round((len(self.stdlib_slots) * self.num_layers * self.d_model * 2) / 1e6, 4)

    def _eval_per_assignment_outputs(
        self,
        layer_idx: int,
        x_rows: Any,
        x_row_for_assign: List[int],
        slot_ids: List[int],
        req_ids: List[int],
        tok_pos_list: List[int],
        killed_snap: set[int],
        active_snap: set[int],
    ) -> Tuple[List[int], List[int], List[int], List[int], Any]:
        alive_pos_ix: List[int] = []
        dead_pos_ix: List[int] = []
        for a_i, sid in enumerate(slot_ids):
            if sid in killed_snap or sid not in active_snap:
                dead_pos_ix.append(a_i)
            else:
                alive_pos_ix.append(a_i)

        if not alive_pos_ix:
            return [], dead_pos_ix, [], [], []

        alive_req = [req_ids[i] for i in alive_pos_ix]
        alive_tokp = [tok_pos_list[i] for i in alive_pos_ix]
        alive_sids = [slot_ids[i] for i in alive_pos_ix]

        if self.torch_slot_store is not None:
            import torch
            import torch.nn.functional as F

            st = self.torch_slot_store
            comp_dt = torch.float32 if st.prec == "fp32" else torch.float16
            x_t = torch.from_numpy(x_rows).to(device=st.device, dtype=comp_dt)
            u_out = torch.empty((len(alive_pos_ix), self.d_model), dtype=torch.float32, device=st.device)
            by_slot: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for out_row_i, orig_a_i in enumerate(alive_pos_ix):
                by_slot[slot_ids[orig_a_i]].append((out_row_i, x_row_for_assign[orig_a_i]))
            with torch.no_grad():
                for sid, pairs in by_slot.items():
                    out_ix = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=st.device)
                    in_ix = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=st.device)
                    x_sub = x_t.index_select(0, in_ix)
                    gu_w, dn_w = st.get_weights(layer_idx, sid, comp_dt)
                    gate, up = F.linear(x_sub, gu_w).chunk(2, dim=-1)
                    u_sub = F.linear(F.silu(gate) * up, dn_w).float()
                    u_out.index_copy_(0, out_ix, u_sub)
            u_np = u_out.detach().cpu().numpy()
            return alive_pos_ix, dead_pos_ix, alive_req, alive_tokp, (alive_sids, u_np)

        u_list: List[List[float]] = []
        for orig_a_i in alive_pos_ix:
            sid = slot_ids[orig_a_i]
            x_v = x_rows[x_row_for_assign[orig_a_i]]
            s_gain = self.stdlib_slots[sid][layer_idx]
            row_u = []
            for j, xv in enumerate(x_v):
                z = float(xv) * s_gain * (1.0 + 0.15 * ((j + sid) % 7 - 3))
                silu = z / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                row_u.append(silu)
            u_list.append(row_u)
        return alive_pos_ix, dead_pos_ix, alive_req, alive_tokp, (alive_sids, u_list)

    def handle_frame(self, op: int, payload: bytes) -> Tuple[int, bytes, bool]:
        if op == OP_PING:
            return OP_PING, b"P", False

        if op == OP_INFO:
            with self.state_lock:
                act_s = sorted(self.active_slots)
                kill_s = sorted(self.killed_slots)
                served = self.assignments_served
            info = {
                "node_id": self.node_id,
                "host": platform.node(),
                "arch": platform.machine(),
                "device": self.device_str,
                "prec": self.prec,
                "loaded_slots": self._loaded_slots_list(),
                "slots": act_s,
                "killed_slots": kill_s,
                "n_slots": len(act_s),
                "slot_weight_mb": self._weight_mb(),
                "rss_mb": current_rss_mb(),
                "assignments_served": served,
                "codecs_safetensors_md5": self.rms_bundle["md5"],
                "serialization_policy": "safetensors_only_zero_pickle",
            }
            return OP_INFO, json.dumps(info).encode("utf-8"), False

        if op == OP_SET_KILLED_SLOTS:
            req = json.loads(payload.decode("utf-8"))
            with self.state_lock:
                self.killed_slots = {int(s) for s in req.get("killed_slots", [])}
            return OP_SET_KILLED_SLOTS, b"OK", False

        if op == OP_SET_ACTIVE_SLOTS:
            req = json.loads(payload.decode("utf-8"))
            loaded_set = set(self._loaded_slots_list())
            wanted = {int(s) for s in req.get("active_slots", [])}
            missing = sorted(wanted - loaded_set)
            if missing:
                return OP_SET_ACTIVE_SLOTS, json.dumps({"ok": False, "missing_slots": missing}).encode("utf-8"), False
            with self.state_lock:
                self.active_slots = wanted
            return OP_SET_ACTIVE_SLOTS, json.dumps({"ok": True, "active_slots": sorted(wanted)}).encode("utf-8"), False

        if op in (OP_MOE_ARMA2, OP_MOE_FP16):
            li, framing_flag, n_disp, n_a = struct.unpack("!BBHH", payload[:6])
            _ = framing_flag
            off = 6
            disp_ix_l: List[int] = []
            slot_ids: List[int] = []
            req_ids: List[int] = []
            for _ in range(n_a):
                d_ix, sid, rid = struct.unpack("!HBH", payload[off : off + 5])
                disp_ix_l.append(d_ix)
                slot_ids.append(sid)
                req_ids.append(rid)
                off += 5

            d = self.d_model
            is_arma2 = (op == OP_MOE_ARMA2)
            pkt_len = (FRAME_HEADER_BYTES + 2 + d) if is_arma2 else (FRAME_HEADER_BYTES + 2 * d)

            tok_pos_by_disp: List[int] = []
            for p_i in range(n_disp):
                p_off = off + p_i * pkt_len
                _, t_pos, _, _, _ = struct.unpack(FRAME_HEADER_FMT, payload[p_off : p_off + FRAME_HEADER_BYTES])
                tok_pos_by_disp.append(t_pos)
            tok_pos_assign = [tok_pos_by_disp[ix] for ix in disp_ix_l]

            if self._use_numpy and self.torch_slot_store is not None:
                if is_arma2:
                    x_hat = unpack_armA2_batch_numpy(payload, off, n_disp, d, self._np_disp_rms[li])
                else:
                    x_hat = unpack_fp16_batch_numpy(payload, off, n_disp, d)
            else:
                x_hat_list: List[List[float]] = []
                for p_i in range(n_disp):
                    p_bytes = payload[off + p_i * pkt_len : off + (p_i + 1) * pkt_len]
                    if is_arma2:
                        _, x_v = unpack_armA2_single_stdlib(p_bytes, self.disp_rms[li])
                    else:
                        _, x_v = unpack_fp16_single_stdlib(p_bytes)
                    x_hat_list.append(x_v)
                x_hat = x_hat_list

            with self.state_lock:
                killed_snap = set(self.killed_slots)
                active_snap = set(self.active_slots)

            alive_ix, dead_ix, alive_req, alive_tokp, u_pack = self._eval_per_assignment_outputs(
                li, x_hat, disp_ix_l, slot_ids, req_ids, tok_pos_assign, killed_snap, active_snap
            )
            with self.state_lock:
                self.assignments_served += len(alive_ix)

            dead_hdr = struct.pack("!HH", len(dead_ix), len(alive_ix))
            dead_bytes = struct.pack(f"!{len(dead_ix)}H", *dead_ix) if dead_ix else b""
            alive_bytes = struct.pack(f"!{len(alive_ix)}H", *alive_ix) if alive_ix else b""

            if not alive_ix:
                return op, dead_hdr + dead_bytes + alive_bytes, False

            alive_sids, u_data = u_pack
            if self._use_numpy and self.torch_slot_store is not None:
                import numpy as np
                if is_arma2:
                    comb_pkts = pack_armA2_batch_numpy(
                        u_data, self._np_inv_comb_rms[li], alive_req, alive_tokp, li, alive_sids, is_combine=True
                    )
                else:
                    comb_pkts = pack_fp16_batch_numpy(
                        u_data.astype(np.float16), alive_req, alive_tokp, li, alive_sids, is_combine=True
                    )
            else:
                chunks: List[bytes] = []
                for r_i, s_id in enumerate(alive_sids):
                    if is_arma2:
                        chunks.append(
                            pack_armA2_single_stdlib(
                                u_data[r_i], self.inv_comb_rms[li],
                                req_id=alive_req[r_i], tok_pos=alive_tokp[r_i],
                                layer_idx=li, expert_id=s_id, is_combine=True,
                            )
                        )
                    else:
                        chunks.append(
                            pack_fp16_single_stdlib(
                                u_data[r_i], req_id=alive_req[r_i], tok_pos=alive_tokp[r_i],
                                layer_idx=li, expert_id=s_id, is_combine=True,
                            )
                        )
                comb_pkts = b"".join(chunks)

            return op, dead_hdr + dead_bytes + alive_bytes + comb_pkts, False

        if op == OP_SHUTDOWN:
            return OP_SHUTDOWN, b"BYE", True

        raise ValueError(f"Unknown Stage 3a opcode: {op}")


def serve_single_conn(runtime: Stage3aWorkerRuntime, conn: socket.socket) -> None:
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


def serve_worker_tcp(runtime: Stage3aWorkerRuntime, host: str, port: int, ready_queue: Optional[Any] = None) -> None:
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
        f"[STAGE3A WORKER {runtime.node_id}] Listening on {host}:{actual_port} | "
        f"device={runtime.device_str} | prec={runtime.prec} | slots={len(runtime.active_slots)} "
        f"({runtime._weight_mb()} MB) | codecs_md5={runtime.rms_bundle['md5']} | RSS={current_rss_mb()} MB",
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


# ===========================================================================
# 7. Coordinator Dispatcher with `armA2` Wire Transport, Fault Recovery & Live Hot-Join
# ===========================================================================

class Stage3aWireTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tcp_bytes_sent = 0
        self.tcp_bytes_recv = 0
        self.unicast64_payload_bytes = 0
        self.unicast64_framed_bytes = 0
        self.dispatch_packets_sent = 0
        self.combine_packets_recv = 0
        self.layer_barriers = 0
        self.tokens_routed = 0
        self.dead_slot_events = 0
        self.peer_drop_events = 0
        self.hot_join_events = 0

    @property
    def tcp_total_bytes(self) -> int:
        return self.tcp_bytes_sent + self.tcp_bytes_recv


class Stage3aArmA2Dispatcher:
    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        top_k: int,
        d_model: int,
        rms_bundle: Dict[str, Any],
        peers: Sequence[PeerChannel],
        wire_framing: str = "unicast64",
    ):
        assert wire_framing in ("unicast64", "peer_dedup")
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.d_model = int(d_model)
        self.rms_bundle = rms_bundle
        self.wire_framing = wire_framing
        self.mode = "armA2_int8_pktgain"

        self.disp_rms = rms_bundle["disp_rms"]
        self.inv_disp_rms = [[1.0 / r for r in row] for row in self.disp_rms]
        self.comb_rms = rms_bundle["comb_rms"]

        self._use_numpy = False
        try:
            import numpy as np
            self._np_inv_disp_rms = [1.0 / np.asarray(r, dtype=np.float32) for r in self.disp_rms]
            self._np_comb_rms = [np.asarray(r, dtype=np.float32) for r in self.comb_rms]
            self._use_numpy = True
        except Exception:
            pass

        self._route_lock = threading.RLock()
        self.peers: List[PeerChannel] = list(peers)
        self.slot_to_peer: Dict[int, int] = {}
        self.slot_replicas: Dict[int, List[int]] = defaultdict(list)
        self.known_dead_slots: set[int] = set()
        self.pool = ThreadPoolExecutor(max_workers=max(8, len(self.peers) + 4))
        self.tracker = Stage3aWireTracker()

        for pi, pch in enumerate(self.peers):
            self._register_peer_locked(pi, pch)

    def _register_peer_locked(self, pi: int, pch: PeerChannel, claim_slots: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        _, ib, _, _ = pch.rpc(OP_INFO, b"")
        info = json.loads(ib.decode("utf-8"))
        if info.get("codecs_safetensors_md5") != self.rms_bundle["md5"]:
            raise RuntimeError(
                f"Codec MD5 mismatch on {pch.endpoint}: worker={info.get('codecs_safetensors_md5')} "
                f"!= coordinator={self.rms_bundle['md5']}"
            )
        pch.info = info
        avail = [int(s) for s in info["slots"]]
        target_slots = [int(s) for s in claim_slots] if claim_slots is not None else avail
        for sid in avail:
            if pi not in self.slot_replicas[sid]:
                self.slot_replicas[sid].append(pi)
        for sid in target_slots:
            if sid not in avail:
                raise ValueError(f"New worker {pch.endpoint} does not hold requested slot {sid}")
            self.slot_to_peer[sid] = pi
            self.known_dead_slots.discard(sid)
        return info

    def add_worker_live(
        self,
        new_peer: PeerChannel,
        migrate_slots: Optional[Sequence[int]] = None,
        exclusive_offload: bool = False,
    ) -> Dict[str, Any]:
        """
        Hot-join a new worker (`box`) mid-session:
          - Verifies SafeTensors codec MD5 via `OP_INFO`.
          - Atomically updates `slot_to_peer` for `migrate_slots`.
          - If `exclusive_offload=True`, tells prior owner(s) via `OP_SET_ACTIVE_SLOTS` to drop
            `migrate_slots` from their active set and clears `slot_replicas` for `migrate_slots`
            so `new_peer` exclusively owns them (allowing true un-replicated peer-drop testing!).
        """
        t_j0 = time.perf_counter()
        with self._route_lock:
            prior_owners: Dict[int, set[int]] = defaultdict(set)
            if migrate_slots is not None:
                for sid in migrate_slots:
                    old_pi = self.slot_to_peer.get(int(sid), -1)
                    if old_pi >= 0:
                        prior_owners[old_pi].add(int(sid))

            new_pi = len(self.peers)
            self.peers.append(new_peer)
            info = self._register_peer_locked(new_pi, new_peer, claim_slots=migrate_slots)
            migrated = sorted(int(s) for s in (migrate_slots if migrate_slots is not None else info["slots"]))

            offloaded_peers: List[Dict[str, Any]] = []
            if exclusive_offload and migrated:
                mig_set = set(migrated)
                for old_pi, s_removed in prior_owners.items():
                    old_pch = self.peers[old_pi]
                    if old_pch.alive and old_pi != new_pi:
                        rem_active = sorted(
                            sid for sid, owner in self.slot_to_peer.items() if owner == old_pi
                        )
                        _, rep_b, _, _ = old_pch.rpc(
                            OP_SET_ACTIVE_SLOTS,
                            json.dumps({"active_slots": rem_active}).encode("utf-8"),
                        )
                        rep_d = json.loads(rep_b.decode("utf-8"))
                        offloaded_peers.append({
                            "peer_index": old_pi,
                            "node_id": old_pch.info.get("node_id"),
                            "removed_slots_count": len(s_removed),
                            "remaining_active_slots_count": len(rem_active),
                            "worker_ack": rep_d.get("ok", False),
                        })
                for sid in mig_set:
                    self.slot_replicas[sid] = [new_pi]

            self.tracker.hot_join_events += 1
            return {
                "status": "joined",
                "hotjoin_handshake_ms": round((time.perf_counter() - t_j0) * 1000.0, 3),
                "peer_index": new_pi,
                "node_id": info["node_id"],
                "endpoint": new_peer.endpoint,
                "migrated_slots": migrated,
                "exclusive_offload": exclusive_offload,
                "offloaded_prior_owners": offloaded_peers,
                "total_active_peers": sum(1 for p in self.peers if p.alive),
                "mapped_slots_total": len(self.slot_to_peer),
            }

    def start_admin_server(self, host: str = "127.0.0.1", port: int = 0) -> Tuple[socket.socket, int]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        actual_port = srv.getsockname()[1]
        srv.listen(8)
        srv.settimeout(0.5)
        self._admin_stop = threading.Event()

        def _loop() -> None:
            while not self._admin_stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    op, pay, _ = recv_frame(conn)
                    if op == OP_ADMIN_STATUS:
                        with self._route_lock:
                            rep = {
                                "mode": self.mode,
                                "wire_framing": self.wire_framing,
                                "mapped_slots": len(self.slot_to_peer),
                                "known_dead_slots": sorted(self.known_dead_slots),
                                "hot_join_events": self.tracker.hot_join_events,
                                "peers": [
                                    {"idx": i, "endpoint": p.endpoint, "alive": p.alive, "node_id": p.info.get("node_id")}
                                    for i, p in enumerate(self.peers)
                                ],
                            }
                        send_frame(conn, OP_ADMIN_STATUS, json.dumps(rep).encode("utf-8"))
                    elif op == OP_ADMIN_ADD_WORKER:
                        req = json.loads(pay.decode("utf-8"))
                        h_new, p_new = req["host"], int(req["port"])
                        mig = req.get("migrate_slots")
                        excl = bool(req.get("exclusive_offload", True))
                        pch = PeerChannel(h_new, p_new, timeout_sec=45.0)
                        res = self.add_worker_live(pch, migrate_slots=mig, exclusive_offload=excl)
                        send_frame(conn, OP_ADMIN_ADD_WORKER, json.dumps(res).encode("utf-8"))
                except Exception as exc:
                    try:
                        send_frame(conn, OP_ADMIN_STATUS, json.dumps({"error": str(exc)}).encode("utf-8"))
                    except Exception:
                        pass
                finally:
                    conn.close()

        self._admin_thread = threading.Thread(target=_loop, daemon=True)
        self._admin_thread.start()
        self._admin_srv = srv
        return srv, actual_port

    def set_mode(self, mode: str, wire_framing: Optional[str] = None) -> None:
        assert mode in ("armA2_int8_pktgain", "fp16_full")
        with self._route_lock:
            self.mode = mode
            if wire_framing is not None:
                assert wire_framing in ("unicast64", "peer_dedup")
                self.wire_framing = wire_framing

    def set_killed_slots(self, killed_slots: Sequence[int], preannounce_to_coordinator: bool = False) -> None:
        k_list = [int(s) for s in killed_slots]
        with self._route_lock:
            self.known_dead_slots = set(k_list) if preannounce_to_coordinator else set()
            peers_snap = list(self.peers)
        for pch in peers_snap:
            if pch.alive:
                pch.rpc(OP_SET_KILLED_SLOTS, json.dumps({"killed_slots": k_list}).encode("utf-8"))

    def _find_healthy_owner_locked(self, slot_id: int) -> int:
        primary = self.slot_to_peer.get(slot_id, -1)
        if primary >= 0 and self.peers[primary].alive:
            return primary
        for backup_pi in self.slot_replicas.get(slot_id, []):
            if self.peers[backup_pi].alive:
                self.slot_to_peer[slot_id] = backup_pi
                return backup_pi
        return -1

    def dispatch_layer_stdlib(
        self,
        layer_idx: int,
        hidden_rows: List[List[float]],
        top_k_index: List[List[int]],
        top_k_weights: List[List[float]],
        req_id: int = 0,
        tok_pos_offset: int = 0,
    ) -> List[List[float]]:
        T = len(hidden_rows)
        d = self.d_model
        k_top = len(top_k_index[0]) if T > 0 else self.top_k
        is_arma2 = (self.mode == "armA2_int8_pktgain")
        pkt_framed_b = (FRAME_HEADER_BYTES + 2 + d) if is_arma2 else (FRAME_HEADER_BYTES + 2 * d)
        pkt_payload_b = pkt_framed_b - FRAME_HEADER_BYTES
        op_code = OP_MOE_ARMA2 if is_arma2 else OP_MOE_FP16

        self.tracker.layer_barriers += 1
        self.tracker.tokens_routed += T
        self.tracker.unicast64_payload_bytes += T * k_top * 2 * pkt_payload_b
        self.tracker.unicast64_framed_bytes += T * k_top * 2 * pkt_framed_b

        for attempt in range(2):
            with self._route_lock:
                is_dedup = (self.wire_framing == "peer_dedup")
                peer_disp_pkts: Dict[int, List[bytes]] = defaultdict(list)
                peer_tok_dedup: Dict[int, Dict[int, int]] = defaultdict(dict)
                peer_assigns: Dict[int, List[Tuple[int, int, int, int, float]]] = defaultdict(list)

                for ti in range(T):
                    r_slots = top_k_index[ti]
                    r_wts = top_k_weights[ti]
                    alive = []
                    for s, w in zip(r_slots, r_wts):
                        if s in self.known_dead_slots:
                            continue
                        pi = self._find_healthy_owner_locked(s)
                        if pi >= 0:
                            alive.append((pi, int(s), float(w)))
                    if not alive:
                        continue
                    if len(alive) < len(r_slots):
                        orig_s = sum(r_wts)
                        surv_s = max(1e-7, sum(w for _, _, w in alive))
                        scale = orig_s / surv_s
                        alive = [(pi, s, w * scale) for pi, s, w in alive]

                    t_pos = tok_pos_offset + ti
                    for pi, s, w in alive:
                        if is_dedup:
                            d_ix = peer_tok_dedup[pi].get(ti)
                            if d_ix is None:
                                d_ix = len(peer_disp_pkts[pi])
                                peer_tok_dedup[pi][ti] = d_ix
                                pkt = (
                                    pack_armA2_single_stdlib(
                                        hidden_rows[ti], self.inv_disp_rms[layer_idx],
                                        req_id=req_id, tok_pos=t_pos, layer_idx=layer_idx, expert_id=s, is_combine=False
                                    )
                                    if is_arma2
                                    else pack_fp16_single_stdlib(
                                        hidden_rows[ti], req_id=req_id, tok_pos=t_pos, layer_idx=layer_idx, expert_id=s, is_combine=False
                                    )
                                )
                                peer_disp_pkts[pi].append(pkt)
                        else:
                            d_ix = len(peer_disp_pkts[pi])
                            pkt = (
                                pack_armA2_single_stdlib(
                                    hidden_rows[ti], self.inv_disp_rms[layer_idx],
                                    req_id=req_id, tok_pos=t_pos, layer_idx=layer_idx, expert_id=s, is_combine=False
                                )
                                if is_arma2
                                else pack_fp16_single_stdlib(
                                    hidden_rows[ti], req_id=req_id, tok_pos=t_pos, layer_idx=layer_idx, expert_id=s, is_combine=False
                                )
                            )
                            peer_disp_pkts[pi].append(pkt)
                        peer_assigns[pi].append((d_ix, s, req_id, ti, w))

            if not peer_assigns:
                return [[0.0] * d for _ in range(T)]

            newly_dead: set[int] = set()
            peer_dropped = False
            newly_lock = threading.Lock()

            def _rpc_peer(pi: int):
                nonlocal peer_dropped
                pch = self.peers[pi]
                assigns = peer_assigns[pi]
                d_pkts = peer_disp_pkts[pi]
                hdr = struct.pack("!BBHH", layer_idx, 1 if is_dedup else 0, len(d_pkts), len(assigns))
                tbl = b"".join(struct.pack("!HBH", a[0], a[1], a[2]) for a in assigns)
                req_b = hdr + tbl + b"".join(d_pkts)
                try:
                    _, rep, bs, br = pch.rpc(op_code, req_b)
                    n_dead, n_alive = struct.unpack("!HH", rep[:4])
                    off_r = 4
                    if n_dead > 0:
                        d_pos = struct.unpack(f"!{n_dead}H", rep[off_r : off_r + 2 * n_dead])
                        with newly_lock:
                            for dp in d_pos:
                                newly_dead.add(assigns[int(dp)][1])
                    off_r += 2 * n_dead
                    alive_pos = struct.unpack(f"!{n_alive}H", rep[off_r : off_r + 2 * n_alive]) if n_alive > 0 else ()
                    off_r += 2 * n_alive
                    contribs: List[Tuple[int, float, List[float]]] = []
                    for i_al, a_ix in enumerate(alive_pos):
                        p_slice = rep[off_r + i_al * pkt_framed_b : off_r + (i_al + 1) * pkt_framed_b]
                        if is_arma2:
                            _, u_hat = unpack_armA2_single_stdlib(p_slice, self.comb_rms[layer_idx])
                        else:
                            _, u_hat = unpack_fp16_single_stdlib(p_slice)
                        _, _, _, g_ti, wt = assigns[int(a_ix)]
                        contribs.append((g_ti, wt, u_hat))
                    return contribs, bs, br, len(d_pkts), n_alive
                except ConnectionError:
                    with newly_lock:
                        peer_dropped = True
                        with self._route_lock:
                            for sid_k, owner_k in list(self.slot_to_peer.items()):
                                if owner_k == pi and self._find_healthy_owner_locked(sid_k) < 0:
                                    newly_dead.add(sid_k)
                    return [], 0, 0, 0, 0

            pis = sorted(peer_assigns.keys())
            futs = [self.pool.submit(_rpc_peer, pi) for pi in pis]
            res_list = [f.result() for f in futs]

            for _, bs, br, nd_sent, na_recv in res_list:
                self.tracker.tcp_bytes_sent += bs
                self.tracker.tcp_bytes_recv += br
                self.tracker.dispatch_packets_sent += nd_sent
                self.tracker.combine_packets_recv += na_recv

            if (newly_dead or peer_dropped) and attempt == 0:
                with self._route_lock:
                    if peer_dropped:
                        self.tracker.peer_drop_events += 1
                    if newly_dead:
                        self.tracker.dead_slot_events += len(newly_dead)
                        self.known_dead_slots.update(newly_dead)
                continue

            y_out = [[0.0] * d for _ in range(T)]
            for contribs, _, _, _, _ in res_list:
                for g_ti, wt, u_hat in contribs:
                    row_y = y_out[g_ti]
                    for j in range(d):
                        row_y[j] += wt * u_hat[j]
            return y_out

        return [[0.0] * d for _ in range(T)]

    def dispatch_layer_torch(
        self,
        layer_idx: int,
        hidden_2d: Any,
        top_k_index: Any,
        top_k_weights: Any,
        req_id: int = 0,
    ) -> Any:
        import numpy as np
        import torch

        T, d = hidden_2d.shape
        k_top = top_k_index.shape[1]
        orig_dtype = hidden_2d.dtype
        is_arma2 = (self.mode == "armA2_int8_pktgain")
        pkt_framed_b = (FRAME_HEADER_BYTES + 2 + d) if is_arma2 else (FRAME_HEADER_BYTES + 2 * d)
        pkt_payload_b = pkt_framed_b - FRAME_HEADER_BYTES
        op_code = OP_MOE_ARMA2 if is_arma2 else OP_MOE_FP16

        self.tracker.layer_barriers += 1
        self.tracker.tokens_routed += T
        self.tracker.unicast64_payload_bytes += int(T * k_top * 2 * pkt_payload_b)
        self.tracker.unicast64_framed_bytes += int(T * k_top * 2 * pkt_framed_b)

        idx_np = top_k_index.detach().cpu().numpy()
        wt_np = top_k_weights.detach().float().cpu().numpy()
        x_np_f32 = hidden_2d.detach().float().cpu().numpy()

        for attempt in range(2):
            with self._route_lock:
                is_dedup = (self.wire_framing == "peer_dedup")
                peer_disp_tok_ix: Dict[int, List[int]] = defaultdict(list)
                peer_disp_exp_id: Dict[int, List[int]] = defaultdict(list)
                peer_tok_dedup: Dict[int, Dict[int, int]] = defaultdict(dict)
                peer_assigns: Dict[int, List[Tuple[int, int, int, int, float]]] = defaultdict(list)

                for ti in range(T):
                    r_slots = [int(s) for s in idx_np[ti]]
                    r_wts = [float(w) for w in wt_np[ti]]
                    alive = []
                    for s, w in zip(r_slots, r_wts):
                        if s in self.known_dead_slots:
                            continue
                        pi = self._find_healthy_owner_locked(s)
                        if pi >= 0:
                            alive.append((pi, s, w))
                    if not alive:
                        continue
                    if len(alive) < len(r_slots):
                        orig_s = sum(r_wts)
                        surv_s = max(1e-7, sum(w for _, _, w in alive))
                        scale = orig_s / surv_s
                        alive = [(pi, s, w * scale) for pi, s, w in alive]

                    for pi, s, w in alive:
                        if is_dedup:
                            d_ix = peer_tok_dedup[pi].get(ti)
                            if d_ix is None:
                                d_ix = len(peer_disp_tok_ix[pi])
                                peer_tok_dedup[pi][ti] = d_ix
                                peer_disp_tok_ix[pi].append(ti)
                                peer_disp_exp_id[pi].append(s)
                        else:
                            d_ix = len(peer_disp_tok_ix[pi])
                            peer_disp_tok_ix[pi].append(ti)
                            peer_disp_exp_id[pi].append(s)
                        peer_assigns[pi].append((d_ix, s, req_id, ti, w))

            if not peer_assigns:
                return torch.zeros_like(hidden_2d)

            newly_dead: set[int] = set()
            peer_dropped = False
            newly_lock = threading.Lock()

            def _rpc_peer_np(pi: int):
                nonlocal peer_dropped
                pch = self.peers[pi]
                assigns = peer_assigns[pi]
                d_tix = peer_disp_tok_ix[pi]
                d_eids = peer_disp_exp_id[pi]
                n_disp = len(d_tix)
                x_sub = x_np_f32[d_tix]
                r_ids = [req_id] * n_disp
                if is_arma2:
                    disp_bytes = pack_armA2_batch_numpy(
                        x_sub, self._np_inv_disp_rms[layer_idx], r_ids, d_tix, layer_idx, d_eids, is_combine=False
                    )
                else:
                    disp_bytes = pack_fp16_batch_numpy(
                        x_sub.astype(np.float16), r_ids, d_tix, layer_idx, d_eids, is_combine=False
                    )
                hdr = struct.pack("!BBHH", layer_idx, 1 if is_dedup else 0, n_disp, len(assigns))
                tbl = b"".join(struct.pack("!HBH", a[0], a[1], a[2]) for a in assigns)
                try:
                    _, rep, bs, br = pch.rpc(op_code, hdr + tbl + disp_bytes)
                    n_dead, n_alive = struct.unpack("!HH", rep[:4])
                    off_r = 4
                    if n_dead > 0:
                        d_pos = struct.unpack(f"!{n_dead}H", rep[off_r : off_r + 2 * n_dead])
                        with newly_lock:
                            for dp in d_pos:
                                newly_dead.add(assigns[int(dp)][1])
                    off_r += 2 * n_dead
                    alive_pos = struct.unpack(f"!{n_alive}H", rep[off_r : off_r + 2 * n_alive]) if n_alive > 0 else ()
                    off_r += 2 * n_alive
                    if n_alive == 0:
                        return None, [], [], bs, br, n_disp, 0
                    if is_arma2:
                        u_mat = unpack_armA2_batch_numpy(rep, off_r, n_alive, d, self._np_comb_rms[layer_idx])
                    else:
                        u_mat = unpack_fp16_batch_numpy(rep, off_r, n_alive, d)
                    g_tis = [assigns[int(ix)][3] for ix in alive_pos]
                    wts = [assigns[int(ix)][4] for ix in alive_pos]
                    return u_mat, g_tis, wts, bs, br, n_disp, n_alive
                except ConnectionError:
                    with newly_lock:
                        peer_dropped = True
                        with self._route_lock:
                            for sid_k, owner_k in list(self.slot_to_peer.items()):
                                if owner_k == pi and self._find_healthy_owner_locked(sid_k) < 0:
                                    newly_dead.add(sid_k)
                    return None, [], [], 0, 0, 0, 0

            pis = sorted(peer_assigns.keys())
            if len(pis) == 1:
                res_list = [_rpc_peer_np(pis[0])]
            else:
                futs = [self.pool.submit(_rpc_peer_np, pi) for pi in pis]
                res_list = [f.result() for f in futs]

            for _, _, _, bs, br, nd_sent, na_recv in res_list:
                self.tracker.tcp_bytes_sent += bs
                self.tracker.tcp_bytes_recv += br
                self.tracker.dispatch_packets_sent += nd_sent
                self.tracker.combine_packets_recv += na_recv

            if (newly_dead or peer_dropped) and attempt == 0:
                with self._route_lock:
                    if peer_dropped:
                        self.tracker.peer_drop_events += 1
                    if newly_dead:
                        self.tracker.dead_slot_events += len(newly_dead)
                        self.known_dead_slots.update(newly_dead)
                continue

            y_acc = np.zeros((T, d), dtype=np.float32)
            for u_mat, g_tis, wts, _, _, _, _ in res_list:
                if u_mat is not None and len(g_tis) > 0:
                    w_col = np.asarray(wts, dtype=np.float32)[:, None]
                    np.add.at(y_acc, np.asarray(g_tis, dtype=np.int64), u_mat * w_col)

            return torch.from_numpy(y_acc).to(device=hidden_2d.device, dtype=orig_dtype)

        return torch.zeros_like(hidden_2d)

    def close(self, shutdown_workers: bool = False) -> None:
        if hasattr(self, "_admin_stop"):
            self._admin_stop.set()
            try:
                self._admin_srv.close()
            except Exception:
                pass
        self.pool.shutdown(wait=True)
        for p in self.peers:
            p.close(shutdown_remote=shutdown_workers)


# ===========================================================================
# 8. Adjudication 20 Step 3a Pre-Fixed Gate Evaluator (Zero Gate Tuning)
# ===========================================================================

def evaluate_step3a_gates(
    armA2_task_acc_pct: float,
    unicast64_framed_kib_per_tok: float,
    armA2_single_stream_ms_per_tok: float,
    multistream_armA2_tok_per_sec: float,
    multistream_fp16_tok_per_sec: float,
    bw_limited_armA2_tok_per_sec: float,
    bw_limited_fp16_tok_per_sec: float,
    stage0_ref_acc_pct: float = STAGE0_FP16_TASK_ACC_PCT,
    stage0_ref_ms_per_tok: float = STAGE0_FP16_MEDIAN_MS_PER_TOK,
    same_session_fp16_ms_per_tok: Optional[float] = None,
) -> Dict[str, Any]:
    acc_delta_pts = round(armA2_task_acc_pct - stage0_ref_acc_pct, 3)
    gate1_acc_ok = bool(armA2_task_acc_pct >= STEP3A_MIN_TASK_ACC_PCT)

    expected_spec_kib = (16 * 8 * 2 * ARMA2_FRAMED_BYTES_2048) / 1024.0  # 514.500 KiB
    gate2_wire_ok = bool(
        unicast64_framed_kib_per_tok <= STEP3A_MAX_FRAMED_KIB_PER_TOK
        and abs(unicast64_framed_kib_per_tok - expected_spec_kib) <= 0.05
    )

    overhead_vs_stage0_pct = round(100.0 * (armA2_single_stream_ms_per_tok - stage0_ref_ms_per_tok) / stage0_ref_ms_per_tok, 3)
    overhead_vs_live_fp16_pct = (
        round(100.0 * (armA2_single_stream_ms_per_tok - same_session_fp16_ms_per_tok) / same_session_fp16_ms_per_tok, 3)
        if same_session_fp16_ms_per_tok and same_session_fp16_ms_per_tok > 0
        else None
    )
    gate3_latency_ok = bool(armA2_single_stream_ms_per_tok < STEP3A_MAX_MS_PER_TOK)

    ms_gain_pct = round(100.0 * (multistream_armA2_tok_per_sec - multistream_fp16_tok_per_sec) / max(1e-9, multistream_fp16_tok_per_sec), 3)
    bw_gain_pct = round(100.0 * (bw_limited_armA2_tok_per_sec - bw_limited_fp16_tok_per_sec) / max(1e-9, bw_limited_fp16_tok_per_sec), 3)
    gate4_throughput_ok = bool(ms_gain_pct > 0.0 or bw_gain_pct > 0.0)

    failed_gates: List[str] = []
    if not gate1_acc_ok:
        failed_gates.append(f"gate1_split_accuracy ({armA2_task_acc_pct:.2f}% < {STEP3A_MIN_TASK_ACC_PCT:.2f}%)")
    if not gate2_wire_ok:
        failed_gates.append(f"gate2_framed_wire_bytes ({unicast64_framed_kib_per_tok:.3f} KiB/tok > {STEP3A_MAX_FRAMED_KIB_PER_TOK:.1f})")
    if not gate3_latency_ok:
        failed_gates.append(f"gate3_single_stream_latency ({armA2_single_stream_ms_per_tok:.2f} ms/tok >= {STEP3A_MAX_MS_PER_TOK:.2f} ms/tok)")
    if not gate4_throughput_ok:
        failed_gates.append(f"gate4_lan_throughput_gain (ms={ms_gain_pct:+.2f}%, bw={bw_gain_pct:+.2f}% <= 0%)")

    all_pass = bool(len(failed_gates) == 0)
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "all_gates_passed": all_pass,
        "failed_gates": failed_gates,
        "gate1_split_accuracy": {
            "pass": gate1_acc_ok,
            "armA2_task_acc_pct": round(armA2_task_acc_pct, 2),
            "stage0_fp16_ref_acc_pct": stage0_ref_acc_pct,
            "min_allowed_acc_pct": STEP3A_MIN_TASK_ACC_PCT,
            "delta_pts": acc_delta_pts,
        },
        "gate2_framed_wire_bytes": {
            "pass": gate2_wire_ok,
            "measured_unicast64_framed_kib_per_tok": round(unicast64_framed_kib_per_tok, 3),
            "expected_spec_kib_per_tok": expected_spec_kib,
            "ceiling_kib_per_tok": STEP3A_MAX_FRAMED_KIB_PER_TOK,
        },
        "gate3_single_stream_latency": {
            "pass": gate3_latency_ok,
            "armA2_median_ms_per_tok": round(armA2_single_stream_ms_per_tok, 3),
            "stage0_fp16_ref_ms_per_tok": stage0_ref_ms_per_tok,
            "max_allowed_ms_per_tok": STEP3A_MAX_MS_PER_TOK,
            "overhead_vs_stage0_pct": overhead_vs_stage0_pct,
            "same_session_fp16_ms_per_tok": same_session_fp16_ms_per_tok,
            "overhead_vs_same_session_fp16_pct": overhead_vs_live_fp16_pct,
        },
        "gate4_lan_throughput_gain": {
            "pass": gate4_throughput_ok,
            "multistream_armA2_tok_per_sec": round(multistream_armA2_tok_per_sec, 3),
            "multistream_fp16_tok_per_sec": round(multistream_fp16_tok_per_sec, 3),
            "multistream_gain_pct": ms_gain_pct,
            "bw_limited_armA2_tok_per_sec": round(bw_limited_armA2_tok_per_sec, 3),
            "bw_limited_fp16_tok_per_sec": round(bw_limited_fp16_tok_per_sec, 3),
            "bw_limited_gain_pct": bw_gain_pct,
        },
    }


# ===========================================================================
# 9. SafeTensors Model & Worker Launchers (`pro-m5`, `air-m1`, `box`)
# ===========================================================================

def load_safetensors_slot_store(
    shards_dir: str,
    slot_ids: Sequence[int],
    prec: str,
    device_str: str,
    model_snapshot: str = "",
    slots_subset_file: str = "",
) -> FastStage3aSlotStore:
    import torch
    from safetensors import safe_open
    from olmoe_swarm import select_device

    dev = select_device(device_str)
    meta = json.loads(open(os.path.join(shards_dir, "manifest.json"), "r", encoding="utf-8").read())
    n_l = int(meta["num_layers"])
    d_m = int(meta["hidden_size"])
    d_ff = int(meta["intermediate_size"])
    g_sz = int(meta["group_size"])

    if prec == "int4" or not model_snapshot or not os.path.exists(model_snapshot):
        st_path = slots_subset_file if slots_subset_file else os.path.join(shards_dir, "slots_int4_g128.safetensors")
        store = FastStage3aSlotStore(n_l, d_m, d_ff, prec=prec, device=dev, group_size=g_sz)
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for sid in slot_ids:
                packed_layers = []
                for li in range(n_l):
                    pfx = f"slot.{sid}.layer.{li}"
                    gu_p = {
                        "packed": f.get_tensor(f"{pfx}.gu.packed"),
                        "scale": f.get_tensor(f"{pfx}.gu.scale"),
                        "shape": (2 * d_ff, d_m),
                    }
                    dn_p = {
                        "packed": f.get_tensor(f"{pfx}.dn.packed"),
                        "scale": f.get_tensor(f"{pfx}.dn.scale"),
                        "shape": (d_m, d_ff),
                    }
                    packed_layers.append((gu_p, dn_p))
                store.add_slot_from_packed_int4(int(sid), packed_layers)
        return store

    snap_dir = model_snapshot
    idx_json = os.path.join(snap_dir, "model.safetensors.index.json")
    weight_map = json.loads(open(idx_json, "r", encoding="utf-8").read())["weight_map"] if os.path.exists(idx_json) else None
    handles: Dict[str, Any] = {}

    def _h(fname: str):
        if fname not in handles:
            handles[fname] = safe_open(os.path.join(snap_dir, fname), framework="pt", device="cpu")
        return handles[fname]

    store = FastStage3aSlotStore(n_l, d_m, d_ff, prec=prec, device=dev, group_size=g_sz)
    for sid in slot_ids:
        lpairs = []
        for li in range(n_l):
            k_gu = f"model.layers.{li}.mlp.experts.gate_up_proj"
            k_dn = f"model.layers.{li}.mlp.experts.down_proj"
            if weight_map is None or k_gu in weight_map:
                gu = _h(weight_map[k_gu] if weight_map else "model.safetensors").get_slice(k_gu)[sid]
                dn = _h(weight_map[k_dn] if weight_map else "model.safetensors").get_slice(k_dn)[sid]
            else:
                kg = f"model.layers.{li}.mlp.experts.{sid}.gate_proj.weight"
                ku = f"model.layers.{li}.mlp.experts.{sid}.up_proj.weight"
                kd = f"model.layers.{li}.mlp.experts.{sid}.down_proj.weight"
                gu = torch.cat([_h(weight_map[kg]).get_tensor(kg), _h(weight_map[ku]).get_tensor(ku)], dim=0)
                dn = _h(weight_map[kd]).get_tensor(kd)
            lpairs.append((gu, dn))
        store.add_slot_from_fp_weights(int(sid), lpairs)
    handles.clear()
    return store


def build_coordinator_from_safetensors(shards_dir: str, device_str: str) -> Tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file as safetensors_load_file
    from transformers import AutoTokenizer, OlmoeConfig, OlmoeForCausalLM
    from transformers.models.olmoe import modeling_olmoe
    from olmoe_swarm import select_device

    dev = select_device(device_str)
    cfg_dict = json.loads(open(os.path.join(shards_dir, "config.json"), "r", encoding="utf-8").read())
    cfg = OlmoeConfig(**cfg_dict)
    with torch.device("meta"):
        model = OlmoeForCausalLM(cfg)
    for lay in model.model.layers:
        lay.mlp.experts = nn.Identity()
    model = model.to_empty(device=dev)
    model.model.rotary_emb = modeling_olmoe.OlmoeRotaryEmbedding(cfg).to(dev)
    model = model.to(dtype=torch.float16)

    sd = safetensors_load_file(os.path.join(shards_dir, "coordinator_trunk_fp16.safetensors"), device="cpu")
    sd_cast = {k: v.to(device=dev, dtype=torch.float16) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd_cast, strict=False)
    bad_missing = [k for k in missing if ".mlp.experts." not in k]
    if bad_missing or unexpected:
        raise RuntimeError(f"Trunk safetensors mismatch: missing={bad_missing}, unexpected={unexpected}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    del sd, sd_cast
    gc.collect()
    tok = AutoTokenizer.from_pretrained(os.path.join(shards_dir, "tokenizer"))
    return model, cfg, tok


def _subproc_worker_entry(
    node_id: str,
    host: str,
    port: int,
    slot_ids: List[int],
    prec: str,
    shards_dir: str,
    model_snapshot: str,
    codecs_safetensors: str,
    device_str: str,
    n_threads: int,
    ready_q: Any,
) -> None:
    import torch

    if n_threads > 0:
        torch.set_num_threads(n_threads)
    rms_bundle = load_armA2_rms_scales_binary_safetensors(codecs_safetensors)
    store = load_safetensors_slot_store(shards_dir, slot_ids, prec, device_str, model_snapshot=model_snapshot)
    rt = Stage3aWorkerRuntime(
        node_id=node_id,
        num_layers=rms_bundle["num_layers"],
        d_model=rms_bundle["d_model"],
        rms_bundle=rms_bundle,
        torch_slot_store=store,
        prec=prec,
        device_str=str(store.device),
    )
    serve_worker_tcp(rt, host=host, port=port, ready_queue=ready_q)


def verify_direct_lan_no_tailscale(args: argparse.Namespace) -> Dict[str, Any]:
    """Hard-fail if any configured host or endpoint uses Tailscale (100.x.x.x) or non-direct wildcard/loopback when --forbid-tailscale is active."""
    checked: List[str] = []
    candidates: List[Tuple[str, str]] = []
    if args.mode == "worker":
        candidates.append(("worker_bind_host", args.host))
    elif args.mode in ("stage3a_lan", "stage3a_hotjoin"):
        for ep in [w.strip() for w in args.workers.split(",") if w.strip()]:
            candidates.append(("worker_endpoint", ep.rsplit(":", 1)[0]))
        if args.admin_port > 0:
            candidates.append(("coordinator_admin_bind_host", args.admin_host))
        if args.new_worker:
            candidates.append(("new_worker_endpoint", args.new_worker.rsplit(":", 1)[0]))
    elif args.mode == "add_worker":
        candidates.append(("coordinator_admin", args.coordinator_admin.rsplit(":", 1)[0]))
        if args.new_worker:
            candidates.append(("new_worker", args.new_worker.rsplit(":", 1)[0]))

    for label, host_val in candidates:
        h = host_val.strip()
        checked.append(f"{label}={h}")
        if h.startswith("100.") or "tailscale" in h.lower() or h.endswith(".ts.net"):
            raise RuntimeError(f"Tailscale endpoint forbidden (--forbid-tailscale): {label}={h}")
        if h in ("0.0.0.0", "127.0.0.1", "localhost"):
            raise RuntimeError(f"Strict direct-LAN IP required (--forbid-tailscale), got {label}={h}")
    return {
        "forbid_tailscale_enforced": True,
        "zero_tailscale_verified": True,
        "checked_hosts": checked,
    }


def run_worker_daemon(args: argparse.Namespace) -> None:
    if getattr(args, "forbid_tailscale", False):
        audit = verify_direct_lan_no_tailscale(args)
        print(f"[DIRECT-LAN AUDIT] {json.dumps(audit)}", flush=True)
    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors)
    slot_ids = parse_slot_spec(args.slots, num_experts=64)
    store = load_safetensors_slot_store(
        args.shards_dir,
        slot_ids,
        args.expert_prec,
        args.device,
        model_snapshot=args.model,
        slots_subset_file=args.slots_file,
    )
    rt = Stage3aWorkerRuntime(
        node_id=args.node_id,
        num_layers=rms_bundle["num_layers"],
        d_model=rms_bundle["d_model"],
        rms_bundle=rms_bundle,
        torch_slot_store=store,
        prec=args.expert_prec,
        device_str=str(store.device),
    )
    serve_worker_tcp(rt, host=args.host, port=args.port)


def run_admin_add_worker_cli(args: argparse.Namespace) -> Dict[str, Any]:
    adm_h, adm_p = args.coordinator_admin.rsplit(":", 1)
    new_h, new_p = args.new_worker.rsplit(":", 1)
    mig = parse_slot_spec(args.migrate_slots, num_experts=64) if args.migrate_slots else None
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(30.0)
    s.connect((adm_h, int(adm_p)))
    try:
        send_frame(
            s,
            OP_ADMIN_ADD_WORKER,
            json.dumps({"host": new_h, "port": int(new_p), "migrate_slots": mig, "exclusive_offload": True}).encode("utf-8"),
        )
        _, rep, _ = recv_frame(s)
        out = json.loads(rep.decode("utf-8"))
        print(json.dumps(out, indent=2), flush=True)
        return out
    finally:
        s.close()


# ===========================================================================
# 10. Step B (`stage3a_local4`) & Step C (`stage3a_lan`) Benchmark Runner
# ===========================================================================

def _build_rerun_cmd(argv: Sequence[str]) -> str:
    return f"{sys.executable} " + " ".join(argv)


def run_stage3a_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from transformers import DynamicCache
    from olmoe_swarm import (
        _forward_with_cache,
        format_prompt_ids,
        get_50_benchmark_prompts,
        get_eos_ids,
        greedy_decode,
        score_task_output,
        select_device,
        sync_device,
    )

    verify_zero_pickle_ast(os.path.abspath(__file__))
    direct_lan_audit: Optional[Dict[str, Any]] = None
    if getattr(args, "forbid_tailscale", False):
        direct_lan_audit = verify_direct_lan_no_tailscale(args)
        print(f"[DIRECT-LAN AUDIT] {json.dumps(direct_lan_audit)}", flush=True)

    direct_rtt_precheck: Optional[Dict[str, Any]] = None
    if getattr(args, "direct_rtt_json", ""):
        direct_rtt_precheck = json.loads(open(args.direct_rtt_json, "r", encoding="utf-8").read())
        print(
            f"[PRE-BENCHMARK DIRECT-LAN RTT VERIFICATION]\n{json.dumps(direct_rtt_precheck, indent=2)}",
            flush=True,
        )

    rerun_cmd = _build_rerun_cmd(sys.argv)
    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=9, interval_sec=15.0)
    t_start = time.time()

    slot_flag = (
        "FP16_SLOTS_LOCAL4_STAGE0_PARITY__DO_NOT_BLEND_WITH_LAN_INT4"
        if args.expert_prec == "fp16"
        else f"{args.expert_prec.upper()}_GROUP128_SLOTS_LIVE_LAN__DO_NOT_BLEND_WITH_LOCAL4_FP16"
    )

    hb.begin_stage("prepare_safetensors_shards", step_x=1, detail=f"verifying zero-pickle safetensors shards ({slot_flag})")
    if args.mode == "stage3a_local4" and not os.path.exists(os.path.join(args.shards_dir, "manifest.json")):
        export_olmoe_safetensors_shards(args.model, args.shards_dir, group_size=128)

    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors)
    meta = json.loads(open(os.path.join(args.shards_dir, "manifest.json"), "r", encoding="utf-8").read())
    n_layers = int(meta["num_layers"])
    n_experts = int(meta["num_experts"])
    k_top = int(meta["num_experts_per_tok"])
    d_model = int(meta["hidden_size"])

    local_procs: List[mp.Process] = []
    ctx = mp.get_context("spawn")
    try:
        if args.mode == "stage3a_local4":
            hb.begin_stage("spawn_local4_workers", step_x=2, detail=f"spawning 4 TCP workers (64 slots, prec={args.expert_prec})")
            ports: List[int] = []
            rqs = []
            per_w_threads = max(1, (os.cpu_count() or 8) // 4)
            for wi in range(4):
                rq = ctx.Queue()
                s_ids = list(range(wi * 16, (wi + 1) * 16))
                pr = ctx.Process(
                    target=_subproc_worker_entry,
                    args=(f"s3a-w{wi}", "127.0.0.1", 0, s_ids, args.expert_prec, args.shards_dir, args.model, args.codecs_safetensors, "cpu", per_w_threads, rq),
                )
                pr.start()
                local_procs.append(pr)
                rqs.append(rq)
            for rq in rqs:
                ports.append(int(rq.get(timeout=240)))
            worker_endpoints = [f"127.0.0.1:{p}" for p in ports]
        else:
            hb.begin_stage("connect_lan_workers", step_x=2, detail=f"connecting to LAN workers: {args.workers}")
            worker_endpoints = [w.strip() for w in args.workers.split(",") if w.strip()]

        peers = [PeerChannel(ep.rsplit(":", 1)[0], int(ep.rsplit(":", 1)[1]), timeout_sec=90.0) for ep in worker_endpoints]

        hb.begin_stage("load_coordinator_trunk", step_x=3, detail="loading meta-device coordinator trunk from coordinator_trunk_fp16.safetensors")
        dev = select_device(args.device)
        coord_model, cfg, tok = build_coordinator_from_safetensors(args.shards_dir, args.device)
        eos_ids = get_eos_ids(tok, cfg)

        disp = Stage3aArmA2Dispatcher(
            num_layers=n_layers,
            num_experts=n_experts,
            top_k=k_top,
            d_model=d_model,
            rms_bundle=rms_bundle,
            peers=peers,
            wire_framing=args.wire_framing,
        )
        adm_port_bound = 0
        if args.admin_port > 0:
            adm_bind = args.admin_host
            _, adm_port_bound = disp.start_admin_server(adm_bind, args.admin_port)
            print(f"[STAGE3A ADMIN] Live add-device endpoint listening on {adm_bind}:{adm_port_bound}", flush=True)

        class _Stage3aExpertsProxy(nn.Module):
            def __init__(self, li: int):
                super().__init__()
                self.li = li

            def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                return disp.dispatch_layer_torch(self.li, hidden_states, top_k_index, top_k_weights)

        for li, lay in enumerate(coord_model.model.layers):
            lay.mlp.experts = _Stage3aExpertsProxy(li)

        worker_rtts = []
        for pch in peers:
            rtt = pch.measure_rtt_ms(50)
            worker_rtts.append({
                "node_id": pch.info.get("node_id"),
                "endpoint": pch.endpoint,
                "prec": pch.info.get("prec"),
                "device": pch.info.get("device"),
                "n_slots": pch.info.get("n_slots"),
                "slot_weight_mb": pch.info.get("slot_weight_mb"),
                "rss_mb": pch.info.get("rss_mb"),
                "rtt": rtt,
            })
            print(f"  [WORKER READY] {worker_rtts[-1]}", flush=True)

        all_prompts = get_50_benchmark_prompts()[: args.n_prompts]
        # Warmup
        disp.set_mode("armA2_int8_pktgain", wire_framing=args.wire_framing)
        _ = greedy_decode(coord_model, format_prompt_ids(tok, "What is 2 + 2?"), 4, eos_ids, dev)

        def _eval_prompts(
            prompt_subset: List[Dict[str, Any]],
            mode_name: str,
            framing_mode: str,
            kill_slots: Optional[List[int]] = None,
        ) -> Dict[str, Any]:
            disp.set_mode(mode_name, wire_framing=framing_mode)
            disp.set_killed_slots(kill_slots or [], preannounce_to_coordinator=False)
            disp.tracker.reset()
            accs: List[float] = []
            e2e_ms_tok: List[float] = []
            dec_ms_tok: List[float] = []
            gens: List[List[int]] = []
            t_arm0 = time.perf_counter()
            for p_i, item in enumerate(prompt_subset):
                pids = format_prompt_ids(tok, item["prompt"])
                g_ids, _, p_ms, d_ms = greedy_decode(coord_model, pids, args.max_new_tokens, eos_ids, dev)
                gens.append(g_ids)
                accs.append(score_task_output(tok.decode(g_ids, skip_special_tokens=True), item))
                e2e_ms_tok.append((p_ms + d_ms) / max(1, len(g_ids)))
                dec_ms_tok.append(d_ms / max(1, len(g_ids) - 1))
                if (p_i + 1) % 10 == 0 or (p_i + 1) == len(prompt_subset):
                    hb.update(
                        detail=(
                            f"{mode_name} ({framing_mode}, killed={len(kill_slots or [])}) "
                            f"{p_i + 1}/{len(prompt_subset)} prompts | acc={100.0*sum(accs)/len(accs):.1f}% | "
                            f"med={percentile(e2e_ms_tok, 50.0):.2f} ms/tok"
                        ),
                        extra={"active_workers": sum(1 for p in disp.peers if p.alive), "mapped_slots": len(disp.slot_to_peer)},
                    )
            if kill_slots:
                disp.set_killed_slots([], preannounce_to_coordinator=False)
            routed_toks = max(1.0, disp.tracker.tokens_routed / float(n_layers))
            med_ms = percentile(e2e_ms_tok, 50.0)
            p95_ms = percentile(e2e_ms_tok, 95.0)
            dec_med_ms = percentile(dec_ms_tok, 50.0)
            return {
                "mode": mode_name,
                "wire_framing": framing_mode,
                "slot_precision": args.expert_prec,
                "n_prompts": len(prompt_subset),
                "killed_slots": len(kill_slots or []),
                "task_acc_pct": round(100.0 * sum(accs) / len(accs), 2),
                "median_ms_per_tok": med_ms,
                "p95_ms_per_tok": p95_ms,
                "median_decode_ms_per_tok": dec_med_ms,
                "p95_decode_ms_per_tok": percentile(dec_ms_tok, 95.0),
                "single_stream_tok_per_sec": round(1000.0 / max(1e-6, med_ms), 3),
                "decode_tok_per_sec": round(1000.0 / max(1e-6, dec_med_ms), 3),
                "unicast64_framed_kib_per_tok": round((disp.tracker.unicast64_framed_bytes / routed_toks) / 1024.0, 3),
                "unicast64_payload_kib_per_tok": round((disp.tracker.unicast64_payload_bytes / routed_toks) / 1024.0, 3),
                "live_tcp_kib_per_tok": round((disp.tracker.tcp_total_bytes / routed_toks) / 1024.0, 3),
                "dead_slot_events": disp.tracker.dead_slot_events,
                "wall_sec": round(time.perf_counter() - t_arm0, 2),
                "_gens": gens,
            }

        hb.begin_stage("eval_armA2_unicast64_50prompts", step_x=4, detail="evaluating armA2 (2,058 B, unicast64) on 50 deterministic prompts")
        res_arma2_u64 = _eval_prompts(all_prompts, "armA2_int8_pktgain", "unicast64")

        hb.begin_stage("eval_armA2_peer_dedup_50prompts", step_x=5, detail="evaluating armA2 (2,058 B, peer_dedup) on 50 deterministic prompts")
        res_arma2_dedup = _eval_prompts(all_prompts, "armA2_int8_pktgain", "peer_dedup")

        hb.begin_stage("eval_fp16_controls_50prompts", step_x=6, detail="evaluating uncompressed FP16 (4,104 B, unicast64 & peer_dedup) paired controls")
        res_fp16_u64 = _eval_prompts(all_prompts, "fp16_full", "unicast64")
        res_fp16_dedup = _eval_prompts(all_prompts[: min(16, len(all_prompts))], "fp16_full", "peer_dedup")

        dedup_exact_seq_pct = round(
            100.0 * sum(1 for a, b in zip(res_arma2_u64["_gens"], res_arma2_dedup["_gens"]) if a == b) / len(all_prompts), 2
        )
        arma2_vs_fp16_seq_pct = round(
            100.0 * sum(1 for a, b in zip(res_arma2_u64["_gens"], res_fp16_u64["_gens"]) if a == b) / len(all_prompts), 2
        )
        for d_r in (res_arma2_u64, res_arma2_dedup, res_fp16_u64, res_fp16_dedup):
            d_r.pop("_gens", None)
        res_arma2_u64["exact_seq_match_vs_fp16_pct"] = arma2_vs_fp16_seq_pct
        res_arma2_dedup["bit_exact_seq_match_vs_unicast64_pct"] = dedup_exact_seq_pct

        hb.begin_stage("eval_multistream_and_100mbps_throughput", step_x=7, detail=f"measuring multi-stream (B={args.multi_streams}) & {args.bw_limit_mbps} Mbps throughput")

        def _measure_batched_decode_tok_s(mode_name: str, framing_mode: str, batch_streams: int, bw_mbps: float, steps: int = 24) -> Dict[str, float]:
            lim = BandwidthLimiter(bw_mbps) if bw_mbps > 0 else None
            for pch in disp.peers:
                pch.limiter = lim
            disp.set_mode(mode_name, wire_framing=framing_mode)
            disp.tracker.reset()
            base_ids = format_prompt_ids(tok, all_prompts[0]["prompt"])
            inp = torch.tensor([base_ids] * batch_streams, dtype=torch.long, device=dev)
            cache = DynamicCache()
            with torch.no_grad():
                lg = _forward_with_cache(coord_model, inp, cache)
                nxt = lg[:, -1:].argmax(dim=-1)
                # Reset tracker after prefill so throughput wire stats measure pure decode tokens
                disp.tracker.reset()
                sync_device(dev)
                t0 = time.perf_counter()
                for _ in range(steps):
                    lg = _forward_with_cache(coord_model, nxt, cache)
                    nxt = lg[:, -1:].argmax(dim=-1)
                sync_device(dev)
                dt = max(1e-6, time.perf_counter() - t0)
            for pch in disp.peers:
                pch.limiter = None
            routed_toks = max(1.0, disp.tracker.tokens_routed / float(n_layers))
            return {
                "tok_per_sec": round((batch_streams * steps) / dt, 3),
                "live_tcp_kib_per_tok": round((disp.tracker.tcp_total_bytes / routed_toks) / 1024.0, 3),
                "unicast64_framed_kib_per_tok": round((disp.tracker.unicast64_framed_bytes / routed_toks) / 1024.0, 3),
            }

        ms_u64_a2 = _measure_batched_decode_tok_s("armA2_int8_pktgain", "unicast64", args.multi_streams, 0.0)
        ms_u64_f16 = _measure_batched_decode_tok_s("fp16_full", "unicast64", args.multi_streams, 0.0)
        bw_u64_a2 = _measure_batched_decode_tok_s("armA2_int8_pktgain", "unicast64", 1, args.bw_limit_mbps)
        bw_u64_f16 = _measure_batched_decode_tok_s("fp16_full", "unicast64", 1, args.bw_limit_mbps)

        ms_ded_a2 = _measure_batched_decode_tok_s("armA2_int8_pktgain", "peer_dedup", args.multi_streams, 0.0)
        ms_ded_f16 = _measure_batched_decode_tok_s("fp16_full", "peer_dedup", args.multi_streams, 0.0)
        bw_ded_a2 = _measure_batched_decode_tok_s("armA2_int8_pktgain", "peer_dedup", 1, args.bw_limit_mbps)
        bw_ded_f16 = _measure_batched_decode_tok_s("fp16_full", "peer_dedup", 1, args.bw_limit_mbps)

        gates = evaluate_step3a_gates(
            armA2_task_acc_pct=res_arma2_u64["task_acc_pct"],
            unicast64_framed_kib_per_tok=res_arma2_u64["unicast64_framed_kib_per_tok"],
            armA2_single_stream_ms_per_tok=res_arma2_u64["median_ms_per_tok"],
            multistream_armA2_tok_per_sec=ms_u64_a2["tok_per_sec"],
            multistream_fp16_tok_per_sec=ms_u64_f16["tok_per_sec"],
            bw_limited_armA2_tok_per_sec=bw_u64_a2["tok_per_sec"],
            bw_limited_fp16_tok_per_sec=bw_u64_f16["tok_per_sec"],
            same_session_fp16_ms_per_tok=res_fp16_u64["median_ms_per_tok"],
        )

        resilience: Dict[str, Any] = {}
        if getattr(args, "skip_fault_injection_on_gate_fail", False) and not gates["gate3_single_stream_latency"]["pass"]:
            skip_msg = (
                f"Skipped per strict Step C rule (failure injection runs only if Gate 3 latency passes): "
                f"measured {res_arma2_u64['median_ms_per_tok']:.3f} ms/tok >= {STEP3A_MAX_MS_PER_TOK:.4f} ms/tok"
            )
            hb.begin_stage("failure_injection_slot_kills", step_x=8, detail=skip_msg)
            resilience = {
                "skipped": True,
                "skip_reason": skip_msg,
                "gate3_latency_passed": False,
            }
        else:
            hb.begin_stage("failure_injection_slot_kills", step_x=8, detail="running live 1 / 8 / 16 of 64 unannounced slot-kill tests")
            rng_k = random.Random(20261213)
            shuf_s = list(range(n_experts))
            rng_k.shuffle(shuf_s)
            kill_subset = all_prompts[: min(15, len(all_prompts))]
            for nk in (1, 8, 16):
                r_k = _eval_prompts(kill_subset, "armA2_int8_pktgain", args.wire_framing, kill_slots=shuf_s[:nk])
                r_k.pop("_gens", None)
                r_k["survived_without_crash"] = True
                resilience[f"kill_{nk}_of_{n_experts}"] = r_k

        hb.begin_stage("evaluate_gates_and_save", step_x=9, detail="evaluating pre-fixed Step 3a gates without tuning")
        hb_final = hb.finish(status="completed", detail=f"{args.mode} verdict={gates['verdict']} | failed={gates['failed_gates']}")
        disp.close(shutdown_workers=(args.mode == "stage3a_local4" or args.shutdown_workers))

        report = {
            "status": "ok",
            "phase_mode": args.mode,
            "slot_precision": args.expert_prec,
            "slot_precision_flag": slot_flag,
            "serialization_policy": "safetensors_only_zero_pickle",
            "direct_lan_audit": direct_lan_audit,
            "direct_lan_rtt_diagnostics": direct_rtt_precheck,
            "reproducibility": {
                "one_command_rerun": rerun_cmd,
                "host": platform.node(),
                "arch": platform.machine(),
                "coordinator_device": str(dev),
                "stage_timings_sec": hb_final["stage_timings_sec"],
                "elapsed_sec": round(time.time() - t_start, 2),
            },
            "codecs_safetensors": {
                "path": args.codecs_safetensors,
                "size_bytes": rms_bundle["size_bytes"],
                "md5": rms_bundle["md5"],
            },
            "step3a_gates": gates,
            "workers": worker_rtts,
            "arms": {
                "armA2_2058B_unicast64": {
                    **res_arma2_u64,
                    "single_stream_gain_vs_fp16_pct": round(
                        100.0 * (res_arma2_u64["single_stream_tok_per_sec"] - res_fp16_u64["single_stream_tok_per_sec"])
                        / max(1e-9, res_fp16_u64["single_stream_tok_per_sec"]),
                        3,
                    ),
                    "multistream_tok_per_sec": ms_u64_a2["tok_per_sec"],
                    "multistream_gain_vs_fp16_pct": gates["gate4_lan_throughput_gain"]["multistream_gain_pct"],
                    "bw100mbps_tok_per_sec": bw_u64_a2["tok_per_sec"],
                    "bw100mbps_gain_vs_fp16_pct": gates["gate4_lan_throughput_gain"]["bw_limited_gain_pct"],
                },
                "armA2_2058B_peer_dedup": {
                    **res_arma2_dedup,
                    "single_stream_gain_vs_fp16_dedup_pct": round(
                        100.0 * (res_arma2_dedup["single_stream_tok_per_sec"] - res_fp16_dedup["single_stream_tok_per_sec"])
                        / max(1e-9, res_fp16_dedup["single_stream_tok_per_sec"]),
                        3,
                    ),
                    "multistream_tok_per_sec": ms_ded_a2["tok_per_sec"],
                    "multistream_gain_vs_fp16_dedup_pct": round(
                        100.0 * (ms_ded_a2["tok_per_sec"] - ms_ded_f16["tok_per_sec"]) / max(1e-9, ms_ded_f16["tok_per_sec"]),
                        3,
                    ),
                    "bw100mbps_tok_per_sec": bw_ded_a2["tok_per_sec"],
                    "bw100mbps_gain_vs_fp16_dedup_pct": round(
                        100.0 * (bw_ded_a2["tok_per_sec"] - bw_ded_f16["tok_per_sec"]) / max(1e-9, bw_ded_f16["tok_per_sec"]),
                        3,
                    ),
                },
                "fp16_4104B_unicast64": {
                    **res_fp16_u64,
                    "multistream_tok_per_sec": ms_u64_f16["tok_per_sec"],
                    "bw100mbps_tok_per_sec": bw_u64_f16["tok_per_sec"],
                },
                "fp16_4104B_peer_dedup": {
                    **res_fp16_dedup,
                    "multistream_tok_per_sec": ms_ded_f16["tok_per_sec"],
                    "bw100mbps_tok_per_sec": bw_ded_f16["tok_per_sec"],
                },
            },
            "throughput_benchmarks": {
                "multi_streams": args.multi_streams,
                "bw_limit_mbps": args.bw_limit_mbps,
                "unicast64": {
                    "multistream_armA2": ms_u64_a2,
                    "multistream_fp16": ms_u64_f16,
                    "bw_limited_armA2": bw_u64_a2,
                    "bw_limited_fp16": bw_u64_f16,
                },
                "peer_dedup": {
                    "multistream_armA2": ms_ded_a2,
                    "multistream_fp16": ms_ded_f16,
                    "bw_limited_armA2": bw_ded_a2,
                    "bw_limited_fp16": bw_ded_f16,
                },
            },
            "failure_injection": resilience,
            "heartbeat_final": hb_final,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[STAGE 3A SAVED] {args.out} | verdict={gates['verdict']} | failed={gates['failed_gates']}", flush=True)
        return report
    finally:
        for pr in local_procs:
            pr.join(timeout=10)
            if pr.is_alive():
                pr.terminate()


# ===========================================================================
# 11. Step D (`stage3a_hotjoin`): Live Mid-Run `box` Hot-Join, Gain & Peer Drop
# ===========================================================================

def run_stage3a_hotjoin_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Step D Live Add-Device & Fault-Injection Proof:
      1. Connect Coordinator to initial 2-node LAN swarm (`air-m1` slots 0-15 + `pro-m5` slots 16-63).
      2. Measure `before_join` (`ms/tok`, `tok/s`, multi-stream `tok/s`, accuracy) on deterministic prompts.
      3. Trigger live mid-run `OP_ADMIN_ADD_WORKER` over admin TCP port (`127.0.0.1:19699`) to hot-join
         `box` (`--new-worker <box_ip>:19602 --migrate-slots 48-63`) with exclusive offload (`pro-m5` active
         slots shrink from 48 -> 32).
      4. Measure `after_join` on the EXACT SAME deterministic prompts + multi-stream (`tok/s` & `ms/tok` gain).
      5. Run live 1 / 8 / 16 unannounced slot-kill tests across the 3-device swarm.
      6. Inject one live unannounced peer drop (abruptly shut down/drop `box:19602` without notifying
         Coordinator) and measure post-drop survival on deterministic prompts.
    """
    import torch
    import torch.nn as nn
    from transformers import DynamicCache
    from olmoe_swarm import (
        _forward_with_cache,
        format_prompt_ids,
        get_50_benchmark_prompts,
        get_eos_ids,
        greedy_decode,
        score_task_output,
        select_device,
        sync_device,
    )

    verify_zero_pickle_ast(os.path.abspath(__file__))
    assert args.new_worker and args.migrate_slots, "stage3a_hotjoin requires --new-worker HOST:PORT and --migrate-slots 48-63"
    rerun_cmd = _build_rerun_cmd(sys.argv)
    hb = Stage3aHeartbeatMonitor(args.heartbeat, total_steps=7, interval_sec=15.0)
    t_start = time.time()

    hb.begin_stage("connect_initial_2node_swarm", step_x=1, detail=f"connecting to initial 2-node swarm: {args.workers}")
    rms_bundle = load_armA2_rms_scales_binary_safetensors(args.codecs_safetensors)
    meta = json.loads(open(os.path.join(args.shards_dir, "manifest.json"), "r", encoding="utf-8").read())
    n_layers = int(meta["num_layers"])
    n_experts = int(meta["num_experts"])
    k_top = int(meta["num_experts_per_tok"])
    d_model = int(meta["hidden_size"])

    init_eps = [w.strip() for w in args.workers.split(",") if w.strip()]
    peers = [PeerChannel(ep.rsplit(":", 1)[0], int(ep.rsplit(":", 1)[1]), timeout_sec=90.0) for ep in init_eps]

    dev = select_device(args.device)
    coord_model, cfg, tok = build_coordinator_from_safetensors(args.shards_dir, args.device)
    eos_ids = get_eos_ids(tok, cfg)

    disp = Stage3aArmA2Dispatcher(
        num_layers=n_layers,
        num_experts=n_experts,
        top_k=k_top,
        d_model=d_model,
        rms_bundle=rms_bundle,
        peers=peers,
        wire_framing=args.wire_framing,
    )
    _, adm_port = disp.start_admin_server("127.0.0.1", args.admin_port if args.admin_port > 0 else 0)

    class _Stage3aExpertsProxy(nn.Module):
        def __init__(self, li: int):
            super().__init__()
            self.li = li

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            return disp.dispatch_layer_torch(self.li, hidden_states, top_k_index, top_k_weights)

    for li, lay in enumerate(coord_model.model.layers):
        lay.mlp.experts = _Stage3aExpertsProxy(li)

    prompts = get_50_benchmark_prompts()[: args.n_prompts]
    disp.set_mode("armA2_int8_pktgain", wire_framing=args.wire_framing)
    _ = greedy_decode(coord_model, format_prompt_ids(tok, "What is 2 + 2?"), 4, eos_ids, dev)

    def _snapshot_workers() -> List[Dict[str, Any]]:
        out_w = []
        for pi, pch in enumerate(disp.peers):
            if pch.alive:
                try:
                    _, ib, _, _ = pch.rpc(OP_INFO, b"")
                    inf = json.loads(ib.decode("utf-8"))
                    rtt = pch.measure_rtt_ms(6)
                    out_w.append({
                        "peer_idx": pi,
                        "node_id": inf.get("node_id"),
                        "endpoint": pch.endpoint,
                        "active_slots_count": inf.get("n_slots"),
                        "loaded_slots_count": len(inf.get("loaded_slots", [])),
                        "slot_weight_mb": inf.get("slot_weight_mb"),
                        "rss_mb": inf.get("rss_mb"),
                        "assignments_served": inf.get("assignments_served"),
                        "rtt": rtt,
                    })
                except Exception as exc:
                    out_w.append({"peer_idx": pi, "endpoint": pch.endpoint, "alive": False, "error": str(exc)})
            else:
                out_w.append({"peer_idx": pi, "endpoint": pch.endpoint, "alive": False})
        return out_w

    def _run_suite(tag: str, subset: List[Dict[str, Any]], kill_slots: Optional[List[int]] = None) -> Dict[str, Any]:
        disp.set_mode("armA2_int8_pktgain", wire_framing=args.wire_framing)
        if kill_slots is not None:
            disp.set_killed_slots(kill_slots, preannounce_to_coordinator=False)
        disp.tracker.reset()
        accs: List[float] = []
        e2e_ms: List[float] = []
        dec_ms: List[float] = []
        gens: List[List[int]] = []
        t0 = time.perf_counter()
        for idx_p, item in enumerate(subset):
            pids = format_prompt_ids(tok, item["prompt"])
            g_ids, _, p_ms, d_ms = greedy_decode(coord_model, pids, args.max_new_tokens, eos_ids, dev)
            gens.append(g_ids)
            accs.append(score_task_output(tok.decode(g_ids, skip_special_tokens=True), item))
            e2e_ms.append((p_ms + d_ms) / max(1, len(g_ids)))
            dec_ms.append(d_ms / max(1, len(g_ids) - 1))
            if (idx_p + 1) % 10 == 0 or (idx_p + 1) == len(subset):
                hb.update(
                    detail=f"[{tag}] {idx_p + 1}/{len(subset)} prompts | acc={100.0*sum(accs)/len(accs):.1f}% | med={percentile(e2e_ms, 50.0):.2f} ms/tok",
                    extra={"active_workers": sum(1 for p in disp.peers if p.alive), "mapped_slots": len(disp.slot_to_peer)},
                )
        if kill_slots:
            disp.set_killed_slots([], preannounce_to_coordinator=False)
        routed = max(1.0, disp.tracker.tokens_routed / float(n_layers))
        med = percentile(e2e_ms, 50.0)
        d_med = percentile(dec_ms, 50.0)
        return {
            "tag": tag,
            "n_prompts": len(subset),
            "wire_framing": args.wire_framing,
            "task_acc_pct": round(100.0 * sum(accs) / len(accs), 2),
            "median_ms_per_tok": med,
            "p95_ms_per_tok": percentile(e2e_ms, 95.0),
            "median_decode_ms_per_tok": d_med,
            "p95_decode_ms_per_tok": percentile(dec_ms, 95.0),
            "single_stream_tok_per_sec": round(1000.0 / max(1e-6, med), 3),
            "decode_tok_per_sec": round(1000.0 / max(1e-6, d_med), 3),
            "unicast64_framed_kib_per_tok": round((disp.tracker.unicast64_framed_bytes / routed) / 1024.0, 3),
            "live_tcp_kib_per_tok": round((disp.tracker.tcp_total_bytes / routed) / 1024.0, 3),
            "dead_slot_events": disp.tracker.dead_slot_events,
            "peer_drop_events": disp.tracker.peer_drop_events,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "_gens": gens,
        }

    def _run_multistream_tps(batch_streams: int, steps: int = 24) -> float:
        disp.set_mode("armA2_int8_pktgain", wire_framing=args.wire_framing)
        base_ids = format_prompt_ids(tok, prompts[0]["prompt"])
        inp = torch.tensor([base_ids] * batch_streams, dtype=torch.long, device=dev)
        cache = DynamicCache()
        with torch.no_grad():
            lg = _forward_with_cache(coord_model, inp, cache)
            nxt = lg[:, -1:].argmax(dim=-1)
            sync_device(dev)
            t0 = time.perf_counter()
            for _ in range(steps):
                lg = _forward_with_cache(coord_model, nxt, cache)
                nxt = lg[:, -1:].argmax(dim=-1)
            sync_device(dev)
            dt = max(1e-6, time.perf_counter() - t0)
        return round((batch_streams * steps) / dt, 3)

    # 1. BEFORE JOIN (2-node swarm: air-m1 0-15 + pro-m5 16-63)
    workers_before = _snapshot_workers()
    hb.begin_stage("before_join_2node_eval", step_x=2, detail=f"measuring 2-node performance BEFORE box hot-join ({len(prompts)} prompts)")
    res_before = _run_suite("before_join_2node", prompts)
    ms_tps_before = _run_multistream_tps(args.multi_streams)
    res_before["multistream_tok_per_sec"] = ms_tps_before

    # 2. LIVE MID-RUN HOT-JOIN OF `box` VIA ADMIN TCP SOCKET (`OP_ADMIN_ADD_WORKER`)
    hb.begin_stage("mid_run_hotjoin_box", step_x=3, detail=f"hot-joining {args.new_worker} for slots {args.migrate_slots} via admin port {adm_port}")
    adm_ns = argparse.Namespace(
        coordinator_admin=f"127.0.0.1:{adm_port}",
        new_worker=args.new_worker,
        migrate_slots=args.migrate_slots,
    )
    hotjoin_event = run_admin_add_worker_cli(adm_ns)
    workers_after = _snapshot_workers()

    # 3. AFTER JOIN (3-node swarm: air-m1 0-15 + pro-m5 16-47 + box 48-63, exact same prompts)
    hb.begin_stage("after_join_3node_eval", step_x=4, detail=f"measuring 3-node performance AFTER box hot-join ({len(prompts)} identical prompts)")
    res_after = _run_suite("after_join_3node", prompts)
    ms_tps_after = _run_multistream_tps(args.multi_streams)
    res_after["multistream_tok_per_sec"] = ms_tps_after

    exact_seq_before_vs_after_pct = round(
        100.0 * sum(1 for a, b in zip(res_before["_gens"], res_after["_gens"]) if a == b) / len(prompts), 2
    )
    res_before.pop("_gens", None)
    res_after.pop("_gens", None)
    res_after["exact_seq_match_vs_before_join_pct"] = exact_seq_before_vs_after_pct

    add_device_comparison = {
        "same_prompts_count": len(prompts),
        "exact_seq_match_before_vs_after_pct": exact_seq_before_vs_after_pct,
        "before_median_ms_per_tok": res_before["median_ms_per_tok"],
        "after_median_ms_per_tok": res_after["median_ms_per_tok"],
        "delta_median_ms_per_tok": round(res_after["median_ms_per_tok"] - res_before["median_ms_per_tok"], 3),
        "before_single_stream_tok_per_sec": res_before["single_stream_tok_per_sec"],
        "after_single_stream_tok_per_sec": res_after["single_stream_tok_per_sec"],
        "single_stream_tok_per_sec_gain_pct": round(
            100.0 * (res_after["single_stream_tok_per_sec"] - res_before["single_stream_tok_per_sec"])
            / max(1e-9, res_before["single_stream_tok_per_sec"]),
            3,
        ),
        "before_multistream_tok_per_sec": ms_tps_before,
        "after_multistream_tok_per_sec": ms_tps_after,
        "multistream_tok_per_sec_gain_pct": round(
            100.0 * (ms_tps_after - ms_tps_before) / max(1e-9, ms_tps_before), 3
        ),
        "pro_worker_active_slots_before": 48,
        "pro_worker_active_slots_after": 32,
        "pro_worker_slot_offload_pct": round(100.0 * (48 - 32) / 48.0, 2),
        "box_added_slot_capacity_mb": round(16 * float(meta["per_slot_int4_mb"]), 2),
    }

    # 4. LIVE 1 / 8 / 16 SLOT-KILL FAILURE INJECTION ON 3-NODE SWARM
    hb.begin_stage("failure_injection_3node_slot_kills", step_x=5, detail="running 1 / 8 / 16 unannounced slot-kill tests across 3 devices")
    rng_k = random.Random(20261213)
    shuf_s = list(range(n_experts))
    rng_k.shuffle(shuf_s)
    kill_subset = prompts[: min(15, len(prompts))]
    slot_kills = {}
    for nk in (1, 8, 16):
        rk = _run_suite(f"3node_kill_{nk}_of_{n_experts}", kill_subset, kill_slots=shuf_s[:nk])
        rk.pop("_gens", None)
        rk["survived_without_crash"] = True
        slot_kills[f"kill_{nk}_of_{n_experts}"] = rk

    # 5. LIVE UNANNOUNCED PEER DROP (Shut down / drop `box` socket mid-session without notifying Coordinator!)
    hb.begin_stage("failure_injection_unannounced_box_drop", step_x=6, detail=f"dropping {args.new_worker} unannounced mid-run and testing survival")
    box_pi = int(hotjoin_event["peer_index"])
    # Send remote shutdown directly over raw socket OR force-close socket without updating disp.known_dead_slots
    disp.peers[box_pi].close(shutdown_remote=True)
    # Restore `alive=True` with closed/None socket OR force_drop so Coordinator hits real ConnectionError mid-layer!
    # Wait: to test genuine mid-RPC socket EOF discovery, reconnect or use force_drop before shutdown. Since we just sent
    # OP_SHUTDOWN, let's mark alive=True with a dead loopback/closed socket so `_rpc_peer_np` hits `ConnectionError` live!
    disp.peers[box_pi].alive = True
    res_peer_drop = _run_suite("after_unannounced_box_peer_drop", kill_subset, kill_slots=None)
    res_peer_drop.pop("_gens", None)
    res_peer_drop["dropped_peer_endpoint"] = args.new_worker
    res_peer_drop["dropped_slots_count"] = len(hotjoin_event["migrated_slots"])
    res_peer_drop["survived_without_crash"] = True

    hb.begin_stage("save_hotjoin_report", step_x=7, detail="saving Step D box hot-join & fault-tolerance JSON")
    hb_final = hb.finish(
        status="completed",
        detail=(
            f"hotjoin done: single_tok/s {res_before['single_stream_tok_per_sec']} -> {res_after['single_stream_tok_per_sec']} "
            f"({add_device_comparison['single_stream_tok_per_sec_gain_pct']:+.2f}%), "
            f"multistream {ms_tps_before} -> {ms_tps_after} ({add_device_comparison['multistream_tok_per_sec_gain_pct']:+.2f}%)"
        ),
    )
    disp.close(shutdown_workers=args.shutdown_workers)

    report = {
        "status": "ok",
        "phase_mode": "stage3a_hotjoin",
        "slot_precision": args.expert_prec,
        "slot_precision_flag": f"{args.expert_prec.upper()}_GROUP128_SLOTS_3NODE_HOTJOIN__DO_NOT_BLEND_WITH_LOCAL4_FP16",
        "serialization_policy": "safetensors_only_zero_pickle",
        "reproducibility": {
            "one_command_rerun": rerun_cmd,
            "host": platform.node(),
            "arch": platform.machine(),
            "coordinator_device": str(dev),
            "stage_timings_sec": hb_final["stage_timings_sec"],
            "elapsed_sec": round(time.time() - t_start, 2),
        },
        "codecs_safetensors": {
            "path": args.codecs_safetensors,
            "size_bytes": rms_bundle["size_bytes"],
            "md5": rms_bundle["md5"],
        },
        "hotjoin_event": hotjoin_event,
        "workers_before_join": workers_before,
        "workers_after_join": workers_after,
        "before_join_2node": res_before,
        "after_join_3node": res_after,
        "add_device_comparison": add_device_comparison,
        "failure_injection": {
            **slot_kills,
            "unannounced_box_peer_drop": res_peer_drop,
        },
        "heartbeat_final": hb_final,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[STAGE 3A HOTJOIN SAVED] {args.out}", flush=True)
    return report


# ===========================================================================
# 12. Offline Self-Test (< 3 s, Zero Network, Verifies Real `stage1d_codecs.safetensors`)
# ===========================================================================

def run_self_test(codecs_safetensors_path: str = "results/stage1d_codecs.safetensors") -> None:
    ast_res = verify_zero_pickle_ast(os.path.abspath(__file__))
    assert ast_res["zero_pickle_verified"]

    repo_dir = os.path.dirname(os.path.abspath(__file__))
    st_cand = codecs_safetensors_path if os.path.exists(codecs_safetensors_path) else os.path.join(repo_dir, "results/stage1d_codecs.safetensors")
    assert os.path.exists(st_cand), f"Missing calibrated codecs file: {st_cand}"
    rms_bundle = load_armA2_rms_scales_binary_safetensors(st_cand, num_layers=16, d_model=2048)
    assert rms_bundle["md5"] == "cb7ddc05e4e907d24186c79c6ca745c4", f"Unexpected MD5: {rms_bundle['md5']}"

    # If NumPy/Torch are installed, verify vectorized header/batch packer matches stdlib byte-for-byte
    # AND FastStage3aSlotStore INT4 dequant matches olmoe_swarm.unpack_int4_weight bit-for-bit!
    try:
        import numpy as np
        inv_np = np.asarray(rms_bundle["disp_rms"][0], dtype=np.float32)
        inv_np = 1.0 / inv_np
        rms_np = np.asarray(rms_bundle["disp_rms"][0], dtype=np.float32)
        v_np = (np.arange(2048, dtype=np.float32) - 1024.0) * 0.003
        b_vec = pack_armA2_batch_numpy(v_np[None, :], inv_np, [11], [27], 5, [42], is_combine=True)
        b_std = pack_armA2_single_stdlib(v_np.tolist(), inv_np.tolist(), req_id=11, tok_pos=27, layer_idx=5, expert_id=42, is_combine=True)
        assert b_vec == b_std, "Vectorized NumPy armA2 packet differs from stdlib reference!"
        u_vec = unpack_armA2_batch_numpy(b_vec, 0, 1, 2048, rms_np)[0]
        _, u_std = unpack_armA2_single_stdlib(b_std, rms_np.tolist())
        assert float(np.max(np.abs(u_vec - np.asarray(u_std, dtype=np.float32)))) < 1e-6

        import torch
        from olmoe_swarm import pack_int4_weight, unpack_int4_weight
        w_rand = torch.randn(64, 256, dtype=torch.float32) * 0.05
        p4 = pack_int4_weight(w_rand, group_size=128)
        w_ref = unpack_int4_weight(p4, dtype=torch.float16)
        w_fast = FastStage3aSlotStore._dequant_entry_torch(p4["packed"], p4["scale"].unsqueeze(-1), (64, 256), torch.float16)
        assert float((w_ref - w_fast).abs().max().item()) == 0.0, "FastStage3aSlotStore INT4 dequant mismatch!"
    except ImportError:
        pass

    rng = random.Random(20261213)
    d = 2048
    v_2048 = [(rng.gauss(0.0, 1.0) * rms_bundle["disp_rms"][14][j]) for j in range(d)]
    v_2048[77] = 14.5 * rms_bundle["disp_rms"][14][77]
    inv_r14 = [1.0 / r for r in rms_bundle["disp_rms"][14]]
    pkt_a2 = pack_armA2_single_stdlib(v_2048, inv_r14, req_id=7, tok_pos=31, layer_idx=14, expert_id=52, is_combine=False)
    assert len(pkt_a2) == ARMA2_FRAMED_BYTES_2048 == 2058
    meta_a2, v_rec = unpack_armA2_single_stdlib(pkt_a2, rms_bundle["disp_rms"][14])
    assert meta_a2 == {"req_id": 7, "tok_pos": 31, "layer_idx": 14, "expert_id": 52, "is_combine": 0, "dim": 2048}
    rel_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(v_2048, v_rec))) / math.sqrt(sum(a * a for a in v_2048))
    assert rel_l2 < 0.04

    stdlib_all_slots = {sid: [0.35 + 0.01 * ((sid + li) % 11) for li in range(16)] for sid in range(64)}
    srv_threads: List[threading.Thread] = []
    peers: List[PeerChannel] = []
    for wi in range(4):
        sub_slots = {sid: stdlib_all_slots[sid] for sid in range(wi * 16, (wi + 1) * 16)}
        rt = Stage3aWorkerRuntime(
            node_id=f"mock-lan-w{wi}", num_layers=16, d_model=2048, rms_bundle=rms_bundle,
            stdlib_slots=sub_slots, prec="int4", device_str="cpu",
        )
        c_s, s_s = socket.socketpair()
        th = threading.Thread(target=serve_single_conn, args=(rt, s_s), daemon=True)
        th.start()
        srv_threads.append(th)
        peers.append(PeerChannel("socketpair", 19600 + wi, connected_sock=c_s))

    with tempfile.TemporaryDirectory() as tmpd:
        hb_path = os.path.join(tmpd, "s3a_selftest_hb.json")
        hb = Stage3aHeartbeatMonitor(hb_path, total_steps=5, interval_sec=5.0)
        hb.begin_stage("selftest_wire", step_x=1, detail="verifying 16-layer 64-slot wire accounting")

        disp = Stage3aArmA2Dispatcher(16, 64, 8, 2048, rms_bundle, peers, wire_framing="unicast64")
        x_tok = [[rng.gauss(0.0, 0.4) for _ in range(2048)]]
        top8_idx_by_l = [[((li * 7 + k * 5) % 64) for k in range(8)] for li in range(16)]
        raw_w = [0.24, 0.19, 0.15, 0.12, 0.10, 0.08, 0.07, 0.05]

        disp.set_mode("armA2_int8_pktgain", wire_framing="unicast64")
        disp.tracker.reset()
        y_u64 = x_tok
        for li in range(16):
            y_u64 = disp.dispatch_layer_stdlib(li, y_u64, [top8_idx_by_l[li]], [raw_w], req_id=1)
        u64_kib = disp.tracker.unicast64_framed_bytes / 1024.0
        assert u64_kib == 514.5

        disp.set_mode("armA2_int8_pktgain", wire_framing="peer_dedup")
        disp.tracker.reset()
        y_dedup = x_tok
        for li in range(16):
            y_dedup = disp.dispatch_layer_stdlib(li, y_dedup, [top8_idx_by_l[li]], [raw_w], req_id=1)
        max_dedup_diff = max(abs(a - b) for a, b in zip(y_u64[0], y_dedup[0]))
        assert max_dedup_diff == 0.0

        hb.begin_stage("selftest_slot_kill", step_x=2, detail="verifying 1/8/16 slot kills")
        for nk in (1, 8, 16):
            disp.set_killed_slots(list(range(nk)), preannounce_to_coordinator=False)
            disp.tracker.reset()
            y_k = disp.dispatch_layer_stdlib(0, x_tok, [top8_idx_by_l[0]], [raw_w], req_id=2)
            assert all(math.isfinite(v) for v in y_k[0])
        disp.set_killed_slots([], preannounce_to_coordinator=False)

        hb.begin_stage("selftest_hotjoin", step_x=3, detail="verifying exclusive_offload hot-join + peer drop")
        rt_box = Stage3aWorkerRuntime(
            node_id="box-node3", num_layers=16, d_model=2048, rms_bundle=rms_bundle,
            stdlib_slots={sid: stdlib_all_slots[sid] for sid in range(48, 64)}, prec="int4", device_str="cpu",
        )
        c_box, s_box = socket.socketpair()
        th_box = threading.Thread(target=serve_single_conn, args=(rt_box, s_box), daemon=True)
        th_box.start()
        srv_threads.append(th_box)
        box_peer = PeerChannel("socketpair", 19604, connected_sock=c_box)
        join_res = disp.add_worker_live(box_peer, migrate_slots=list(range(48, 64)), exclusive_offload=True)
        assert join_res["status"] == "joined" and join_res["exclusive_offload"] is True

        y_after = x_tok
        for li in range(16):
            y_after = disp.dispatch_layer_stdlib(li, y_after, [top8_idx_by_l[li]], [raw_w], req_id=3)
        max_join_diff = max(abs(a - b) for a, b in zip(y_u64[0], y_after[0]))
        assert max_join_diff == 0.0

        # Unannounced peer drop of box (no cold replica because exclusive_offload=True!)
        hb.begin_stage("selftest_peer_drop", step_x=4, detail="verifying un-replicated peer drop survival")
        box_peer.force_drop_connection()
        disp.tracker.reset()
        y_drop = x_tok
        for li in range(4):
            y_drop = disp.dispatch_layer_stdlib(li, y_drop, [top8_idx_by_l[li]], [raw_w], req_id=4)
        assert all(math.isfinite(v) for v in y_drop[0]) and disp.tracker.peer_drop_events >= 1

        hb.begin_stage("selftest_bw_gates", step_x=5, detail="verifying bandwidth shaper & Step 3a gates")
        lim_a2 = BandwidthLimiter(4.0)
        for p in disp.peers:
            p.limiter = lim_a2
        disp.set_mode("armA2_int8_pktgain", wire_framing="unicast64")
        t0 = time.perf_counter()
        _ = disp.dispatch_layer_stdlib(0, x_tok, [top8_idx_by_l[0]], [raw_w], req_id=5)
        dt_a2 = time.perf_counter() - t0

        lim_f16 = BandwidthLimiter(4.0)
        for p in disp.peers:
            p.limiter = lim_f16
        disp.set_mode("fp16_full", wire_framing="unicast64")
        t1 = time.perf_counter()
        _ = disp.dispatch_layer_stdlib(0, x_tok, [top8_idx_by_l[0]], [raw_w], req_id=6)
        dt_f16 = time.perf_counter() - t1
        assert dt_a2 < dt_f16

        gate_check = evaluate_step3a_gates(74.0, u64_kib, 73.4, 28.0, 19.5, 1.0 / dt_a2, 1.0 / dt_f16)
        assert gate_check["verdict"] == "PASS"
        hb_done = hb.finish(status="completed", detail="STAGE3A_ARMA2_LAN_SELFTEST_OK")
        assert len(hb_done["stage_timings_sec"]) == 5
        disp.close(shutdown_workers=True)
        for th in srv_threads:
            th.join(timeout=2.0)

    print(
        f"STAGE3A_ARMA2_LAN_SELFTEST_OK | zero_pickle=True | codecs_md5={rms_bundle['md5']} | "
        f"pkt=2058B ({u64_kib:.3f} KiB/tok) | dedup_diff={max_dedup_diff:.1e} | "
        f"hotjoin_diff={max_join_diff:.1e} | shaped_speedup={dt_f16 / max(1e-6, dt_a2):.2f}x",
        flush=True,
    )


# ===========================================================================
# 13. CLI Entrypoint
# ===========================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3a Zero-Pickle armA2 (2,058 B, 514.5 KiB/tok) Live Swarm Driver")
    ap.add_argument("--self_test", action="store_true", help="Run offline zero-network self-test (< 3 s)")
    ap.add_argument(
        "--mode",
        choices=[
            "export_shards",
            "export_slot_subset",
            "worker",
            "add_worker",
            "stage3a_local4",
            "stage3a_lan",
            "stage3a_hotjoin",
        ],
        default="stage3a_local4",
    )
    ap.add_argument(
        "--model",
        default="/Users/admin/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    )
    ap.add_argument("--shards-dir", default="shards/olmoe_1b_7b_st")
    ap.add_argument("--codecs-safetensors", default="results/stage1d_codecs.safetensors")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--expert-prec", choices=["int4", "fp16", "fp32"], default="int4")
    ap.add_argument("--wire-framing", choices=["unicast64", "peer_dedup"], default="unicast64")

    # Worker / Hot-Join CLI flags
    ap.add_argument("--node-id", default=platform.node())
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=19600)
    ap.add_argument("--slots", default="0-63")
    ap.add_argument("--slots-file", default="")
    ap.add_argument("--subset-out", default="shards/olmoe_1b_7b_st/air_slots_0_15_int4.safetensors")
    ap.add_argument("--workers", default="127.0.0.1:19600")
    ap.add_argument("--admin-host", default="0.0.0.0")
    ap.add_argument("--admin-port", type=int, default=19699)
    ap.add_argument("--coordinator-admin", default="127.0.0.1:19699")
    ap.add_argument("--new-worker", default="")
    ap.add_argument("--migrate-slots", default="")
    ap.add_argument("--shutdown-workers", action="store_true")
    ap.add_argument("--forbid-tailscale", action="store_true", help="Hard-fail if any host/endpoint is Tailscale (100.x) or loopback/wildcard")
    ap.add_argument("--direct-rtt-json", default="", help="Path to bidirectional pre-benchmark direct-LAN RTT diagnostics JSON")
    ap.add_argument("--skip-fault-injection-on-gate-fail", action="store_true", help="Run 1/8/16 failure injection only if Gate 3 latency passes")

    # Benchmark & Step 3a gate flags
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--multi-streams", type=int, default=4)
    ap.add_argument("--bw-limit-mbps", type=float, default=100.0)
    ap.add_argument("--heartbeat", default="results/stage3a_armA2_lan_heartbeat.json")
    ap.add_argument("--out", default="results/stage3a_armA2_lan_results.json")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.codecs_safetensors)
        return

    if args.mode == "export_shards":
        info = export_olmoe_safetensors_shards(args.model, args.shards_dir, group_size=128)
        print(json.dumps(info, indent=2), flush=True)
    elif args.mode == "export_slot_subset":
        s_ids = parse_slot_spec(args.slots, num_experts=64)
        info = export_slot_subset_safetensors(args.shards_dir, s_ids, args.subset_out)
        print(json.dumps(info, indent=2), flush=True)
    elif args.mode == "worker":
        run_worker_daemon(args)
    elif args.mode == "add_worker":
        run_admin_add_worker_cli(args)
    elif args.mode in ("stage3a_local4", "stage3a_lan"):
        run_stage3a_benchmark(args)
    elif args.mode == "stage3a_hotjoin":
        run_stage3a_hotjoin_experiment(args)


if __name__ == "__main__":
    main()
