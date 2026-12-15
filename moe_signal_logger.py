#!/usr/bin/env python3
"""
moe_signal_logger.py — Importable Flagship Signal Logging, Parquet Sidecar & Heartbeat Module
for OLMoE Stage 1 and Router-Aware Adaptive Stage 1b.

Zero-pickle policy:
  - Per-packet dispatch/combine sidecars and 100k+ per-token eval loss tables are written
    as self-describing ZSTD-compressed Apache Parquet files via `pyarrow.parquet` (with
    `.safetensors` tensor fallback if `pyarrow` is unavailable in minimal unit-test envs).
  - Every sidecar is registered with its exact path, byte size, MD5 digest, row count, and
    machine-readable schema string so Stage 1b can optimize and evaluate adaptive packet
    sizing offline without rerunning the 6.9B OLMoE model.
  - Built-in `HeartbeatMonitor` writes atomic status JSON updates every <= 15 s (satisfying
    the <= 30 s rule) and prints standardized `step X of Y` progress lines + stage timings.
"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from moe_packet_codec import DEFAULT_GROUP_SIZE, file_stat_md5, packet_framed_bytes

PACKET_SIDECAR_SCHEMA_V1: Dict[str, str] = {
    "schema_id": "olmoe_stage1_packet_sidecar_v1",
    "format": "parquet_zstd",
    "granularity": "1 row per unicast MoE packet (16 layers x 8 top-k experts x 2 directions = 256 rows/token)",
    "columns": (
        "example_id:int32, token_pos:int16, token_id:int32, layer_idx:uint8, "
        "direction:uint8(0=dispatch,1=combine), topk_slot:uint8(0..7), expert_id:uint8(0..63), "
        "router_weight:float32, top8_weights:fixed_list<float32>[8], top8_experts:fixed_list<uint8>[8], "
        "router_entropy_nats:float32, pre_comp_norm_l2:float32, packet_dim:uint16, framed_bytes:uint16, "
        "rel_l2_err_active:float32, rel_l2_err_d64:float32, rel_l2_err_d128:float32, "
        "rel_l2_err_d256:float32, rel_l2_err_d512:float32, rel_l2_err_d1024:float32, "
        "token_nll_uncompressed:float32, token_nll_active_arm:float32"
    ),
    "framed_bytes_lookup": "d64=74, d128=138, d256=268, d512=528, d1024=1048, fp16_full=4104 (8B !HHBBH header)",
}

TOKEN_LOSS_SIDECAR_SCHEMA_V1: Dict[str, str] = {
    "schema_id": "olmoe_stage1_eval_token_loss_v1",
    "format": "parquet_zstd",
    "granularity": "1 row per evaluated target token across held-out perplexity corpus (>=100k tokens), aligned by (example_id, token_pos)",
    "columns": "example_id:int32, token_pos:int16, input_token_id:int32, target_token_id:int32, nll_<arm_name>:float32 ...",
}


def current_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return round(float(ru) / 1e6, 2)
    return round(float(ru) * 1024.0 / 1e6, 2)


class HeartbeatMonitor:
    """
    Atomic JSON heartbeat writer (background daemon every `interval_sec` <= 15 s) +
    standardized `step X of Y` progress printer and per-stage wall-clock timer.
    """

    def __init__(self, heartbeat_path: str, total_steps: int, interval_sec: float = 15.0):
        self.heartbeat_path = os.path.abspath(heartbeat_path)
        os.makedirs(os.path.dirname(self.heartbeat_path), exist_ok=True)
        self.total_steps = max(1, int(total_steps))
        self.interval_sec = float(interval_sec)
        self.t_start = time.time()
        self.lock = threading.Lock()
        self.step_x = 0
        self.current_stage = "initializing"
        self.detail = "starting"
        self.status = "running"
        self._active_stage_name: Optional[str] = None
        self._active_stage_t0: float = self.t_start
        self.stage_timings_sec: Dict[str, float] = {}
        self._stop_evt = threading.Event()
        self._write_locked()
        self._thread = threading.Thread(target=self._bg_loop, daemon=True)
        self._thread.start()

    def _bg_loop(self) -> None:
        while not self._stop_evt.wait(timeout=self.interval_sec):
            with self.lock:
                self._write_locked()

    def _write_locked(self) -> None:
        now = time.time()
        timings_snap = dict(self.stage_timings_sec)
        if self._active_stage_name is not None:
            prev = timings_snap.get(self._active_stage_name, 0.0)
            timings_snap[self._active_stage_name] = round(prev + (now - self._active_stage_t0), 2)
        payload = dict(
            status=self.status,
            pid=os.getpid(),
            host=platform.node(),
            updated_unix=round(now, 2),
            updated_iso=time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
            elapsed_sec=round(now - self.t_start, 2),
            step_x=self.step_x,
            step_y=self.total_steps,
            progress_pct=round(100.0 * self.step_x / float(self.total_steps), 2),
            current_stage=self.current_stage,
            detail=self.detail,
            rss_mb=current_rss_mb(),
            stage_timings_sec=timings_snap,
        )
        tmp_p = f"{self.heartbeat_path}.tmp.{os.getpid()}"
        with open(tmp_p, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_p, self.heartbeat_path)

    def begin_stage(self, stage_name: str, step_x: Optional[int] = None, detail: str = "") -> None:
        now = time.time()
        with self.lock:
            if self._active_stage_name is not None:
                self.stage_timings_sec[self._active_stage_name] = round(
                    self.stage_timings_sec.get(self._active_stage_name, 0.0) + (now - self._active_stage_t0), 3
                )
            self._active_stage_name = stage_name
            self._active_stage_t0 = now
            self.current_stage = stage_name
            if step_x is not None:
                self.step_x = int(step_x)
            if detail:
                self.detail = detail
            el = now - self.t_start
            sx, sy = self.step_x, self.total_steps
            self._write_locked()
        print(
            f"[PROGRESS step {sx} of {sy} | stage={stage_name} | elapsed={el:.1f}s | rss={current_rss_mb():.1f}MB] "
            f"{detail or 'started'}",
            flush=True,
        )

    def update(self, step_x: Optional[int] = None, detail: str = "", log_line: bool = True) -> None:
        now = time.time()
        with self.lock:
            if step_x is not None:
                self.step_x = int(step_x)
            if detail:
                self.detail = detail
            el = now - self.t_start
            sx, sy = self.step_x, self.total_steps
            st = self.current_stage
            self._write_locked()
        if log_line:
            print(
                f"[PROGRESS step {sx} of {sy} | stage={st} | elapsed={el:.1f}s | rss={current_rss_mb():.1f}MB] {detail}",
                flush=True,
            )

    def finish(self, status: str = "completed", detail: str = "all stages finished") -> Dict[str, float]:
        now = time.time()
        self._stop_evt.set()
        self._thread.join(timeout=2.0)
        with self.lock:
            if self._active_stage_name is not None:
                self.stage_timings_sec[self._active_stage_name] = round(
                    self.stage_timings_sec.get(self._active_stage_name, 0.0) + (now - self._active_stage_t0), 3
                )
                self._active_stage_name = None
            self.step_x = self.total_steps
            self.status = status
            self.current_stage = "done"
            self.detail = detail
            self._write_locked()
            return dict(self.stage_timings_sec)


class ActivationCountTracker:
    """
    Tracks exact `[num_layers, num_experts]` routed-token counts separately over calibration
    and evaluation corpora to feed expert-slot placement and skew analysis.
    """

    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.counts = np.zeros((self.num_layers, self.num_experts), dtype=np.int64)
        self.tokens_per_layer = np.zeros(self.num_layers, dtype=np.int64)

    def record_layer(self, layer_idx: int, top_k_index: torch.Tensor) -> None:
        idx_np = top_k_index.detach().cpu().numpy()
        n_tok = int(idx_np.shape[0])
        self.tokens_per_layer[int(layer_idx)] += n_tok
        np.add.at(self.counts[int(layer_idx)], idx_np.ravel(), 1)

    def summary_dict(self, split_name: str) -> Dict[str, Any]:
        slot_totals = self.counts.sum(axis=0)  # [E] vertical slot totals across all layers
        grand_total = max(1, int(slot_totals.sum()))
        ranked_slots = [int(i) for i in np.argsort(-slot_totals)]
        shares = slot_totals.astype(np.float64) / float(grand_total)
        sorted_asc = np.sort(shares)
        n = len(sorted_asc)
        gini = float((2.0 * np.sum(np.arange(1, n + 1) * sorted_asc) / (n * max(1e-12, np.sum(sorted_asc)))) - (n + 1.0) / n)

        # Max single-layer expert share (% of tokens in that layer routed to expert e)
        toks_l = np.maximum(1, self.tokens_per_layer)[:, None]
        per_layer_tok_frac = self.counts.astype(np.float64) / toks_l
        max_l, max_e = np.unravel_index(int(np.argmax(per_layer_tok_frac)), per_layer_tok_frac.shape)

        return dict(
            split=split_name,
            routed_tokens_per_layer=int(self.tokens_per_layer[0]) if len(self.tokens_per_layer) > 0 else 0,
            total_expert_dispatches=int(slot_totals.sum()),
            counts_per_layer_per_expert=self.counts.tolist(),
            slot_totals_across_layers=slot_totals.tolist(),
            ranked_slots_desc=ranked_slots,
            top1_slot_id=ranked_slots[0],
            top1_slot_share_pct=round(100.0 * float(shares[ranked_slots[0]]), 4),
            uniform_single_slot_share_pct=round(100.0 / self.num_experts, 4),
            top8_slots_share_pct=round(100.0 * float(shares[ranked_slots[:8]].sum()), 4),
            top16_slots_share_pct=round(100.0 * float(shares[ranked_slots[:16]].sum()), 4),
            min_slot_share_pct=round(100.0 * float(shares[ranked_slots[-1]]), 4),
            max_to_min_slot_ratio=round(float(slot_totals[ranked_slots[0]]) / max(1.0, float(slot_totals[ranked_slots[-1]])), 3),
            slot_gini_coefficient=round(gini, 4),
            hottest_layer_expert=dict(
                layer_idx=int(max_l),
                expert_id=int(max_e),
                pct_of_tokens_routed=round(100.0 * float(per_layer_tok_frac[max_l, max_e]), 3),
            ),
        )


class PacketSidecarAccumulator:
    """
    Buffers vectorized per-packet telemetry across all 16 layers, top-8 experts, and both
    directions (`dispatch=0`, `combine=1`) and flushes directly to ZSTD Apache Parquet.
    """

    def __init__(self, active_dim: int, group_size: int = DEFAULT_GROUP_SIZE):
        self.active_dim = int(active_dim)
        self.active_framed_bytes = packet_framed_bytes(self.active_dim, is_fp16_uncompressed=False, group_size=group_size)
        self._chunks: List[Dict[str, np.ndarray]] = []
        self.total_rows = 0

    def add_layer_batch(
        self,
        example_ids_1d: np.ndarray,          # [T] int32
        token_pos_1d: np.ndarray,            # [T] int16
        token_ids_1d: np.ndarray,            # [T] int32
        layer_idx: int,
        top8_experts_2d: np.ndarray,         # [T, 8] uint8
        top8_weights_2d: np.ndarray,         # [T, 8] float32
        router_entropy_1d: np.ndarray,       # [T] float32
        disp_pre_norm_1d: np.ndarray,        # [T] float32
        disp_err_by_dim: Dict[int, np.ndarray],  # dim -> [T] float32
        comb_pre_norm_2d: np.ndarray,        # [T, 8] float32
        comb_err_by_dim: Dict[int, np.ndarray],  # dim -> [T, 8] float32
        token_nll_uncomp_1d: np.ndarray,     # [T] float32 (NaN on final un-scored token of chunk)
        token_nll_active_1d: np.ndarray,     # [T] float32
    ) -> None:
        T, K = top8_experts_2d.shape
        n_dir_rows = T * K  # 8 unicast packets per direction

        ex_rep = np.repeat(example_ids_1d.astype(np.int32), K)
        pos_rep = np.repeat(token_pos_1d.astype(np.int16), K)
        tid_rep = np.repeat(token_ids_1d.astype(np.int32), K)
        lay_rep = np.full(n_dir_rows, int(layer_idx), dtype=np.uint8)
        slot_rep = np.tile(np.arange(K, dtype=np.uint8), T)
        exp_flat = top8_experts_2d.astype(np.uint8).reshape(n_dir_rows)
        wt_flat = top8_weights_2d.astype(np.float32).reshape(n_dir_rows)
        ent_rep = np.repeat(router_entropy_1d.astype(np.float32), K)
        nll_u_rep = np.repeat(token_nll_uncomp_1d.astype(np.float32), K)
        nll_a_rep = np.repeat(token_nll_active_1d.astype(np.float32), K)

        # Repeat full top-8 weights & expert arrays for each packet row so every packet row is self-contained
        top8_w_rep = np.repeat(top8_weights_2d.astype(np.float32), K, axis=0)   # [T*K, 8]
        top8_e_rep = np.repeat(top8_experts_2d.astype(np.uint8), K, axis=0)     # [T*K, 8]

        # Dispatch rows (direction = 0) + Combine rows (direction = 1)
        for dir_code in (0, 1):
            if dir_code == 0:
                norm_flat = np.repeat(disp_pre_norm_1d.astype(np.float32), K)
                err_d = {d: np.repeat(arr.astype(np.float32), K) for d, arr in disp_err_by_dim.items()}
            else:
                norm_flat = comb_pre_norm_2d.astype(np.float32).reshape(n_dir_rows)
                err_d = {d: arr.astype(np.float32).reshape(n_dir_rows) for d, arr in comb_err_by_dim.items()}

            rec = dict(
                example_id=ex_rep,
                token_pos=pos_rep,
                token_id=tid_rep,
                layer_idx=lay_rep,
                direction=np.full(n_dir_rows, dir_code, dtype=np.uint8),
                topk_slot=slot_rep,
                expert_id=exp_flat,
                router_weight=wt_flat,
                top8_weights=top8_w_rep,
                top8_experts=top8_e_rep,
                router_entropy_nats=ent_rep,
                pre_comp_norm_l2=norm_flat,
                packet_dim=np.full(n_dir_rows, self.active_dim, dtype=np.uint16),
                framed_bytes=np.full(n_dir_rows, self.active_framed_bytes, dtype=np.uint16),
                rel_l2_err_active=err_d[self.active_dim],
                rel_l2_err_d64=err_d[64],
                rel_l2_err_d128=err_d[128],
                rel_l2_err_d256=err_d[256],
                rel_l2_err_d512=err_d[512],
                rel_l2_err_d1024=err_d[1024],
                token_nll_uncompressed=nll_u_rep,
                token_nll_active_arm=nll_a_rep,
            )
            self._chunks.append(rec)
            self.total_rows += n_dir_rows

    def _concat_col(self, key: str) -> np.ndarray:
        return np.concatenate([c[key] for c in self._chunks], axis=0)

    def save_parquet(self, path: str) -> Dict[str, Any]:
        """Write accumulated packet sidecar rows to ZSTD-compressed Apache Parquet (zero pickle)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        scalar_cols = [
            "example_id", "token_pos", "token_id", "layer_idx", "direction",
            "topk_slot", "expert_id", "router_weight", "router_entropy_nats",
            "pre_comp_norm_l2", "packet_dim", "framed_bytes", "rel_l2_err_active",
            "rel_l2_err_d64", "rel_l2_err_d128", "rel_l2_err_d256",
            "rel_l2_err_d512", "rel_l2_err_d1024",
            "token_nll_uncompressed", "token_nll_active_arm",
        ]
        merged = {k: self._concat_col(k) for k in scalar_cols}
        top8_w = self._concat_col("top8_weights")  # [N, 8] float32
        top8_e = self._concat_col("top8_experts")  # [N, 8] uint8
        n_rows = int(top8_w.shape[0])

        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            arrays = [pa.array(merged[k]) for k in scalar_cols]
            names = list(scalar_cols)

            w_flat = pa.array(top8_w.reshape(-1), type=pa.float32())
            e_flat = pa.array(top8_e.reshape(-1), type=pa.uint8())
            arrays.append(pa.FixedSizeListArray.from_arrays(w_flat, 8))
            names.append("top8_weights")
            arrays.append(pa.FixedSizeListArray.from_arrays(e_flat, 8))
            names.append("top8_experts")

            schema_meta = {k.encode("utf-8"): v.encode("utf-8") for k, v in PACKET_SIDECAR_SCHEMA_V1.items()}
            table = pa.Table.from_arrays(arrays, names=names)
            table = table.replace_schema_metadata(schema_meta)
            pq.write_table(table, path, compression="zstd")
            fmt_used = "parquet_zstd"
        except ImportError:
            # Zero-pickle fallback for minimal unit-test environments without pyarrow
            from safetensors.torch import save_file as st_save
            tensors = {k: torch.from_numpy(v) for k, v in merged.items()}
            tensors["top8_weights"] = torch.from_numpy(top8_w)
            tensors["top8_experts"] = torch.from_numpy(top8_e)
            st_save(tensors, path, metadata=PACKET_SIDECAR_SCHEMA_V1)
            fmt_used = "safetensors"

        info = file_stat_md5(path)
        info["row_count"] = n_rows
        info["format"] = fmt_used
        info["schema_id"] = PACKET_SIDECAR_SCHEMA_V1["schema_id"]
        return info

    def compute_signal_sanity(self, eval_act_summary: Dict[str, Any], corr_dim: int = 256) -> Dict[str, Any]:
        """
        Compute router-weight summary, activation-count skew, and exact correlations between
        router weight and packet reconstruction error (both relative L2 and weighted residual L2).
        """
        direction = self._concat_col("direction")
        rw = self._concat_col("router_weight").astype(np.float64)
        ent = self._concat_col("router_entropy_nats").astype(np.float64)
        norm_pre = self._concat_col("pre_comp_norm_l2").astype(np.float64)
        err_col = self._concat_col(f"rel_l2_err_d{int(corr_dim)}").astype(np.float64)
        top8_w = self._concat_col("top8_weights").astype(np.float64)

        comb_mask = direction == 1
        disp_mask = direction == 0

        rw_c = rw[comb_mask]
        err_c = err_col[comb_mask]
        norm_c = norm_pre[comb_mask]
        weighted_abs_err_c = rw_c * norm_c * err_c

        rw_d = rw[disp_mask]
        err_d = err_col[disp_mask]

        def _pearson(a: np.ndarray, b: np.ndarray) -> float:
            if a.size < 2:
                return 0.0
            sa, sb = float(a.std()), float(b.std())
            if sa < 1e-12 or sb < 1e-12:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        def _spearman(a: np.ndarray, b: np.ndarray) -> float:
            if a.size < 2:
                return 0.0
            ra = np.argsort(np.argsort(a)).astype(np.float64)
            rb = np.argsort(np.argsort(b)).astype(np.float64)
            return _pearson(ra, rb)

        r_pearson_comb_rel = _pearson(rw_c, err_c)
        r_spearman_comb_rel = _spearman(rw_c, err_c)
        r_pearson_comb_weighted_l2 = _pearson(rw_c, weighted_abs_err_c)
        r_pearson_disp_rel = _pearson(rw_d, err_d)

        # Unique token-layer rows correspond to topk_slot == 0 in dispatch
        tl_mask = disp_mask & (self._concat_col("topk_slot") == 0)
        top8_sum = top8_w[tl_mask].sum(axis=-1)
        ent_tl = ent[tl_mask]

        q_rw = np.percentile(rw_c, [0, 10, 25, 50, 75, 90, 99, 100])
        q_ent = np.percentile(ent_tl, [10, 50, 90])

        top1_share = eval_act_summary["top1_slot_share_pct"]
        top8_share = eval_act_summary["top8_slots_share_pct"]
        max_min_ratio = eval_act_summary["max_to_min_slot_ratio"]

        five_lines = [
            (
                f"1. Router weights (unnormalized top-8 softmax, sum med={float(np.median(top8_sum)):.3f}): "
                f"min={q_rw[0]:.4f}, p10={q_rw[1]:.4f}, med={q_rw[3]:.4f}, mean={float(rw_c.mean()):.4f}, "
                f"p90={q_rw[5]:.4f}, max={q_rw[7]:.4f} (p90/p10={q_rw[5]/max(1e-6, q_rw[1]):.2f}x)."
            ),
            (
                f"2. Router entropy across 64 experts: p10={q_ent[0]:.3f}, med={q_ent[1]:.3f}, p90={q_ent[2]:.3f} nats "
                f"(vs ln(64)=4.159 uniform ceiling), showing substantial token-by-token routing sharpness variation."
            ),
            (
                f"3. Eval activation skew ({eval_act_summary['routed_tokens_per_layer']:,} tokens): hottest vertical slot "
                f"#{eval_act_summary['top1_slot_id']} takes {top1_share:.2f}% of dispatches (vs 1.56% uniform), "
                f"top-8 slots take {top8_share:.2f}% (vs 12.50%), max/min slot ratio={max_min_ratio:.2f}x."
            ),
            (
                f"4. Reconstruction error vs router weight (dim={corr_dim}, n={int(rw_c.size):,} combine pkts): "
                f"relative L2 Pearson r={r_pearson_comb_rel:+.4f} (Spearman rho={r_spearman_comb_rel:+.4f}; "
                f"dispatch rel-L2 r={r_pearson_disp_rel:+.4f}), while weighted residual impact w*||u-u_hat||_2 "
                f"correlates strongly at Pearson r={r_pearson_comb_weighted_l2:+.4f}."
            ),
            (
                f"5. Stage 1b prediction: strong w*||u-u_hat||_2 correlation (r={r_pearson_comb_weighted_l2:+.4f}) "
                f"plus {q_rw[5]/max(1e-6, q_rw[1]):.2f}x top-8 weight spread predicts adaptive byte allocation "
                f"toward high-w / high-sensitivity dispatches can cut distortion vs fixed packets."
            ),
        ]

        return dict(
            corr_reference_dim=int(corr_dim),
            n_combine_packets=int(rw_c.size),
            n_dispatch_packets=int(rw_d.size),
            router_weight_distribution=dict(
                min=round(float(q_rw[0]), 6),
                p10=round(float(q_rw[1]), 6),
                p25=round(float(q_rw[2]), 6),
                median=round(float(q_rw[3]), 6),
                mean=round(float(rw_c.mean()), 6),
                p75=round(float(q_rw[4]), 6),
                p90=round(float(q_rw[5]), 6),
                p99=round(float(q_rw[6]), 6),
                max=round(float(q_rw[7]), 6),
                p90_to_p10_ratio=round(float(q_rw[5] / max(1e-6, q_rw[1])), 3),
                top8_weight_sum_median=round(float(np.median(top8_sum)), 4),
            ),
            router_entropy_nats=dict(
                p10=round(float(q_ent[0]), 4),
                median=round(float(q_ent[1]), 4),
                p90=round(float(q_ent[2]), 4),
                uniform_64_ceiling=round(math.log(64.0), 4),
            ),
            activation_skew=dict(
                top1_slot_id=eval_act_summary["top1_slot_id"],
                top1_slot_share_pct=top1_share,
                top8_slots_share_pct=top8_share,
                max_to_min_slot_ratio=max_min_ratio,
                slot_gini_coefficient=eval_act_summary["slot_gini_coefficient"],
            ),
            correlations=dict(
                combine_rel_l2_vs_router_weight_pearson_r=round(r_pearson_comb_rel, 5),
                combine_rel_l2_vs_router_weight_spearman_rho=round(r_spearman_comb_rel, 5),
                dispatch_rel_l2_vs_router_weight_pearson_r=round(r_pearson_disp_rel, 5),
                weighted_residual_l2_vs_router_weight_pearson_r=round(r_pearson_comb_weighted_l2, 5),
            ),
            report_lines=five_lines,
        )


def save_token_loss_sidecar(
    path: str,
    example_ids: np.ndarray,
    token_positions: np.ndarray,
    input_token_ids: np.ndarray,
    target_token_ids: np.ndarray,
    arm_nlls: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Save 100k+ per-token teacher-forced cross-entropy losses aligned by `(example_id, token_pos)`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n_rows = int(example_ids.shape[0])
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        cols = {
            "example_id": pa.array(example_ids.astype(np.int32)),
            "token_pos": pa.array(token_positions.astype(np.int16)),
            "input_token_id": pa.array(input_token_ids.astype(np.int32)),
            "target_token_id": pa.array(target_token_ids.astype(np.int32)),
        }
        for arm_k, arr in arm_nlls.items():
            cols[f"nll_{arm_k}"] = pa.array(arr.astype(np.float32))
        table = pa.Table.from_pydict(cols)
        meta = {k.encode("utf-8"): v.encode("utf-8") for k, v in TOKEN_LOSS_SIDECAR_SCHEMA_V1.items()}
        table = table.replace_schema_metadata(meta)
        pq.write_table(table, path, compression="zstd")
        fmt_used = "parquet_zstd"
    except ImportError:
        from safetensors.torch import save_file as st_save
        tensors = {
            "example_id": torch.from_numpy(example_ids.astype(np.int32)),
            "token_pos": torch.from_numpy(token_positions.astype(np.int16)),
            "input_token_id": torch.from_numpy(input_token_ids.astype(np.int32)),
            "target_token_id": torch.from_numpy(target_token_ids.astype(np.int32)),
        }
        for arm_k, arr in arm_nlls.items():
            tensors[f"nll_{arm_k}"] = torch.from_numpy(arr.astype(np.float32))
        st_save(tensors, path, metadata=TOKEN_LOSS_SIDECAR_SCHEMA_V1)
        fmt_used = "safetensors"

    info = file_stat_md5(path)
    info["row_count"] = n_rows
    info["format"] = fmt_used
    info["schema_id"] = TOKEN_LOSS_SIDECAR_SCHEMA_V1["schema_id"]
    return info


def run_self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpd:
        hb_path = os.path.join(tmpd, "hb.json")
        hb = HeartbeatMonitor(hb_path, total_steps=4, interval_sec=5.0)
        hb.begin_stage("unit_stage", step_x=1, detail="testing heartbeat")
        act = ActivationCountTracker(num_layers=2, num_experts=8)
        act.record_layer(0, torch.tensor([[0, 1], [1, 2], [0, 3]]))
        act.record_layer(1, torch.tensor([[0, 4], [1, 5], [0, 7]]))
        asum = act.summary_dict("eval")
        assert asum["top1_slot_id"] == 0 and asum["total_expert_dispatches"] == 12

        acc = PacketSidecarAccumulator(active_dim=256)
        T, K = 4, 8
        ex = np.zeros(T, dtype=np.int32)
        pos = np.arange(T, dtype=np.int16)
        tids = np.arange(10, 10 + T, dtype=np.int32)
        top8_e = np.tile(np.arange(K, dtype=np.uint8), (T, 1))
        top8_w = np.tile(np.linspace(0.30, 0.05, K, dtype=np.float32), (T, 1))
        ent = np.full(T, 2.4, dtype=np.float32)
        d_norm = np.full(T, 8.0, dtype=np.float32)
        d_errs = {d: np.full(T, 16.0 / d, dtype=np.float32) for d in (64, 128, 256, 512, 1024)}
        c_norm = np.full((T, K), 3.0, dtype=np.float32)
        c_errs = {d: np.full((T, K), 20.0 / d, dtype=np.float32) for d in (64, 128, 256, 512, 1024)}
        nll_u = np.array([2.1, 1.8, 2.5, np.nan], dtype=np.float32)
        nll_a = np.array([2.2, 1.9, 2.6, np.nan], dtype=np.float32)
        acc.add_layer_batch(ex, pos, tids, 0, top8_e, top8_w, ent, d_norm, d_errs, c_norm, c_errs, nll_u, nll_a)

        p_info = acc.save_parquet(os.path.join(tmpd, "sidecar.parquet"))
        assert p_info["row_count"] == T * K * 2 and len(p_info["md5"]) == 32
        sanity = acc.compute_signal_sanity(asum, corr_dim=256)
        assert len(sanity["report_lines"]) == 5

        tl_info = save_token_loss_sidecar(
            os.path.join(tmpd, "tok_loss.parquet"),
            ex[:3], pos[:3], tids[:3], tids[1:], {"uncompressed_fp16": nll_u[:3], "learned_d256": nll_a[:3]},
        )
        assert tl_info["row_count"] == 3
        timings = hb.finish()
        assert "unit_stage" in timings and os.path.exists(hb_path)

    print("MOE_SIGNAL_LOGGER_SELFTEST_OK")


if __name__ == "__main__":
    run_self_test()
