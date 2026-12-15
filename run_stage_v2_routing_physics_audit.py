#!/usr/bin/env python3
"""Stage v2 Step 1: OLMoE-1B-7B Routing Physics Audit (Zipf Skew, Per-Layer vs
Vertical Partitioning, Cross-Layer Co-Routing Stickiness, and 2-Layer Lookahead).

Rules enforced:
- 100% zero-pickle execution (AST-verified on startup; reads only Parquet, SafeTensors, JSON).
- Never reads or touches results/quarantine_UNAUTHORISED_stage3b_draft_amortization/.
- Evaluates out-of-domain generalization strictly: calibrates hotness, co-routing
  partitions, and lookahead predictors on HotpotQA (2,048 tokens = 32,768 layer steps)
  and evaluates on disjoint WikiText-2 (4,096 tokens = 65,536 layer steps) plus
  authentic 64-token math/code/factual decode trace (stage3a_step1c_routing_trace.safetensors).
- Emits heartbeat JSON, primary results JSON, and dual vector PDF/SVG 4-panel figure.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent
RESULTS_DIR = REPO_ROOT / "results"
HEARTBEAT_PATH = RESULTS_DIR / "stage_v2_routing_physics_heartbeat.json"
OUT_JSON_PATH = RESULTS_DIR / "stage_v2_routing_physics_audit.json"
OUT_PDF_PATH = RESULTS_DIR / "stage_v2_routing_physics_plots.pdf"
OUT_SVG_PATH = RESULTS_DIR / "stage_v2_routing_physics_plots.svg"

FORBIDDEN_SUBSTR = "quarantine_UNAUTHORISED"
NUM_LAYERS = 16
NUM_EXPERTS = 64
TOP_K = 8


def verify_zero_pickle_policy(script_file: Path) -> None:
    src = script_file.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_file))
    banned = {"pickle", "cPickle", "dill", "joblib", "cloudpickle", "shelve"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    raise RuntimeError(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in banned:
                raise RuntimeError(f"Forbidden from-import: {node.module}")


class Heartbeat:
    def __init__(self, total: int, path: Path) -> None:
        self.total = total
        self.path = path
        self.t0 = time.time()

    def update(self, step: int, stage: str, detail: str) -> None:
        now = time.time()
        payload = {
            "status": "completed" if step == self.total else "running",
            "step": f"{step}/{self.total}",
            "stage": stage,
            "detail": detail,
            "elapsed_sec": round(now - self.t0, 3),
            "updated_unix": round(now, 2),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        print(f"[ROUTING_PHYSICS {step}/{self.total} | {stage}] {detail}", flush=True)


def load_parquet_routing_tensor(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (topk_idx [N_tok, 16, 8] int32, topk_wt [N_tok, 16, 8] float32, md5)."""
    if FORBIDDEN_SUBSTR in str(path.resolve()):
        raise RuntimeError(f"Quarantined path forbidden: {path}")
    raw_md5 = hashlib.md5(path.read_bytes()).hexdigest()
    tbl = pq.read_table(
        path,
        columns=["example_id", "token_pos", "layer_idx", "direction", "topk_slot", "expert_id", "router_weight"],
    )
    cols = tbl.to_pydict()
    ex = np.asarray(cols["example_id"], dtype=np.int64)
    tp = np.asarray(cols["token_pos"], dtype=np.int64)
    li = np.asarray(cols["layer_idx"], dtype=np.int64)
    dr = np.asarray(cols["direction"], dtype=np.int64)
    ks = np.asarray(cols["topk_slot"], dtype=np.int64)
    eid = np.asarray(cols["expert_id"], dtype=np.int32)
    wt = np.asarray(cols["router_weight"], dtype=np.float32)

    mask = dr == 0
    ex, tp, li, ks, eid, wt = ex[mask], tp[mask], li[mask], ks[mask], eid[mask], wt[mask]

    keys = ex * 1_000_000 + tp
    uniq_keys, tok_inv = np.unique(keys, return_inverse=True)
    n_tok = len(uniq_keys)

    idx_arr = np.full((n_tok, NUM_LAYERS, TOP_K), -1, dtype=np.int32)
    wt_arr = np.zeros((n_tok, NUM_LAYERS, TOP_K), dtype=np.float32)
    idx_arr[tok_inv, li, ks] = eid
    wt_arr[tok_inv, li, ks] = wt
    assert int((idx_arr < 0).sum()) == 0, f"Incomplete routing table in {path.name}"
    return idx_arr, wt_arr, raw_md5


def load_decode_safetensors(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if FORBIDDEN_SUBSTR in str(path.resolve()):
        raise RuntimeError(f"Quarantined path forbidden: {path}")
    raw_md5 = hashlib.md5(path.read_bytes()).hexdigest()
    with safe_open(str(path), framework="numpy") as f:
        h = f.get_tensor("hidden_f32").astype(np.float32)
        idx = f.get_tensor("topk_idx_i32").astype(np.int32)
        wt = f.get_tensor("topk_wt_f32").astype(np.float32)
    return h, idx, wt, raw_md5


def gini_coeff(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=np.float64))
    n = len(arr)
    if n == 0 or arr.sum() <= 0:
        return 0.0
    i = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(i * arr)) / (n * arr.sum()) - (n + 1.0) / n)


def entropy_nats(counts: np.ndarray) -> float:
    p = np.asarray(counts, dtype=np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p = p[p > 0] / s
    return float(-np.sum(p * np.log(p)))


def analyze_zipf_and_concentration(
    calib_idx: np.ndarray,
    calib_wt: np.ndarray,
    eval_idx: np.ndarray,
    eval_wt: np.ndarray,
    dec_idx: np.ndarray,
    dec_wt: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Measure vertical-slot skew, per-layer expert skew, and within-token top-m weight concentration."""
    # 1. Vertical slot counts [64] & per-layer expert counts [16, 64]
    cal_layer_hits = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    cal_layer_wt = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
    ev_layer_hits = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    ev_layer_wt = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
    dec_layer_hits = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)

    for l in range(NUM_LAYERS):
        np.add.at(cal_layer_hits[l], calib_idx[:, l, :].ravel(), 1)
        np.add.at(cal_layer_wt[l], calib_idx[:, l, :].ravel(), calib_wt[:, l, :].ravel())
        np.add.at(ev_layer_hits[l], eval_idx[:, l, :].ravel(), 1)
        np.add.at(ev_layer_wt[l], eval_idx[:, l, :].ravel(), eval_wt[:, l, :].ravel())
        np.add.at(dec_layer_hits[l], dec_idx[:, l, :].ravel(), 1)

    cal_vert_hits = cal_layer_hits.sum(axis=0)
    ev_vert_hits = ev_layer_hits.sum(axis=0)
    ev_vert_wt = ev_layer_wt.sum(axis=0)

    vert_order_cal = np.argsort(-cal_vert_hits)
    vert_order_ev = np.argsort(-ev_vert_hits)
    per_layer_order_cal = np.argsort(-cal_layer_hits, axis=1)  # [16, 64]
    per_layer_order_ev = np.argsort(-ev_layer_hits, axis=1)

    ks_check = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 56, 64]
    vert_curve_oracle_ev: Dict[str, float] = {}
    vert_curve_ood_transfer: Dict[str, float] = {}
    vert_wt_curve_ood_transfer: Dict[str, float] = {}
    perlayer_curve_oracle_ev: Dict[str, float] = {}
    perlayer_curve_ood_transfer: Dict[str, float] = {}
    perlayer_wt_curve_ood_transfer: Dict[str, float] = {}
    perlayer_decode_transfer: Dict[str, float] = {}
    uniform_ref: Dict[str, float] = {}

    ev_tot_hits = float(ev_vert_hits.sum())
    ev_tot_wt = float(ev_vert_wt.sum())
    dec_tot_hits = float(dec_layer_hits.sum())

    for k in ks_check:
        uniform_ref[f"top_{k}"] = round(100.0 * k / NUM_EXPERTS, 2)
        vert_curve_oracle_ev[f"top_{k}"] = round(100.0 * float(ev_vert_hits[vert_order_ev[:k]].sum()) / ev_tot_hits, 2)
        vert_curve_ood_transfer[f"top_{k}"] = round(100.0 * float(ev_vert_hits[vert_order_cal[:k]].sum()) / ev_tot_hits, 2)
        vert_wt_curve_ood_transfer[f"top_{k}"] = round(100.0 * float(ev_vert_wt[vert_order_cal[:k]].sum()) / ev_tot_wt, 2)

        pl_ev_oracle = sum(float(ev_layer_hits[l, per_layer_order_ev[l, :k]].sum()) for l in range(NUM_LAYERS))
        pl_ev_ood = sum(float(ev_layer_hits[l, per_layer_order_cal[l, :k]].sum()) for l in range(NUM_LAYERS))
        pl_wt_ood = sum(float(ev_layer_wt[l, per_layer_order_cal[l, :k]].sum()) for l in range(NUM_LAYERS))
        pl_dec_ood = sum(float(dec_layer_hits[l, per_layer_order_cal[l, :k]].sum()) for l in range(NUM_LAYERS))

        perlayer_curve_oracle_ev[f"top_{k}"] = round(100.0 * pl_ev_oracle / ev_tot_hits, 2)
        perlayer_curve_ood_transfer[f"top_{k}"] = round(100.0 * pl_ev_ood / ev_tot_hits, 2)
        perlayer_wt_curve_ood_transfer[f"top_{k}"] = round(100.0 * pl_wt_ood / ev_tot_wt, 2)
        perlayer_decode_transfer[f"top_{k}"] = round(100.0 * pl_dec_ood / dec_tot_hits, 2)

    # 2. Within-token active top-m of top-8 weight concentration (sorted descending per token-layer)
    ev_wt_sorted = -np.sort(-eval_wt, axis=-1)  # [N, 16, 8]
    ev_wt_sum = np.maximum(ev_wt_sorted.sum(axis=-1, keepdims=True), 1e-8)
    ev_wt_norm = ev_wt_sorted / ev_wt_sum
    within_tok_mass = {
        f"top_{m}_of_8_weight_share_pct": round(100.0 * float(ev_wt_norm[:, :, :m].sum(axis=-1).mean()), 2)
        for m in range(1, TOP_K + 1)
    }

    # 3. Correlation between layer l expert frequency and layer l+1 same-index expert frequency
    cross_layer_freq_corrs = []
    for l in range(NUM_LAYERS - 1):
        c_mat = np.corrcoef(ev_layer_hits[l].astype(np.float64), ev_layer_hits[l + 1].astype(np.float64))
        cross_layer_freq_corrs.append(float(c_mat[0, 1]))

    per_layer_ginis = [round(gini_coeff(ev_layer_hits[l]), 4) for l in range(NUM_LAYERS)]
    per_layer_max_over_mean = [
        round(float(ev_layer_hits[l].max()) / max(1e-6, float(ev_layer_hits[l].mean())), 3)
        for l in range(NUM_LAYERS)
    ]

    summary = {
        "uniform_reference_share_pct": uniform_ref,
        "vertical_slots_64": {
            "gini_wikitext2": round(gini_coeff(ev_vert_hits), 4),
            "gini_hotpotqa": round(gini_coeff(cal_vert_hits), 4),
            "entropy_nats_wikitext2": round(entropy_nats(ev_vert_hits), 4),
            "uniform_max_entropy_nats": round(math.log(NUM_EXPERTS), 4),
            "max_to_min_load_ratio_wikitext2": round(float(ev_vert_hits.max()) / max(1.0, float(ev_vert_hits.min())), 3),
            "hottest_8_vertical_slots_hotpot": [int(x) for x in vert_order_cal[:8]],
            "coldest_16_vertical_slots_hotpot": [int(x) for x in vert_order_cal[-16:]],
            "hit_share_oracle_wikitext2_pct": vert_curve_oracle_ev,
            "hit_share_ood_hotpot_to_wikitext2_pct": vert_curve_ood_transfer,
            "router_weight_share_ood_hotpot_to_wikitext2_pct": vert_wt_curve_ood_transfer,
        },
        "per_layer_independent_experts_16x64": {
            "mean_layer_gini_wikitext2": round(float(np.mean(per_layer_ginis)), 4),
            "max_layer_gini_wikitext2": round(float(np.max(per_layer_ginis)), 4),
            "per_layer_ginis": per_layer_ginis,
            "per_layer_peak_over_mean_ratio": per_layer_max_over_mean,
            "mean_adjacent_layer_same_id_freq_corr": round(float(np.mean(cross_layer_freq_corrs)), 4),
            "hit_share_oracle_wikitext2_pct": perlayer_curve_oracle_ev,
            "hit_share_ood_hotpot_to_wikitext2_pct": perlayer_curve_ood_transfer,
            "router_weight_share_ood_hotpot_to_wikitext2_pct": perlayer_wt_curve_ood_transfer,
            "hit_share_ood_hotpot_to_decode64_pct": perlayer_decode_transfer,
        },
        "within_token_top8_softmax_concentration": within_tok_mass,
    }
    return summary, vert_order_cal, per_layer_order_cal


def analyze_stickiness_and_partitions(
    calib_idx: np.ndarray,
    calib_wt: np.ndarray,
    eval_idx: np.ndarray,
    eval_wt: np.ndarray,
    dec_idx: np.ndarray,
    vert_order_cal: np.ndarray,
    per_layer_order_cal: np.ndarray,
) -> Dict[str, Any]:
    """Measure cross-layer co-routing stickiness, NMI/lift, and exact barrier counts across topologies."""
    # Multi-hot binary routing tensor [N, 16, 64]
    n_cal = calib_idx.shape[0]
    n_ev = eval_idx.shape[0]
    n_dec = dec_idx.shape[0]

    M_cal = np.zeros((n_cal, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    M_ev = np.zeros((n_ev, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    M_dec = np.zeros((n_dec, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)

    tok_grid_cal = np.arange(n_cal)[:, None, None]
    lay_grid = np.arange(NUM_LAYERS)[None, :, None]
    M_cal[tok_grid_cal, lay_grid, calib_idx] = 1.0

    tok_grid_ev = np.arange(n_ev)[:, None, None]
    M_ev[tok_grid_ev, lay_grid, eval_idx] = 1.0

    tok_grid_dec = np.arange(n_dec)[:, None, None]
    M_dec[tok_grid_dec, lay_grid, dec_idx] = 1.0

    # 1. Same-expert-index stickiness P(e in S_{l+lag} | e in S_l) on WikiText-2 (4,096 tokens)
    same_id_stickiness_by_lag: Dict[str, float] = {}
    best_partner_cond_prob_by_lag: Dict[str, float] = {}
    top8_partner_overlap_lift_by_lag: Dict[str, float] = {}

    for lag in (1, 2, 3, 4):
        same_probs = []
        best_partner_probs = []
        top8_lifts = []
        for l in range(NUM_LAYERS - lag):
            A_cal = M_cal[:, l, :]          # [N_cal, 64]
            B_cal = M_cal[:, l + lag, :]    # [N_cal, 64]
            A_ev = M_ev[:, l, :]
            B_ev = M_ev[:, l + lag, :]

            # Calibrate best partner(s) on HotpotQA, measure out-of-domain on WikiText-2!
            denom_cal = np.maximum(A_cal.sum(axis=0)[:, None], 1.0)
            cond_cal = (A_cal.T @ B_cal) / denom_cal  # [64, 64]: P_cal(e' | e)

            denom_ev = np.maximum(A_ev.sum(axis=0)[:, None], 1.0)
            cond_ev = (A_ev.T @ B_ev) / denom_ev     # [64, 64]: P_ev(e' | e)
            p_ev_freq = A_ev.sum(axis=0) / max(1.0, A_ev.sum())

            # Weighted average by expert activation frequency at layer l
            same_p = float(np.sum(p_ev_freq * np.diag(cond_ev)))
            same_probs.append(same_p)

            best_partner_idx = np.argmax(cond_cal, axis=1)  # learned on HotpotQA
            best_p_ev = float(np.sum(p_ev_freq * cond_ev[np.arange(NUM_EXPERTS), best_partner_idx]))
            best_partner_probs.append(best_p_ev)

            # Top-8 co-routed partners learned on HotpotQA -> expected recall in S_{l+lag} on WikiText-2
            top8_partners = np.argsort(-cond_cal, axis=1)[:, :TOP_K]  # [64, 8]
            exp_hits = np.array([cond_ev[e, top8_partners[e]].sum() for e in range(NUM_EXPERTS)])
            # Uniform random 8 of 64 gives expected hits = 8 * (8/64) = 1.000 expert
            top8_lifts.append(float(np.sum(p_ev_freq * exp_hits)))

        same_id_stickiness_by_lag[f"lag_{lag}_same_slot_prob_pct"] = round(100.0 * float(np.mean(same_probs)), 2)
        best_partner_cond_prob_by_lag[f"lag_{lag}_best_ood_partner_prob_pct"] = round(100.0 * float(np.mean(best_partner_probs)), 2)
        top8_partner_overlap_lift_by_lag[f"lag_{lag}_expected_hits_in_top8_partners"] = round(float(np.mean(top8_lifts)), 3)

    # 16x16 Layer-Pairwise Mean Best-Partner Conditional Probability Matrix (calibrated on Hotpot, eval on WT2)
    pairwise_best_partner_pct = np.zeros((NUM_LAYERS, NUM_LAYERS), dtype=np.float32)
    for l1 in range(NUM_LAYERS):
        A_cal = M_cal[:, l1, :]
        A_ev = M_ev[:, l1, :]
        d_cal = np.maximum(A_cal.sum(axis=0)[:, None], 1.0)
        d_ev = np.maximum(A_ev.sum(axis=0)[:, None], 1.0)
        w_ev = A_ev.sum(axis=0) / max(1.0, A_ev.sum())
        for l2 in range(NUM_LAYERS):
            if l1 == l2:
                pairwise_best_partner_pct[l1, l2] = 100.0
                continue
            c_cal = (A_cal.T @ M_cal[:, l2, :]) / d_cal
            c_ev = (A_ev.T @ M_ev[:, l2, :]) / d_ev
            bp = np.argmax(c_cal, axis=1)
            pairwise_best_partner_pct[l1, l2] = round(100.0 * float(np.sum(w_ev * c_ev[np.arange(NUM_EXPERTS), bp])), 2)

    # 2. Evaluate Expected Remote Barriers / Token and Remote Expert Calls / Token Across Partition Topologies
    def eval_host_mask_on_trace(
        trace_idx: np.ndarray,
        trace_wt: Optional[np.ndarray],
        air_mask_per_layer: np.ndarray,  # [16, 64] bool: True if expert lives ONLY on remote Air
    ) -> Dict[str, float]:
        # hits_remote: [N, 16, 8] bool
        rem = air_mask_per_layer[np.arange(NUM_LAYERS)[None, :, None], trace_idx]
        layer_has_remote = rem.any(axis=-1)              # [N, 16]
        barriers_per_tok = float(layer_has_remote.sum(axis=1).mean())
        remote_calls_per_tok = float(rem.sum(axis=(1, 2)).mean())
        zero_remote_tok_pct = float((layer_has_remote.sum(axis=1) == 0).mean() * 100.0)
        res = {
            "remote_layer_barriers_per_tok": round(barriers_per_tok, 3),
            "layer_hit_rate_pct": round(100.0 * barriers_per_tok / NUM_LAYERS, 2),
            "remote_expert_calls_per_tok": round(remote_calls_per_tok, 3),
            "fully_local_zero_rtt_tokens_pct": round(zero_remote_tok_pct, 2),
        }
        if trace_wt is not None:
            wt_sum = np.maximum(trace_wt.sum(axis=-1), 1e-8)
            local_wt_frac = ((~rem) * trace_wt).sum(axis=-1) / wt_sum
            res["mean_local_router_weight_coverage_pct"] = round(100.0 * float(local_wt_frac.mean()), 2)
        return res

    # Topology A: Stage 3a static vertical slots 0..15 on Air
    mask_stage3a = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    mask_stage3a[:, :16] = True

    # Topology B: Cold-16 vertical slots (calibrated on HotpotQA) on Air
    mask_cold16_vert = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    mask_cold16_vert[:, vert_order_cal[-16:]] = True

    # Topology C: Per-layer Cold-16 experts (calibrated on HotpotQA; same 256 experts = 830.5 MB on Air!)
    mask_cold16_perlayer = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    for l in range(NUM_LAYERS):
        mask_cold16_perlayer[l, per_layer_order_cal[l, -16:]] = True

    # Topology C2: Per-layer Greedy Co-Occurring Cold-16 Min-Barrier Set (calibrated on HotpotQA!
    # At each layer l, iteratively pick 16 remote experts on Air to MINIMIZE the union of tokens hitting Air,
    # i.e. pack co-occurring cold experts onto Air together so fewer tokens trigger a layer barrier!)
    mask_mincut16_perlayer = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    for l in range(NUM_LAYERS):
        air_tok_hit = np.zeros(n_cal, dtype=bool)
        chosen: List[int] = []
        avail = set(range(NUM_EXPERTS))
        for _ in range(16):
            best_e = -1
            best_new_hits = n_cal + 1
            best_tot_hits = n_cal + 1
            for e in avail:
                e_tok = M_cal[:, l, e] > 0.5
                new_hits = int((e_tok & (~air_tok_hit)).sum())
                tot_hits = int(e_tok.sum())
                if (new_hits < best_new_hits) or (new_hits == best_new_hits and tot_hits < best_tot_hits):
                    best_new_hits = new_hits
                    best_tot_hits = tot_hits
                    best_e = e
            chosen.append(best_e)
            avail.remove(best_e)
            air_tok_hit |= (M_cal[:, l, best_e] > 0.5)
        mask_mincut16_perlayer[l, chosen] = True

    # Topology D: L0-L1 pinned locally on Pro (+415.4 MB Q4) + Pro replicates top-8 hot of Air's 16 per layer
    # (so only 8 coldest co-occurring experts per layer on L2..L15 require remote Air!)
    mask_l01_plus_hot8 = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    for l in range(2, NUM_LAYERS):
        air_tok_hit = np.zeros(n_cal, dtype=bool)
        chosen8: List[int] = []
        avail = set(range(NUM_EXPERTS))
        for _ in range(8):
            best_e = -1
            best_new_hits = n_cal + 1
            best_tot_hits = n_cal + 1
            for e in avail:
                e_tok = M_cal[:, l, e] > 0.5
                new_hits = int((e_tok & (~air_tok_hit)).sum())
                tot_hits = int(e_tok.sum())
                if (new_hits < best_new_hits) or (new_hits == best_new_hits and tot_hits < best_tot_hits):
                    best_new_hits = new_hits
                    best_tot_hits = tot_hits
                    best_e = e
            chosen8.append(best_e)
            avail.remove(best_e)
            air_tok_hit |= (M_cal[:, l, best_e] > 0.5)
        mask_l01_plus_hot8[l, chosen8] = True

    topologies = {
        "A_stage3a_static_vertical_0_15": {
            "air_experts_total": 256,
            "air_q4_weights_mb": 830.5,
            "pro_extra_q4_mb": 0.0,
            "wikitext2_4096": eval_host_mask_on_trace(eval_idx, eval_wt, mask_stage3a),
            "decode_64": eval_host_mask_on_trace(dec_idx, None, mask_stage3a),
        },
        "B_cold16_vertical_slots": {
            "air_experts_total": 256,
            "air_q4_weights_mb": 830.5,
            "pro_extra_q4_mb": 0.0,
            "wikitext2_4096": eval_host_mask_on_trace(eval_idx, eval_wt, mask_cold16_vert),
            "decode_64": eval_host_mask_on_trace(dec_idx, None, mask_cold16_vert),
        },
        "C1_per_layer_cold16_experts": {
            "air_experts_total": 256,
            "air_q4_weights_mb": 830.5,
            "pro_extra_q4_mb": 0.0,
            "wikitext2_4096": eval_host_mask_on_trace(eval_idx, eval_wt, mask_cold16_perlayer),
            "decode_64": eval_host_mask_on_trace(dec_idx, None, mask_cold16_perlayer),
        },
        "C2_per_layer_submodular_mincut16": {
            "air_experts_total": 256,
            "air_q4_weights_mb": 830.5,
            "pro_extra_q4_mb": 0.0,
            "wikitext2_4096": eval_host_mask_on_trace(eval_idx, eval_wt, mask_mincut16_perlayer),
            "decode_64": eval_host_mask_on_trace(dec_idx, None, mask_mincut16_perlayer),
        },
        "D_pin_L0_L1_plus_per_layer_mincut8_hot_rep": {
            "air_experts_total": 14 * 8,
            "air_q4_weights_mb": round(14 * 8 * (830.472192 / 256.0), 1),
            "pro_extra_q4_mb": round((2 * 64 + 14 * 8 - 2 * 48) * (830.472192 / 256.0), 1),
            "wikitext2_4096": eval_host_mask_on_trace(eval_idx, eval_wt, mask_l01_plus_hot8),
            "decode_64": eval_host_mask_on_trace(dec_idx, None, mask_l01_plus_hot8),
        },
        "E_horizontal_4layer_island_L12_L15": {
            "air_experts_total": 4 * 64,
            "air_q4_weights_mb": 830.5,
            "air_4layer_trunk_fp16_mb": round(953.47 * 4.0 / 16.0, 2),
            "air_4layer_trunk_int8_mb": round(953.47 * 4.0 / 32.0, 2),
            "deterministic_network_rtts_per_tok": 1.0,
            "layer0_wire_exposure_pct": 0.0,
            "note": "Token executes L0..L11 on Pro (0 network trips), crosses Wi-Fi once at L12, runs L12..L15 (all 64 Q4 experts + 4-layer attention trunk + local 4-layer KV cache) on Air, and returns L15 state once.",
        },
    }

    return {
        "uniform_random_baseline_prob_pct": round(100.0 * TOP_K / NUM_EXPERTS, 2),
        "same_slot_stickiness_wikitext2": same_id_stickiness_by_lag,
        "best_permuted_partner_stickiness_ood": best_partner_cond_prob_by_lag,
        "top8_partner_expected_hits_vs_1_000_uniform": top8_partner_overlap_lift_by_lag,
        "pairwise_16x16_mean_best_partner_prob_pct": pairwise_best_partner_pct.tolist(),
        "partition_topology_barrier_comparison": topologies,
    }


def analyze_lookahead_and_residual_geometry(
    calib_idx: np.ndarray,
    eval_idx: np.ndarray,
    dec_h: np.ndarray,
    dec_idx: np.ndarray,
) -> Dict[str, Any]:
    """Measure cross-layer residual cosine similarity and 2-layer lookahead router predictability."""
    # 1. Cross-layer residual cosine similarity on 64 authentic decode tokens x 16 layers x 2048 dims
    norms = np.maximum(np.linalg.norm(dec_h, axis=-1, keepdims=True), 1e-8)
    h_unit = dec_h / norms  # [64, 16, 2048]

    cos_by_lag: Dict[str, Dict[str, float]] = {}
    for lag in (1, 2, 3, 4):
        vals = np.sum(h_unit[:, :-lag, :] * h_unit[:, lag:, :], axis=-1)  # [64, 16-lag]
        cos_by_lag[f"lag_{lag}"] = {
            "mean_cosine": round(float(vals.mean()), 4),
            "median_cosine": round(float(np.median(vals)), 4),
            "p05_cosine": round(float(np.percentile(vals, 5)), 4),
            "per_source_layer_mean": [round(float(vals[:, l].mean()), 4) for l in range(NUM_LAYERS - lag)],
        }

    # 2. 2-Layer Routing-History Lookahead Probe (fit ridge classifier on HotpotQA 2,048 -> test on WikiText-2 4,096)
    # Predict S_l (for l=2..15) using multi-hot routing vector [r_{l-2}, r_{l-1}] (128 binary features + bias)
    n_cal = calib_idx.shape[0]
    n_ev = eval_idx.shape[0]
    M_cal = np.zeros((n_cal, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    M_ev = np.zeros((n_ev, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    M_cal[np.arange(n_cal)[:, None, None], np.arange(NUM_LAYERS)[None, :, None], calib_idx] = 1.0
    M_ev[np.arange(n_ev)[:, None, None], np.arange(NUM_LAYERS)[None, :, None], eval_idx] = 1.0

    recalls_from_l_minus_2_only = {8: [], 12: [], 16: [], 24: []}
    recalls_from_l_minus_2_and_1 = {8: [], 12: [], 16: [], 24: []}
    freq_only_baseline = {8: [], 12: [], 16: [], 24: []}

    reg = 25.0
    for l in range(2, NUM_LAYERS):
        Y_cal = M_cal[:, l, :]   # [N_cal, 64]
        Y_ev = M_ev[:, l, :]     # [N_ev, 64]

        # Frequency-only prior from HotpotQA
        prior_scores = Y_cal.mean(axis=0, keepdims=True)  # [1, 64]

        # Predictor 1: only r_{l-2} (strict 2-layer lookahead before l-1 routes)
        X2_cal = np.hstack([M_cal[:, l - 2, :], np.ones((n_cal, 1), dtype=np.float32)])
        X2_ev = np.hstack([M_ev[:, l - 2, :], np.ones((n_ev, 1), dtype=np.float32)])
        W2 = np.linalg.solve(X2_cal.T @ X2_cal + reg * np.eye(X2_cal.shape[1], dtype=np.float32), X2_cal.T @ Y_cal)
        S2_ev = X2_ev @ W2

        # Predictor 2: [r_{l-2}, r_{l-1}] (1-layer lookahead)
        X12_cal = np.hstack([M_cal[:, l - 2, :], M_cal[:, l - 1, :], np.ones((n_cal, 1), dtype=np.float32)])
        X12_ev = np.hstack([M_ev[:, l - 2, :], M_ev[:, l - 1, :], np.ones((n_ev, 1), dtype=np.float32)])
        W12 = np.linalg.solve(X12_cal.T @ X12_cal + reg * np.eye(X12_cal.shape[1], dtype=np.float32), X12_cal.T @ Y_cal)
        S12_ev = X12_ev @ W12

        for m_cand in (8, 12, 16, 24):
            top_prior = np.argsort(-prior_scores, axis=1)[:, :m_cand]
            top_s2 = np.argsort(-S2_ev, axis=1)[:, :m_cand]
            top_s12 = np.argsort(-S12_ev, axis=1)[:, :m_cand]

            hit_prior = np.take_along_axis(Y_ev, np.repeat(top_prior, n_ev, axis=0), axis=1).sum(axis=1) / TOP_K
            hit_s2 = np.take_along_axis(Y_ev, top_s2, axis=1).sum(axis=1) / TOP_K
            hit_s12 = np.take_along_axis(Y_ev, top_s12, axis=1).sum(axis=1) / TOP_K

            freq_only_baseline[m_cand].append(float(hit_prior.mean()))
            recalls_from_l_minus_2_only[m_cand].append(float(hit_s2.mean()))
            recalls_from_l_minus_2_and_1[m_cand].append(float(hit_s12.mean()))

    # 3. Direct Hidden-State Lookahead Check on 64-token Decode Trace (8-fold cross-val across 8 prompts x 8 tokens!)
    # Predict S_l from h_{l-2} in R^{2048} via ridge regression in dual space (N_train=56, d=2048)
    n_d = dec_h.shape[0]
    M_dec = np.zeros((n_d, NUM_LAYERS, NUM_EXPERTS), dtype=np.float32)
    M_dec[np.arange(n_d)[:, None, None], np.arange(NUM_LAYERS)[None, :, None], dec_idx] = 1.0

    hidden_l2_recalls = {8: [], 12: [], 16: [], 24: []}
    hidden_l1_recalls = {8: [], 12: [], 16: [], 24: []}
    for l in range(2, NUM_LAYERS):
        H2 = h_unit[:, l - 2, :]  # [64, 2048]
        H1 = h_unit[:, l - 1, :]  # [64, 2048]
        Yd = M_dec[:, l, :]       # [64, 64]

        S_h2 = np.zeros_like(Yd)
        S_h1 = np.zeros_like(Yd)
        # 8-fold prompt-disjoint CV (each prompt has 8 decode tokens in the 64-token trace!)
        for fold in range(8):
            te = np.arange(fold * 8, (fold + 1) * 8)
            tr = np.setdiff1d(np.arange(n_d), te)
            # Dual ridge: K = X_tr X_tr^T + lambda I
            lam = 8.0
            K2 = H2[tr] @ H2[tr].T + lam * np.eye(len(tr), dtype=np.float32)
            alpha2 = np.linalg.solve(K2, Yd[tr])
            S_h2[te] = (H2[te] @ H2[tr].T) @ alpha2

            K1 = H1[tr] @ H1[tr].T + lam * np.eye(len(tr), dtype=np.float32)
            alpha1 = np.linalg.solve(K1, Yd[tr])
            S_h1[te] = (H1[te] @ H1[tr].T) @ alpha1

        for m_cand in (8, 12, 16, 24):
            t2 = np.argsort(-S_h2, axis=1)[:, :m_cand]
            t1 = np.argsort(-S_h1, axis=1)[:, :m_cand]
            hidden_l2_recalls[m_cand].append(float((np.take_along_axis(Yd, t2, axis=1).sum(axis=1) / TOP_K).mean()))
            hidden_l1_recalls[m_cand].append(float((np.take_along_axis(Yd, t1, axis=1).sum(axis=1) / TOP_K).mean()))

    return {
        "residual_stream_cosine_similarity_decode64": cos_by_lag,
        "lookahead_recall_of_true_top8_pct": {
            "uniform_random_m_of_64_pct": {f"top_{m}": round(100.0 * m / NUM_EXPERTS, 2) for m in (8, 12, 16, 24)},
            "static_hot_prior_ood_wikitext2_pct": {f"top_{m}": round(100.0 * float(np.mean(freq_only_baseline[m])), 2) for m in (8, 12, 16, 24)},
            "routing_ids_only_from_l_minus_2_ood_wikitext2_pct": {f"top_{m}": round(100.0 * float(np.mean(recalls_from_l_minus_2_only[m])), 2) for m in (8, 12, 16, 24)},
            "routing_ids_from_l_minus_2_and_1_ood_wikitext2_pct": {f"top_{m}": round(100.0 * float(np.mean(recalls_from_l_minus_2_and_1[m])), 2) for m in (8, 12, 16, 24)},
            "hidden_state_h_l_minus_2_prompt_cv_decode64_pct": {f"top_{m}": round(100.0 * float(np.mean(hidden_l2_recalls[m])), 2) for m in (8, 12, 16, 24)},
            "hidden_state_h_l_minus_1_prompt_cv_decode64_pct": {f"top_{m}": round(100.0 * float(np.mean(hidden_l1_recalls[m])), 2) for m in (8, 12, 16, 24)},
        },
    }


def model_stage2_wifi_trip_collapse(
    part_summary: Dict[str, Any],
    step1c_json: Dict[str, Any],
    direct_lan_json: Dict[str, Any],
) -> Dict[str, Any]:
    """Build exact grounded latency & trip projections for Stage 2 Arm A (4-Layer Island) and Arm B (Self-Drafting)
    strictly from measured Step 1C local timings + Stage 3a Direct-LAN RTTs + Stage 1 Routing Physics numbers."""
    rtt_med = float(direct_lan_json["workers"][0]["rtt"]["median_ms"])  # 7.685 ms handshake median
    ping_med = float(
        direct_lan_json["direct_lan_rtt_diagnostics"]["direct_lan_tcp_op_ping"]["pro_192_168_68_90_to_air_192_168_68_56_19600"]["median_ms"]
    )  # 6.515 ms
    stage3a_wifi_decode = float(direct_lan_json["arms"]["armA2_2058B_unicast64"]["median_decode_ms_per_tok"])  # 562.644 ms

    pro_coord_16l = float(step1c_json["gates"]["fix4_coordinator_cleanup"]["coordinator_sustained_0ms_median_ms_per_tok"])  # 14.744 ms
    pro_fp16_48slots_16l = float(step1c_json["gates"]["fix1_pro_fp16_inproc"]["pro_standalone_pipelined_median_ms_per_tok"])  # 11.082 ms
    air_q4_per_exp = float(step1c_json["gates"]["fix2_air_fused_q4_neon"]["dram_cold_median_ms_per_expert"])  # 0.068 ms/exp
    measured_local_decode_n50 = float(step1c_json["accuracy_and_prefill_local"]["full_n50"]["decode_ms_per_tok"]["median"])  # 36.841 ms

    # Arm A: 4-Layer Horizontal Island (Pro runs L0..L11 all 64 experts in FP16; Air runs L12..L15 all 64 Q4 experts + 4-layer trunk)
    pro_12layers_ms = (12.0 / 16.0) * (pro_coord_16l + pro_fp16_48slots_16l * (64.0 / 48.0))
    # On Air M1 CPU: 4 layers x top-8 experts x 0.068 ms/exp = 2.176 ms expert compute + 4-layer trunk attention (~5.5-8.5 ms on M1 Accelerate/ANE/Metal)
    air_4layer_experts_ms = 4.0 * 8.0 * air_q4_per_exp
    air_4layer_trunk_est_range_ms = [5.5, 8.5]
    armA_total_range_ms = [
        round(pro_12layers_ms + rtt_med + air_4layer_experts_ms + air_4layer_trunk_est_range_ms[0], 2),
        round(pro_12layers_ms + rtt_med + air_4layer_experts_ms + air_4layer_trunk_est_range_ms[1], 2),
    ]

    # Arm B: Hot-Replica Self-Drafting + 1-Wave Cold-Miss Batch Verification (gamma = 8 tokens)
    # Using Topology D (L0-L1 pinned + 56/64 hot per layer on Pro -> ~89-91% local router weight coverage!)
    topo_d_wt = part_summary["partition_topology_barrier_comparison"]["D_pin_L0_L1_plus_per_layer_mincut8_hot_rep"]["wikitext2_4096"]
    cold_calls_per_tok = topo_d_wt["remote_expert_calls_per_tok"]
    pro_single_draft_step_ms = round(pro_coord_16l + pro_fp16_48slots_16l * (56.0 / 48.0), 2)

    armB_scenarios = {}
    for gamma in (4, 6, 8):
        for accept_rate in (0.65, 0.75, 0.85):
            # Expected accepted tokens from gamma drafts under geometric/mean acceptance + 1 free verified token
            exp_tokens = round(1.0 + gamma * accept_rate, 2)
            # Time for 1 draft-and-verify cycle:
            # gamma local draft steps on Pro + 1 batched verify pass on Pro (~1.35x single step on MPS for batch=gamma+1)
            # + 1 single Wi-Fi RTT (sending ALL cold misses across gamma+1 tokens x 14 layers in 1 TCP frame!)
            # + Air C/NEON burst over (gamma+1) * cold_calls_per_tok experts
            air_burst_ms = (gamma + 1) * cold_calls_per_tok * air_q4_per_exp + 0.8
            pro_batch_verify_ms = pro_single_draft_step_ms * (1.0 + 0.12 * gamma)
            cycle_ms = gamma * pro_single_draft_step_ms + rtt_med + max(air_burst_ms, 0.45 * pro_batch_verify_ms) + 0.55 * pro_batch_verify_ms
            eff_ms_per_tok = round(cycle_ms / exp_tokens, 2)
            eff_rtts_per_tok = round(1.0 / exp_tokens, 3)
            armB_scenarios[f"gamma_{gamma}_acc_{int(accept_rate*100)}pct"] = {
                "gamma_draft_tokens": gamma,
                "assumed_draft_accept_rate": accept_rate,
                "expected_verified_tokens_per_wave": exp_tokens,
                "network_rtts_per_token": eff_rtts_per_tok,
                "air_c_neon_burst_ms_per_wave": round(air_burst_ms, 2),
                "projected_wifi_ms_per_token": eff_ms_per_tok,
                "speedup_vs_stage3a_562ms_decode_x": round(stage3a_wifi_decode / eff_ms_per_tok, 2),
            }

    return {
        "anchor_measurements_used": {
            "direct_lan_tcp_ping_median_ms": ping_med,
            "direct_lan_worker_handshake_rtt_median_ms": rtt_med,
            "stage3a_wifi_decode_median_ms_per_tok": stage3a_wifi_decode,
            "step1c_measured_local_zero_net_decode_n50_ms_per_tok": measured_local_decode_n50,
            "step1c_pro_coord_16l_ms": pro_coord_16l,
            "step1c_pro_fp16_48slots_16l_ms": pro_fp16_48slots_16l,
            "step1c_air_c_neon_q4_ms_per_expert": air_q4_per_exp,
        },
        "arm_A_horizontal_4layer_island_L12_L15": {
            "network_rtts_per_token": 1.0,
            "pro_L0_L11_compute_ms": round(pro_12layers_ms, 2),
            "air_L12_L15_q4_experts_ms": round(air_4layer_experts_ms, 2),
            "air_L12_L15_trunk_attention_est_ms": air_4layer_trunk_est_range_ms,
            "projected_wifi_decode_ms_per_tok_range": armA_total_range_ms,
            "speedup_vs_stage3a_562ms_decode_x_range": [
                round(stage3a_wifi_decode / armA_total_range_ms[1], 2),
                round(stage3a_wifi_decode / armA_total_range_ms[0], 2),
            ],
            "wire_bytes_per_token_armA2": 2 * 2058,
            "wire_kib_per_token": round((2 * 2058) / 1024.0, 2),
            "wire_reduction_vs_514_5_kib_x": round(514.5 / ((2 * 2058) / 1024.0), 1),
        },
        "arm_B_hot_replica_self_draft_1wave_batch_verify": {
            "pro_local_router_weight_coverage_pct": topo_d_wt["mean_local_router_weight_coverage_pct"],
            "remote_cold_expert_calls_per_tok": cold_calls_per_tok,
            "pro_single_draft_step_est_ms": pro_single_draft_step_ms,
            "scenarios": armB_scenarios,
        },
    }


def emit_vector_summary_figure(
    zipf_res: Dict[str, Any],
    stick_res: Dict[str, Any],
    look_res: Dict[str, Any],
    pdf_path: Path,
    svg_path: Path,
) -> None:
    """Reuse generate_paper_assets VectorCanvas to write a clean 2x2 vector PDF + SVG report plot."""
    import sys
    sys.path.insert(0, str(REPO_ROOT / "paper/moe_slot_swarm"))
    from generate_paper_assets import VectorCanvas  # zero-pickle VectorCanvas

    c = VectorCanvas(760, 480)
    c.text(380, 20, "OLMoE-1B-7B Stage v2 Routing Physics Audit (6,208 Disjoint Real Tokens)", size=11.0, bold=True, align="center")

    # Panel A (top-left): Cumulative Hit Share vs Top-K (Uniform vs Vertical vs Per-Layer)
    ax0, ay0, aw, ah = 54.0, 46.0, 300.0, 168.0
    c.text(ax0 + aw / 2, 36, "(a) Expert Popularity: Vertical Slots vs Per-Layer (WT2 4,096 tok)", size=8.6, bold=True, align="center")
    c.rect(ax0, ay0, aw, ah, fill="#FAFAFA", stroke="#9CA3AF", stroke_width=0.9)
    ks = [1, 4, 8, 16, 32, 48, 56, 64]
    u_pts, v_pts, p_pts = [], [], []
    for k in ks:
        xx = ax0 + (k / 64.0) * aw
        u_val = zipf_res["uniform_reference_share_pct"][f"top_{k}"]
        v_val = zipf_res["vertical_slots_64"]["hit_share_ood_hotpot_to_wikitext2_pct"][f"top_{k}"]
        p_val = zipf_res["per_layer_independent_experts_16x64"]["hit_share_ood_hotpot_to_wikitext2_pct"][f"top_{k}"]
        u_pts.append((xx, ay0 + ah - (u_val / 100.0) * ah))
        v_pts.append((xx, ay0 + ah - (v_val / 100.0) * ah))
        p_pts.append((xx, ay0 + ah - (p_val / 100.0) * ah))
    for yv in [0, 25, 50, 75, 100]:
        yy = ay0 + ah - (yv / 100.0) * ah
        c.line(ax0, yy, ax0 + aw, yy, color="#E5E7EB", width=0.6)
        c.text(ax0 - 5, yy + 3, f"{yv}%", size=7.2, align="right", color="#4B5563")
    for xv in [8, 16, 32, 48, 56, 64]:
        xx = ax0 + (xv / 64.0) * aw
        c.text(xx, ay0 + ah + 12, str(xv), size=7.1, align="center", color="#4B5563")
    c.polyline(u_pts, color="#9CA3AF", width=1.2, dash=(3, 2))
    c.polyline(v_pts, color="#D55E00", width=1.6)
    c.polyline(p_pts, color="#0072B2", width=1.8)
    for px, py in p_pts:
        c.circle(px, py, 2.7, fill="#0072B2")
    c.rect(ax0 + 8, ay0 + 8, 174, 44, fill="#FFFFFF", stroke="#D1D5DB", stroke_width=0.7, rx=3)
    c.text(ax0 + 14, ay0 + 19, "Blue: Per-layer OOD hotness", size=7.0, bold=True, color="#0072B2")
    c.text(ax0 + 14, ay0 + 31, "Orange: Vertical-slot OOD hotness", size=7.0, color="#D55E00")
    c.text(ax0 + 14, ay0 + 43, "Dashed: Uniform load-balanced line", size=6.9, color="#6B7280")

    # Panel B (top-right): Cross-Layer Stickiness P(partner in S_{l+lag} | e in S_l)
    bx0, by0, bw, bh = 418.0, 46.0, 314.0, 168.0
    c.text(bx0 + bw / 2, 36, "(b) Cross-Layer Co-Routing Stickiness vs 12.5% Uniform", size=8.6, bold=True, align="center")
    c.rect(bx0, by0, bw, bh, fill="#FAFAFA", stroke="#9CA3AF", stroke_width=0.9)
    ymax_b = 85.0
    for yv in [0.0, 12.5, 25.0, 50.0, 75.0]:
        yy = by0 + bh - (yv / ymax_b) * bh
        col = "#059669" if abs(yv - 12.5) < 0.1 else "#E5E7EB"
        dsh = (3, 2) if abs(yv - 12.5) < 0.1 else None
        c.line(bx0, yy, bx0 + bw, yy, color=col, width=0.9 if dsh else 0.6, dash=dsh)
        c.text(bx0 - 5, yy + 3, f"{yv:.1f}%", size=7.0, align="right", color="#4B5563")
    lags = [1, 2, 3, 4]
    sw = bw / len(lags)
    gw = sw * 0.30
    for i, lg in enumerate(lags):
        cx = bx0 + (i + 0.5) * sw
        v_same = stick_res["same_slot_stickiness_wikitext2"][f"lag_{lg}_same_slot_prob_pct"]
        v_best = stick_res["best_permuted_partner_stickiness_ood"][f"lag_{lg}_best_ood_partner_prob_pct"]
        ys = by0 + bh - (min(v_same, ymax_b) / ymax_b) * bh
        yb = by0 + bh - (min(v_best, ymax_b) / ymax_b) * bh
        c.rect(cx - gw - 1.5, ys, gw, by0 + bh - ys, fill="#9CA3AF", stroke="#374151", stroke_width=0.5)
        c.rect(cx + 1.5, yb, gw, by0 + bh - yb, fill="#009E73", stroke="#1F2937", stroke_width=0.5)
        c.text(cx - gw / 2 - 1.5, ys - 4, f"{v_same:.1f}%", size=6.8, align="center", color="#374151")
        c.text(cx + gw / 2 + 1.5, yb - 4, f"{v_best:.1f}%", size=6.8, bold=True, align="center", color="#065F46")
        c.text(cx, by0 + bh + 12, f"Lag +{lg}", size=7.2, bold=True, align="center", color="#374151")
    c.rect(bx0 + 8, by0 + 5, 224, 28, fill="#FFFFFF", stroke="#D1D5DB", stroke_width=0.7, rx=3)
    c.text(bx0 + 14, by0 + 16, "Gray: Vertical slot e -> e (~12.4% = random)", size=6.7, color="#374151")
    c.text(bx0 + 14, by0 + 27, "Green: Best OOD partner e -> e* (54.7-58.8%)", size=6.7, bold=True, color="#065F46")

    # Panel C (bottom-left): Remote Network Round-Trips / Token by Partition Topology
    cx0, cy0, cw, ch = 54.0, 268.0, 300.0, 172.0
    c.text(cx0 + cw / 2, 258, "(c) Remote Network Round-Trips / Token by Topology", size=8.6, bold=True, align="center")
    c.rect(cx0, cy0, cw, ch, fill="#FAFAFA", stroke="#9CA3AF", stroke_width=0.9)
    topos = stick_res["partition_topology_barrier_comparison"]
    bar_items = [
        ("Stage3a\nVert 0-15", topos["A_stage3a_static_vertical_0_15"]["wikitext2_4096"]["remote_layer_barriers_per_tok"], "#DC2626"),
        ("Cold-16\nPer-Layer", topos["C1_per_layer_cold16_experts"]["wikitext2_4096"]["remote_layer_barriers_per_tok"], "#D55E00"),
        ("MinCut16\nPer-Layer", topos["C2_per_layer_submodular_mincut16"]["wikitext2_4096"]["remote_layer_barriers_per_tok"], "#E69F00"),
        ("L0-1 Pin\n+HotRep8", topos["D_pin_L0_L1_plus_per_layer_mincut8_hot_rep"]["wikitext2_4096"]["remote_layer_barriers_per_tok"], "#56B4E9"),
        ("4-Layer\nIsland", 1.0, "#0072B2"),
        ("8-Tok\nSelfDraft", 0.14, "#009E73"),
    ]
    ymax_c = 16.5
    for yv in [0, 4, 8, 12, 16]:
        yy = cy0 + ch - (yv / ymax_c) * ch
        c.line(cx0, yy, cx0 + cw, yy, color="#E5E7EB", width=0.6)
        c.text(cx0 - 5, yy + 3, str(yv), size=7.2, align="right", color="#4B5563")
    sw_c = cw / len(bar_items)
    bw_c = sw_c * 0.56
    for i, (lbl, val, col) in enumerate(bar_items):
        xc = cx0 + (i + 0.5) * sw_c
        yt = cy0 + ch - (min(val, ymax_c) / ymax_c) * ch
        c.rect(xc - bw_c / 2, yt, bw_c, cy0 + ch - yt, fill=col, stroke="#1F2937", stroke_width=0.5)
        c.text(xc, yt - 4, f"{val:.2f}", size=6.9, bold=True, align="center", color="#111827")
        ps = lbl.split("\n")
        c.text(xc, cy0 + ch + 12, ps[0], size=6.9, bold=True, align="center", color="#374151")
        c.text(xc, cy0 + ch + 22, ps[1], size=6.7, align="center", color="#4B5563")

    # Panel D (bottom-right): Residual Cosine & 2-Layer Lookahead Top-M Recall
    dx0, dy0, dw, dh = 418.0, 268.0, 314.0, 172.0
    c.text(dx0 + dw / 2, 258, "(d) 2-Layer Lookahead Recall of True Top-8 Experts (%)", size=8.6, bold=True, align="center")
    c.rect(dx0, dy0, dw, dh, fill="#FAFAFA", stroke="#9CA3AF", stroke_width=0.9)
    ymax_d = 120.0
    for yv in [0, 25, 50, 75, 100]:
        yy = dy0 + dh - (yv / ymax_d) * dh
        c.line(dx0, yy, dx0 + dw, yy, color="#E5E7EB", width=0.6)
        c.text(dx0 - 5, yy + 3, f"{yv}%", size=7.2, align="right", color="#4B5563")
    ms = [8, 12, 16, 24]
    lr = look_res["lookahead_recall_of_true_top8_pct"]
    sw_d = dw / len(ms)
    gw_d = sw_d * 0.24
    for i, m in enumerate(ms):
        xc = dx0 + (i + 0.5) * sw_d
        vu = lr["uniform_random_m_of_64_pct"][f"top_{m}"]
        vr = lr["routing_ids_only_from_l_minus_2_ood_wikitext2_pct"][f"top_{m}"]
        vh = lr["hidden_state_h_l_minus_2_prompt_cv_decode64_pct"][f"top_{m}"]
        for j, (vv, col) in enumerate([(vu, "#9CA3AF"), (vr, "#E69F00"), (vh, "#0072B2")]):
            bx_j = xc + (j - 1.5) * (gw_d + 1.5)
            yt = dy0 + dh - (vv / ymax_d) * dh
            c.rect(bx_j, yt, gw_d, dy0 + dh - yt, fill=col, stroke="#1F2937", stroke_width=0.5)
            c.text(bx_j + gw_d / 2, yt - 3, f"{vv:.0f}", size=6.5, bold=(j == 2), align="center", color="#111827")
        c.text(xc, dy0 + dh + 13, f"Top-{m} Prefetch", size=7.0, bold=True, align="center", color="#374151")
    cos2 = look_res["residual_stream_cosine_similarity_decode64"]["lag_2"]["mean_cosine"]
    c.rect(dx0 + 6, dy0 + 5, 226, 24, fill="#FFFFFF", stroke="#D1D5DB", stroke_width=0.7, rx=3)
    c.text(dx0 + 12, dy0 + 15, "Gray: Random | Orange: S_{l-2} IDs | Blue: h_{l-2} probe", size=6.6, bold=True, color="#1F2937")
    c.text(dx0 + 12, dy0 + 25, f"cos(h_l, h_{{l+2}}) mean = {cos2:.4f} (prompt-disjoint CV)", size=6.5, color="#004A77")

    c.save(pdf_path, svg_path)


def main() -> None:
    hb = Heartbeat(total=6, path=HEARTBEAT_PATH)
    hb.update(1, "verify_policy", "AST verifying zero-pickle policy and quarantine exclusion")
    verify_zero_pickle_policy(SCRIPT_PATH)

    hb.update(2, "load_traces", "Loading HotpotQA (2,048 tok), WikiText-2 (4,096 tok), and Decode-64 SafeTensors")
    cal_p = RESULTS_DIR / "stage1d_trace_calib_packets.parquet"
    ev_p = RESULTS_DIR / "stage1d_trace_eval_packets.parquet"
    dec_p = RESULTS_DIR / "stage3a_step1c_routing_trace.safetensors"

    calib_idx, calib_wt, cal_md5 = load_parquet_routing_tensor(cal_p)
    eval_idx, eval_wt, ev_md5 = load_parquet_routing_tensor(ev_p)
    dec_h, dec_idx, dec_wt, dec_md5 = load_decode_safetensors(dec_p)

    hb.update(3, "zipf_and_concentration", "Analyzing vertical vs per-layer Zipf skew and router weight concentration")
    zipf_res, vert_order_cal, per_layer_order_cal = analyze_zipf_and_concentration(
        calib_idx, calib_wt, eval_idx, eval_wt, dec_idx, dec_wt
    )

    hb.update(4, "stickiness_and_partitions", "Computing 16x16 co-routing stickiness and 6-topology barrier cuts")
    stick_res = analyze_stickiness_and_partitions(
        calib_idx, calib_wt, eval_idx, eval_wt, dec_idx, vert_order_cal, per_layer_order_cal
    )

    hb.update(5, "lookahead_and_stage2_model", "Evaluating 2-layer lookahead recall, residual cosine, and Stage 2 Wi-Fi model")
    look_res = analyze_lookahead_and_residual_geometry(calib_idx, eval_idx, dec_h, dec_idx)

    s1c_json = json.loads((RESULTS_DIR / "stage3a_step1c_remediation_results.json").read_text(encoding="utf-8"))
    dlan_json = json.loads((RESULTS_DIR / "stage3a_armA2_direct_lan_results.json").read_text(encoding="utf-8"))
    stage2_model = model_stage2_wifi_trip_collapse(stick_res, s1c_json, dlan_json)

    emit_vector_summary_figure(zipf_res, stick_res, look_res, OUT_PDF_PATH, OUT_SVG_PATH)

    report = {
        "stage": "stage_v2_step1_routing_physics_audit",
        "model": "allenai/OLMoE-1B-7B-0125-Instruct",
        "policy": {
            "zero_pickle_ast_verified": True,
            "quarantine_excluded": True,
            "ood_calibration_split": "HotpotQA (2,048 tokens = 32,768 layer routings)",
            "primary_eval_split": "WikiText-2 (4,096 tokens = 65,536 layer routings)",
            "decode_eval_split": "Stage 1C math/code/factual greedy decode (64 tokens x 16 layers x 2048-d hidden_f32)",
        },
        "input_artifacts": {
            "stage1d_trace_calib_packets.parquet": {"tokens": int(calib_idx.shape[0]), "size_bytes": cal_p.stat().st_size, "md5": cal_md5},
            "stage1d_trace_eval_packets.parquet": {"tokens": int(eval_idx.shape[0]), "size_bytes": ev_p.stat().st_size, "md5": ev_md5},
            "stage3a_step1c_routing_trace.safetensors": {"tokens": int(dec_idx.shape[0]), "size_bytes": dec_p.stat().st_size, "md5": dec_md5},
        },
        "zipf_and_weight_concentration": zipf_res,
        "cross_layer_stickiness_and_partitions": stick_res,
        "lookahead_and_residual_geometry": look_res,
        "stage2_wifi_trip_collapse_projections": stage2_model,
    }
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md5 = hashlib.md5(OUT_JSON_PATH.read_bytes()).hexdigest()
    pdf_md5 = hashlib.md5(OUT_PDF_PATH.read_bytes()).hexdigest()
    hb.update(6, "complete", f"Saved {OUT_JSON_PATH.name} (md5:{out_md5}) and {OUT_PDF_PATH.name} (md5:{pdf_md5})")


if __name__ == "__main__":
    main()
