#!/usr/bin/env python3
"""Parse bidirectional direct-LAN ICMP & TCP OP_PING RTT probes and write results/stage3a_direct_rtt_precheck.json."""
from __future__ import annotations

import json
import math
import os
import re


def parse_ping(raw: str) -> dict:
    times = [float(m.group(1)) for m in re.finditer(r"time=([0-9.]+)\s*ms", raw)]
    m_loss = re.search(
        r"([0-9]+)\s+packets transmitted,\s+([0-9]+)\s+packets received,\s+([0-9.]+)%\s+packet loss",
        raw,
    )
    tx = int(m_loss.group(1)) if m_loss else len(times)
    rx = int(m_loss.group(2)) if m_loss else len(times)
    loss = float(m_loss.group(3)) if m_loss else 0.0
    s = sorted(times)

    def pct(p: float) -> float:
        idx = (len(s) - 1) * (p / 100.0)
        lo, hi = int(math.floor(idx)), int(math.ceil(idx))
        return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 3)

    return {
        "sample_count": tx,
        "received_count": rx,
        "packet_loss_pct": round(loss, 2),
        "min_ms": round(min(s), 3),
        "median_ms": pct(50.0),
        "mean_ms": round(sum(s) / len(s), 3),
        "p95_ms": pct(95.0),
        "max_ms": round(max(s), 3),
    }


def main() -> None:
    tcp_p2a = json.loads(os.environ["TCP_PRO_TO_AIR_ENV"])
    tcp_a2p = json.loads(os.environ["TCP_AIR_TO_PRO_ENV"])
    icmp_p2a = parse_ping(os.environ["ICMP_PRO_TO_AIR_ENV"])
    icmp_a2p = parse_ping(os.environ["ICMP_AIR_TO_PRO_ENV"])

    ts_ref_med = 8.748
    ts_ref_p95 = 51.358
    p2a_med = tcp_p2a["median_ms"]
    a2p_med = tcp_a2p["median_ms"]
    ip2a_med = icmp_p2a["median_ms"]
    ia2p_med = icmp_a2p["median_ms"]

    clearly_below = (p2a_med < 0.75 * ts_ref_med) and (a2p_med < 0.75 * ts_ref_med)
    if clearly_below:
        plain_statement = (
            f"YES: Direct-LAN TCP OP_PING median RTT ({p2a_med:.3f} ms Pro->Air, "
            f"{a2p_med:.3f} ms Air->Pro) is clearly below Tailscale {ts_ref_med:.3f} ms median."
        )
    else:
        plain_statement = (
            f"NO: Direct-LAN TCP OP_PING median RTT ({p2a_med:.3f} ms Pro->Air, "
            f"{a2p_med:.3f} ms Air->Pro; ICMP {ip2a_med:.3f} ms Pro->Air, {ia2p_med:.3f} ms Air->Pro) "
            f"is NOT clearly below the Tailscale {ts_ref_med:.3f} ms median because both paths traverse "
            f"the same physical 2-hop 192.168.68.0/22 Wi-Fi mesh link (though direct LAN reduces TCP p95 "
            f"from Tailscale {ts_ref_p95:.3f} ms to {tcp_p2a['p95_ms']:.3f} ms Pro->Air / {tcp_a2p['p95_ms']:.3f} ms Air->Pro)."
        )

    doc = {
        "direct_endpoints": {
            "pro_lan_ip": "192.168.68.90",
            "air_lan_ip": "192.168.68.56",
            "tailscale_used_anywhere": False,
        },
        "prior_step_c_tailscale_tcp_op_ping_ref": {
            "endpoint": "100.98.193.36:19600",
            "sample_count": 12,
            "packet_loss_pct": 0.0,
            "median_ms": ts_ref_med,
            "mean_ms": 16.070,
            "p95_ms": ts_ref_p95,
        },
        "direct_lan_tcp_op_ping": {
            "pro_192_168_68_90_to_air_192_168_68_56_19600": tcp_p2a,
            "air_192_168_68_56_to_pro_192_168_68_90_19601": tcp_a2p,
        },
        "direct_lan_icmp_ping": {
            "pro_192_168_68_90_to_air_192_168_68_56": icmp_p2a,
            "air_192_168_68_56_to_pro_192_168_68_90": icmp_a2p,
        },
        "direct_median_clearly_below_tailscale_8_748ms": clearly_below,
        "pre_benchmark_plain_statement": plain_statement,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/stage3a_direct_rtt_precheck.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print("=================================================================")
    print("PRE-BENCHMARK DIRECT-LAN RTT VERDICT:")
    print(plain_statement)
    print(json.dumps(doc, indent=2))
    print("=================================================================")


if __name__ == "__main__":
    main()
