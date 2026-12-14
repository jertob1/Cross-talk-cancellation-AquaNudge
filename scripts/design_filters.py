"""Design the two CTC filter sets from the design head and write them to filters/.

Outputs
  filters/method1_fir.npy   (2, n) rows [mid, side]: truncated IR of the recursive filters
  filters/method2.npy       (2, n) rows [mid, side]: Schroeder inverse FIR
  filters/design.json       every parameter and derived number used in the report

Run from the repo root:  .venv/bin/python scripts/design_filters.py
Another head without touching the default set (e.g. the D2 filters played on Dec 11):
    .venv/bin/python scripts/design_filters.py --head D2
  -> filters/method1_fir_D2.npy, filters/method2_D2.npy, filters/design_D2.json
"""
import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctc.config import REPO_ROOT, load_config  # noqa: E402
from ctc.design import design_method1, design_method2, gain_report  # noqa: E402
from ctc.hrir import build_plant, check_convention  # noqa: E402


def latency_ms(delay_samples, fs, machines):
    """Modelling delay + one block of buffering, per machine."""
    return {name: round(1000 * (delay_samples + m["block_size"]) / fs, 2)
            for name, m in machines.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--head", help="design head (default: hrir.design_head in config.yaml); "
                                   "a non-default head writes files with a _<head> suffix")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    fs = cfg["fs"]
    d = cfg["design"]
    head = args.head or cfg["hrir"]["design_head"]
    sfx = "" if head == cfg["hrir"]["design_head"] else f"_{head}"
    out_dir = REPO_ROOT / "filters"
    out_dir.mkdir(exist_ok=True)

    plant = build_plant(cfg, head)
    check_convention(plant)
    hi, hc = plant.Hi, plant.Hc

    # ---- Method 1: recursive delay-and-subtract
    p1 = d["method1"]
    m1 = design_method1(hi, hc, fs, p1["band_lo_hz"], p1["band_hi_hz"], H=plant.H)
    cM1, cS1 = m1.fir(p1["fir_taps"])
    np.save(out_dir / f"method1_fir{sfx}.npy", np.stack([cM1, cS1]))
    g1 = gain_report(cM1, cS1, fs, d["analysis_n_fft"])

    # ---- Method 2: Schroeder inverse with 1/H equalization
    p2 = d["method2"]
    m2 = design_method2(hi, hc, fs, p2["n_fft"], p2["band_lo_hz"], p2["band_hi_hz"],
                        p2["rolloff_lo_hz"], p2["rolloff_hi_hz"], p2["floor_db"],
                        p2["tukey_alpha"])
    np.save(out_dir / f"method2{sfx}.npy", np.stack([m2.cM, m2.cS]))
    g2 = gain_report(m2.cM, m2.cS, fs, d["analysis_n_fft"])

    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "fs": fs,
        "design_head": head,
        "directions_used": {k: {"az": v[0], "el": v[1], "err_deg": v[2]}
                            for k, v in plant.used.items()},
        "hrir_distance_note": "SADIE HRIRs measured at 1.2 m; real speakers at "
                              f"{cfg['geometry']['speaker_distance_m']} m",
        "method1": {
            "tau_samples": m1.tau,
            "tau_us": round(1e6 * m1.tau / fs, 1),
            "tau_xcorr_samples": round(m1.tau_xcorr, 3),
            "tau_rounding_error_us": round(1e6 * (m1.tau - m1.tau_xcorr) / fs, 1),
            "tau_broadband_samples": m1.tau_broadband,
            "tau_candidates_residual_db_200_4k": m1.tau_choice,
            "g": round(m1.g, 4),
            "g_db": round(20 * np.log10(m1.g), 2),
            "side_dc_gain_1_over_1_minus_g": round(1 / (1 - m1.g), 3),
            "estimation_band_hz": [p1["band_lo_hz"], p1["band_hi_hz"]],
            "fir_taps": p1["fir_taps"],
            "fir_truncation_error_db": round(m1.truncation_error_db(p1["fir_taps"]), 1),
            "modelling_delay_samples": 0,
            "latency_ms": latency_ms(0, fs, cfg["machines"]),
            **{k: round(v, 2) for k, v in g1.items()},
        },
        "method2": {
            **p2,
            "modelling_delay_samples": m2.delay,
            "modelling_delay_ms": round(1000 * m2.delay / fs, 2),
            "floor_clamped_bins": m2.n_floor_bins,
            "latency_ms": latency_ms(m2.delay, fs, cfg["machines"]),
            **{k: round(v, 2) for k, v in g2.items()},
        },
    }
    with open(out_dir / f"design{sfx}.json", "w") as f:
        json.dump(report, f, indent=2)

    r1, r2 = report["method1"], report["method2"]
    print(f"\nDesign head {head}, speakers +/-{cfg['geometry']['speaker_azimuth_deg']} deg")
    print(f"Method 1: tau = {r1['tau_samples']} samples ({r1['tau_us']} us; xcorr {r1['tau_xcorr_samples']}, "
          f"error {r1['tau_rounding_error_us']} us), g = {r1['g']} ({r1['g_db']} dB)")
    print(f"          tau candidates (residual crosstalk dB): {m1.tau_choice}")
    print(f"          max speaker gain {r1['speaker_gain_db']} dB @ {r1['speaker_gain_freq_hz']:.0f} Hz "
          f"-> input gain {r1['input_gain_db']} dB; latency {r1['latency_ms']} ms")
    print(f"Method 2: N = {p2['n_fft']}, delay {r2['modelling_delay_ms']} ms, "
          f"floor hits {r2['floor_clamped_bins']}")
    print(f"          max speaker gain {r2['speaker_gain_db']} dB @ {r2['speaker_gain_freq_hz']:.0f} Hz "
          f"-> input gain {r2['input_gain_db']} dB; latency {r2['latency_ms']} ms")
    print(f"Wrote {out_dir.relative_to(REPO_ROOT)}/method1_fir{sfx}.npy, method2{sfx}.npy, design{sfx}.json")


if __name__ == "__main__":
    main()
