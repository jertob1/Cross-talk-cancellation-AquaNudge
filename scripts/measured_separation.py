"""Measured channel separation from the Dec 11 KU100 recording, compared with the simulation.

What was recorded: the 30 s water scene (CTC off, Method 1, Method 2, with 2 s gaps) played on
the Pi through the two speakers, recorded at the ears of a Neumann KU100 (D1). The filters
were designed on D2 (KEMAR). See measurement: in config.yaml.

Why system identification: during the scene both channels play at once, so an ear recording
mixes direct sound and crosstalk. But we know exactly what was played: the binaural target d
is rebuilt sample-for-sample (fixed seed). For each method m the ears receive e = E_m d, with
E_m (2 ears x 2 inputs, per frequency) = room plant x filters. We estimate it with the
two-input H1 estimator  E = S_ed S_dd^-1  (Welch cross-spectra), which averages out noise that
is not correlated with d. Separation per ear = |E[ear, other input]| / |E[ear, own input]|,
the same metric as the simulation.

Steps: rebuild d -> align (bulk lag, clock-drift fit, per-segment fractional lag) -> estimate
E per method with coherence masks -> separation curves and band averages -> compare with the
simulated H x C for the head measured (D1) and the design head (D2) -> split-half check ->
estimate the real room plant from all three segments and predict filters designed on D1.

Run from the repo root:  .venv/bin/python scripts/measured_separation.py
Writes figures/measured_vs_simulated.png and results/measured_separation.json.
"""
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctc.config import REPO_ROOT, load_config  # noqa: E402
from ctc.hrir import build_plant  # noqa: E402
from ctc.measure import (apply_matrix, band_separation, cross_spectra, design_filters,  # noqa: E402
                         measure, separation_curves, simulated_E)

NAMES = {"off": "CTC off", "m1": "Method 1", "m2": "Method 2"}
COLOR = {"off": "#8a8a8a", "m1": "#257de0", "m2": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- main

def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cfg = load_config()
    fs, M = cfg["fs"], cfg["measurement"]
    nps = M["nperseg"]
    rel = tuple(M["reliable_band_hz"])

    # ---- 1-3. rebuild what was played, align, estimate E per method (ctc/measure.py)
    meas = measure(cfg)
    f, per = meas["f"], meas["per"]
    C_played, delays, m1_params = meas["C_played"], meas["delays"], meas["m1_params"]
    C_d1, _, m1_d1 = design_filters(cfg, M["head_measured"])
    bulk, drift_ppm, resid = meas["bulk"], meas["drift_ppm"], meas["lag_resid"]
    lr, swapped = meas["channel_check_db"], meas["swapped"]

    # ---- 4. simulated references on the same grid
    sim = {}
    for head in (M["head_measured"], M["played_design_head"]):
        H = build_plant(cfg, head).H
        sim[head] = {m: simulated_E(H, C_played[m], fs, nps) for m in NAMES}

    # ---- 5. room plant from all three segments (inputs = speaker feeds s = C d), what-if D1
    Sxx_t, Syx_t = 0, 0
    for m in NAMES:
        s_feed = apply_matrix(C_played[m], per[m]["x"])[:, delays[m]: delays[m] + per[m]["x"].shape[1]]
        _, Sxx, Syx, _ = cross_spectra(s_feed, per[m]["y"], fs, nps)
        Sxx_t, Syx_t = Sxx_t + Sxx, Syx_t + Syx
    H_room = Syx_t @ np.linalg.inv(Sxx_t)                      # (nf, ear, speaker)
    whatif = {}
    for m in NAMES:
        Cf = simulated_E(np.eye(2)[:, :, None], C_d1[m], fs, nps)   # C_d1 on the grid
        whatif[m] = H_room @ Cf

    # ---- 6. masks, curves, band numbers
    minc = M["min_coherence"]
    results = {"created": datetime.now().isoformat(timespec="seconds"),
               "recording": M["recording"], "head_measured": M["head_measured"],
               "filters_played_designed_on": M["played_design_head"], "method1_played": m1_params,
               "method1_if_designed_on_D1": m1_d1,
               "alignment": {"bulk_offset_s": round(bulk / fs, 4), "clock_drift_ppm": round(drift_ppm, 2),
                             "lag_fit_residual_rms_samples": round(float(np.sqrt(np.mean(resid ** 2))), 3),
                             "lag_mid_samples": {NAMES[m]: round(per[m]["lag_mid"], 2) for m in NAMES}},
               "channel_check_db": round(float(lr), 1), "ears_swapped_in_recording": swapped,
               "reliable_band_hz": list(rel),
               "min_coherence": minc, "methods": {}}
    bands = [rel, (200, 4000), (4000, 12000)]
    for m in NAMES:
        p = per[m]
        mask = (p["coh"] >= minc).all(axis=1)
        p["mask"] = mask
        p["sep"] = separation_curves(f, p["E"])
        p["sep"][:, ~mask] = np.nan
        bnd = lambda E, lo, hi, msk=mask: band_separation(f, E, lo, hi, msk)
        results["methods"][NAMES[m]] = {
            "measured_db_per_ear": {f"{lo}-{hi}": [round(v, 1) for v in bnd(p["E"], lo, hi)] for lo, hi in bands},
            "split_half_db": [[round(v, 1) for v in bnd(Eh, *rel)] for Eh in p["halves"]],
            "simulated_D1_db": {f"{lo}-{hi}": [round(v, 1) for v in band_separation(f, sim["D1"][m], lo, hi)] for lo, hi in bands},
            "simulated_D2_db": {f"{lo}-{hi}": [round(v, 1) for v in band_separation(f, sim["D2"][m], lo, hi)] for lo, hi in bands},
            "room_plant_with_D1_filters_db": {f"{lo}-{hi}": [round(v, 1) for v in band_separation(f, whatif[m], lo, hi, mask)] for lo, hi in bands},
            "median_coherence_reliable_band": [round(float(np.median(p["coh"][(f >= rel[0]) & (f <= rel[1]), e])), 3) for e in (0, 1)],
            "valid_bins_pct_reliable_band": round(100 * float(mask[(f >= rel[0]) & (f <= rel[1])].mean()), 1),
            "median_coherence_by_octave": {f"{lo}-{2 * lo}": [round(float(np.median(p["coh"][(f >= lo) & (f < 2 * lo), e])), 2) for e in (0, 1)]
                                           for lo in (125, 250, 500, 1000, 2000, 4000, 8000)},
        }
    # sensitivity of the measured band average to the coherence threshold (report a range)
    results["threshold_sensitivity_db"] = {
        str(t): {NAMES[m]: round(float(np.mean(band_separation(f, per[m]["E"], *rel,
                                                                 (per[m]["coh"] >= t).all(axis=1)))), 1)
                 for m in NAMES} for t in (0.0, 0.5, 0.7, 0.8)}
    with open(REPO_ROOT / "results" / "measured_separation.json", "w") as fj:
        json.dump(results, fj, indent=2)

    # ---- 7. figure: one panel per method, measured vs simulated
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "savefig.dpi": 220, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    top = cfg["design"]["method2"]["rolloff_hi_hz"]        # Method 2 output ~0 above this: 0/0
    k = f"{rel[0]}-{rel[1]}"
    for ax, m in zip(axes, NAMES):
        ax.axvspan(100, rel[0], color="#f2f2f2", zorder=0, lw=0)
        meas = np.nanmean(per[m]["sep"], axis=0)
        meas[f < rel[0]] = np.nan          # below the reliable band: noise, not shown
        s_d1 = separation_curves(f, sim["D1"][m]).mean(0)
        s_d2 = separation_curves(f, sim["D2"][m]).mean(0)
        if m == "m2":
            s_d1[f >= top] = np.nan
            s_d2[f >= top] = np.nan
            meas[f >= top] = np.nan
        r = results["methods"][NAMES[m]]
        ax.plot(f, s_d2, color=TEXT2, lw=1.4, ls=":", label="simulated, KEMAR (D2): the slides")
        ax.plot(f, s_d1, color=COLOR[m], lw=1.8, ls="--", label="simulated, KU100 (D1)")
        ax.plot(f, meas, color=COLOR[m], lw=2.4, label="measured, real KU100")
        ax.set_title(f"{NAMES[m]}\nmeasured {np.mean(r['measured_db_per_ear'][k]):.0f} · "
                     f"sim KU100 {np.mean(r['simulated_D1_db'][k]):.0f} · sim KEMAR {np.mean(r['simulated_D2_db'][k]):.0f} dB",
                     loc="left", fontsize=10.5)
        ax.set_xscale("log")
        ax.set_xlim(100, 20000)
        ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000, 20000]))
        ax.set_xticklabels(["100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylim(-45, 5)
    axes[0].set_ylabel("Crosstalk re. direct (dB)\nlower = better")
    # one legend for the line styles (colors = method, as in the other figures)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=TEXT, lw=2.4, label="measured, real KU100"),
               Line2D([], [], color=TEXT, lw=1.8, ls="--", label="simulated, KU100 HRIRs (D1)"),
               Line2D([], [], color=TEXT2, lw=1.4, ls=":", label="simulated, KEMAR HRIRs (D2), as on the slides")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=3, frameon=False)
    fig.subplots_adjust(top=0.74)
    fig.suptitle("Channel separation: measured on a real KU100 vs simulated (filters designed on D2, "
                 "speakers ±15°, 0.5 m)", x=0.01, y=0.995, ha="left", fontsize=12.5)
    fig.text(0.01, -0.03, f"Measured: two-input H1 estimate from the 30 s water scene, mean of both ears, "
             f"1/6-octave smoothed; bins with coherence < {minc} hidden. Titles: average {rel[0]}–{rel[1]} Hz. "
             f"Shaded: below {rel[0]} Hz room noise dominates (SNR < 6 dB), measurement not shown. "
             f"Method 2 curves stop at {top / 1000:g} kHz.",
             fontsize=8.8, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "measured_vs_simulated.png")

    # ---- console summary
    print(f"Sequence starts at {bulk / fs:.3f} s in the take; clock drift {drift_ppm:+.1f} ppm "
          f"(lag-fit residual {results['alignment']['lag_fit_residual_rms_samples']} samples rms); "
          f"channel check {lr:+.1f} dB (L input louder at L ear)")
    print(f"\nSeparation, mean of both ears, energy over {rel[0]}-{rel[1]} Hz (dB):")
    print(f"{'':<10}{'measured':>10}{'half 1':>8}{'half 2':>8}{'sim D1':>8}{'sim D2':>8}{'room+D1 filt':>14}{'coh':>7}{'valid%':>8}")
    k = f"{rel[0]}-{rel[1]}"
    for m in NAMES:
        r = results["methods"][NAMES[m]]
        print(f"{NAMES[m]:<10}{np.mean(r['measured_db_per_ear'][k]):>10.1f}"
              f"{np.mean(r['split_half_db'][0]):>8.1f}{np.mean(r['split_half_db'][1]):>8.1f}"
              f"{np.mean(r['simulated_D1_db'][k]):>8.1f}{np.mean(r['simulated_D2_db'][k]):>8.1f}"
              f"{np.mean(r['room_plant_with_D1_filters_db'][k]):>14.1f}"
              f"{np.mean(r['median_coherence_reliable_band']):>7.2f}{r['valid_bins_pct_reliable_band']:>8.0f}")
    print("\nMeasured average vs coherence threshold (dB): " + " | ".join(
        f"{t}: " + ", ".join(f"{k.split()[-1] if k != 'CTC off' else 'off'} {v}" for k, v in row.items())
        for t, row in results["threshold_sensitivity_db"].items()))
    print("\nWrote figures/measured_vs_simulated.png and results/measured_separation.json")


if __name__ == "__main__":
    main()
