"""Speaker responses of the CTC filters (what the drivers must reproduce), Choueiri's S metrics.

Choueiri (2017, ch. 5) writes the filter as H and the plant as C; here it is the reverse
(filter C[speaker, input, n], plant H[ear, speaker, n]). For a unit input:
  side image, ipsilateral speaker     S_si  = |C[L, L]|
  side image, contralateral speaker   S_siX = |C[R, L]|
  centre image                        S_ci  = |C[L, L] + C[L, R]| / 2
  envelope (worst input of unit energy) S^  = ||C(f)||_2, the largest singular value
     (for mid/side filters = max(|cM|, |cS|): in-phase and out-of-phase responses)
CTC off is C = I: S^ = 0 dB, S_ci = -6 dB.

Report: peak boost of S^ (headroom the input needs), and the dynamic-range reduction
max - min of S^ inside the design band (Choueiri's Figs. 5.11-5.12). Method 1 is the
free-field model of the chapter (eq. 5.15 with our g, tau), so its peak must equal
1/(1 - g) (eq. 5.19): printed as a check. The plant condition number kappa(f) shows where
inversion is ill-conditioned, i.e. where boosts and sensitivity to errors concentrate.

Run from the repo root:  .venv/bin/python scripts/speaker_response.py
Uses filters/ (designed on config design_head) and redesigns on the played head for comparison.
Writes figures/speaker_response.png and results/speaker_response.json.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctc.config import REPO_ROOT, load_config  # noqa: E402
from ctc.design import ms_to_matrix  # noqa: E402
from ctc.hrir import build_plant  # noqa: E402
from ctc.measure import design_filters, smooth_power  # noqa: E402

NAMES = {"m1": "Method 1", "m2": "Method 2"}
COLOR = {"m1": "#257de0", "m2": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DB = lambda x: 20 * np.log10(np.maximum(x, 1e-12))  # noqa: E731


def speaker_metrics(C, n_fft):
    """Choueiri S spectra (linear magnitude) of a filter matrix C[speaker, input, n]."""
    Cf = np.fft.rfft(C, n_fft, axis=-1)
    sv = np.linalg.svd(np.moveaxis(Cf, -1, 0), compute_uv=False)        # (nf, 2)
    return {"S_hat": sv[:, 0], "S_si": np.abs(Cf[0, 0]), "S_siX": np.abs(Cf[1, 0]),
            "S_ci": np.abs(Cf[0, 0] + Cf[0, 1]) / 2}


def smooth_db(f, mag, octaves=1 / 24):
    return 10 * np.log10(smooth_power(f, mag ** 2, octaves) + 1e-24)


def main():
    cfg = load_config()
    fs, n_fft = cfg["fs"], cfg["design"]["analysis_n_fft"]
    p2 = cfg["design"]["method2"]
    band = (p2["band_lo_hz"], p2["band_hi_hz"])
    head, played = cfg["hrir"]["design_head"], cfg["measurement"]["played_design_head"]
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    inb = (f >= band[0]) & (f <= band[1])

    design = json.loads((REPO_ROOT / "filters" / "design.json").read_text())
    if design["design_head"] != head:
        raise SystemExit(f"filters/ were designed on {design['design_head']}, config says {head}: "
                         "run scripts/design_filters.py first")
    C = {head: {"m1": ms_to_matrix(*np.load(REPO_ROOT / "filters" / "method1_fir.npy")),
                "m2": ms_to_matrix(*np.load(REPO_ROOT / "filters" / "method2.npy"))}}
    C[played] = {m: c for m, c in design_filters(cfg, played)[0].items() if m in NAMES}
    g = {head: design["method1"]["g"], played: design_filters(cfg, played)[2]["g"]}

    results = {"created": datetime.now().isoformat(timespec="seconds"), "n_fft": n_fft,
               "design_band_hz": list(band), "note": "dB re. unprocessed input (CTC off: S_hat = 0 dB)",
               "heads": {}}
    S, kappa = {}, {}
    for h in C:
        H = build_plant(cfg, h).H
        sv = np.linalg.svd(np.moveaxis(np.fft.rfft(H, n_fft, axis=-1), -1, 0), compute_uv=False)
        kappa[h] = sv[:, 0] / sv[:, 1]
        ik = int(np.argmax(np.where(inb, kappa[h], 0)))
        res = {"plant_condition_number": {"max_db": round(float(DB(kappa[h][ik])), 1),
                                          "max_freq_hz": round(float(f[ik])),
                                          "median_db_in_band": round(float(np.median(DB(kappa[h][inb]))), 1)}}
        for m in NAMES:
            s = speaker_metrics(C[h][m], n_fft)
            S[h, m] = s
            sh = DB(s["S_hat"])
            ip = int(np.argmax(sh))
            row = {"S_hat_peak_db": round(float(sh[ip]), 1), "S_hat_peak_freq_hz": round(float(f[ip])),
                   "S_hat_min_db_in_band": round(float(sh[inb].min()), 1),
                   "dynamic_range_reduction_db": round(float(sh[inb].max() - sh[inb].min()), 1),
                   "S_ci_peak_db": round(float(DB(s["S_ci"]).max()), 1),
                   "S_ci_peak_freq_hz": round(float(f[int(np.argmax(s["S_ci"]))])),
                   "S_si_peak_db": round(float(DB(s["S_si"]).max()), 1),
                   "S_siX_peak_db": round(float(DB(s["S_siX"]).max()), 1)}
            if m == "m1":
                row["choueiri_1_over_1_minus_g_db"] = round(float(DB(1 / (1 - g[h]))), 1)
                row["g"] = g[h]
            res[NAMES[m]] = row
        results["heads"][h] = res
    with open(REPO_ROOT / "results" / "speaker_response.json", "w") as fj:
        json.dump(results, fj, indent=2)

    # ---- figure: Method 1, Method 2, plant condition number
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "savefig.dpi": 220, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, m in zip(axes, NAMES):
        s, r = S[head, m], results["heads"][head][NAMES[m]]
        ax.axhline(0, color=TEXT2, lw=0.9)
        ax.plot(f, smooth_db(f, S[played, m]["S_hat"]), color=TEXT2, lw=1.4, ls=":")
        ax.plot(f, smooth_db(f, s["S_ci"]), color=COLOR[m], lw=1.3, ls="--")
        ax.plot(f, smooth_db(f, s["S_si"]), color=COLOR[m], lw=1.3, alpha=0.55)
        ax.plot(f, smooth_db(f, s["S_hat"]), color=COLOR[m], lw=2.6)
        ax.axhline(r["S_hat_peak_db"], color=COLOR[m], lw=0.8, ls=(0, (2, 3)))
        rp = results["heads"][played][NAMES[m]]
        fp = r["S_hat_peak_freq_hz"]
        where = (f"DC, repeats every {fs / (2 * design['method1']['tau_samples']) / 1000:.1f} kHz"
                 if m == "m1" else f"{fp / 1000:.2g} kHz")
        ax.set_title(f"{NAMES[m]}: peak S^ {r['S_hat_peak_db']:.1f} dB (KEMAR {rp['S_hat_peak_db']:.1f})\n"
                     f"at {where} · range {r['dynamic_range_reduction_db']:.0f} dB",
                     loc="left", fontsize=10.5)
        ax.set_ylim(-25, 35)
        ax.set_ylabel("Speaker level re. input (dB)" if m == "m1" else "")
    ax = axes[2]
    for h, ls, col in ((head, "-", TEXT), (played, ":", TEXT2)):
        ax.plot(f, smooth_db(f, kappa[h]), color=col, lw=2.0 if ls == "-" else 1.4, ls=ls)
    k = results["heads"][head]["plant_condition_number"]
    ax.set_title(f"Plant condition number κ (sensitivity to errors)\n"
                 f"max {k['max_db']:.0f} dB at {k['max_freq_hz'] / 1000:.2g} kHz · median {k['median_db_in_band']:.0f} dB",
                 loc="left", fontsize=10.5)
    ax.set_ylabel("κ = σ_max / σ_min (dB)")
    ax.set_ylim(0, 40)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(100, 20000)
        ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000, 20000]))
        ax.set_xticklabels(["100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Frequency (Hz)")
        ax.axvspan(100, band[0], color="#f2f2f2", zorder=0, lw=0)
        ax.axvspan(band[1], 20000, color="#f2f2f2", zorder=0, lw=0)
    names = {"D1": "KU100 (D1)", "D2": "KEMAR (D2)"}
    handles = [Line2D([], [], color=TEXT, lw=2.6, label=f"S^ envelope, worst case, {names[head]} filters (in filters/)"),
               Line2D([], [], color=TEXT, lw=1.3, alpha=0.55, label="S_si side image, same-side speaker"),
               Line2D([], [], color=TEXT, lw=1.3, ls="--", label="S_ci centre image"),
               Line2D([], [], color=TEXT2, lw=1.4, ls=":", label=f"S^ with {names[played]} filters (played Dec 11)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=4, frameon=False, fontsize=10)
    fig.subplots_adjust(top=0.74, wspace=0.3)
    fig.suptitle("Speaker responses of the CTC filters (Choueiri's S metrics): 0 dB = CTC off, above = boost the "
                 "drivers must reproduce", x=0.01, y=0.995, ha="left", fontsize=12.5)
    fig.text(0.01, -0.04, f"1/24-octave smoothed for display; peaks and ranges from the unsmoothed response. "
             f"Range = max - min of S^ in the design band {band[0]}–{band[1] // 1000} kHz (dynamic-range reduction). "
             f"Shaded: outside the design band. Method 2 includes the 1/H equalization, so its boosts follow the head's "
             f"notches;\nMethod 1 is the free-field model, S^ peak = 1/(1-g) (Choueiri eq. 5.19). "
             f"κ in dB = 20 log10(σ_max/σ_min) of the 2x2 plant.", fontsize=8.8, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "speaker_response.png")

    print(f"Speaker responses, dB re. input (design band {band[0]}-{band[1]} Hz):")
    for h in C:
        for m in NAMES:
            r = results["heads"][h][NAMES[m]]
            extra = f"  [1/(1-g) = {r['choueiri_1_over_1_minus_g_db']} dB]" if m == "m1" else ""
            print(f"  {h} {NAMES[m]:<9} S^ peak {r['S_hat_peak_db']:>5.1f} dB at {r['S_hat_peak_freq_hz']:>6} Hz, "
                  f"range {r['dynamic_range_reduction_db']:>5.1f} dB, S_ci peak {r['S_ci_peak_db']:>5.1f} dB{extra}")
        k = results["heads"][h]["plant_condition_number"]
        print(f"  {h} plant κ max {k['max_db']} dB at {k['max_freq_hz']} Hz, median {k['median_db_in_band']} dB")
    print("Wrote figures/speaker_response.png and results/speaker_response.json")


if __name__ == "__main__":
    main()
