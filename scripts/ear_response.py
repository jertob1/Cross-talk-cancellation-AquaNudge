"""Ear-response coloration of each CTC method: measured on the KU100 vs simulated.

Metrics from Choueiri (2017, ch. 5, "Metrics"), with E = H x C the 2x2 response from the
binaural inputs to the ears (E[f, ear, input]):
  side image, ipsilateral ear   E_si = |E[ear, ear]|               (one channel only)
  centre image                  E_ci = |E[ear, L] + E[ear, R]| / 2  (same signal on both)

Coloration here = how much a method changes the spectrum at the ears compared with plain
stereo playback (CTC off), as in Choueiri's Fig. 5.12 where the ear response is compared with
the plant response C_LL. Dividing by CTC off also cancels what we cannot know in the
measurement: speaker, amp, mic and room response. Each curve is level-aligned (mean 0 dB over
the reliable band) because the demo level-matched the three methods: only the shape matters.
Number per curve: rms deviation from flat (dB) over the band, on a log-frequency grid.

Run from the repo root:  .venv/bin/python scripts/ear_response.py
Writes figures/ear_response_coloration.png and results/ear_response.json.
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
from ctc.hrir import build_plant  # noqa: E402
from ctc.measure import measure, simulated_E, smooth_power  # noqa: E402

NAMES = {"off": "CTC off", "m1": "Method 1", "m2": "Method 2"}
COLOR = {"off": "#8a8a8a", "m1": "#257de0", "m2": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
IMAGES = {"side": "Side image, ipsilateral ear (E_si)", "centre": "Centre image (E_ci)"}


def image_power(E, image):
    """|E_si|^2 or |E_ci|^2 per ear: (2, nf)."""
    if image == "side":
        return np.abs(np.stack([E[:, 0, 0], E[:, 1, 1]])) ** 2
    return np.abs(np.stack([E[:, e, 0] + E[:, e, 1] for e in (0, 1)]) / 2) ** 2


def relative_db(f, E, E_ref, image, weight=None, octaves=1 / 6):
    """Smoothed |image(E)| / |image(E_ref)| in dB, mean of both ears: (nf,)."""
    P, R = image_power(E, image), image_power(E_ref, image)
    return np.mean([10 * np.log10(smooth_power(f, P[e], octaves, weight) /
                                  smooth_power(f, R[e], octaves, weight)) for e in (0, 1)], axis=0)


def log_grid(lo, hi, per_octave=48):
    return np.geomspace(lo, hi, int(np.log2(hi / lo) * per_octave) + 1)


def align_and_score(f, curve, lo, hi):
    """Remove the mean over [lo, hi] (log grid); return aligned curve, rms and peak-to-peak (dB)."""
    g = log_grid(lo, hi)
    v = np.interp(g, f, curve)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return curve, float("nan"), float("nan")
    mean = float(np.mean(v))
    return curve - mean, float(np.sqrt(np.mean((v - mean) ** 2))), float(np.ptp(v))


def main():
    cfg = load_config()
    fs, M = cfg["fs"], cfg["measurement"]
    nps, minc = M["nperseg"], M["min_coherence"]
    rel = tuple(M["reliable_band_hz"])
    wide = (200, 12000)
    top = cfg["design"]["method2"]["rolloff_hi_hz"]

    meas = measure(cfg)
    f, per = meas["f"], meas["per"]
    masks = {m: (per[m]["coh"] >= minc).all(axis=1) for m in NAMES}
    sim = {h: {m: simulated_E(build_plant(cfg, h).H, meas["C_played"][m], fs, nps) for m in NAMES}
           for h in (M["head_measured"], M["played_design_head"])}
    eye = np.broadcast_to(np.eye(2), (len(f), 2, 2))

    results = {"created": datetime.now().isoformat(timespec="seconds"),
               "metric": "rms deviation from flat (dB) of the ear response re. CTC off, level-aligned",
               "filters_designed_on": M["played_design_head"], "head_measured": M["head_measured"],
               "reliable_band_hz": list(rel), "wide_band_hz": list(wide), "min_coherence": minc,
               "images": {}, "simulated_vs_target_rms_db": {}}
    curves = {}
    for image in IMAGES:
        results["images"][image] = {}
        for m in ("m1", "m2"):
            w = masks[m] & masks["off"]
            meas_c = relative_db(f, per[m]["E"], per["off"]["E"], image, w)
            meas_c[f < rel[0]] = np.nan
            meas_c, meas_rms, meas_pp = align_and_score(f, meas_c, *rel)
            row = {"measured": {"rms_db": round(meas_rms, 1), "peak_to_peak_db": round(meas_pp, 1)}}
            curves[image, m, "meas"] = meas_c
            for h in sim:
                c = relative_db(f, sim[h][m], sim[h]["off"], image)
                if m == "m2":
                    c[f >= top] = np.nan
                c_al, r_rms, r_pp = align_and_score(f, c, *rel)
                _, w_rms, w_pp = align_and_score(f, c, *wide)
                row[f"simulated_{h}"] = {"rms_db": round(r_rms, 1), "peak_to_peak_db": round(r_pp, 1),
                                         f"rms_db_{wide[0]}-{wide[1]}": round(w_rms, 1),
                                         f"peak_to_peak_db_{wide[0]}-{wide[1]}": round(w_pp, 1)}
                curves[image, m, h] = c_al
            results["images"][image][NAMES[m]] = row
    # Choueiri's own reference: ear response vs the ideal target (flat, E = I), simulation only
    for h in sim:
        results["simulated_vs_target_rms_db"][h] = {
            NAMES[m]: {img: round(align_and_score(f, relative_db(f, sim[h][m], eye, img), *wide)[1], 1)
                       for img in IMAGES} for m in NAMES}
    with open(REPO_ROOT / "results" / "ear_response.json", "w") as fj:
        json.dump(results, fj, indent=2)

    # ---- figure: rows = image, columns = method
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "savefig.dpi": 220, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharex=True, sharey=True)
    hm, hd = M["head_measured"], M["played_design_head"]
    for r, image in enumerate(IMAGES):
        for c, m in enumerate(("m1", "m2")):
            ax = axes[r, c]
            ax.axvspan(100, rel[0], color="#f2f2f2", zorder=0, lw=0)
            ax.axhline(0, color=TEXT2, lw=0.9)
            ax.plot(f, curves[image, m, hd], color=TEXT2, lw=1.4, ls=":")
            ax.plot(f, curves[image, m, hm], color=COLOR[m], lw=1.8, ls="--")
            ax.plot(f, curves[image, m, "meas"], color=COLOR[m], lw=2.4)
            row = results["images"][image][NAMES[m]]
            ax.set_title(f"{NAMES[m]}, {IMAGES[image].split(' (')[0].lower()}\n"
                         f"rms {rel[0]}–{rel[1] // 1000}k: measured {row['measured']['rms_db']:.1f} · "
                         f"sim KU100 {row[f'simulated_{hm}']['rms_db']:.1f} · "
                         f"sim KEMAR {row[f'simulated_{hd}']['rms_db']:.1f} dB", loc="left", fontsize=10.5)
            ax.set_xscale("log")
            ax.set_xlim(100, 20000)
            ax.set_ylim(-20, 20)
            ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000, 20000]))
            ax.set_xticklabels(["100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
            ax.xaxis.set_minor_locator(NullLocator())
        axes[r, 0].set_ylabel(f"{'Side' if image == 'side' else 'Centre'} image at the ear\n"
                              "re. CTC off (dB)")
    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    handles = [Line2D([], [], color=TEXT, lw=2.4, label="measured, real KU100"),
               Line2D([], [], color=TEXT, lw=1.8, ls="--", label="simulated, KU100 HRIRs (D1)"),
               Line2D([], [], color=TEXT2, lw=1.4, ls=":", label="simulated, KEMAR HRIRs (D2)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False)
    fig.subplots_adjust(top=0.84, hspace=0.38)
    fig.suptitle("Ear-response coloration: change at the ears caused by each method, re. CTC off "
                 "(0 dB = no coloration)", x=0.01, y=0.995, ha="left", fontsize=12.5)
    fig.text(0.01, 0.005, f"Filters designed on D2, as played. Choueiri (2017) metrics: side image = one input only, "
             f"centre image = same signal on both inputs. Mean of both ears, 1/6-octave smoothed, each curve level-aligned\n"
             f"over {rel[0]}–{rel[1]} Hz. Measured: two-input H1 estimate, bins with coherence < {minc} hidden; "
             f"shaded below {rel[0]} Hz: noise, not shown. Method 2 curves stop at {top / 1000:g} kHz.",
             fontsize=8.8, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "ear_response_coloration.png")

    print(f"Ear-response coloration re. CTC off, rms deviation from flat (dB), {rel[0]}-{rel[1]} Hz "
          f"[sim also {wide[0]}-{wide[1]} Hz]:")
    for image in IMAGES:
        for m in ("m1", "m2"):
            row = results["images"][image][NAMES[m]]
            print(f"  {image:<6} {NAMES[m]:<9} measured {row['measured']['rms_db']:>5.1f}   "
                  + "   ".join(f"sim {h} {row[f'simulated_{h}']['rms_db']:>5.1f} "
                             f"[{row[f'simulated_{h}'][f'rms_db_{wide[0]}-{wide[1]}']:.1f}]" for h in sim))
    print("Simulated ear response vs the ideal flat target, rms dB 200-12k:",
          json.dumps(results["simulated_vs_target_rms_db"]))
    print("Wrote figures/ear_response_coloration.png and results/ear_response.json")


if __name__ == "__main__":
    main()
