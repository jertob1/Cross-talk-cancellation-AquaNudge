"""Simulated results for the report: separation, ear-response coloration, filter effort.

Simulation only, no recording. The filters designed on KEMAR (D2, filters/*_D2.npy, the
set played in class) are combined with SADIE II HRIRs at +/-15 deg:
    E = H_eval x C      (2 ears x 2 binaural inputs, per frequency)
for three evaluation heads: D2 (the design head, best case), D1 (KU100, another dummy head)
and H4 (a human subject).

Figures (figures/sim_*.png) and numbers (results/simulated_results.json):
  separation   crosstalk relative to direct sound per ear, energy over a band (lower is better)
  coloration   Choueiri's E_si (side image, ipsilateral ear) and E_ci (centre image), divided
               by CTC off and level-aligned; summed up as the rms deviation from flat (dB)
  effort       Choueiri's S metrics of the filters (speaker level relative to the input) and
               the condition number of the plant

Run from the repo root (after scripts/design_filters.py):
    .venv/bin/python scripts/simulated_results.py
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
from ctc.analysis import smooth_power  # noqa: E402

DESIGN = "D2"
HEADS = {"D2": "KEMAR (D2): design head", "D1": "KU100 (D1): another dummy head",
         "H4": "Human (H4): a real listener's head"}
NAMES = {"off": "CTC off", "m1": "Method 1", "m2": "Method 2"}
COLOR = {"off": "#8a8a8a", "m1": "#257de0", "m2": "#f47230"}
STYLE = {"off": ":", "m1": "-", "m2": "--"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BANDS = [(200, 4000), (4000, 12000)]          # separation bands; first = headline number
COLOR_BAND = (200, 4000)                      # coloration rms band
N_FFT = 16384
DB = lambda x: 20 * np.log10(np.maximum(x, 1e-12))  # noqa: E731


# ---------------------------------------------------------------- helpers

def load_filters():
    fdir = REPO_ROOT / "filters"
    design = json.loads((fdir / f"design_{DESIGN}.json").read_text())
    eye = np.zeros((2, 2, 1))
    eye[0, 0, 0] = eye[1, 1, 0] = 1.0
    return design, {"off": eye,
                    "m1": ms_to_matrix(*np.load(fdir / f"method1_fir_{DESIGN}.npy")),
                    "m2": ms_to_matrix(*np.load(fdir / f"method2_{DESIGN}.npy"))}


def response(H, C):
    """E[f, ear, input] = H x C."""
    return np.einsum("esk,sik->kei", np.fft.rfft(H, N_FFT), np.fft.rfft(C, N_FFT))


def band_sep(f, E, lo, hi):
    b = (f >= lo) & (f <= hi)
    return [float(10 * np.log10(np.sum(np.abs(E[b, e, o]) ** 2) / np.sum(np.abs(E[b, e, e]) ** 2)))
            for e, o in ((0, 1), (1, 0))]


def sep_curve(f, E):
    """Crosstalk relative to direct sound (dB), 1/6-octave smoothed, mean of both ears."""
    return np.mean([10 * np.log10(smooth_power(f, np.abs(E[:, e, o]) ** 2) /
                                  smooth_power(f, np.abs(E[:, e, e]) ** 2))
                    for e, o in ((0, 1), (1, 0))], axis=0)


def image_power(E, image):
    if image == "side":
        return np.abs(np.stack([E[:, 0, 0], E[:, 1, 1]])) ** 2
    return np.abs(np.stack([E[:, e, 0] + E[:, e, 1] for e in (0, 1)]) / 2) ** 2


def coloration(f, E, E_off, image):
    """How much a method changes the image at the ears compared with CTC off (dB).

    Smoothed |image(E)| / |image(E_off)|, mean of both ears, level-aligned over COLOR_BAND
    on a log-frequency grid. Returns (curve, rms, peak-to-peak)."""
    P, R = image_power(E, image), image_power(E_off, image)
    c = np.mean([10 * np.log10(smooth_power(f, P[e]) / smooth_power(f, R[e])) for e in (0, 1)], axis=0)
    g = np.geomspace(*COLOR_BAND, int(np.log2(COLOR_BAND[1] / COLOR_BAND[0]) * 48) + 1)
    v = np.interp(g, f, c)
    m = float(np.mean(v))
    return c - m, float(np.sqrt(np.mean((v - m) ** 2))), float(np.ptp(v))


def style_freq_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(100, 20000)
    ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000, 5000, 10000, 20000]))
    ax.set_xticklabels(["100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.xaxis.set_minor_locator(NullLocator())


# ---------------------------------------------------------------- main

def main():
    np.seterr(divide="ignore", invalid="ignore")   # Method 2 is 0 above its band: log(0) shows as a gap
    cfg = load_config()
    fs = cfg["fs"]
    top = cfg["design"]["method2"]["rolloff_hi_hz"]          # Method 2 outputs about nothing above this
    band2 = (cfg["design"]["method2"]["band_lo_hz"], cfg["design"]["method2"]["band_hi_hz"])
    design, C = load_filters()
    f = np.fft.rfftfreq(N_FFT, 1 / fs)
    plants = {h: build_plant(cfg, h).H for h in HEADS}
    E = {h: {m: response(plants[h], C[m]) for m in NAMES} for h in HEADS}

    res = {"created": datetime.now().isoformat(timespec="seconds"),
           "filters": f"designed on {DESIGN} (filters/design_{DESIGN}.json)",
           "speakers_deg": cfg["geometry"]["speaker_azimuth_deg"],
           "separation_db_per_ear": {}, "coloration_rms_db": {}, "speaker_response": {}}

    # ---- separation
    for h in HEADS:
        res["separation_db_per_ear"][h] = {
            NAMES[m]: {f"{lo}-{hi}": [round(v, 1) for v in band_sep(f, E[h][m], lo, hi)] for lo, hi in BANDS}
            for m in NAMES}

    # ---- coloration
    col = {}
    for h in HEADS:
        res["coloration_rms_db"][h] = {}
        for m in ("m1", "m2"):
            row = {}
            for image in ("side", "centre"):
                c, rms, pp = coloration(f, E[h][m], E[h]["off"], image)
                if m == "m2":
                    c[f >= top] = np.nan
                col[h, m, image] = c
                row[image] = {"rms_db": round(rms, 1), "peak_to_peak_db": round(pp, 1)}
            res["coloration_rms_db"][h][NAMES[m]] = row

    # ---- filter effort (depends only on the filters, except the condition number)
    inb = (f >= band2[0]) & (f <= band2[1])
    S = {}
    for m in ("m1", "m2"):
        Cf = np.fft.rfft(C[m], N_FFT, axis=-1)
        sv = np.linalg.svd(np.moveaxis(Cf, -1, 0), compute_uv=False)
        S[m] = {"S_hat": sv[:, 0], "S_si": np.abs(Cf[0, 0]), "S_ci": np.abs(Cf[0, 0] + Cf[0, 1]) / 2}
        sh = DB(S[m]["S_hat"])
        ip = int(np.argmax(sh))
        res["speaker_response"][NAMES[m]] = {
            "S_hat_peak_db": round(float(sh[ip]), 1), "S_hat_peak_freq_hz": round(float(f[ip])),
            "dynamic_range_reduction_db": round(float(sh[inb].max() - sh[inb].min()), 1),
            "S_ci_peak_db": round(float(DB(S[m]["S_ci"]).max()), 1)}
    res["speaker_response"]["Method 1"]["one_over_1_minus_g_db"] = round(float(DB(1 / (1 - design["method1"]["g"]))), 1)
    sv = np.linalg.svd(np.moveaxis(np.fft.rfft(plants[DESIGN], N_FFT, axis=-1), -1, 0), compute_uv=False)
    kappa = sv[:, 0] / sv[:, 1]
    ik = int(np.argmax(np.where(inb, kappa, 0)))
    res["speaker_response"]["plant_condition_number_D2"] = {
        "max_db": round(float(DB(kappa[ik])), 1), "max_freq_hz": round(float(f[ik])),
        "median_db_in_band": round(float(np.median(DB(kappa[inb]))), 1)}

    with open(REPO_ROOT / "results" / "simulated_results.json", "w") as fj:
        json.dump(res, fj, indent=2)

    # ---- figures
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "savefig.dpi": 220, "savefig.bbox": "tight"})
    k = f"{BANDS[0][0]}-{BANDS[0][1]}"

    # 1. separation: one panel per evaluation head
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), sharey=True)
    for ax, h in zip(axes, HEADS):
        ax.axvspan(*BANDS[0], color="#f1eff8", zorder=0, lw=0)
        for m in NAMES:
            c = sep_curve(f, E[h][m])
            if m == "m2":
                c[f >= top] = np.nan
            avg = np.mean(res["separation_db_per_ear"][h][NAMES[m]][k])
            ax.plot(f, c, color=COLOR[m], ls=STYLE[m], lw=2.2, label=f"{NAMES[m]} ({avg:.0f} dB avg)")
        ax.set_title(HEADS[h], loc="left", fontsize=11)
        ax.legend(loc="lower right", frameon=False, fontsize=9.5)
        style_freq_axis(ax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylim(-50, 5)
    axes[0].set_ylabel("Crosstalk re. direct (dB)\nlower = better")
    fig.suptitle(f"Simulated channel separation, filters designed on KEMAR (D2), speakers at ±15°",
                 x=0.01, y=1.02, ha="left", fontsize=12.5)
    fig.text(0.01, -0.06, f"SADIE II HRIRs; mean of both ears, 1/6-octave smoothed. Shaded: averaged band "
             f"{BANDS[0][0]} Hz–{BANDS[0][1] // 1000} kHz. Method 2 stops at {top / 1000:g} kHz where its filters fade out.",
             fontsize=9, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "sim_separation.png")
    plt.close(fig)

    # 2. coloration: rows = image, columns = method; one line per evaluation head
    hstyle = {"D2": (":", TEXT2, 1.6), "D1": ("--", None, 1.8), "H4": ("-", None, 2.3)}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=True)
    for r, image in enumerate(("side", "centre")):
        for cidx, m in enumerate(("m1", "m2")):
            ax = axes[r, cidx]
            ax.axhline(0, color=TEXT2, lw=0.9)
            for h, (ls, colr, lw) in hstyle.items():
                ax.plot(f, col[h, m, image], color=colr or COLOR[m], ls=ls, lw=lw)
            rms = " · ".join(f"{h} {res['coloration_rms_db'][h][NAMES[m]][image]['rms_db']:.1f}" for h in HEADS)
            title = "side image, ipsilateral ear (E_si)" if image == "side" else "centre image (E_ci)"
            ax.set_title(f"{NAMES[m]}, {title}\nrms {COLOR_BAND[0]} Hz–{COLOR_BAND[1] // 1000} kHz: {rms} dB",
                         loc="left", fontsize=10.5)
            style_freq_axis(ax)
            ax.set_ylim(-20, 20)
            if r == 1:
                ax.set_xlabel("Frequency (Hz)")
        axes[r, 0].set_ylabel("Ear response re. CTC off (dB)")
    handles = [Line2D([], [], color=TEXT2, ls=":", lw=1.6, label="KEMAR (D2), design head"),
               Line2D([], [], color=TEXT, ls="--", lw=1.8, label="KU100 (D1)"),
               Line2D([], [], color=TEXT, ls="-", lw=2.3, label="Human (H4)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=3, frameon=False)
    fig.subplots_adjust(top=0.84, hspace=0.35)
    fig.suptitle("Simulated ear-response coloration: change at the ears caused by each method, "
                 "re. CTC off (0 dB = no coloration)", x=0.01, y=0.995, ha="left", fontsize=12.5)
    fig.text(0.01, 0.0, f"Choueiri (2017) metrics: side image = one input only, centre image = same signal on both "
             f"inputs. Mean of both ears, 1/6-octave smoothed, each curve level-aligned over "
             f"{COLOR_BAND[0]}–{COLOR_BAND[1]} Hz. Filters designed on D2.", fontsize=9, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "sim_ear_response.png")
    plt.close(fig)

    # 3. filter effort: Method 1, Method 2, plant condition number
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, m in zip(axes, ("m1", "m2")):
        r = res["speaker_response"][NAMES[m]]
        ax.axhline(0, color=TEXT2, lw=0.9)
        ax.plot(f, 10 * np.log10(smooth_power(f, S[m]["S_ci"] ** 2, 1 / 24)), color=COLOR[m], lw=1.3, ls="--")
        ax.plot(f, 10 * np.log10(smooth_power(f, S[m]["S_si"] ** 2, 1 / 24)), color=COLOR[m], lw=1.3, alpha=0.55)
        ax.plot(f, 10 * np.log10(smooth_power(f, S[m]["S_hat"] ** 2, 1 / 24)), color=COLOR[m], lw=2.6)
        where = "DC" if r["S_hat_peak_freq_hz"] < 50 else f"{r['S_hat_peak_freq_hz']} Hz"
        ax.set_title(f"{NAMES[m]}: peak Ŝ {r['S_hat_peak_db']:.1f} dB at {where}\n"
                     f"dynamic-range reduction {r['dynamic_range_reduction_db']:.0f} dB", loc="left", fontsize=10.5)
        ax.set_ylim(-25, 30)
        ax.set_ylabel("Speaker level re. input (dB)" if m == "m1" else "")
    kk = res["speaker_response"]["plant_condition_number_D2"]
    axes[2].plot(f, 10 * np.log10(smooth_power(f, kappa ** 2, 1 / 24)), color=TEXT, lw=2.0)
    axes[2].set_title(f"KEMAR plant condition number κ\nmax {kk['max_db']:.0f} dB at {kk['max_freq_hz']} Hz · "
                      f"median {kk['median_db_in_band']:.0f} dB", loc="left", fontsize=10.5)
    axes[2].set_ylabel("κ = σ_max / σ_min (dB)")
    axes[2].set_ylim(0, 40)
    for ax in axes:
        style_freq_axis(ax)
        ax.set_xlabel("Frequency (Hz)")
        ax.axvspan(100, band2[0], color="#f2f2f2", zorder=0, lw=0)
        ax.axvspan(band2[1], 20000, color="#f2f2f2", zorder=0, lw=0)
    handles = [Line2D([], [], color=TEXT, lw=2.6, label="Ŝ envelope (worst case)"),
               Line2D([], [], color=TEXT, lw=1.3, alpha=0.55, label="S_si side image, same-side speaker"),
               Line2D([], [], color=TEXT, lw=1.3, ls="--", label="S_ci centre image")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(top=0.74, wspace=0.3)
    fig.suptitle("Filter effort: speaker responses of the CTC filters designed on KEMAR (Choueiri's S metrics), "
                 "0 dB = CTC off", x=0.01, y=0.995, ha="left", fontsize=12.5)
    fig.text(0.01, -0.04, f"1/24-octave smoothed for display; peaks from the unsmoothed response. Dynamic-range "
             f"reduction = max - min of Ŝ in the design band {band2[0]} Hz–{band2[1] // 1000} kHz (unshaded). "
             f"Method 1 peak = 1/(1-g) = {res['speaker_response']['Method 1']['one_over_1_minus_g_db']} dB.",
             fontsize=9, color=TEXT2)
    fig.savefig(REPO_ROOT / "figures" / "sim_filter_effort.png")
    plt.close(fig)

    # ---- console summary
    print(f"Separation, mean of both ears, {k} Hz (dB):")
    for h in HEADS:
        print(f"  {h}: " + ", ".join(f"{NAMES[m]} {np.mean(res['separation_db_per_ear'][h][NAMES[m]][k]):.1f}"
                                    for m in NAMES))
    print(f"Coloration rms re. CTC off, {COLOR_BAND[0]}-{COLOR_BAND[1]} Hz (dB): side / centre")
    for h in HEADS:
        print(f"  {h}: " + ", ".join(f"{NAMES[m]} {res['coloration_rms_db'][h][NAMES[m]]['side']['rms_db']}"
                                    f" / {res['coloration_rms_db'][h][NAMES[m]]['centre']['rms_db']}"
                                    for m in ("m1", "m2")))
    print("Filter effort:", json.dumps(res["speaker_response"]))
    print("Wrote figures/sim_separation.png, sim_ear_response.png, sim_filter_effort.png, "
          "results/simulated_results.json")


if __name__ == "__main__":
    main()
