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
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
from scipy import signal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ctc.config import REPO_ROOT, load_config  # noqa: E402
from ctc.design import design_method1, design_method2, ms_to_matrix  # noqa: E402
from ctc.hrir import build_plant, load_hrirs  # noqa: E402
from ctc.scene import build_scene  # noqa: E402

NAMES = {"off": "CTC off", "m1": "Method 1", "m2": "Method 2"}
COLOR = {"off": "#8a8a8a", "m1": "#257de0", "m2": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- filters and signals

def design_filters(cfg, head):
    """{method: C (2 spk, 2 in, n)} designed on head, plus Method 2's modelling delay."""
    d = cfg["design"]
    plant = build_plant(cfg, head)
    p1, p2 = d["method1"], d["method2"]
    m1 = design_method1(plant.Hi, plant.Hc, cfg["fs"], p1["band_lo_hz"], p1["band_hi_hz"], H=plant.H)
    m2 = design_method2(plant.Hi, plant.Hc, cfg["fs"], p2["n_fft"], p2["band_lo_hz"], p2["band_hi_hz"],
                        p2["rolloff_lo_hz"], p2["rolloff_hi_hz"], p2["floor_db"], p2["tukey_alpha"])
    eye = np.zeros((2, 2, 1))
    eye[0, 0, 0] = eye[1, 1, 0] = 1.0
    C = {"off": eye, "m1": ms_to_matrix(*m1.fir(p1["fir_taps"])), "m2": ms_to_matrix(m2.cM, m2.cS)}
    return C, {"off": 0, "m1": 0, "m2": m2.delay}, {"tau": m1.tau, "g": round(m1.g, 4)}


def apply_matrix(M, x):
    return np.stack([sum(signal.oaconvolve(M[o, i], x[i]) for i in range(2)) for o in range(2)])


# ---------------------------------------------------------------- alignment

def lag_at(rec_mono, ref_mono, rec_pos, ref_pos, win, search):
    """Sub-sample lag of ref[ref_pos:+win] inside rec around rec_pos (+/- search), and peak r."""
    ref = ref_mono[ref_pos:ref_pos + win]
    seg = rec_mono[rec_pos - search:rec_pos + win + search]
    c = np.abs(signal.correlate(seg, ref, mode="valid", method="fft"))
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        y0, y1, y2 = c[k - 1:k + 2]
        frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    r = c[k] / (np.linalg.norm(ref) * np.linalg.norm(seg[k:k + win]) + 1e-20)
    return k - search + frac, float(r)


def fractional_shift(x, delay):
    """Delay x (2, n) by a fractional number of samples (FFT phase shift, circular)."""
    n = x.shape[-1]
    w = 2 * np.pi * np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.exp(-1j * w * delay), n, axis=-1)


# ---------------------------------------------------------------- 2x2 spectral estimation

def cross_spectra(x, y, fs, nperseg):
    """Welch auto/cross spectra: Sxx (nf, 2, 2), Syx (nf, 2, 2), Syy (nf, 2)."""
    _, _, X = signal.stft(x, fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)   # (2, nf, nt)
    f, _, Y = signal.stft(y, fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    Sxx = np.einsum("ift,jft->fij", X, X.conj()) / X.shape[-1]
    Syx = np.einsum("ift,jft->fij", Y, X.conj()) / X.shape[-1]
    Syy = np.einsum("ift,ift->fi", Y, Y.conj()).real / X.shape[-1]
    return f, Sxx, Syx, Syy


def h1_estimate(Sxx, Syx, Syy):
    """E = Syx Sxx^-1 per bin, multiple coherence per output ear, and condition number of Sxx."""
    inv = np.linalg.inv(Sxx)
    E = Syx @ inv
    explained = np.einsum("fij,fjk,fik->fi", Syx, inv, Syx.conj()).real   # diag(Syx Sxx^-1 Sxy)
    coh = np.clip(explained / (Syy + 1e-30), 0, 1)
    return E, coh, np.linalg.cond(Sxx)


def separation_curves(f, E, octaves=1 / 6):
    """Smoothed crosstalk/direct (dB) per ear (2, nf) from E (nf, ear, input)."""
    def smooth(P):
        cs = np.concatenate([[0], np.cumsum(P)])
        lo = np.searchsorted(f, f * 2 ** (-octaves / 2))
        hi = np.maximum(np.searchsorted(f, f * 2 ** (octaves / 2), side="right"), lo + 1)
        return (cs[hi] - cs[lo]) / (hi - lo)
    out = []
    for ear, other in ((0, 1), (1, 0)):
        out.append(10 * np.log10(smooth(np.abs(E[:, ear, other]) ** 2) /
                                 (smooth(np.abs(E[:, ear, ear]) ** 2) + 1e-30) + 1e-30))
    return np.array(out)


def band_separation(f, E, lo, hi, mask=None):
    """Energy-based separation per ear over [lo, hi] (same definition as the simulation)."""
    b = (f >= lo) & (f <= hi)
    if mask is not None:
        b &= mask
    if not np.any(b):
        return [float("nan"), float("nan")]
    return [float(10 * np.log10(np.sum(np.abs(E[b, ear, other]) ** 2) / np.sum(np.abs(E[b, ear, ear]) ** 2)))
            for ear, other in ((0, 1), (1, 0))]


def simulated_E(H, C, fs, nperseg):
    """H x C on the same frequency grid as the measurement (nf, ear, input)."""
    n = int(2 ** np.ceil(np.log2(H.shape[-1] + C.shape[-1])))
    E = np.einsum("esk,sik->kei", np.fft.rfft(H, n), np.fft.rfft(C, n))
    fq = np.fft.rfftfreq(n, 1 / fs)
    f = np.fft.rfftfreq(nperseg, 1 / fs)
    re = np.stack([[np.interp(f, fq, E[:, e, i].real) for i in range(2)] for e in range(2)])
    im = np.stack([[np.interp(f, fq, E[:, e, i].imag) for i in range(2)] for e in range(2)])
    return np.moveaxis(re + 1j * im, -1, 0)


# ---------------------------------------------------------------- main

def main():
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    cfg = load_config()
    fs, M = cfg["fs"], cfg["measurement"]
    nps = M["nperseg"]
    rel = tuple(M["reliable_band_hz"])

    # ---- 1. rebuild exactly what was played
    pcfg = copy.deepcopy(cfg)
    pcfg["demo"].update(M["played_demo"])
    d, _ = build_scene(pcfg, load_hrirs(pcfg, pcfg["demo"]["head"]), REPO_ROOT)
    C_played, delays, m1_params = design_filters(cfg, M["played_design_head"])
    C_d1, _, m1_d1 = design_filters(cfg, M["head_measured"])

    rec, rfs = sf.read(str(Path(M["recording"]).expanduser()))
    if rfs != fs:
        raise SystemExit(f"recording is {rfs} Hz, expected {fs} Hz (use the raw take)")
    rec = rec.T
    rec_mono, d_mono = rec.sum(0), d.sum(0)
    seg_n, trim = int(M["segment_s"] * fs), int(M["trim_s"] * fs)

    # ---- 2. alignment: bulk lag, then clock drift from many local lags
    x = d_mono[: seg_n]
    c = np.abs(signal.correlate(rec_mono[: (M["segments"][-1][1] + 40) * fs], x, mode="valid", method="fft"))
    bulk = int(np.argmax(c))
    win, step = 6 * fs, 2 * fs
    pts = []     # (segment index, time in recording (s), lag)
    for si, (m, start) in enumerate(M["segments"]):
        for t in range(trim, seg_n - win - trim, step):
            lag, r = lag_at(rec_mono, d_mono, bulk + start * fs + t, t, win, 400)
            if r > 0.1:
                pts.append((si, (bulk + start * fs + t) / fs, lag))
    pts = np.array(pts)
    # lag = intercept[segment] + slope * time  (one drift slope, one offset per method)
    A = np.zeros((len(pts), len(M["segments"]) + 1))
    A[np.arange(len(pts)), pts[:, 0].astype(int)] = 1
    A[:, -1] = pts[:, 1]
    coef, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    slope = coef[-1]                                   # samples of lag per second
    resid = pts[:, 2] - A @ coef
    drift_ppm = 1e6 * slope / fs

    # ---- 3. per method: undo drift and lag, estimate E = room x filter
    per = {}
    for si, (m, start) in enumerate(M["segments"]):
        a = bulk + start * fs
        seg = rec[:, a - 2000: a + seg_n + 2000]
        t_mid = (a + seg_n / 2) / fs
        lag_mid = coef[si] + slope * t_mid
        # remove drift: time-stretch so the lag is constant, then remove the mid lag
        n_new = int(round(seg.shape[1] * (1 - slope / fs)))
        seg = signal.resample(seg, n_new, axis=-1)
        seg = fractional_shift(seg, -(lag_mid + 2000))[:, :seg_n]
        y, xin = seg[:, trim:seg_n - trim], d[:, trim:seg_n - trim]
        f, Sxx, Syx, Syy = cross_spectra(xin, y, fs, nps)
        E, coh, cond = h1_estimate(Sxx, Syx, Syy)
        half = y.shape[1] // 2
        Eh = [h1_estimate(*cross_spectra(xin[:, s], y[:, s], fs, nps)[1:])[0]
              for s in (slice(0, half), slice(half, None))]
        per[m] = dict(E=E, coh=coh, cond=cond, halves=Eh, lag_mid=float(lag_mid),
                      y=y, x=xin)

    # channel order check: with CTC off, input L must reach ear L more than ear R (1-4 kHz)
    b14 = (f >= 1000) & (f <= 4000)
    Eoff = per["off"]["E"]
    lr = 10 * np.log10(np.sum(np.abs(Eoff[b14, 0, 0]) ** 2) / np.sum(np.abs(Eoff[b14, 1, 0]) ** 2))
    swapped = bool(lr < 0)
    if swapped:   # recording ch 1 = right ear: swap the ear (output) rows everywhere
        print(f"Recording ears are swapped (L input {lr:+.1f} dB at L ear vs R ear): swapping channels.")
        for p in per.values():
            p["E"], p["coh"], p["y"] = p["E"][:, ::-1], p["coh"][:, ::-1], p["y"][::-1]
            p["halves"] = [Eh[:, ::-1] for Eh in p["halves"]]
        lr = -lr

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
