"""Measured 2x2 ear responses from a recording of the demo on a dummy head.

What was recorded: the demo sequence (CTC off, Method 1, Method 2, 2 s gaps) played through
the two speakers and recorded at the ears of a dummy head. See measurement: in config.yaml.

Why system identification: during the scene both channels play at once, so an ear recording
mixes direct sound and crosstalk. But we know exactly what was played: the binaural target d
is rebuilt sample-for-sample (fixed seed). For each method m the ears receive e = E_m d, with
E_m (2 ears x 2 inputs, per frequency) = room plant x filters. We estimate it with the
two-input H1 estimator  E = S_ed S_dd^-1  (Welch cross-spectra), which averages out noise that
is not correlated with d.

Index convention: E[f, ear, input], ears and inputs ordered [L, R].
"""
import copy
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from ctc.config import REPO_ROOT
from ctc.design import design_method1, design_method2, ms_to_matrix
from ctc.hrir import build_plant, load_hrirs
from ctc.scene import build_scene

METHODS = ("off", "m1", "m2")


# ---------------------------------------------------------------- filters and signals

def design_filters(cfg, head):
    """{method: C (2 spk, 2 in, n)} designed on head, Method 2's modelling delay, M1 params."""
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
    """y[o] = sum_i M[o, i] * x[i] (convolution)."""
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


def smooth_power(f, P, octaves=1 / 6, weight=None):
    """Fractional-octave average of a power spectrum P (nf,). weight (0/1) skips masked bins."""
    w = np.ones_like(P) if weight is None else weight.astype(float)
    cs = np.concatenate([[0], np.cumsum(np.nan_to_num(P) * w)])
    cw = np.concatenate([[0], np.cumsum(w)])
    lo = np.searchsorted(f, f * 2 ** (-octaves / 2))
    hi = np.maximum(np.searchsorted(f, f * 2 ** (octaves / 2), side="right"), lo + 1)
    n = cw[hi] - cw[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


def separation_curves(f, E, octaves=1 / 6):
    """Smoothed crosstalk/direct (dB) per ear (2, nf) from E (nf, ear, input)."""
    out = []
    for ear, other in ((0, 1), (1, 0)):
        out.append(10 * np.log10(smooth_power(f, np.abs(E[:, ear, other]) ** 2, octaves) /
                                 (smooth_power(f, np.abs(E[:, ear, ear]) ** 2, octaves) + 1e-30) + 1e-30))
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


# ---------------------------------------------------------------- the measurement itself

def measure(cfg):
    """Rebuild what was played, align the recording, estimate E per method.

    Returns a dict with f, per[method] = {E, coh, cond, halves, lag_mid, y, x}, the played
    filters (C_played, delays, m1_params) and alignment info. Ear rows are already swapped
    back if the recording had them reversed (checked with CTC off).
    """
    fs, M = cfg["fs"], cfg["measurement"]
    nps = M["nperseg"]

    # 1. rebuild exactly what was played
    pcfg = copy.deepcopy(cfg)
    pcfg["demo"].update(M["played_demo"])
    d, _ = build_scene(pcfg, load_hrirs(pcfg, pcfg["demo"]["head"]), REPO_ROOT)
    C_played, delays, m1_params = design_filters(cfg, M["played_design_head"])

    rec, rfs = sf.read(str(Path(M["recording"]).expanduser()))
    if rfs != fs:
        raise SystemExit(f"recording is {rfs} Hz, expected {fs} Hz (use the raw take)")
    rec = rec.T
    rec_mono, d_mono = rec.sum(0), d.sum(0)
    seg_n, trim = int(M["segment_s"] * fs), int(M["trim_s"] * fs)

    # 2. alignment: bulk lag, then clock drift from many local lags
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

    # 3. per method: undo drift and lag, estimate E = room x filter
    per = {}
    f = None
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
        per[m] = dict(E=E, coh=coh, cond=cond, halves=Eh, lag_mid=float(lag_mid), y=y, x=xin)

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

    return dict(f=f, per=per, C_played=C_played, delays=delays, m1_params=m1_params,
                bulk=bulk, drift_ppm=1e6 * slope / fs, lag_resid=resid,
                channel_check_db=float(lr), swapped=swapped)
