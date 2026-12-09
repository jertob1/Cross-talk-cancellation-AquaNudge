"""CTC filter design: Method 1 (recursive delay-and-subtract) and Method 2 (Schroeder inverse).

Both methods use the mid/side (sum/difference) form:
    M = L + R,   S = L - R
    sM = cM * M, sS = cS * S          (one filter per channel)
    sL = (sM + sS) / 2,  sR = (sM - sS) / 2

Why it works: the symmetric plant H = [[Hi, Hc], [Hc, Hi]] has eigenvectors [1, 1] and
[1, -1], with eigen-filters (Hi + Hc) for mid and (Hi - Hc) for side. So the ears get
    e_M = (Hi + Hc) cM M,    e_S = (Hi - Hc) cS S,
and the 2x2 matrix inversion becomes two scalar inversions:
    perfect CTC: cM = 1 / (Hi + Hc),  cS = 1 / (Hi - Hc).

Equivalent 2x2 filter matrix (C[speaker, input], order [L, R]):
    C = 1/2 [[cM + cS, cM - cS],
             [cM - cS, cM + cS]]
"""
from dataclasses import dataclass

import numpy as np
from scipy import signal


# ---------------------------------------------------------------- helpers

def _pad(h, n):
    out = np.zeros(n)
    out[: len(h)] = h
    return out


def _bandpass(x, fs, lo, hi, order=4):
    """Zero-phase band-pass, so filtering does not shift the delay we estimate."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def band_rms_ratio(num, den, fs, f_lo, f_hi, n_fft=8192):
    """sqrt(band energy of num / band energy of den)."""
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    band = (f >= f_lo) & (f <= f_hi)
    en = np.sum(np.abs(np.fft.rfft(num, n_fft))[band] ** 2)
    ed = np.sum(np.abs(np.fft.rfft(den, n_fft))[band] ** 2)
    return float(np.sqrt(en / ed))


def onset_index(h, thresh_db=-20.0):
    """First sample where |h| reaches thresh_db below its peak."""
    a = np.abs(h)
    return int(np.argmax(a >= a.max() * 10 ** (thresh_db / 20)))


def ms_to_matrix(cM, cS):
    """(2 speakers, 2 inputs, n) filter matrix from mid/side filters."""
    return 0.5 * np.array([[cM + cS, cM - cS], [cM - cS, cM + cS]])


def gain_report(cM, cS, fs, n_fft):
    """Peak gains of a mid/side filter pair (see gain_report_matrix)."""
    return gain_report_matrix(ms_to_matrix(cM, cS), fs, n_fft)


def gain_report_matrix(C, fs, n_fft):
    """Peak gains of a 2x2 filter matrix C[speaker, input, n].

    matrix_gain: max over f of the largest singular value of C(f), the largest gain for any
        input of unit energy (for mid/side filters: max(|CM|, |CS|)).
    speaker_gain: max over f and speakers of |C[s, L]| + |C[s, R]|, the exact worst case for
        ONE speaker when both inputs are full-scale sines with the worst phase. Use it for headroom.
    """
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    Cf = np.fft.rfft(C, n_fft, axis=-1)                       # (2, 2, nf)
    mat = np.linalg.svd(np.moveaxis(Cf, -1, 0), compute_uv=False)[:, 0]
    spk = (np.abs(Cf[:, 0]) + np.abs(Cf[:, 1])).max(axis=0)   # worst speaker per bin
    im, isp = int(np.argmax(mat)), int(np.argmax(spk))
    spk_db = 20 * np.log10(spk[isp])
    return {
        "matrix_gain_db": float(20 * np.log10(mat[im])),
        "matrix_gain_freq_hz": float(f[im]),
        "speaker_gain_db": float(spk_db),
        "speaker_gain_freq_hz": float(f[isp]),
        # global input attenuation so a full-scale input cannot clip the amp
        "input_gain_db": float(-np.ceil(max(spk_db, 0.0))),
    }


# ---------------------------------------------------------------- Method 1

@dataclass
class Method1:
    """Hc ~ g z^-tau Hi  ->  cM = 1/(1 + g z^-tau),  cS = 1/(1 - g z^-tau)."""
    tau: int            # samples (integer: one feedback tap)
    g: float
    tau_xcorr: float    # fractional estimate (samples) from cross-correlation
    tau_broadband: int  # cross-check: full-band cross-correlation lag (samples)
    fs: float
    tau_choice: dict = None   # {candidate tau: residual crosstalk dB} when chosen on the plant

    def iir(self, channel):
        """(b, a) for scipy.signal.lfilter. channel: 'mid' or 'side'."""
        a = np.zeros(self.tau + 1)
        a[0] = 1.0
        a[self.tau] = self.g if channel == "mid" else -self.g
        return np.array([1.0]), a

    def fir(self, n_taps):
        """Truncated impulse responses (cM, cS) for the FFT convolution engine."""
        imp = np.zeros(n_taps)
        imp[0] = 1.0
        return tuple(signal.lfilter(*self.iir(ch), imp) for ch in ("mid", "side"))

    def truncation_error_db(self, n_taps):
        """Energy of the IIR tail beyond n_taps, re. total (dB). Analytic: g^(2k) series."""
        k = n_taps // self.tau        # number of feedback taps that fit
        return float(max(20 * (k + 1) * np.log10(self.g), -300.0))  # clip: float noise floor


def method1_residual_db(H, tau, g, fs, band_lo, band_hi, n_fft=8192):
    """Mean crosstalk re. direct (dB, both ears, energy over the band) of Method 1 on plant H."""
    m = Method1(tau=tau, g=g, tau_xcorr=float(tau), tau_broadband=tau, fs=fs)
    C = ms_to_matrix(*m.fir(1024))
    E = np.einsum("esk,sik->eik", np.fft.rfft(H, n_fft), np.fft.rfft(C, n_fft))
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    b = (f >= band_lo) & (f <= band_hi)
    return float(np.mean([10 * np.log10(np.sum(np.abs(c[b]) ** 2) / np.sum(np.abs(d[b]) ** 2))
                          for d, c in ((E[0, 0], E[0, 1]), (E[1, 1], E[1, 0]))]))


def design_method1(hi, hc, fs, band_lo, band_hi, H=None, choose_band=(200, 4000)):
    """Estimate tau (interaural delay) and g (crosstalk level) from Hi and Hc.

    tau must be an integer (one feedback tap). If the design plant H (2, 2, n) is given, the
    two integers around the fractional estimate are both tried and the one leaving less
    crosstalk on H over choose_band is kept. Plain rounding can pick the wrong one: on D1 the
    estimate is 7.58, rounding gives 8, but 7 cancels 2-4 dB better (left/right paths of the
    real head differ by about 1 sample, so the half-sample rounding error adds up at one ear).
    """
    n = 4096                                     # pad so the band-pass has room to ring
    a = _bandpass(_pad(hi, n), fs, band_lo, band_hi)
    b = _bandpass(_pad(hc, n), fs, band_lo, band_hi)
    xc = signal.correlate(b, a, mode="full")
    lags = signal.correlation_lags(len(b), len(a), mode="full")
    k = int(np.argmax(xc))                       # same polarity: positive peak
    y0, y1, y2 = xc[k - 1], xc[k], xc[k + 1]     # parabolic interpolation -> sub-sample
    tau_frac = lags[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    if tau_frac < 1:
        raise ValueError(f"tau estimate {tau_frac:.2f} samples is not a positive delay")

    g = band_rms_ratio(hc, hi, fs, band_lo, band_hi)
    if not g < 1:
        raise ValueError(f"g = {g:.3f} >= 1: recursive filters would be unstable")

    tau, choice = int(round(tau_frac)), None
    if H is not None:
        cands = sorted({int(np.floor(tau_frac)), int(np.ceil(tau_frac))} - {0})
        choice = {t: round(method1_residual_db(H, t, g, fs, *choose_band), 2) for t in cands}
        tau = min(choice, key=choice.get)

    xb = signal.correlate(hc, hi, mode="full")
    lb = signal.correlation_lags(len(hc), len(hi), mode="full")
    return Method1(tau=tau, g=g, tau_xcorr=float(tau_frac),
                   tau_broadband=int(lb[np.argmax(xb)]), fs=fs, tau_choice=choice)


# ---------------------------------------------------------------- Method 2

def band_window(f, lo_stop, lo_pass, hi_pass, hi_stop):
    """1 in [lo_pass, hi_pass], raised-cosine (log-frequency) to 0 at lo_stop / hi_stop."""
    w = np.zeros_like(f)
    w[(f >= lo_pass) & (f <= hi_pass)] = 1.0
    lo = (f > lo_stop) & (f < lo_pass)
    x = np.log(f[lo] / lo_stop) / np.log(lo_pass / lo_stop)
    w[lo] = 0.5 - 0.5 * np.cos(np.pi * x)
    hi = (f > hi_pass) & (f < hi_stop)
    x = np.log(hi_stop / f[hi]) / np.log(hi_stop / hi_pass)
    w[hi] = 0.5 - 0.5 * np.cos(np.pi * x)
    return w


def guarded_inverse(D, floor_db):
    """1/D, with |D| clamped from below at floor_db re. max|D| (phase kept)."""
    floor = 10 ** (floor_db / 20) * np.max(np.abs(D))
    mag = np.abs(D)
    clamped = mag < floor
    Dg = D.copy()
    Dg[clamped] = floor * np.exp(1j * np.angle(D[clamped]))
    return 1.0 / Dg, int(np.count_nonzero(clamped))


@dataclass
class Method2:
    cM: np.ndarray
    cS: np.ndarray
    delay: int          # modelling delay (samples)
    n_floor_bins: dict  # how many bins hit the floor, per channel (report: should be ~0)
    fs: float


def design_method2(hi, hc, fs, n_fft, band_lo, band_hi, rolloff_lo, rolloff_hi,
                   floor_db, tukey_alpha):
    """Exact per-frequency inverse of the symmetric plant, band-limited to the driver range.

    FFT -> W/(Hi +/- Hc) -> IFFT -> circular shift by n_fft/2 (makes it causal) -> window.
    """
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    Hi = np.fft.rfft(hi, n_fft)
    Hc = np.fft.rfft(hc, n_fft)
    W = band_window(f, rolloff_lo, band_lo, band_hi, min(rolloff_hi, fs / 2))
    win = signal.windows.tukey(n_fft, tukey_alpha)
    delay = n_fft // 2

    out, n_floor = {}, {}
    for name, D in (("mid", Hi + Hc), ("side", Hi - Hc)):
        inv, n_floor[name] = guarded_inverse(D, floor_db)
        c = np.fft.irfft(W * inv, n_fft)
        out[name] = np.roll(c, delay) * win
    return Method2(cM=out["mid"], cS=out["side"], delay=delay, n_floor_bins=n_floor, fs=fs)

