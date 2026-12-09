import numpy as np
import pytest
from scipy import signal

from ctc.config import load_config
from ctc.design import design_method1, design_method2, gain_report, ms_to_matrix
from ctc.hrir import build_plant, sofa_path

CFG = load_config(machine="mac")
FS = CFG["fs"]
HEAD = CFG["hrir"]["design_head"]

pytestmark = pytest.mark.skipif(not sofa_path(CFG, HEAD).exists(), reason="design head not downloaded")


@pytest.fixture(scope="module")
def plant():
    return build_plant(CFG, HEAD)


@pytest.fixture(scope="module")
def m1(plant):
    p = CFG["design"]["method1"]
    return design_method1(plant.Hi, plant.Hc, FS, p["band_lo_hz"], p["band_hi_hz"], H=plant.H)


@pytest.fixture(scope="module")
def m2(plant):
    p = CFG["design"]["method2"]
    return design_method2(plant.Hi, plant.Hc, FS, p["n_fft"], p["band_lo_hz"], p["band_hi_hz"],
                          p["rolloff_lo_hz"], p["rolloff_hi_hz"], p["floor_db"], p["tukey_alpha"])


def ear_transfer(H, C, n_fft=16384):
    """E[ear, input, f] = sum_spk H[ear, spk] C[spk, input]."""
    return np.einsum("esk,sik->eik", np.fft.rfft(H, n_fft), np.fft.rfft(C, n_fft))


def test_method1_stable(m1):
    assert 0 < m1.g < 1
    for ch in ("mid", "side"):
        _, a = m1.iir(ch)
        assert np.all(np.abs(np.roots(a)) < 1), f"{ch} filter has a pole outside the unit circle"


def test_method1_tau_plausible(m1):
    # ITD at 15 deg is ~130-150 us = 6-7 samples at 48 kHz
    assert 5 <= m1.tau <= 9
    assert abs(m1.tau - m1.tau_xcorr) < 1          # one of the two integers around the estimate


def test_method1_tau_is_the_better_integer(m1):
    """The chosen tau is the candidate with the least residual crosstalk on the design plant."""
    assert m1.tau == min(m1.tau_choice, key=m1.tau_choice.get)


def test_method1_fir_matches_iir(m1):
    x = np.random.default_rng(0).standard_normal(8000)
    cM, cS = m1.fir(CFG["design"]["method1"]["fir_taps"])
    for c, ch in ((cM, "mid"), (cS, "side")):
        y_iir = signal.lfilter(*m1.iir(ch), x)
        y_fir = signal.fftconvolve(x, c)[: len(x)]
        assert np.max(np.abs(y_iir - y_fir)) < 1e-9


def test_method2_inverts_symmetric_plant(plant, m2):
    """H.C = delayed identity inside the guard band, for the symmetric design plant."""
    p = CFG["design"]["method2"]
    H = np.array([[plant.Hi, plant.Hc], [plant.Hc, plant.Hi]])
    E = ear_transfer(H, ms_to_matrix(m2.cM, m2.cS))
    f = np.fft.rfftfreq(16384, 1 / FS)
    band = (f >= p["band_lo_hz"] * 1.5) & (f <= p["band_hi_hz"] / 1.5)
    assert np.max(np.abs(20 * np.log10(np.abs(E[0, 0][band])))) < 0.1      # flat, unity gain
    assert np.max(20 * np.log10(np.abs(E[0, 1][band]) / np.abs(E[0, 0][band]))) < -60
    assert np.argmax(np.abs(np.fft.irfft(E[0, 0]))) == m2.delay             # modelling delay


def test_gain_report_worst_speaker():
    """Speaker gain = |C_LL| + |C_LR| for a known flat matrix: 0.5*|3+1| + 0.5*|3-1| = 3."""
    cM = np.zeros(64)
    cM[0] = 3.0
    cS = np.zeros(64)
    cS[0] = 1.0
    r = gain_report(cM, cS, FS, 64)
    assert np.isclose(r["speaker_gain_db"], 20 * np.log10(3.0))
