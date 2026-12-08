"""Load SADIE II HRIRs and build the 2x2 loudspeaker-to-ear plant.

Conventions
-----------
- SADIE azimuth is anticlockwise: positive = LEFT. Left speaker = +az, right = -az (360-az).
- SOFA receiver 0 is the left ear (+y), receiver 1 the right ear.
- Plant matrix index convention: H[ear, speaker, n], ear and speaker both ordered [L, R].
  So H[0, 0] = left speaker -> left ear (ipsilateral, Hi),
     H[0, 1] = right speaker -> left ear (contralateral, Hc), etc.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import sofar

from .config import REPO_ROOT

log = logging.getLogger(__name__)


@dataclass
class HRIRSet:
    head: str
    ir: np.ndarray          # (n_dirs, 2 ears, n_taps)
    fs: float
    az_deg: np.ndarray      # (n_dirs,) in [0, 360)
    el_deg: np.ndarray      # (n_dirs,)


@dataclass
class Plant:
    """2x2 speaker-to-ear impulse responses for one head and one speaker layout."""
    head: str
    H: np.ndarray           # (2 ears, 2 speakers, n_taps), see module docstring
    fs: float
    requested: dict         # {'L': (az, el), 'R': (az, el)} asked for
    used: dict = field(default_factory=dict)   # nearest grid directions actually used

    @property
    def Hi(self):
        """Ipsilateral path, averaged over both sides (symmetric model)."""
        return 0.5 * (self.H[0, 0] + self.H[1, 1])

    @property
    def Hc(self):
        """Contralateral (crosstalk) path, averaged over both sides."""
        return 0.5 * (self.H[0, 1] + self.H[1, 0])


def sofa_path(cfg, head):
    return REPO_ROOT / cfg["hrir"]["sofa_path"].format(head=head)


def load_hrirs(cfg, head):
    """Read one subject's 48 kHz HRIR SOFA file."""
    path = sofa_path(cfg, head)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Download SADIE II {head} into data/ (see README).")
    s = sofar.read_sofa(str(path), verbose=False)
    fs = float(np.squeeze(s.Data_SamplingRate))
    if fs != cfg["fs"]:
        raise ValueError(f"{path.name} is {fs} Hz, config expects {cfg['fs']} Hz")
    pos = np.asarray(s.SourcePosition)
    return HRIRSet(head=head, ir=np.asarray(s.Data_IR, dtype=np.float64), fs=fs,
                   az_deg=np.mod(pos[:, 0], 360.0), el_deg=pos[:, 1])


def _angular_distance_deg(az1, el1, az2, el2):
    """Great-circle angle between directions (degrees)."""
    a1, e1, a2, e2 = map(np.radians, (az1, el1, az2, el2))
    c = np.sin(e1) * np.sin(e2) + np.cos(e1) * np.cos(e2) * np.cos(a1 - a2)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def nearest_direction(hset, az_deg, el_deg=0.0):
    """Index, az and el of the grid point closest to (az, el), plus its angular error."""
    d = _angular_distance_deg(hset.az_deg, hset.el_deg, np.mod(az_deg, 360.0), el_deg)
    i = int(np.argmin(d))   # first match if the grid has duplicates
    return i, float(hset.az_deg[i]), float(hset.el_deg[i]), float(d[i])


def get_hrir(hset, az_deg, el_deg=0.0, max_err_deg=None):
    """(2, n_taps) HRIR [L ear, R ear] for the nearest available direction."""
    i, az, el, err = nearest_direction(hset, az_deg, el_deg)
    msg = f"{hset.head}: requested az={az_deg:g} el={el_deg:g} -> using az={az:g} el={el:g} (err {err:.2f} deg)"
    if max_err_deg is not None and err > max_err_deg:
        log.warning(msg)
    else:
        log.info(msg)
    return hset.ir[i], (az, el, err)


def build_plant(cfg, head, az_left=None, az_right=None, el_deg=None, hset=None):
    """Plant for speakers at az_left (positive) and az_right (negative), default from config.

    Asymmetric pairs (e.g. +10 / -20) simulate a listener shifted sideways.
    """
    g = cfg["geometry"]
    az_left = g["speaker_azimuth_deg"] if az_left is None else az_left
    az_right = -g["speaker_azimuth_deg"] if az_right is None else az_right
    el_deg = g["elevation_deg"] if el_deg is None else el_deg
    hset = hset or load_hrirs(cfg, head)
    max_err = cfg["hrir"].get("max_direction_error_deg")

    hl, used_l = get_hrir(hset, az_left, el_deg, max_err)    # left speaker -> [L ear, R ear]
    hr, used_r = get_hrir(hset, az_right, el_deg, max_err)   # right speaker -> [L ear, R ear]
    H = np.stack([hl, hr], axis=1)                            # (ear, speaker, n)
    return Plant(head=head, H=H, fs=hset.fs,
                 requested={"L": (az_left, el_deg), "R": (az_right, el_deg)},
                 used={"L": used_l, "R": used_r})


def band_energy_db(h, fs, f_lo=200.0, f_hi=4000.0, n_fft=4096):
    """Mean power (dB) of impulse response h over [f_lo, f_hi]."""
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    mag2 = np.abs(np.fft.rfft(h, n_fft)) ** 2
    band = (f >= f_lo) & (f <= f_hi)
    return 10 * np.log10(np.mean(mag2[band]) + 1e-20)


def check_convention(plant):
    """Ipsilateral must be louder than contralateral for both speakers.

    If this fails, the azimuth convention is swapped and so would be the channels.
    Returns (ipsi - contra) level differences in dB for the left and right speaker.
    """
    fs = plant.fs
    H = plant.H
    d_left = band_energy_db(H[0, 0], fs) - band_energy_db(H[1, 0], fs)   # left spk: L ear vs R ear
    d_right = band_energy_db(H[1, 1], fs) - band_energy_db(H[0, 1], fs)  # right spk: R ear vs L ear
    if not (d_left > 0 and d_right > 0):
        raise AssertionError(
            f"{plant.head}: azimuth convention looks swapped "
            f"(left spk ILD {d_left:.1f} dB, right spk ILD {d_right:.1f} dB)")
    return d_left, d_right
