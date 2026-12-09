import numpy as np
import pytest

from ctc.config import load_config
from ctc.hrir import load_hrirs, sofa_path
from ctc.scene import bubble, place_moving, place_static

CFG = load_config(machine="mac")
FS = CFG["fs"]
HEAD = CFG["demo"]["head"]
need_data = pytest.mark.skipif(not sofa_path(CFG, HEAD).exists(), reason="HRIRs not downloaded")


def _zero_crossings(x):
    return np.count_nonzero(np.diff(np.signbit(x)))


def test_bubble_decays_and_rises_in_pitch():
    x = bubble(FS, 1000.0, damping_scale=0.3, pitch_rise=0.1)
    q = len(x) // 4
    assert np.max(np.abs(x[-q:])) < 0.05 * np.max(np.abs(x[:q]))      # decays
    a, b = x[: len(x) // 8], x[len(x) // 8: len(x) // 4]
    assert _zero_crossings(b) / len(b) > _zero_crossings(a) / len(a)   # pitch goes up


@pytest.fixture(scope="module")
def hset():
    return load_hrirs(CFG, HEAD)


def _lr_db(y):
    return 10 * np.log10(np.sum(y[0] ** 2) / np.sum(y[1] ** 2))


@need_data
def test_static_left_source_is_louder_left(hset):
    x = np.random.default_rng(0).standard_normal(FS // 2)
    assert _lr_db(place_static(x, hset, 70)[0]) > 6
    assert _lr_db(place_static(x, hset, -45)[0]) < -6


@need_data
def test_moving_source_goes_left_to_right(hset):
    x = np.random.default_rng(1).standard_normal(2 * FS)
    y = place_moving(x, hset, [80.0, 0.0, -80.0])
    q = y.shape[1] // 5
    assert _lr_db(y[:, :q]) > 6            # starts on the left
    assert abs(_lr_db(y[:, 2 * q:3 * q])) < 3   # passes the front
    assert _lr_db(y[:, -q:]) < -6          # ends on the right


@need_data
def test_moving_source_at_fixed_angle_equals_static(hset):
    """Overlap-add with a constant path must equal plain convolution (no frame artifacts)."""
    x = np.random.default_rng(2).standard_normal(FS // 4)
    ym = place_moving(x, hset, [30.0, 30.0])
    ys, _ = place_static(x, hset, 30)
    np.testing.assert_allclose(ym, ys, atol=1e-9)
