import numpy as np
import pytest

from ctc.config import load_config
from ctc.hrir import build_plant, check_convention, load_hrirs, nearest_direction, sofa_path

CFG = load_config(machine="mac")
HEADS = [CFG["hrir"]["design_head"], CFG["hrir"]["eval_head"]]


def _have(head):
    return sofa_path(CFG, head).exists()


@pytest.mark.parametrize("head", HEADS)
def test_left_ear_louder_for_left_speaker(head):
    if not _have(head):
        pytest.skip(f"{head} SOFA not downloaded")
    plant = build_plant(CFG, head)
    d_left, d_right = check_convention(plant)
    # at 15 deg the ILD over 200 Hz-4 kHz should be clearly positive
    assert d_left > 1 and d_right > 1


@pytest.mark.parametrize("head", HEADS)
def test_design_directions_exist(head):
    if not _have(head):
        pytest.skip(f"{head} SOFA not downloaded")
    hset = load_hrirs(CFG, head)
    az = CFG["geometry"]["speaker_azimuth_deg"]
    for a in (az, -az):
        _, used_az, used_el, err = nearest_direction(hset, a, 0)
        assert err < 1e-6, f"{head}: +/-{az} deg not on grid (nearest {used_az}, {used_el})"


def test_right_speaker_maps_to_345():
    if not _have(HEADS[0]):
        pytest.skip("design head not downloaded")
    plant = build_plant(CFG, HEADS[0])
    assert np.isclose(plant.used["R"][0], 345.0)
    assert np.isclose(plant.used["L"][0], 15.0)
