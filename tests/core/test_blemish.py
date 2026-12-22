# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for building a blemish from the bad pixels that recur in several scans."""

import h5py
import numpy as np
import pytest
import tifffile

from pysimplemask.core import SimpleMaskModel
from pysimplemask.core.blemish import (
    build_blemish,
    detect_bad_pixels,
    save_blemish,
    vote_bad_pixels,
)

NUM_FRAMES, H, W = 64, 96, 128
HOT = (20, 30)        # counts steadily, far above its neighbours
DEAD = (48, 80)       # never counts
FLICKER = (70, 100)   # counts in bursts
BRAGG = (10, 110)     # bright in the first scan only: the sample, not the detector
PERSISTENT = [HOT, DEAD, FLICKER]


def _scan(tmp_path, name, rate, seed, bragg=False):
    """Write a scan of Poisson frames at ``rate`` photons per pixel per frame,
    with the detector's three bad pixels."""
    rng = np.random.default_rng(seed)
    frames = rng.poisson(rate, (NUM_FRAMES, H, W)).astype(np.uint16)
    frames[:, HOT[0], HOT[1]] = rng.poisson(50 * rate + 5, NUM_FRAMES)
    frames[:, DEAD[0], DEAD[1]] = 0
    frames[:, FLICKER[0], FLICKER[1]] = 0
    frames[::8, FLICKER[0], FLICKER[1]] = max(8, int(8 * rate))
    if bragg:
        frames[:, BRAGG[0], BRAGG[1]] = rng.poisson(40 * rate, NUM_FRAMES)
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = frames
    return str(path)


@pytest.fixture
def scans(tmp_path):
    return [
        _scan(tmp_path, "a.h5", rate=8.0, seed=0, bragg=True),
        _scan(tmp_path, "b.h5", rate=3.0, seed=1),
        # too dim to tell a dead pixel: 3 photons a pixel in the whole scan
        _scan(tmp_path, "c.h5", rate=0.05, seed=2),
    ]


def _pixels(mask):
    return sorted(zip(*np.nonzero(mask)))


# ── vote_bad_pixels ──────────────────────────────────────────────────────────


def test_vote_needs_enough_scans_and_a_majority_of_those_with_a_say():
    #                 always  once   half   dead: 2 scans could tell, 8 could not
    bad = np.array([10,     1,     5,     2])
    good = np.array([0,     9,     5,     0])
    assert vote_bad_pixels(bad, good).tolist() == [True, False, True, True]
    assert vote_bad_pixels(bad, good, min_votes=3).tolist() == [True, False, True, False]
    assert vote_bad_pixels(bad, good, min_fraction=0.6).tolist() == [
        True, False, False, True
    ]


def test_single_vote_is_not_enough_by_default():
    assert not vote_bad_pixels(np.array([1]), np.array([0]))[0]
    assert vote_bad_pixels(np.array([1]), np.array([0]), min_votes=1)[0]


# ── detect_bad_pixels ────────────────────────────────────────────────────────


def test_detect_finds_every_kind_of_bad_pixel_in_one_scan(scans):
    m = SimpleMaskModel()
    assert m.read_data(scans[0], num_frames=0)
    bad, alive = detect_bad_pixels(m, box_size=32)
    assert _pixels(bad) == sorted(PERSISTENT + [BRAGG])
    assert not (bad & alive).any()
    assert alive.sum() == H * W - 4


def test_detect_in_rings_finds_what_a_gradient_hides_from_the_boxes(tmp_path):
    # intensity falling steeply from the beam: a box spans a wide range of it,
    # so a pixel at half of its ring's level is ordinary there
    yy, xx = np.indices((H, W))
    radius = np.hypot(yy - H / 2, xx - W / 2)
    rate = 400.0 / (1.0 + (radius / 6.0) ** 2)
    frames = np.random.default_rng(4).poisson(rate, (16, H, W)).astype(np.uint16)
    weak = (H // 2 + 12, W // 2 + 9)
    frames[:, weak[0], weak[1]] //= 2
    path = tmp_path / "saxs.h5"
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = frames
    m = SimpleMaskModel()
    assert m.read_data(str(path), num_frames=0)
    m.update_parameters({"beam_center_x": W / 2, "beam_center_y": H / 2})

    bad, _ = detect_bad_pixels(m, num_rings=0, temporal=False)
    assert not bad[weak]
    bad, _ = detect_bad_pixels(m, num_rings=60, temporal=False)
    assert bad[weak]


def test_detect_without_the_temporal_test_misses_the_flicker(scans):
    m = SimpleMaskModel()
    assert m.read_data(scans[1], num_frames=0)
    bad, _ = detect_bad_pixels(m, box_size=32, temporal=False)
    assert _pixels(bad) == sorted([HOT, DEAD])


def test_detect_on_a_file_without_frames_skips_the_temporal_test(tmp_path, caplog):
    path = str(tmp_path / "image.tif")
    image = np.random.default_rng(3).poisson(200, (H, W)).astype(np.uint16)
    image[HOT] = 60000
    tifffile.imwrite(path, image)
    m = SimpleMaskModel()
    assert m.read_data(path, beamline="NativeFiles")
    bad, _ = detect_bad_pixels(m, box_size=32)
    assert _pixels(bad) == [HOT]
    assert "no temporal test" in caplog.text


def test_empty_pixel_of_a_dim_scan_has_no_say(scans):
    m = SimpleMaskModel()
    assert m.read_data(scans[2], num_frames=0)
    bad, alive = detect_bad_pixels(m, box_size=32)
    assert not bad[DEAD] and not alive[DEAD]


# ── build_blemish ────────────────────────────────────────────────────────────


def test_build_keeps_what_recurs_and_drops_the_one_off(scans):
    result = build_blemish(scans, box_size=32)
    assert _pixels(result["new_bad"]) == sorted(PERSISTENT)
    assert _pixels(~result["blemish"]) == sorted(PERSISTENT)
    assert result["bad_votes"][BRAGG] == 1 and result["good_votes"][BRAGG] == 2
    # the dim scan could not tell that the dead pixel is dead: 2 votes of 2
    assert result["bad_votes"][DEAD] == 2 and result["good_votes"][DEAD] == 0
    assert result["bad_votes"][HOT] == 3


def test_build_starts_from_an_existing_blemish(scans, tmp_path):
    start = np.ones((H, W), dtype=bool)
    start[HOT] = False
    start[0, :5] = False
    start_path = str(tmp_path / "start.tif")
    save_blemish(start_path, start)

    result = build_blemish(scans, box_size=32, blemish=start_path)
    # the pixel that was already masked is not found again, and stays masked
    assert _pixels(result["new_bad"]) == sorted([DEAD, FLICKER])
    assert not result["blemish"][HOT] and not result["blemish"][0, :5].any()
    assert (~result["blemish"]).sum() == 6 + 2


def test_build_with_one_vote_takes_a_single_scan_at_its_word(scans):
    result = build_blemish(scans[:1], box_size=32, min_votes=1)
    assert _pixels(result["new_bad"]) == sorted(PERSISTENT + [BRAGG])


def test_build_needs_as_many_scans_as_votes(scans):
    with pytest.raises(ValueError, match="cannot give the 2 votes"):
        build_blemish(scans[:1])


def test_build_rejects_scans_of_another_shape(scans, tmp_path):
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["/entry/data/data"] = np.ones((8, 32, 32), dtype=np.uint16)
    with pytest.raises(ValueError, match="has shape"):
        build_blemish(scans[:1] + [str(other)])


def test_build_reports_a_scan_that_does_not_load(scans, tmp_path):
    with pytest.raises(RuntimeError, match="failed to load"):
        build_blemish(scans[:1] + [str(tmp_path / "missing.h5")])


def test_saved_blemish_is_read_back_by_the_mask_file_worker(scans, tmp_path):
    result = build_blemish(scans, box_size=32)
    path = str(tmp_path / "blemish.tif")
    save_blemish(path, result["blemish"])

    m = SimpleMaskModel()
    assert m.read_data(scans[0], num_frames=0)
    m.mask_evaluate("mask_blemish", fname=path, key=None)
    m.mask_apply("mask_blemish")
    assert _pixels(~m.mask) == sorted(PERSISTENT)
