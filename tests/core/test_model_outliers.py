# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Headless model tests for the photon-statistics and temporal outlier methods."""

from unittest.mock import patch

import h5py
import numpy as np
import pytest

from pysimplemask.core import SimpleMaskModel

NUM_FRAMES, H, W = 64, 96, 128
HOT = (20, 30)        # counts steadily, far above its neighbours
DEAD = (48, 80)       # never counts
FLICKER = (70, 100)   # the mean of its neighbours, but in bursts


def _frames(seed=0):
    rng = np.random.default_rng(seed)
    frames = rng.poisson(8.0, (NUM_FRAMES, H, W)).astype(np.uint16)
    frames[:, HOT[0], HOT[1]] = rng.poisson(200.0, NUM_FRAMES)
    frames[:, DEAD[0], DEAD[1]] = 0
    frames[:, FLICKER[0], FLICKER[1]] = 0
    frames[::8, FLICKER[0], FLICKER[1]] = 64
    return frames


@pytest.fixture
def model(make_hdf):
    m = SimpleMaskModel()
    assert m.read_data(make_hdf(_frames(), name="scan.h5"), num_frames=0)
    # a centre on the detector, so that the q-rings are rings
    m.update_parameters({"beam_center_x": W / 2, "beam_center_y": H / 2})
    return m


def _pixels(zero_loc):
    return sorted(zip(*np.asarray(zero_loc).tolist()))


def test_averaged_frames_is_the_loaded_range(model):
    assert model.averaged_frames() == NUM_FRAMES


def test_poisson_rings_flag_hot_and_dead_but_not_the_flicker(model):
    saxs1d, zero_loc = model.compute_saxs1d(method="poisson", cutoff=5.0, num=12)
    # the flickering pixel has the mean of its ring: only the frames tell
    assert _pixels(zero_loc) == [HOT, DEAD]
    assert saxs1d.shape[0] == 5
    assert np.allclose(saxs1d[1], 8.0, rtol=0.05)   # mean counts per frame


def test_poisson_boxes_flag_hot_and_dead(model):
    _, zero_loc = model.compute_adjacent_saxs1d(
        method="poisson", cutoff=5.0, box_size=32
    )
    assert _pixels(zero_loc) == [HOT, DEAD]


def test_poisson_needs_more_frames_to_find_what_fewer_cannot(model):
    # told that the image is one frame, 8 photons: an empty pixel is likely
    _, zero_loc = model.compute_saxs1d(
        method="poisson", cutoff=5.0, num=12, num_frames=1
    )
    assert _pixels(zero_loc) == [HOT]


def test_temporal_rings_flag_the_flicker(model):
    saxs1d, zero_loc = model.compute_saxs1d(
        method="temporal", cutoff=5.0, num=12, num_blocks=16
    )
    # the hot pixel counts steadily, the dead one not at all: neither is here
    assert _pixels(zero_loc) == [FLICKER]
    assert saxs1d.shape[0] == 5 and saxs1d.shape[1] > 0
    assert np.all(np.diff(saxs1d[0]) > 0)           # q of the rings
    assert np.median(saxs1d[1]) == pytest.approx(1.0, abs=0.2)


def test_temporal_boxes_flag_the_flicker(model):
    saxs1d, zero_loc = model.compute_adjacent_saxs1d(
        method="temporal", cutoff=5.0, box_size=32
    )
    assert _pixels(zero_loc) == [FLICKER]
    assert saxs1d.shape == (5, 12)                  # 3 x 4 boxes
    assert saxs1d[0].tolist() == list(range(12))


def test_temporal_boxes_keep_to_the_region(model):
    region = np.zeros((H, W), dtype=bool)
    region[:40, :60] = True                         # holds HOT only
    _, zero_loc = model.compute_adjacent_saxs1d(
        method="temporal", cutoff=5.0, box_size=32, region=region
    )
    assert _pixels(zero_loc) == []


def test_temporal_outliers_can_be_applied_as_a_mask(model):
    _, zero_loc = model.compute_saxs1d(method="temporal", cutoff=5.0, num=12)
    model.mask_evaluate("mask_outlier", zero_loc=zero_loc)
    model.mask_apply("mask_outlier")
    assert not model.mask[FLICKER]
    assert model.mask.sum() == H * W - 1
    # a masked pixel is no longer tested
    _, zero_loc = model.compute_saxs1d(method="temporal", cutoff=5.0, num=12)
    assert _pixels(zero_loc) == []


def test_frames_are_read_once_for_the_same_blocks(model):
    with patch.object(
        model.dset, "get_block_sums", wraps=model.dset.get_block_sums
    ) as spy:
        model.compute_saxs1d(method="temporal", num=12)
        model.compute_adjacent_saxs1d(method="temporal", box_size=32)
        assert spy.call_count == 1
        model.compute_saxs1d(method="temporal", num=12, num_blocks=8)
        assert spy.call_count == 2


def test_loading_another_file_drops_the_blocks(model, make_hdf):
    model.compute_saxs1d(method="temporal", num=12)
    assert model._block_sums is not None
    assert model.read_data(make_hdf(_frames(1), name="other.h5"), num_frames=0)
    assert model._block_sums is None


def test_photon_statistics_need_the_frame_count(tmp_path):
    # an XPCS result holds a mean image, not the frames it was averaged from
    path = str(tmp_path / "result.hdf")
    with h5py.File(path, "w") as f:
        f["/xpcs/temporal_mean/scattering_2d"] = np.full((1, 32, 32), 5.0, np.float32)
        f["/xpcs/qmap/beam_center_x"] = 16.0
        f["/xpcs/qmap/beam_center_y"] = 16.0
        f["/xpcs/qmap/energy"] = 10.0
        f["/xpcs/qmap/detector_distance"] = 5.0
        f["/xpcs/qmap/pixel_size"] = 7.5e-5
    m = SimpleMaskModel()
    assert m.read_data(path)
    assert m.averaged_frames() is None
    with pytest.raises(ValueError, match="how many frames"):
        m.compute_saxs1d(method="poisson", num=4)
    # given the count, it runs
    m.compute_saxs1d(method="poisson", num=4, num_frames=1000)
    with pytest.raises(ValueError, match="cannot be read in blocks"):
        m.compute_saxs1d(method="temporal", num=4)
