# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the frame range a reader averaged and its sums over blocks."""

import numpy as np
import pytest
import tifffile

from pysimplemask.core.file_handler import get_handler


def _load(path, beamline="APS_8IDI", **kwargs):
    dset = get_handler(beamline, path)
    dset.prepare_data(**kwargs)
    return dset


def _frames(n=10, shape=(6, 8), seed=0):
    return np.random.default_rng(seed).integers(0, 50, (n, *shape)).astype(np.uint16)


def test_frame_range_of_all_the_frames(make_hdf):
    dset = _load(make_hdf(_frames(10)), num_frames=0)
    assert dset.frame_range == (0, 10)


def test_frame_range_of_a_subset(make_hdf):
    dset = _load(make_hdf(_frames(10)), begin_idx=2, num_frames=5)
    assert dset.frame_range == (2, 5)
    # clamped to the end of the file, as the mean is
    dset = _load(make_hdf(_frames(10), name="b.h5"), begin_idx=8, num_frames=5)
    assert dset.frame_range == (8, 2)


def test_frame_range_of_the_default_subset(make_hdf):
    # the representative subset is at least 1000 frames: all of a short file
    assert _load(make_hdf(_frames(10))).frame_range == (0, 10)


def test_block_sums_add_up_to_the_frames_of_each_block(make_hdf):
    frames = _frames(10)
    dset = _load(make_hdf(frames), begin_idx=1, num_frames=9)
    sums, counts = dset.get_block_sums(3)
    assert sums.shape == (3, 6, 8) and sums.dtype == np.float32
    assert counts.tolist() == [3, 3, 3]
    for k, begin in enumerate((1, 4, 7)):
        assert np.allclose(sums[k], frames[begin : begin + 3].sum(axis=0))
    # together, the blocks are the image that was loaded
    assert np.allclose(sums.sum(axis=0) / 9, dset.scat)


def test_blocks_of_unequal_length_cover_every_frame(make_hdf):
    frames = _frames(10)
    sums, counts = _load(make_hdf(frames), num_frames=0).get_block_sums(4)
    assert counts.sum() == 10 and counts.min() >= 2
    assert np.allclose(sums.sum(axis=0), frames.sum(axis=0))


def test_no_more_blocks_than_frames(make_hdf):
    frames = _frames(3)
    sums, counts = _load(make_hdf(frames), num_frames=0).get_block_sums(16)
    assert counts.tolist() == [1, 1, 1]
    assert np.allclose(sums, frames)


def test_single_image_cannot_be_cut_in_blocks(make_hdf):
    dset = _load(make_hdf(_frames(1)[0]))
    assert dset.frame_range == (0, 1)
    with pytest.raises(ValueError, match="cannot be cut in blocks"):
        dset.get_block_sums()


def test_rigaku_block_sums(make_rigaku):
    events = [(0, 0, 0, 5), (1, 0, 0, 3), (2, 1, 2, 10), (3, 0, 0, 1)]
    dset = _load(make_rigaku(events), num_frames=0)
    assert dset.frame_range == (0, 4)
    sums, counts = dset.get_block_sums(2)
    assert counts.tolist() == [2, 2]
    assert sums[0, 0, 0] == 8 and sums[1, 0, 0] == 1 and sums[1, 1, 2] == 10


@pytest.mark.parametrize("sparse", [False, True])
def test_imm_block_sums(make_imm, sparse):
    frames = _frames(6, shape=(2, 3))
    dset = _load(make_imm(frames, sparse=sparse), num_frames=0)
    assert dset.frame_range == (0, 6)
    sums, counts = dset.get_block_sums(3)
    assert counts.tolist() == [2, 2, 2]
    assert np.allclose(sums[1], frames[2:4].sum(axis=0))


def test_tiff_stack_tells_its_frames_but_has_no_blocks(tmp_path):
    path = str(tmp_path / "stack.tif")
    tifffile.imwrite(path, _frames(4), photometric="minisblack")
    dset = _load(path, beamline="NativeFiles")
    assert dset.frame_range == (0, 4)
    with pytest.raises(ValueError, match="cannot be read in blocks"):
        dset.get_block_sums()


def test_tiff_image_is_one_frame(tmp_path):
    path = str(tmp_path / "image.tif")
    tifffile.imwrite(path, _frames(1)[0])
    assert _load(path, beamline="NativeFiles").frame_range == (0, 1)


def test_xpcs_result_does_not_tell_its_frames(make_xpcs_result):
    dset = _load(make_xpcs_result())
    assert dset.frame_range is None
    with pytest.raises(ValueError, match="cannot be read in blocks"):
        dset.get_block_sums()
