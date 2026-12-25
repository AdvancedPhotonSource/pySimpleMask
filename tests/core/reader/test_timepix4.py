# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the Timepix4 raw files (tempus and aeon750k): how they are told
from other files, and how their hits become frames.

The files are written by ``timepix4_synth``. What needs numba, the ``timepix``
extra, is skipped without it; what must work without it is not."""

import importlib.util
import logging
import sys

import numpy as np
import pytest

from pysimplemask.core import SimpleMaskModel
from pysimplemask.core.file_handler import find_dataset, get_handler, looks_like_dataset
from pysimplemask.core.reader.beamlines.aps_8idi import get_metadata
from pysimplemask.core.reader.formats import (
    RigakuDataset,
    count_frames,
    get_format_loader,
    is_timepix4_raw,
    timepix4,
)

from . import timepix4_synth as synth

needs_numba = pytest.mark.skipif(
    importlib.util.find_spec("numba") is None, reason="needs the timepix extra"
)

FRAME = 4000   # clock ticks (25 ns) in a frame of 100 us
T0 = 6_164_759_765   # the counter of tempus runs freely, it does not start at 0
# Hits stay this far from the edges of the frames: the fine time moves a hit by
# up to about 2.5 ticks.
MARGIN = 10


def _hits(per_frame, start=0):
    """One hit for each (frame, x, y, count) count, spread within the frame.
    The first is at the start of frame 0, where the frames start."""
    hits = [{"x": 1, "y": 1, "tick": start + MARGIN}]
    for frame, x, y, count in per_frame:
        for k in range(count):
            tick = start + frame * FRAME + 100 + 37 * k
            hits.append({"x": x, "y": y, "tick": tick})
    return sorted(hits, key=lambda h: h["tick"])


@pytest.fixture
def make_tpx(tmp_path):
    """A single-chip ``.tpx`` file of ``[(frame, x, y, count), ...]``."""

    def _make(per_frame, name="scan.tpx"):
        path = tmp_path / name
        synth.write_flat(path, synth.aeon_words(_hits(per_frame)))
        return str(path)

    return _make


@pytest.fixture
def make_tempus(tmp_path):
    """A tempus acquisition; returns its ``_TOP.bin``."""

    def _make(per_frame, name="scan"):
        hits = _hits(per_frame, start=T0)
        last = hits[-1]["tick"] + FRAME
        return str(synth.write_tempus(tmp_path, name, hits, T0, last))

    return _make


# ---------------------------------------------------------------------------
# Telling the files apart: without numba
# ---------------------------------------------------------------------------


def test_tempus_is_told_from_rigaku(make_tempus, make_rigaku):
    top = make_tempus([(0, 5, 6, 3)])
    for path in (top, top.replace("_TOP", "_BOT")):
        assert is_timepix4_raw(path)
        assert looks_like_dataset(path)
        assert count_frames(path) == 0   # not the number a Rigaku file would have there
    rigaku = make_rigaku([(0, 0, 0, 1)])
    assert not is_timepix4_raw(rigaku)
    assert isinstance(get_format_loader(rigaku), RigakuDataset)


def test_a_rigaku_file_of_the_size_of_a_capture_is_not_one(tmp_path):
    path = tmp_path / "rigaku.bin"
    words = np.arange(5014, dtype="<u8")   # 8 frames of a capture, by its size
    words.tofile(path)
    assert not is_timepix4_raw(str(path))


@pytest.mark.parametrize("name", ["a.tpx", "a.tpx.000", "a.tpx.001", "a.tpx.002"])
def test_tpx_files_are_told_by_name(name):
    assert is_timepix4_raw(name) and looks_like_dataset(name)


@pytest.mark.parametrize("name", ["", "a.tpx.003", "a.bin.000", "missing.bin", "a.h5"])
def test_other_names(name):
    assert not is_timepix4_raw(name)


def test_dataset_of_a_folder(make_tempus, tmp_path):
    make_tempus([(0, 5, 6, 3)])
    assert find_dataset(str(tmp_path)) == str(tmp_path / "scan_BOT.bin")


def test_without_numba_the_model_says_what_to_install(make_tpx, monkeypatch):
    monkeypatch.setitem(sys.modules, "numba", None)   # an import of it fails
    name = "pysimplemask.core.reader.formats.timepix4_reader"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr(
        "pysimplemask.core.reader.formats.timepix4_reader", raising=False
    )
    path = make_tpx([(0, 5, 6, 3)])
    with pytest.raises(ImportError, match=r"pysimplemask\[timepix\]"):
        SimpleMaskModel().read_data(path)
    assert get_handler("APS_8IDI", path) is None   # as for any file it cannot read
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    with pytest.raises(ImportError, match="this build of the desktop app"):
        SimpleMaskModel().read_data(path)


def test_constants_are_those_of_the_reader():
    reader = pytest.importorskip("numba") and timepix4.load_reader()
    assert (timepix4._UDP_HEADER, timepix4._UDP_FRAME, timepix4._UDP_MAGIC) == (
        reader.UDP_HDR, reader.UDP_FRAME, reader.UDP_MAGIC,
    )


# ---------------------------------------------------------------------------
# The frames
# ---------------------------------------------------------------------------


@needs_numba
def test_frames_are_100_us_by_default(make_tpx):
    path = make_tpx([(0, 5, 6, 3), (1, 5, 6, 2), (1, 7, 300, 1), (3, 9, 400, 4), (4, 0, 0, 1)])
    loader = get_format_loader(path)
    assert loader.frame_time_s == 100e-6
    assert loader.det_size == (512, 448)
    # frame 4 is the last, cut short by the end of the exposure
    assert loader.num_frames_total == loader.num_browsable_frames == 4
    assert loader.default_frame_average == 1   # the browser opens on 100 us

    first = loader.get_frames_mean(0, 1)
    assert first.dtype == np.float32 and first.shape == (512, 448)
    assert first[6, 5] == 3 and first[1, 1] == 1 and first.sum() == 4
    second = loader.get_frames_mean(1, 2)
    assert second[6, 5] == 2 and second[300, 7] == 1 and second.sum() == 3
    assert loader.get_frames_mean(2, 3).sum() == 0   # a frame without hits
    assert loader.get_frames_mean(0, 4)[6, 5] == 5 / 4


@needs_numba
def test_mean_is_over_the_frames_asked_for(make_tpx):
    path = make_tpx([(0, 5, 6, 3), (1, 5, 6, 2), (3, 9, 400, 4), (4, 0, 0, 1)])
    loader = get_format_loader(path)
    assert loader.get_scattering(num_frames=0)[400, 9] == 4 / 4
    assert loader.get_scattering(num_frames=1, begin_idx=1)[6, 5] == 2
    # the last, partial frame is in no mean
    assert loader.get_scattering(num_frames=0)[0, 0] == 0
    for begin, end in ((0, 5), (2, 2), (-1, 1)):
        with pytest.raises(ValueError):
            loader.get_frames_mean(begin, end)


@needs_numba
def test_sum_does_not_depend_on_the_chunks(make_tpx, monkeypatch):
    rng = np.random.default_rng(3)
    rows = [(int(f), int(x), int(y), 1) for f, x, y in
            zip(np.sort(rng.integers(0, 6, 500)), rng.integers(0, 448, 500),
                rng.integers(0, 511, 500))]
    loader = get_format_loader(make_tpx(rows))
    whole = loader.get_scattering(num_frames=0)
    monkeypatch.setattr(timepix4, "_CHUNK_ROWS", 7)
    assert np.array_equal(loader.get_scattering(num_frames=0), whole)
    assert whole.sum() > 0


@needs_numba
def test_other_bin_time(make_tpx):
    path = make_tpx([(0, 5, 6, 3), (1, 5, 6, 2), (3, 9, 400, 4), (4, 0, 0, 1)])
    loader = get_format_loader(path, bin_time_s=200e-6)
    assert loader.num_frames_total == 2
    assert loader.get_frames_mean(0, 1)[6, 5] == 5


@needs_numba
def test_a_file_shorter_than_two_frames_is_one_frame(make_tpx):
    """A blank scan can have a single hit."""
    loader = get_format_loader(make_tpx([]))
    assert loader.num_frames_total == 1
    assert loader.get_scattering(num_frames=-1).sum() == 1


@needs_numba
def test_a_file_without_hits_is_refused(tmp_path):
    path = tmp_path / "empty.tpx"
    words = [synth.control_word(top, synth.HEARTBEAT, 32769 * k)
             for k in range(1, 5) for top in (0, 1)]
    synth.write_flat(path, words)
    with pytest.raises(ValueError, match="no photon hits"):
        get_format_loader(str(path))


@needs_numba
def test_more_counts_than_a_byte_holds(make_tpx):
    # 90 hits of a pixel per frame of 100 us, in one frame of 1 ms
    rows = [(f, 5, 6, 90) for f in range(10)] + [(25, 0, 0, 1)]
    loader = get_format_loader(make_tpx(rows), bin_time_s=1e-3)
    assert loader.get_frames_mean(0, 1)[6, 5] == 900


@needs_numba
def test_tempus(make_tempus):
    top = make_tempus([(0, 5, 6, 3), (1, 7, 300, 2), (2, 9, 9, 1)])
    for path in (top, top.replace("_TOP", "_BOT")):   # either file stands for both
        loader = get_format_loader(path)
        assert loader.det_size == (512, 448)
        assert loader.num_frames_total == 2
        assert loader.get_frames_mean(0, 1)[6, 5] == 3
        assert loader.get_frames_mean(1, 2)[300, 7] == 2


@needs_numba
@pytest.mark.parametrize("member", [0, 1, 2])
def test_three_chips(tmp_path, member):
    for chip in range(3):
        hits = _hits([(0, 5, 6, chip + 1), (2, 9, 9, 1)])
        synth.write_flat(tmp_path / f"scan.tpx.{chip:03d}", synth.aeon_words(hits))
    loader = get_format_loader(str(tmp_path / f"scan.tpx.{member:03d}"))
    assert loader.det_size == (512, 1352)
    img = loader.get_frames_mean(0, 1)
    assert [img[6, 5 + left] for left in (904, 452, 0)] == [1, 2, 3]
    assert not img[:, 448:452].any() and not img[:, 900:904].any()   # the gaps


# ---------------------------------------------------------------------------
# Through the reader and the model
# ---------------------------------------------------------------------------


@needs_numba
def test_reader_blocks_and_frame_range(make_tpx):
    path = make_tpx([(f, 5, 6, f + 1) for f in range(8)] + [(8, 0, 0, 1)])
    dset = get_handler("APS_8IDI", path)
    dset.prepare_data(num_frames=0)
    assert dset.frame_range == (0, 8)
    sums, counts = dset.get_block_sums(4)
    assert counts.tolist() == [2, 2, 2, 2]
    assert sums[:, 6, 5].tolist() == [3, 7, 11, 15]


@needs_numba
def test_model_takes_the_pixel_size_of_the_chip(make_tempus, make_nexus_8idi, caplog):
    """The metadata of tempus has 75 um, that of a Rigaku detector."""
    make_nexus_8idi(name="scan_metadata.hdf")
    model = SimpleMaskModel()
    with caplog.at_level(logging.WARNING):
        assert model.read_data(make_tempus([(0, 5, 6, 3), (2, 9, 9, 1)]), num_frames=0)
    assert model.shape == (512, 448)
    assert model.dset.metadata["pixel_size"] == 55e-6
    assert "x_pixel_size in the metadata is 7.5e-05 m" in caplog.text
    values = model.dset.describe_metadata()["values"]
    assert values["pixel_size"]["origin"] == "detector"
    assert values["energy"]["origin"] == "file"
    # the shift of the detector is turned into pixels of that size too
    assert model.dset.metadata["beam_center_x"] == pytest.approx(500 + 0.0015 / 55e-6)
    frames = model.describe_processing()["frames"]
    assert frames == {
        "begin_idx": 0, "num_frames": 2, "num_frames_in_file": 2, "frame_time_s": 1e-4,
    }


def test_pixel_size_without_metadata(tmp_path):
    fname = str(tmp_path / "scan.tpx")
    assert get_metadata(fname, pixel_size=55e-6)["pixel_size"] == 55e-6
    assert get_metadata(fname)["pixel_size"] == 75e-6


def test_pixel_size_of_other_detectors_is_that_of_the_file(make_rigaku, make_nexus_8idi):
    make_nexus_8idi(name="scan_metadata.hdf", x_pixel_size=7.6e-5)
    dset = get_handler("APS_8IDI", make_rigaku([(0, 0, 0, 1)]))
    dset.prepare_data()
    values = dset.describe_metadata()["values"]
    assert values["pixel_size"] == {"value": 7.6e-5, "unit": "m", "origin": "file"}
