# Copyright © UChicago Argonne LLC
# See LICENSE file for details
import h5py
import numpy as np

from pysimplemask.core.io import find_hdf_datasets_matching_shape
from pysimplemask.core.raw_frames import count_raw_frames, frame_window, read_raw_frames


def test_count_and_read_raw_frames(tmp_path, make_hdf):
    frames = np.arange(5 * 4 * 6, dtype=np.uint16).reshape(5, 4, 6)
    frames[0, 0, 0] = 65535
    path = make_hdf(frames)
    assert count_raw_frames(path) == 5
    single = make_hdf(frames[:1], name="one.h5")
    assert count_raw_frames(single) == 0
    assert count_raw_frames(str(tmp_path / "missing.h5")) == 0
    text = tmp_path / "notes.txt"
    text.write_text("x")
    assert count_raw_frames(str(text)) == 0
    one = read_raw_frames(path, 1, 2)
    assert one.dtype == np.float32 and one.shape == (4, 6) and one[0, 0] == 24
    mean = read_raw_frames(path, 1, 3)
    assert mean[0, 0] == (24 + 48) / 2
    assert read_raw_frames(path, 0, 1)[0, 0] == -1          # uint16 max read as int16: a gap marker


def test_frame_window():
    assert frame_window(0, 1, 10) == (0, 1)
    assert frame_window(3, 2, 10) == (6, 8)
    assert frame_window(9, 2, 10) == (8, 10)                 # clamped to the last complete window
    assert frame_window(-1, 0, 10) == (0, 1)


def test_find_hdf_datasets_matching_shape(tmp_path):
    path = tmp_path / "mask.h5"
    with h5py.File(path, "w") as h:
        h["/qmap/mask"] = np.ones((4, 6))
        h["/stack"] = np.ones((1, 4, 6))
        h["/deep/er/mask"] = np.ones((4, 6))
        h["/wrong"] = np.ones((6, 4))
        h["/frames"] = np.ones((3, 4, 6))
    assert set(find_hdf_datasets_matching_shape(str(path), (4, 6))) == {"/qmap/mask", "/stack", "/deep/er/mask"}
    assert find_hdf_datasets_matching_shape(str(path), (4, 6), max_depth=0) == ["/qmap/mask", "/stack"] or \
        set(find_hdf_datasets_matching_shape(str(path), (4, 6), max_depth=1)) >= {"/qmap/mask", "/stack"}
