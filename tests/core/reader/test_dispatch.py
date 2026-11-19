# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the reader dispatch layer.

Covers extension-based format dispatch (``get_format_loader``), beamline
dispatch (``get_reader``), and the error-swallowing handler (``get_handler``).
"""

import numpy as np
import pytest

from pysimplemask.core.file_handler import (
    find_dataset,
    get_handler,
    looks_like_dataset,
)
from pysimplemask.core.reader import get_reader
from pysimplemask.core.reader.beamlines.aps_8idi import APS8IDIReader
from pysimplemask.core.reader.beamlines.aps_9idd import APS9IDDReader
from pysimplemask.core.reader.formats import (
    HdfDataset,
    ImmDataset,
    Rigaku3MDataset,
    RigakuDataset,
    RigakuExtendDataset,
    get_format_loader,
)


# ---------------------------------------------------------------------------
# get_format_loader: extension-based dispatch to the correct loader type
# ---------------------------------------------------------------------------


def test_get_format_loader_h5(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)), name="data.h5")
    loader = get_format_loader(path)
    assert isinstance(loader, HdfDataset)
    assert loader.det_size == (4, 5)


def test_get_format_loader_hdf_extension(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)), name="data.hdf")
    loader = get_format_loader(path)
    assert isinstance(loader, HdfDataset)
    assert loader.det_size == (4, 5)


def test_get_format_loader_imm(make_imm):
    path = make_imm(np.zeros((2, 2, 3), dtype=np.uint16))
    loader = get_format_loader(path)
    assert isinstance(loader, ImmDataset)


def test_get_format_loader_bin_rigaku(make_rigaku):
    path = make_rigaku([(0, 0, 0, 1)])
    loader = get_format_loader(path)
    assert isinstance(loader, RigakuDataset)
    # Single-module .bin must not be promoted to the 3M loader.
    assert not isinstance(loader, Rigaku3MDataset)


def test_get_format_loader_bin000_rigaku_3m(make_rigaku_3m):
    events_by_suffix = {suffix: [(0, 0, 0, 1)] for suffix in range(6)}
    path = make_rigaku_3m(events_by_suffix)
    assert path.endswith(".bin.000")
    loader = get_format_loader(path)
    # ".bin.000" must dispatch to the 3M loader, taking precedence over ".bin".
    assert isinstance(loader, Rigaku3MDataset)


def test_get_format_loader_bix_rigaku_extend(make_rigaku_extend):
    path = make_rigaku_extend([(0, 0, 0, 1)])
    loader = get_format_loader(path)
    assert isinstance(loader, RigakuExtendDataset)


def test_get_format_loader_unsupported_extension():
    with pytest.raises(ValueError):
        get_format_loader("foo.xyz")


# ---------------------------------------------------------------------------
# get_reader: beamline dispatch
# ---------------------------------------------------------------------------


def test_get_reader_aps_8idi(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    reader = get_reader("APS_8IDI", path)
    assert isinstance(reader, APS8IDIReader)
    assert reader.stype == "Transmission"


def test_get_reader_aps_9idd(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    reader = get_reader("APS_9IDD", path)
    assert isinstance(reader, APS9IDDReader)
    assert reader.stype == "Reflection"


def test_get_reader_bogus_beamline(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    with pytest.raises(ValueError):
        get_reader("BOGUS", path)


# ---------------------------------------------------------------------------
# readers: browsing the frames of the loaded file
# ---------------------------------------------------------------------------


def test_reader_browses_hdf_frames(make_hdf):
    frames = np.arange(4 * 3 * 5).reshape(4, 3, 5)
    for beamline in ("APS_8IDI", "APS_9IDD"):
        reader = get_reader(beamline, make_hdf(frames))
        assert reader.num_browsable_frames == 4
        assert reader.default_frame_average == 1
        assert np.array_equal(reader.get_frames_mean(1, 3), frames[1:3].mean(axis=0))


def test_reader_browses_rigaku_frames(make_rigaku):
    path = make_rigaku([(0, 0, 0, 5), (1, 0, 0, 3), (2, 1, 2, 8)])
    reader = get_reader("APS_8IDI", path)
    assert reader.num_browsable_frames == 3
    assert reader.default_frame_average == 100
    img = reader.get_frames_mean(1, 3)
    assert img.shape == (512, 1024)
    assert img[0, 0] == 3 / 2 and img[1, 2] == 8 / 2


def test_reader_browses_rigaku_3m_frames(make_rigaku_3m):
    events_by_suffix = {suffix: [(0, 0, 0, 1), (1, 0, 0, 3)] for suffix in range(6)}
    reader = get_reader("APS_8IDI", make_rigaku_3m(events_by_suffix))
    assert reader.num_browsable_frames == 2
    assert reader.default_frame_average == 100
    img = reader.get_frames_mean(0, 2)
    assert img.shape == (1676, 2100)
    assert img.sum() == 6 * (1 + 3) / 2


def test_reader_browses_rigaku_extend_frames(make_rigaku_extend):
    path = make_rigaku_extend([(0, 0, 0, 5), (1, 0, 0, 3), (2, 1, 2, 8)])
    reader = get_reader("APS_8IDI", path)
    assert reader.num_browsable_frames == 3
    assert reader.default_frame_average == 100
    img = reader.get_frames_mean(1, 3)
    assert img.shape == (512, 448)
    assert img[0, 0] == 3 / 2 and img[1, 2] == 8 / 2


def test_reader_without_browsable_frames(make_hdf, make_imm, tmp_path):
    """A single image, and the formats that only average their frames."""
    import tifffile

    tif = tmp_path / "img.tif"
    tifffile.imwrite(str(tif), np.ones((2, 8, 8), dtype=np.float32))
    readers = [
        get_reader("APS_8IDI", make_hdf(np.zeros((4, 5)))),
        get_reader("APS_8IDI", make_imm(np.ones((3, 2, 3), dtype=np.uint16))),
        get_reader("NativeFiles", str(tif)),
    ]
    for reader in readers:
        assert reader.num_browsable_frames == 0
        assert reader.default_frame_average == 1
        with pytest.raises(ValueError):
            reader.get_frames_mean(0, 1)


def test_xpcs_result_has_no_frames_to_browse(make_xpcs_result):
    reader = get_handler("APS_8IDI", make_xpcs_result())
    assert reader.num_browsable_frames == 0
    with pytest.raises(ValueError):
        reader.get_frames_mean(0, 1)


# ---------------------------------------------------------------------------
# get_handler: error-swallowing delegator
# ---------------------------------------------------------------------------


def test_get_handler_bogus_returns_none(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    assert get_handler("BOGUS", path) is None


def test_get_handler_aps_8idi_returns_reader(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    reader = get_handler("APS_8IDI", path)
    assert reader is not None
    assert isinstance(reader, APS8IDIReader)


# ---------------------------------------------------------------------------
# XPCS result auto-detection
# ---------------------------------------------------------------------------


def test_get_handler_xpcs_result_overrides_beamline(make_xpcs_result):
    from pysimplemask.core.reader.beamlines.xpcs_result import XPCSResultReader

    path = make_xpcs_result()
    reader = get_handler("APS_8IDI", path)
    assert isinstance(reader, XPCSResultReader)


def test_get_handler_plain_hdf_not_misdetected_as_xpcs(make_hdf):
    path = make_hdf(np.zeros((2, 4, 5)))
    reader = get_handler("APS_8IDI", path)
    assert isinstance(reader, APS8IDIReader)


def test_get_reader_native_files(tmp_path):
    import tifffile
    import numpy as np
    p = tmp_path / "img.tif"
    tifffile.imwrite(str(p), np.ones((8, 8), dtype=np.float32))
    from pysimplemask.core.reader.beamlines.native_files import NativeFilesReader
    reader = get_reader("NativeFiles", str(p))
    assert isinstance(reader, NativeFilesReader)
    assert reader.stype == "Transmission"


def test_native_files_loads_tiff_2d(tmp_path):
    import tifffile
    import numpy as np
    p = tmp_path / "flat.tif"
    tifffile.imwrite(str(p), np.ones((16, 12), dtype=np.float32) * 7)
    from pysimplemask.core.reader.beamlines.native_files import NativeFilesReader
    reader = NativeFilesReader(str(p))
    scat = reader.get_scattering()
    assert scat.shape == (16, 12)
    assert scat.dtype == np.float32
    assert np.allclose(scat, 7.0)


def test_native_files_averages_3d_tiff(tmp_path):
    import tifffile
    import numpy as np
    frames = np.array([[[1, 2], [3, 4]], [[3, 4], [5, 6]]], dtype=np.float32)
    p = tmp_path / "stack.tif"
    tifffile.imwrite(str(p), frames)
    from pysimplemask.core.reader.beamlines.native_files import NativeFilesReader
    reader = NativeFilesReader(str(p))
    scat = reader.get_scattering()
    expected = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    assert scat.shape == (2, 2)
    np.testing.assert_allclose(scat, expected)


def test_native_files_metadata_is_fake(tmp_path):
    import tifffile
    import numpy as np
    p = tmp_path / "img.tif"
    tifffile.imwrite(str(p), np.ones((8, 8), dtype=np.float32))
    from pysimplemask.core.reader.beamlines.native_files import NativeFilesReader
    reader = NativeFilesReader(str(p))
    meta = reader.get_metadata()
    # All fields required by compute_transmission_qmap must be present
    for key in ("beam_center_x", "beam_center_y", "energy", "pixel_size",
                "detector_distance", "swing_angle_horizontal", "swing_angle_vertical"):
        assert key in meta, f"Missing required metadata key: {key}"


# ---------------------------------------------------------------------------
# looks_like_dataset / find_dataset: the dataset of a folder, without loading
# ---------------------------------------------------------------------------

_STACK = np.zeros((2, 4, 5), dtype=np.uint16)


def _tiff(tmp_path):
    import tifffile

    path = tmp_path / "img.tif"
    tifffile.imwrite(str(path), np.ones((8, 8), dtype=np.float32))
    return str(path)


def _text(tmp_path, name):
    path = tmp_path / name
    path.write_text("not a dataset, whatever its name")
    return str(path)


@pytest.mark.parametrize(
    "make",
    [
        lambda fx: fx("make_hdf")(_STACK, name="scan.h5"),
        lambda fx: fx("make_hdf")(_STACK, name="scan.hdf"),
        lambda fx: fx("make_hdf")(_STACK[0], name="image.h5"),   # a single image
        lambda fx: fx("make_rigaku")([(0, 0, 0, 1)]),
        lambda fx: fx("make_rigaku_3m")({i: [(0, 0, 0, 1)] for i in range(6)}),
        lambda fx: fx("make_rigaku_extend")([(0, 0, 0, 1)]),
        lambda fx: fx("make_imm")(np.ones((2, 2, 3), dtype=np.uint16)),
        lambda fx: _tiff(fx("tmp_path")),
        # a result file is one whatever its extension, as in get_handler
        lambda fx: fx("make_xpcs_result")(name="result.hdf5"),
    ],
    ids=["h5", "hdf", "single-image", "rigaku", "rigaku-3m", "rigaku-extend",
         "imm", "tiff", "xpcs-result"],
)
def test_looks_like_dataset(request, make):
    assert looks_like_dataset(make(request.getfixturevalue))


@pytest.mark.parametrize(
    "make",
    [
        lambda fx: _text(fx("tmp_path"), "notes.txt"),
        # the extension of a dataset, the content of none
        lambda fx: _text(fx("tmp_path"), "scan.h5"),
        lambda fx: _text(fx("tmp_path"), "img.tif"),
        lambda fx: fx("make_rigaku")([]),   # an empty .bin
        lambda fx: fx("make_h5_fields")({"/entry/instrument/energy": 10.0}, name="scan.h5"),
        # a stack, but under a name that no format loader takes
        lambda fx: fx("make_hdf")(_STACK, name="scan.nxs"),
        # the sidecar is never the data file, even if it held a stack
        lambda fx: fx("make_hdf")(_STACK, name="scan_metadata.hdf"),
        lambda fx: fx("make_nexus_8idi")()[0],
    ],
    ids=["text", "text-named-h5", "text-named-tif", "empty-bin", "hdf-without-data",
         "stack-with-unknown-extension", "stack-named-as-sidecar", "metadata-sidecar"],
)
def test_looks_like_dataset_rejects(request, make):
    assert not looks_like_dataset(make(request.getfixturevalue))


def test_looks_like_dataset_reads_no_frame(make_hdf, monkeypatch):
    path = make_hdf(_STACK)

    def read(self, key):
        raise AssertionError("frames were read")

    import h5py

    monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
    assert looks_like_dataset(path)


def test_find_dataset_returns_the_first_file_that_looks_like_one(tmp_path, make_hdf):
    _text(tmp_path, "a_notes.txt")
    make_hdf(_STACK, name="b_metadata.hdf")
    first = make_hdf(_STACK, name="c.h5")
    make_hdf(_STACK, name="d.h5")
    assert find_dataset(str(tmp_path)) == first


def test_find_dataset_in_a_raw_data_folder(tmp_path, make_hdf, make_nexus_8idi):
    """The data file and its sidecar, as the beamline writes them."""
    make_nexus_8idi(name="A001_metadata.hdf")
    data = make_hdf(_STACK, name="A001.h5")
    assert find_dataset(str(tmp_path)) == data


def test_find_dataset_does_not_look_into_subfolders(tmp_path):
    import h5py

    sub = tmp_path / "scan_0001"
    sub.mkdir()
    with h5py.File(sub / "scan.h5", "w") as h:
        h["/entry/data/data"] = _STACK
    _text(tmp_path, "notes.txt")
    assert find_dataset(str(tmp_path)) is None
    assert find_dataset(str(sub)) == str(sub / "scan.h5")


def test_find_dataset_does_not_search_a_folder_of_more_than_ten_files(tmp_path, make_hdf):
    data = make_hdf(_STACK, name="scan.h5")
    for i in range(9):
        _text(tmp_path, f"notes_{i}.txt")
    for i in range(12):   # subfolders are not files
        (tmp_path / f"sub_{i}").mkdir()
    assert find_dataset(str(tmp_path)) == data   # ten files

    _text(tmp_path, "one_more.txt")
    assert find_dataset(str(tmp_path)) is None   # eleven
    assert find_dataset(str(tmp_path), max_files=11) == data


def test_find_dataset_without_a_dataset(tmp_path):
    assert find_dataset(str(tmp_path)) is None   # an empty folder
    _text(tmp_path, "notes.txt")
    assert find_dataset(str(tmp_path)) is None
    assert find_dataset(str(tmp_path / "missing")) is None
