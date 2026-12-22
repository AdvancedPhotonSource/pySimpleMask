"""Reading the mask of a mask file: for the preview, and for the worker that
evaluates it."""

import h5py
import numpy as np
import pytest
import tifffile

from pysimplemask.core import SimpleMaskModel
from pysimplemask.core.mask import MaskFile, read_mask_file

H, W = 12, 20


def _keep():
    keep = np.ones((H, W), dtype=bool)
    keep[2, 3:6] = False
    keep[7:, 15] = False
    return keep


def _tiff(path, array):
    tifffile.imwrite(path, np.asarray(array), photometric="minisblack")
    return str(path)


def test_a_tiff_is_read_as_what_is_kept(tmp_path):
    values = _keep().astype(np.int16) * 7        # kept: any value above 0
    values[0, 0] = -3                            # masked: 0 or less
    keep, reason = read_mask_file(_tiff(tmp_path / "mask.tif", values))
    expected = _keep()
    expected[0, 0] = False
    assert reason == "" and keep.dtype == bool
    np.testing.assert_array_equal(keep, expected)


def test_the_dataset_of_an_hdf_file_is_read(tmp_path):
    path = str(tmp_path / "masks.h5")
    with h5py.File(path, "w") as f:
        f["/qmap/mask"] = _keep()
        f["/other/mask"] = np.ones((H, W), np.uint8)
        f["/stack"] = _keep()[np.newaxis].astype(np.uint8)       # one image
        f["/cube"] = np.ones((3, H, W), np.uint8)
        f["/name"] = "not a mask"
    keep, reason = read_mask_file(path, "/qmap/mask")
    np.testing.assert_array_equal(keep, _keep())
    assert read_mask_file(path, "/other/mask")[0].all()
    np.testing.assert_array_equal(read_mask_file(path, "/stack")[0], _keep())

    for key, why in (
        (None, "no HDF path is selected"),
        ("", "no HDF path is selected"),
        ("/missing", "cannot read /missing"),
        ("/cube", "not an image: its shape is (3, 12, 20)"),
        ("/name", "not numbers"),
    ):
        keep, reason = read_mask_file(path, key)
        assert keep is None and reason.startswith(why)


def test_files_that_give_no_mask(tmp_path):
    other = tmp_path / "mask.npy"
    np.save(other, _keep())
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a tiff")
    for fname, why in (
        ("", "no such file"),
        (str(tmp_path / "missing.tif"), "no such file"),
        (str(other), "only TIFF and HDF files are supported"),
        (str(broken), "cannot read the TIFF file"),
    ):
        keep, reason = read_mask_file(fname)
        assert keep is None and reason.startswith(why)


def test_a_transposed_mask_is_turned_to_the_shape_of_the_image(tmp_path):
    transposed = _tiff(tmp_path / "t.tif", _keep().T.astype(np.uint8))
    assert read_mask_file(transposed)[0].shape == (W, H)          # as it is
    keep, _ = read_mask_file(transposed, shape=(H, W))
    np.testing.assert_array_equal(keep, _keep())
    # a mask of any other shape is given as it is: nothing to turn it to
    assert read_mask_file(transposed, shape=(H, W + 1))[0].shape == (W, H)


def test_the_worker_takes_what_the_reader_gives(tmp_path):
    worker = MaskFile(shape=(H, W))
    worker.evaluate(_tiff(tmp_path / "mask.tif", _keep().astype(np.uint8)))
    np.testing.assert_array_equal(worker.get_mask(), _keep())
    assert worker.fname.endswith("mask.tif")

    # a stack of one image, which the GUI lists among the HDF paths
    path = str(tmp_path / "masks.h5")
    with h5py.File(path, "w") as f:
        f["/stack"] = _keep()[np.newaxis].astype(np.uint8)
    worker.evaluate(path, key="/stack")
    np.testing.assert_array_equal(worker.get_mask(), _keep())
    assert worker.info["key"] == "/stack"


def test_a_mask_of_another_shape_is_not_taken(tmp_path, caplog):
    worker = MaskFile(shape=(H, W))
    wrong = _tiff(tmp_path / "wrong.tif", np.zeros((H + 2, W), np.uint8))
    with caplog.at_level("ERROR"):
        worker.evaluate(wrong)              # used to be an AssertionError
    assert worker.zero_loc is None and worker.fname is None
    assert worker.get_mask().all()
    assert "is not that of the image" in caplog.text


@pytest.fixture
def model(tmp_path):
    scan = tmp_path / "scan.h5"
    with h5py.File(scan, "w") as f:
        f["/entry/data/data"] = np.ones((3, H, W), np.uint16)
    m = SimpleMaskModel()
    assert m.read_data(str(scan), beamline="APS_8IDI", num_frames=0)
    return m


def test_the_model_gives_the_mask_of_a_file_without_evaluating_it(model, tmp_path):
    transposed = _tiff(tmp_path / "t.tif", _keep().T.astype(np.uint8))
    before = model.mask.copy()

    keep, reason = model.read_mask_file(transposed)

    np.testing.assert_array_equal(keep, _keep())       # turned to the image
    assert reason == ""
    np.testing.assert_array_equal(model.mask, before)
    assert model.mask_kernel.workers["mask_file"].fname is None
    # what Evaluate then takes is the same mask
    model.mask_evaluate("mask_file", fname=transposed)
    model.mask_apply("mask_file")
    np.testing.assert_array_equal(model.mask, before & _keep())


def test_the_model_reads_a_mask_file_with_no_image_loaded(tmp_path):
    keep, _ = SimpleMaskModel().read_mask_file(
        _tiff(tmp_path / "mask.tif", _keep().astype(np.uint8))
    )
    np.testing.assert_array_equal(keep, _keep())
