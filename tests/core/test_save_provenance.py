# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""What save_partition writes next to the partition: the geometry as in the
parameter tree, where each value is from, and how the mask was made."""

import json
import logging

import h5py
import numpy as np
import pytest
import tifffile

from pysimplemask.core import SimpleMaskModel
from pysimplemask.core.partition import hash_numpy_dict
from pysimplemask.core.reader.beamlines.aps_8idi import (
    DEFAULT_METADATA,
    METADATA_KEYMAPS,
    OPTIONAL_FIELDS,
)

H, W = 48, 64
NUM_FRAMES = 16
HOT = (10, 40)

# raw fields of an 8-ID-I metadata file: a center of (30.0, 20.0) at zero swing
RAW = {
    "energy": 8.0,
    "detector_distance": 8.5,
    "swing_angle_horizontal": 0.5,
    "swing_angle_vertical": 0.0,
    "x_pixel_size": 7.5e-5,
    "y_pixel_size": 7.5e-5,
    "ccdx": 0.0,
    "ccdy": 0.0,
    "ccdx0": 0.0,
    "ccdy0": 0.0,
    "bcx0": 30.0,
    "bcy0": 20.0,
}


def _frames():
    frames = np.random.default_rng(3).poisson(20.0, (NUM_FRAMES, H, W))
    frames[:, HOT[0], HOT[1]] = 2000
    return frames.astype(np.uint16)


def _scan(tmp_path, raw=None, name="scan.h5"):
    """A scan, with the metadata fields ``raw`` in the same file (none: the
    reader falls back to its defaults)."""
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = _frames()
        for key, value in (raw or {}).items():
            f[METADATA_KEYMAPS[key]] = value
    return str(path)


def _model(path, **kwargs):
    m = SimpleMaskModel()
    assert m.read_data(path, beamline="APS_8IDI", num_frames=0, **kwargs)
    return m


def _save(m, tmp_path, name="qmap.hdf"):
    m.compute_partition(mode="q-phi", dq_num=3, sq_num=6, dp_num=1, sp_num=1)
    out = str(tmp_path / name)
    m.save_partition(out)
    return out


def _processing(fname):
    with h5py.File(fname, "r") as f:
        return json.loads(f["/qmap/processing"][()])


def _origins(fname):
    with h5py.File(fname, "r") as f:
        grp = f["/qmap/metadata"]
        return {key: grp[key].attrs["origin"] for key in grp}


# ----------------------------------------------------------------- geometry
def test_metadata_group_has_the_geometry_of_the_parameter_tree(tmp_path):
    path = _scan(tmp_path, RAW)
    out = _save(_model(path), tmp_path)

    with h5py.File(out, "r") as f:
        grp = f["/qmap/metadata"]
        assert grp.attrs["beamline"] == "APS_8IDI"
        assert grp.attrs["scattering_geometry"] == "Transmission"
        assert grp.attrs["metadata_file"] == path
        assert grp["swing_angle_horizontal"][()] == 0.5
        assert grp["swing_angle_horizontal"].attrs["unit"] == "degree"
        assert grp["swing_angle_vertical"][()] == 0.0
        assert grp["energy"][()] == 8.0 and grp["energy"].attrs["unit"] == "keV"
        assert grp["detector_distance"][()] == 8.5
        assert (grp["detector_shape_y"][()], grp["detector_shape_x"][()]) == (H, W)

        # the center of the parameter tree, and the one the swing angle shifts
        assert (grp["beam_center_x"][()], grp["beam_center_y"][()]) == (30.0, 20.0)
        shift = 8.5 * np.tan(np.deg2rad(0.5)) / 7.5e-5
        assert f["/qmap/beam_center_x"][()] == pytest.approx(30.0 + shift)
        assert f["/qmap/beam_center_y"][()] == pytest.approx(20.0)
        assert "swing" in f["/qmap/beam_center_x"].attrs["description"]

    origins = _origins(out)
    assert origins.pop("detector_shape_x") == origins.pop("detector_shape_y") == "image"
    assert set(origins.values()) == {"file"}


def test_default_metadata_is_marked_and_warned_about(tmp_path, caplog):
    m = _model(_scan(tmp_path))     # no metadata anywhere
    with caplog.at_level(logging.WARNING, logger="pysimplemask.core.model"):
        out = _save(m, tmp_path)

    with h5py.File(out, "r") as f:
        grp = f["/qmap/metadata"]
        assert grp.attrs["metadata_file"] == "default_metadata"
        assert grp["energy"][()] == DEFAULT_METADATA["energy"]
    origins = _origins(out)
    geometry = set(origins) - {"detector_shape_x", "detector_shape_y"}
    assert {origins[key] for key in geometry} == {"default"}
    assert set(m.default_metadata_keys()) == geometry
    assert "default values" in caplog.text and "detector_distance" in caplog.text


def test_metadata_of_a_file_is_not_warned_about(tmp_path, caplog):
    m = _model(_scan(tmp_path, RAW))
    with caplog.at_level(logging.WARNING, logger="pysimplemask.core.model"):
        _save(m, tmp_path)
    assert m.default_metadata_keys() == []
    assert "default values" not in caplog.text


def test_an_edited_value_is_no_longer_a_default(tmp_path):
    m = _model(_scan(tmp_path))
    m.update_parameters({"energy": 11.0})
    m.dset.set_center_vh((22.0, 31.0))      # what finding the center does
    m.update_parameters()
    origins = _origins(_save(m, tmp_path))

    assert origins["energy"] == "edited"
    assert origins["beam_center_x"] == origins["beam_center_y"] == "edited"
    assert origins["detector_distance"] == origins["pixel_size"] == "default"
    assert "energy" not in m.default_metadata_keys()

    # typed back to what it was: the default again
    m.update_parameters({"energy": DEFAULT_METADATA["energy"]})
    assert _origins(_save(m, tmp_path))["energy"] == "default"


def test_a_field_that_the_metadata_file_lacks_is_a_default(tmp_path):
    raw = {key: value for key, value in RAW.items() if key not in OPTIONAL_FIELDS}
    origins = _origins(_save(_model(_scan(tmp_path, raw)), tmp_path))

    assert origins["swing_angle_horizontal"] == "default"
    assert origins["swing_angle_vertical"] == "default"
    assert origins["energy"] == origins["beam_center_x"] == "file"


def test_metadata_of_a_tiff_is_all_default(tmp_path):
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, _frames()[0], photometric="minisblack")
    m = SimpleMaskModel()
    assert m.read_data(str(path), beamline="NativeFiles")
    out = _save(m, tmp_path)

    with h5py.File(out, "r") as f:
        assert f["/qmap/metadata"].attrs["metadata_file"] == "default_metadata"
        assert f["/qmap/metadata"].attrs["beamline"] == "NativeFiles"
    origins = _origins(out)
    assert origins["energy"] == origins["swing_angle_horizontal"] == "default"


# --------------------------------------------------------------- processing
def test_processing_tells_the_frames_that_were_averaged(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    assert _processing(_save(m, tmp_path))["frames"] == {
        "begin_idx": 0, "num_frames": NUM_FRAMES, "num_frames_in_file": NUM_FRAMES,
    }

    m = SimpleMaskModel()
    assert m.read_data(_scan(tmp_path, RAW), begin_idx=4, num_frames=6)
    assert _processing(_save(m, tmp_path))["frames"] == {
        "begin_idx": 4, "num_frames": 6, "num_frames_in_file": NUM_FRAMES,
    }


def test_processing_tells_how_the_mask_was_made(tmp_path):
    m = _model(_scan(tmp_path, RAW))

    m.mask_evaluate("mask_threshold", low=5, high=1e6, low_enable=False)
    m.mask_apply("mask_threshold")          # masks nothing: not a step

    m.mask_evaluate("mask_threshold", low=1, high=1000.0)
    m.mask_apply("mask_threshold")          # the hot pixel

    mask_file = tmp_path / "mask.tif"
    keep = np.ones((H, W), np.uint8)
    keep[:2] = 0
    tifffile.imwrite(mask_file, keep, photometric="minisblack")
    m.mask_evaluate("mask_file", fname=str(mask_file))
    m.mask_apply("mask_file")

    m.mask_evaluate("mask_list", zero_loc=np.array([[30, 31], [5, 6]]))
    m.mask_apply("mask_list")

    m.add_circle((20, 30), 3)
    m.add_rectangle((40, 10), (4, 4), mode="exclusive")
    m.evaluate_draw()
    m.mask_apply("mask_draw")

    q = m.qmap["q"]
    constraints = [("q", "AND", "Å⁻¹", float(q.min()), float(np.percentile(q, 90)))]
    m.mask_evaluate("mask_parameter", constraints=constraints)
    m.mask_apply("mask_parameter")

    steps = _processing(_save(m, tmp_path))["mask_steps"]
    assert [step["target"] for step in steps] == [
        "mask_blemish", "mask_threshold", "mask_file", "mask_list", "mask_draw",
        "mask_parameter",
    ]
    blemish, threshold, from_file, pixel_list, draw, parameter = steps
    assert blemish["source"] == "none" and blemish["masked_pixels"] == 0
    assert threshold == {
        "target": "mask_threshold", "masked_pixels": 1, "low": 1.0, "high": 1000.0,
    }
    assert from_file["file"] == str(mask_file) and "key" not in from_file
    assert from_file["masked_pixels"] == 2 * W
    assert pixel_list == {"target": "mask_list", "masked_pixels": 2}
    assert (draw["num_rois"], draw["exclusive"], draw["inclusive"]) == (2, 2, 0)
    assert parameter["constraints"] == [list(constraints[0])]

    with h5py.File(tmp_path / "qmap.hdf", "r") as f:
        saved_mask = f["/qmap/mask"][()]
    assert not saved_mask[HOT] and not saved_mask[:2].any()


def test_a_threshold_side_that_is_off_is_recorded_as_none(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.mask_evaluate("mask_threshold", low=5, high=1000.0, low_enable=False)
    m.mask_apply("mask_threshold")
    step = _processing(_save(m, tmp_path))["mask_steps"][-1]
    assert (step["low"], step["high"]) == (None, 1000.0)


def test_processing_tells_the_settings_of_the_outlier_removal(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.dset.set_center_vh((H / 2, W / 2))
    m.update_parameters({"swing_angle_horizontal": 0.0})

    _, zero_loc = m.compute_saxs1d(method="poisson", cutoff=5.0, num=4)
    assert zero_loc.shape[1] >= 1
    m.mask_evaluate("mask_outlier", zero_loc=zero_loc)
    m.mask_apply("mask_outlier")
    step = _processing(_save(m, tmp_path))["mask_steps"][-1]
    assert step == {
        "target": "mask_outlier", "masked_pixels": zero_loc.shape[1],
        "grouping": "q-rings", "num_rings": 4, "method": "poisson", "cutoff": 5.0,
        "num_frames": NUM_FRAMES,
    }


def test_outlier_settings_of_boxes_tell_the_region_and_the_blocks(tmp_path):
    frames = _frames()
    frames[:, 20, 20] = 0
    frames[::4, 20, 20] = 80                # flickers at the mean rate
    path = tmp_path / "flicker.h5"
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = frames
    m = _model(str(path))
    region = np.zeros((H, W), dtype=bool)
    region[8:40, 8:40] = True

    _, zero_loc = m.compute_adjacent_saxs1d(
        method="temporal", cutoff=5.0, box_size=16, region=region, num_blocks=100
    )
    assert (20, 20) in set(zip(*zero_loc.tolist()))
    m.mask_evaluate("mask_outlier", zero_loc=zero_loc)
    m.mask_apply("mask_outlier")
    step = _processing(_save(m, tmp_path))["mask_steps"][-1]
    assert step["grouping"] == "boxes" and step["box_size"] == 16
    assert step["method"] == "temporal" and step["region"] == [8, 40, 8, 40]
    assert step["num_blocks"] == NUM_FRAMES      # no more blocks than frames


def test_outlier_settings_go_only_with_the_pixels_they_found(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.compute_adjacent_saxs1d(method="poisson", cutoff=5.0, box_size=16)
    # pixels from elsewhere: nothing is known of how they were found
    m.mask_evaluate("mask_outlier", zero_loc=np.array([[3], [3]]))
    m.mask_apply("mask_outlier")
    step = _processing(_save(m, tmp_path))["mask_steps"][-1]
    assert step == {"target": "mask_outlier", "masked_pixels": 1}


def test_the_beamstop_of_find_center_is_a_step(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.dset.set_center_vh((H / 2, W / 2))
    center = m.find_center(beamstop_diameter=6)
    m.mask_apply("mask_beamstop")
    step = _processing(_save(m, tmp_path))["mask_steps"][-1]
    assert step["target"] == "mask_beamstop" and step["diameter"] == 6.0
    assert (step["center_row"], step["center_col"]) == (center[0], center[1])


def test_an_undone_step_is_not_in_the_record(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.mask_evaluate("mask_threshold", low=1, high=1000.0)
    m.mask_apply("mask_threshold")
    m.mask_action("undo")
    assert [s["target"] for s in m.describe_processing()["mask_steps"]] == [
        "mask_blemish"
    ]
    m.mask_action("redo")
    assert [s["target"] for s in m.describe_processing()["mask_steps"]] == [
        "mask_blemish", "mask_threshold",
    ]
    m.mask_action("reset")
    assert len(m.describe_processing()["mask_steps"]) <= 1


def test_the_record_is_that_of_the_partition_not_of_what_came_after(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    m.compute_partition(mode="q-phi", dq_num=3, sq_num=6, dp_num=1, sp_num=1)
    # a mask step and an edit without a new partition: the saved one has neither
    m.mask_evaluate("mask_threshold", low=1, high=1000.0)
    m.mask_apply("mask_threshold")
    m.dset.metadata["energy"] = 12.0
    out = str(tmp_path / "qmap.hdf")
    m.save_partition(out)

    assert [s["target"] for s in _processing(out)["mask_steps"]] == ["mask_blemish"]
    with h5py.File(out, "r") as f:
        assert f["/qmap/mask"][HOT]
        assert f["/qmap/metadata/energy"][()] == 8.0


def test_the_file_names_the_program_that_wrote_it(tmp_path):
    from pysimplemask import __version__

    out = _save(_model(_scan(tmp_path, RAW)), tmp_path)
    with h5py.File(out, "r") as f:
        assert f["/qmap"].attrs["creator"] == "pysimplemask"
        assert f["/qmap"].attrs["version"] == __version__
    # and still does where boost_corr copies the group to
    with h5py.File(_as_result_file(out, tmp_path / "result.hdf"), "r") as f:
        assert f["/xpcs/qmap"].attrs["creator"] == "pysimplemask"


def test_the_hash_is_that_of_the_partition_alone(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    out = _save(m, tmp_path)
    with h5py.File(out, "r") as f:
        assert f["/qmap"].attrs["hash"] == hash_numpy_dict(m.new_partition)
        # every dataset of before is still there, next to the two additions
        assert set(m.new_partition) | {"metadata", "processing"} == set(f["/qmap"])


# ------------------------------------- taking the geometry for another scan
def test_the_geometry_of_a_qmap_file_can_be_taken_for_another_scan(tmp_path):
    first = _model(_scan(tmp_path, RAW))
    first.dset.set_center_vh((22.0, 31.0))
    first.update_parameters({"energy": 9.0})
    qmap_file = _save(first, tmp_path)

    m = _model(_scan(tmp_path, name="other.h5"))      # no metadata: defaults
    saved, reason = m.find_qmap_metadata(qmap_file)
    assert saved is not None and reason == ""
    taken = m.load_qmap_metadata(qmap_file)

    assert taken["swing_angle_horizontal"] == 0.5 and taken["energy"] == 9.0
    assert (taken["beam_center_x"], taken["beam_center_y"]) == (31.0, 22.0)
    assert "detector_shape_x" not in taken and "meta_fname" not in taken
    for key, value in taken.items():
        assert m.dset.metadata[key] == value
    # the q-map is recomputed with it: the one of the first scan
    np.testing.assert_allclose(m.qmap["q"], first.qmap["q"])
    assert m.get_center("xy") == pytest.approx(first.get_center("xy"))
    # nothing is a default any more, so saving has nothing to warn about
    assert m.default_metadata_keys() == [] and _origins(_save(m, tmp_path, "b.hdf"))[
        "detector_distance"
    ] == "edited"


def test_a_default_that_is_taken_from_a_qmap_file_stays_a_default(tmp_path):
    first = _model(_scan(tmp_path))                   # defaults
    first.update_parameters({"energy": 9.0})
    qmap_file = _save(first, tmp_path)

    m = _model(_scan(tmp_path, RAW, name="other.h5"))  # real metadata
    m.load_qmap_metadata(qmap_file)
    origins = _origins(_save(m, tmp_path, "b.hdf"))
    assert origins["detector_distance"] == "default"   # nobody ever gave it
    assert origins["energy"] == "edited"
    assert "detector_distance" in m.default_metadata_keys()


def _older_qmap(qmap_file, path, keep=None):
    """``qmap_file`` as an older pySimpleMask saved it: no mark, no group
    ``metadata``, only the scalars next to the partition (``keep``: only
    those of them)."""
    scalars = ("energy", "detector_distance", "pixel_size", "beam_center_x",
               "beam_center_y")
    with h5py.File(qmap_file, "r") as src, h5py.File(path, "w") as dst:
        src.copy("/qmap", dst)
        del dst["/qmap/metadata"], dst["/qmap/processing"]
        del dst["/qmap"].attrs["creator"]
        for key in scalars:
            if keep is not None and key not in keep:
                del dst["/qmap"][key]
    return str(path)


def test_geometry_is_not_taken_from_a_file_that_has_none_to_give(tmp_path):
    m = _model(_scan(tmp_path, name="other.h5"))
    before = dict(m.dset.metadata)

    # a TIFF, an HDF file of something else, and no file at all
    tif = tmp_path / "mask.tif"
    tifffile.imwrite(tif, np.ones((H, W), np.uint8), photometric="minisblack")
    mask_only = tmp_path / "mask.h5"
    with h5py.File(mask_only, "w") as f:
        f["/qmap/mask"] = np.ones((H, W), bool)
    for fname in (tif, _scan(tmp_path, name="raw.h5"), mask_only,
                  tmp_path / "missing.hdf"):
        saved, reason = m.find_qmap_metadata(str(fname))
        assert saved is None and reason == "the file has none of the geometry values"
        assert m.load_qmap_metadata(str(fname)) == {}
    assert m.dset.metadata == before


def test_the_mark_of_pysimplemask_is_not_needed(tmp_path):
    qmap_file = _save(_model(_scan(tmp_path, RAW)), tmp_path)
    with h5py.File(qmap_file, "r+") as f:
        del f["/qmap"].attrs["creator"]
    m = _model(_scan(tmp_path, name="other.h5"))
    taken = m.load_qmap_metadata(qmap_file)
    assert taken["swing_angle_horizontal"] == 0.5
    assert (taken["beam_center_x"], taken["beam_center_y"]) == (30.0, 20.0)


def test_an_older_qmap_gives_the_part_it_has(tmp_path):
    first = _model(_scan(tmp_path, RAW))             # swing 0.5, center (30, 20)
    older = _older_qmap(_save(first, tmp_path), tmp_path / "older.hdf")

    # for a scan of the same setup: its swing angle is kept, and the center
    # is the one that puts the beam where the file says
    m = _model(_scan(tmp_path, RAW, name="next.h5"))
    m.update_parameters({"beam_center_x": 1.0, "beam_center_y": 2.0, "energy": 5.0})
    saved, _ = m.find_qmap_metadata(older)
    assert sorted(saved["keys"]) == [
        "beam_center_x", "beam_center_y", "detector_distance", "energy", "pixel_size",
    ]
    taken = m.load_qmap_metadata(older)
    assert sorted(taken) == sorted(saved["keys"])
    assert m.dset.metadata["swing_angle_horizontal"] == 0.5
    assert m.dset.metadata["beam_center_x"] == pytest.approx(30.0)
    assert m.dset.metadata["beam_center_y"] == pytest.approx(20.0)
    assert m.dset.metadata["energy"] == 8.0
    assert m.get_center("xy") == pytest.approx(first.get_center("xy"))
    np.testing.assert_allclose(m.qmap["q"], first.qmap["q"])

    # for a scan that knows of no swing angle: the beam is still where the
    # file says, which is all that can be had
    m = _model(_scan(tmp_path, name="no_metadata.h5"))
    m.load_qmap_metadata(older)
    assert m.dset.metadata["swing_angle_horizontal"] == 0.0
    assert m.get_center("xy") == pytest.approx(first.get_center("xy"))
    assert m.dset.metadata["beam_center_x"] == pytest.approx(first.get_center("xy")[0])


def test_the_center_that_a_file_would_give_is_told_without_loading_it(tmp_path):
    first = _model(_scan(tmp_path, RAW))             # swing 0.5, center (30, 20)
    qmap_file = _save(first, tmp_path)
    older = _older_qmap(qmap_file, tmp_path / "older.hdf")
    shown = first.get_center("vh")                   # the swing shift is in it
    assert shown[1] != pytest.approx(30.0)

    m = _model(_scan(tmp_path, name="other.h5"))     # defaults, no swing
    before = dict(m.dset.metadata)
    for fname in (qmap_file, older):
        assert m.find_qmap_center(fname) == pytest.approx(shown)
        assert m.find_qmap_center(fname, mode="xy") == pytest.approx(shown[::-1])
    assert m.dset.metadata == before
    # and it is where the center is once the file is loaded
    m.load_qmap_metadata(older)
    assert m.get_center("vh") == pytest.approx(shown)

    # a file that gives no beam center gives none to tell
    no_center = _older_qmap(qmap_file, tmp_path / "energy.hdf", keep=("energy",))
    assert m.find_qmap_center(no_center) is None
    assert m.find_qmap_center(str(tmp_path / "missing.hdf")) is None


def test_a_single_value_is_enough(tmp_path):
    first = _model(_scan(tmp_path, RAW))
    partial = _older_qmap(_save(first, tmp_path), tmp_path / "partial.hdf",
                          keep=("energy",))
    m = _model(_scan(tmp_path, name="other.h5"))
    before = dict(m.dset.metadata)

    saved, reason = m.find_qmap_metadata(partial)
    assert saved["keys"] == ["energy"] and reason == ""
    assert m.load_qmap_metadata(partial) == {"energy": 8.0}
    after = dict(m.dset.metadata)
    assert after.pop("energy") == 8.0 and before.pop("energy") != 8.0
    assert after == before          # what the file does not have stays


def test_geometry_of_another_detector_shape_can_be_taken(tmp_path):
    # that is for the user to decide: the values are there
    qmap_file = _save(_model(_scan(tmp_path, RAW)), tmp_path)
    other = tmp_path / "wide.h5"
    with h5py.File(other, "w") as f:
        f["/entry/data/data"] = np.ones((4, H, W + 8), np.uint16)
    m = _model(str(other))
    saved, reason = m.find_qmap_metadata(qmap_file)
    assert saved is not None and saved["shape"] == (H, W)
    taken = m.load_qmap_metadata(qmap_file)
    assert taken["energy"] == 8.0 and "detector_shape_x" not in taken
    assert m.dset.metadata["detector_shape_x"] == W + 8


# ------------------------------------------------- reading a result file back
def _as_result_file(qmap_file, path):
    """What boost_corr makes of a qmap file: /qmap copied to /xpcs/qmap."""
    with h5py.File(qmap_file, "r") as src, h5py.File(path, "w") as dst:
        src.copy("/qmap", dst, name="/xpcs/qmap")
        dst["/xpcs/temporal_mean/scattering_2d"] = np.ones((1, H, W), np.float32)
    return str(path)


def test_a_result_file_gives_back_the_geometry_it_was_made_with(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    result = _as_result_file(_save(m, tmp_path), tmp_path / "result.hdf")

    again = SimpleMaskModel()
    assert again.read_data(result)
    assert again.dset.ftype == "XPCS_Result"
    meta = again.dset.metadata
    assert meta["swing_angle_horizontal"] == 0.5
    assert (meta["beam_center_x"], meta["beam_center_y"]) == (30.0, 20.0)
    # so the q-map is the one of the partition, and the center on screen too
    np.testing.assert_allclose(again.qmap["q"], m.qmap["q"])
    assert again.get_center("xy") == pytest.approx(m.get_center("xy"))
    assert again.dset.describe_metadata()["values"]["energy"]["origin"] == "file"

    # the partition of the file is kept as it is: nothing is known to add
    out = str(tmp_path / "again.hdf")
    again.save_partition(out)
    with h5py.File(out, "r") as f:
        assert "metadata" not in f["/qmap"] and "processing" not in f["/qmap"]


def test_a_default_stays_one_through_a_result_file(tmp_path):
    m = _model(_scan(tmp_path))
    m.update_parameters({"energy": 11.0})
    result = _as_result_file(_save(m, tmp_path), tmp_path / "result.hdf")

    again = SimpleMaskModel()
    assert again.read_data(result)
    values = again.dset.describe_metadata()["values"]
    assert values["detector_distance"]["origin"] == "default"
    assert values["energy"]["origin"] == "file"      # it was edited: a real value


def test_a_result_file_without_the_geometry_reads_as_before(tmp_path):
    m = _model(_scan(tmp_path, RAW))
    result = _as_result_file(_save(m, tmp_path), tmp_path / "result.hdf")
    with h5py.File(result, "r+") as f:
        del f["/xpcs/qmap/metadata"]

    again = SimpleMaskModel()
    assert again.read_data(result)
    meta = again.dset.metadata
    assert meta["swing_angle_horizontal"] == 0.0
    assert meta["beam_center_x"] == pytest.approx(m.get_center("xy")[0])
    values = again.dset.describe_metadata()["values"]
    assert values["swing_angle_horizontal"]["origin"] == "default"
    assert values["energy"]["origin"] == "file"
