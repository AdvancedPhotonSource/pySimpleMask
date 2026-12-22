# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the web Outlier tab: the photon-statistics methods."""

import h5py
import numpy as np
import pytest

dash = pytest.importorskip("dash")

from pysimplemask.web import mask_callbacks  # noqa: E402
from pysimplemask.web.mask_layout import build_mask_section  # noqa: E402
from pysimplemask.web.server import model  # noqa: E402

HOT, DEAD, FLICKER = (4, 4), (16, 24), (12, 20)


def _frames():
    rng = np.random.default_rng(0)
    frames = rng.poisson(20.0, (32, 24, 32)).astype(np.uint16)
    frames[:, HOT[0], HOT[1]] = rng.poisson(400.0, 32)
    frames[:, DEAD[0], DEAD[1]] = 0
    frames[:, FLICKER[0], FLICKER[1]] = 0
    frames[::8, FLICKER[0], FLICKER[1]] = 160
    return frames


def _load(tmp_path, data, name="scan.h5"):
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = data
    assert model.read_data(str(path), num_frames=0)


def _evaluate(method):
    _, _, status = mask_callbacks.outlier_evaluate(
        1, "boxes", method, 5.0, 8, "viridis", []
    )
    zero_loc = model.mask_kernel.workers["mask_outlier"].zero_loc
    return status, sorted(zip(*zero_loc.tolist()))


def test_saving_a_partition_of_default_metadata_says_so(tmp_path):
    from pysimplemask.web import partition_callbacks

    _load(tmp_path, _frames())          # no metadata: the reader's defaults
    model.update_parameters({"energy": 9.5})
    model.compute_partition(mode="q-phi", dq_num=3, sq_num=6, dp_num=1, sp_num=1)
    out = str(tmp_path / "qmap.h5")
    status = partition_callbacks.save_partition_cb(1, out)

    assert status.startswith(f"Partition saved to {out}")
    assert "default values" in status and "detector_distance" in status
    assert "energy" not in status
    with h5py.File(out, "r") as f:
        assert f["/qmap/metadata/energy"].attrs["origin"] == "edited"


def _find(component, component_id):
    if getattr(component, "id", None) == component_id:
        return component
    children = getattr(component, "children", None) or []
    for child in children if isinstance(children, list) else [children]:
        found = _find(child, component_id)
        if found is not None:
            return found
    return None


def test_method_dropdown_offers_the_photon_statistics_methods():
    dropdown = _find(build_mask_section(), "outlier-method")
    assert [option["value"] for option in dropdown.options] == [
        "mad", "percentile", "poisson", "temporal"
    ]


def test_poisson_previews_the_hot_and_the_dead_pixel(tmp_path):
    _load(tmp_path, _frames())
    status, pixels = _evaluate("poisson")
    assert pixels == [HOT, DEAD]
    assert status.startswith("Outlier preview")


def test_temporal_previews_the_flickering_pixel(tmp_path):
    _load(tmp_path, _frames())
    assert _evaluate("temporal")[1] == [FLICKER]


def test_temporal_on_a_single_image_previews_nothing(tmp_path):
    _load(tmp_path, _frames())
    assert _evaluate("poisson")[1] == [HOT, DEAD]
    # the next file has no frames: its preview must not keep the last one
    _load(tmp_path, _frames()[0], name="image.h5")
    status, pixels = _evaluate("temporal")
    assert pixels == []
    assert status.startswith("Not available for this file")
