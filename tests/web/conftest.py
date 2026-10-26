# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Fixtures of the web tests: a synthetic multi-frame HDF5 file, the loaded model singleton,
and a way to call a callback as if a given component had triggered it."""

import h5py
import numpy as np
import pytest

dash = pytest.importorskip("dash")

from dash._callback_context import context_value  # noqa: E402
from dash._utils import AttributeDict  # noqa: E402


def set_trigger(component_id, prop="n_clicks"):
    """Make ``dash.ctx.triggered_id`` report ``component_id`` inside the next callback call."""
    context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": f"{component_id}.{prop}", "value": 1}],
        inputs_list=[], states_list=[], outputs_list=[],
    ))


def synthetic_frames():
    """4 frames of 32 × 40 with a radial falloff and a hot pixel, so thresholds, outliers and
    partitions all have something to work on."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:32, 0:40]
    base = 2000.0 / (1.0 + np.hypot(yy - 15.0, xx - 20.0)) + 5.0
    frames = np.stack([base + rng.poisson(5, size=base.shape) for _ in range(4)]).astype(np.uint16)
    frames[:, 3, 5] = 60000
    return frames


@pytest.fixture
def synthetic_file(tmp_path):
    path = tmp_path / "scan_0001.h5"
    with h5py.File(path, "w") as h:
        h["/entry/data/data"] = synthetic_frames()
    return str(path)


@pytest.fixture
def web_app():
    from pysimplemask.web import server

    server.configure(path="/tmp")
    return server


@pytest.fixture
def loaded(web_app, synthetic_file):
    """The model singleton with the synthetic file loaded (all frames averaged)."""
    model = web_app.model
    assert model.read_data(synthetic_file, beamline="APS_8IDI", num_frames=0)
    return model
