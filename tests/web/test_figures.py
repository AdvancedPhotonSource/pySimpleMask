# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The figures: the detector image (PNG trace, color bar, crosshair, shapes) and the outlier profiles."""

import numpy as np
import pytest

dash = pytest.importorskip("dash")
import plotly.graph_objects as go  # noqa: E402

from pysimplemask.web.figures import (  # noqa: E402
    COLORMAPS,
    colorscale,
    image_figure,
    intensity_limits,
    log_image,
    outlier_figure,
    placeholder_figure,
)


def test_image_figure_traces():
    arr = np.linspace(0, 1, 64 * 48).reshape(64, 48)
    fig = image_figure(arr, colormap="jet", center_vh=(10, 20), label="I")
    assert [t.type for t in fig.data] == ["image", "scatter", "scatter"]
    assert fig.data[0].source.startswith("data:image/png")
    assert fig.data[1].marker.showscale and fig.data[1].marker.cmax == pytest.approx(1.0)
    assert fig.layout.dragmode == "pan"


def test_image_figure_skips_an_outside_crosshair_and_keeps_shapes():
    arr = np.ones((8, 8))
    shapes = [{"type": "rect", "x0": 1, "y0": 1, "x1": 3, "y1": 3}]
    fig = image_figure(arr, center_vh=(-5, 2), shapes=shapes, dragmode="drawrect", colorbar=False)
    assert [t.type for t in fig.data] == ["image"]
    assert len(fig.layout.shapes) == 1 and fig.layout.dragmode == "drawrect"


def test_colormaps_produce_different_images():
    arr = np.linspace(0, 1, 64).reshape(8, 8)
    sources = {image_figure(arr, colormap=c, colorbar=False).data[0].source for c in COLORMAPS[:3]}
    assert len(sources) == 3


def test_colorscale_and_limits():
    scale = colorscale("viridis", n=5)
    assert len(scale) == 5 and scale[0][0] == 0 and scale[-1][0] == 1
    arr = np.arange(100, dtype=float)
    assert intensity_limits(arr) == (0.0, 99.0)
    lo, hi = intensity_limits(arr, (10, 90))
    assert lo == pytest.approx(9.9) and hi == pytest.approx(89.1)
    assert intensity_limits(np.zeros(4)) == (0.0, 1.0)      # a flat image still spans something
    assert np.all(np.isfinite(log_image(np.array([[0.0, 10.0], [100.0, 0.0]]))))


def test_placeholder_and_outlier_figures():
    assert isinstance(placeholder_figure("hi"), go.Figure)
    x = np.linspace(0.01, 0.1, 10)
    saxs1d = np.vstack([x, x * 100, x * 200, x * 300, x * 100])
    fig = outlier_figure(saxs1d, "q (Å⁻¹)")
    assert [t.name for t in fig.data] == ["reference average", "cutoff", "maximum"]
    assert fig.layout.yaxis.type == "log"
