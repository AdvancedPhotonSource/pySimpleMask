# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The picture of the image that view_image returns."""

import io

import numpy as np
import pytest

from pysimplemask.agent import render

PNG = b"\x89PNG\r\n\x1a\n"


def _size(png):
    import struct

    return struct.unpack(">II", png[16:24])


def test_clip_region_defaults_to_the_whole_image():
    assert render.clip_region((30, 40)) == (0, 30, 0, 40)


def test_clip_region_includes_both_limits_and_stays_inside():
    assert render.clip_region((30, 40), x_min=5, x_max=9, y_min=2, y_max=2) == (2, 3, 5, 10)
    assert render.clip_region((30, 40), x_min=-50, x_max=500, y_min=28.2) == (28, 30, 0, 40)


def test_clip_region_outside_the_image_is_an_error():
    with pytest.raises(ValueError, match="40 wide and 30 high"):
        render.clip_region((30, 40), x_min=100)
    with pytest.raises(ValueError):
        render.clip_region((30, 40), y_min=10, y_max=5)


def test_render_gives_a_png_of_a_size_to_send():
    image = np.random.default_rng(0).poisson(5, size=(300, 500)).astype(float)
    png = render.render_image(image, (0, 300, 0, 500), title="t", log_scale=True)
    assert png.startswith(PNG)
    width, height = _size(png)
    assert 600 < width <= 1200 and 300 < height <= 1200


def test_render_axes_count_detector_pixels():
    """A bright pixel is drawn where the axes say it is: at (x, y) of the
    data, y counted from the top."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401  (Agg, no display)

    image = np.zeros((60, 80))
    image[10, 70] = 1.0      # row 10 (near the top), column 70 (near the right)
    png = render.render_image(image, (0, 60, 0, 80))
    import matplotlib.image as mpimg

    picture = mpimg.imread(io.BytesIO(png))[..., :3]
    # viridis: the one bright pixel is yellow (much red, little blue), the rest dark violet
    yellow = (picture[..., 0] > 0.8) & (picture[..., 1] > 0.8) & (picture[..., 2] < 0.4)
    rows, cols = np.nonzero(yellow)
    assert rows.size
    height, width = yellow.shape
    assert cols.mean() > 0.6 * width * 0.8     # right part of the axes
    assert rows.mean() < 0.4 * height          # upper part


def test_render_takes_all_the_kinds_of_channel():
    image = np.arange(20 * 30, dtype=float).reshape(20, 30) % 5
    region = (0, 20, 0, 30)
    outline = np.array([[2.0, 2.0], [2.0, 10.0], [8.0, 10.0]])
    for kwargs in ({"binary": True}, {"discrete": True}, {"log_scale": True}, {}):
        png = render.render_image(image, region, center_xy=(15.0, 10.0),
                                  outlines=[outline], **kwargs)
        assert png.startswith(PNG)


def test_render_of_an_image_without_positive_values_does_not_fail():
    png = render.render_image(np.zeros((10, 10)), (0, 10, 0, 10), log_scale=True)
    assert png.startswith(PNG)


def test_render_does_not_use_pyplot():
    """pyplot would start a GUI backend of its own inside the window."""
    import subprocess
    import sys

    code = (
        "import sys, numpy as np\n"
        "from pysimplemask.agent import render\n"
        "render.render_image(np.ones((5, 5)), (0, 5, 0, 5))\n"
        "print('matplotlib.pyplot' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
