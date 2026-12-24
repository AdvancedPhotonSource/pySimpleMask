# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The picture of the image that the ``view_image`` tool returns.

It is drawn from the data, not grabbed from the window: the axes count
detector pixels, so a model (or a person) can read a position off it and give
it back to a tool. matplotlib draws it without a display and without pyplot,
which would bring a GUI backend of its own into the window's process.
"""

from __future__ import annotations

import io

import numpy as np

# The longer side of the picture in pixels: enough to tell single detector
# pixels apart in a crop, small enough to send.
PICTURE_PX = 900
DPI = 100
# A crop of at most this many detector pixels across gets a grid line on
# every pixel edge.
GRID_MAX_PX = 40


def clip_region(shape, x_min=None, x_max=None, y_min=None, y_max=None):
    """The part of an image of ``shape`` (rows, columns) to show, as
    ``(row0, row1, col0, col1)`` with the ends not included. A limit that is
    not given is that of the image. Raises ``ValueError`` if nothing of the
    image is inside."""
    height, width = shape
    col0 = 0 if x_min is None else int(np.floor(x_min))
    col1 = width if x_max is None else int(np.ceil(x_max)) + 1
    row0 = 0 if y_min is None else int(np.floor(y_min))
    row1 = height if y_max is None else int(np.ceil(y_max)) + 1
    col0, row0 = max(col0, 0), max(row0, 0)
    col1, row1 = min(col1, width), min(row1, height)
    if col1 <= col0 or row1 <= row0:
        raise ValueError(
            f"the region is outside the image, which is {width} wide and {height} high"
        )
    return row0, row1, col0, col1


def render_image(
    image,
    region,
    *,
    title="",
    log_scale=False,
    binary=False,
    discrete=False,
    center_xy=None,
    outlines=(),
    colorbar_label="",
):
    """Draw ``image[region]`` with axes in detector pixels; returns PNG bytes.

    ``region`` is ``(row0, row1, col0, col1)`` as ``clip_region`` gives it.
    ``center_xy`` is marked with a cross when it is inside; ``outlines`` are
    arrays of (row, col) vertices, one per shape, drawn closed. ``binary``
    shows a mask (1 kept, 0 masked) in two fixed colors, ``discrete`` a map of
    bin numbers; ``log_scale`` is for intensities, whose values at or below
    zero are then left blank.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap, LogNorm
    from matplotlib.figure import Figure

    row0, row1, col0, col1 = region
    crop = np.asarray(image[row0:row1, col0:col1], dtype=float)
    height, width = crop.shape
    scale = PICTURE_PX / max(width, height) / DPI
    figsize = (max(width * scale, 3.5) + 1.6, max(height * scale, 3.0) + 0.9)
    fig = Figure(figsize=figsize, dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    kwargs = {"interpolation": "nearest"}
    note = ""
    if binary:
        kwargs.update(cmap=ListedColormap(["#b3261e", "#e6e6e6"]), vmin=0, vmax=1)
        colorbar_label = "0 = masked (red), 1 = kept"
    elif discrete:
        kwargs.update(cmap="turbo")
        crop = np.where(crop > 0, crop, np.nan)
        colorbar_label = colorbar_label or "bin (blank = not in a bin)"
    elif log_scale:
        positive = crop[np.isfinite(crop) & (crop > 0)]
        if positive.size and positive.max() > positive.min():
            kwargs.update(norm=LogNorm(vmin=positive.min(), vmax=positive.max()), cmap="viridis")
            crop = np.where(crop > 0, crop, np.nan)
            note = " (log scale; blank = zero or masked)"
        else:
            kwargs.update(cmap="viridis")
    else:
        kwargs.update(cmap="viridis")

    # pixel (row, col) covers [col - 0.5, col + 0.5] x [row - 0.5, row + 0.5],
    # row 0 on top: a tick at an integer is the middle of that pixel
    extent = (col0 - 0.5, col1 - 0.5, row1 - 0.5, row0 - 0.5)
    shown = ax.imshow(crop, origin="upper", extent=extent, **kwargs)
    bar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label(colorbar_label)
    if binary:
        bar.set_ticks([0, 1])

    for vertices in outlines:
        vertices = np.asarray(vertices, dtype=float)
        if len(vertices) < 2:
            continue
        closed = np.vstack([vertices, vertices[:1]])
        ax.plot(closed[:, 1], closed[:, 0], color="black", lw=2.6)
        ax.plot(closed[:, 1], closed[:, 0], color="#ffd400", lw=1.3)
    if center_xy is not None:
        cx, cy = center_xy
        if col0 - 0.5 <= cx <= col1 - 0.5 and row0 - 0.5 <= cy <= row1 - 0.5:
            ax.plot(cx, cy, marker="+", ms=22, mew=3.2, color="black")
            ax.plot(cx, cy, marker="+", ms=20, mew=1.4, color="white")

    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("x (column, px)")
    ax.set_ylabel("y (row, px)")
    ax.set_title(f"{title}{note}", fontsize=10)
    ax.tick_params(labelsize=8, top=True, right=True)
    if max(width, height) <= GRID_MAX_PX:
        ax.set_xticks(np.arange(col0, col1) - 0.5, minor=True)
        ax.set_yticks(np.arange(row0, row1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=0.3, alpha=0.5)
        ax.tick_params(which="minor", length=0)
    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()
