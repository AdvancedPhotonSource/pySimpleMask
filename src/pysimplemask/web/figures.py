# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Plotly figures of the web app: the detector image and the outlier-removal profiles."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# perceptual maps first; jet (familiar at beamlines) and the Qt GUI's other maps after
COLORMAPS = ("viridis", "inferno", "magma", "cividis", "gray", "jet", "hot", "RdBu_r", "turbo")
INK, MUTED, GRID, SURFACE = "#1f1f1d", "#62615d", "#e6e5e1", "#ffffff"
CROSSHAIR = "#ffffff"
_FONT = dict(family="psm-ui, Inter, system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK)
# the color of a drawn ROI by its mode: masked-out regions solid, kept regions dashed (as in the Qt GUI)
SHAPE_STYLE = {"exclusive": dict(color="#ff5a36", width=2, dash="solid"),
               "inclusive": dict(color="#36d1ff", width=2, dash="dash")}
DRAGMODES = {"off": "pan", "rect": "drawrect", "ellipse": "drawcircle", "polygon": "drawclosedpath"}

IMAGE_CONFIG = {"displaylogo": False, "scrollZoom": True, "modeBarButtonsToAdd": ["eraseshape"],
                "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
                "toImageButtonOptions": {"scale": 2, "filename": "pysimplemask"}}


def colorscale(colormap: str, n: int = 32) -> list:
    """A Plotly colorscale sampled from the matplotlib colormap ``colormap``."""
    cmap = plt.get_cmap(colormap)
    out = []
    for i in range(n):
        t = i / (n - 1)
        r, g, b, _ = cmap(t)
        out.append([t, f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})"])
    return out


def log_image(arr: np.ndarray) -> np.ndarray:
    """``log10`` of ``arr`` with non-positive values set to the smallest positive one."""
    display = np.asarray(arr, dtype=np.float64)
    positive = display[display > 0]
    floor = float(positive.min()) if positive.size else 1.0
    return np.log10(np.maximum(display, floor))


def intensity_limits(arr: np.ndarray, contrast=(0.0, 100.0)) -> tuple[float, float]:
    """``(vmin, vmax)`` of ``arr`` at the percentiles ``contrast``; a flat image gets a
    unit-wide range so the colormap still has something to span."""
    finite = np.asarray(arr)[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = (contrast or (0.0, 100.0))
    vmin, vmax = np.percentile(finite, [float(low), float(high)])
    if not vmax > vmin:
        vmin, vmax = float(finite.min()), float(finite.max())
    if not vmax > vmin:
        vmax = vmin + 1.0
    return float(vmin), float(vmax)


def render_rgb(arr: np.ndarray, colormap: str, vmin: float, vmax: float) -> np.ndarray:
    """``arr`` through ``colormap`` between ``vmin`` and ``vmax`` as H×W×3 uint8."""
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    rgba = plt.get_cmap(colormap)(norm(np.asarray(arr, dtype=np.float64)))
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def placeholder_figure(message: str) -> go.Figure:
    """An empty figure showing a centered message (nothing loaded yet, or an error)."""
    fig = go.Figure()
    fig.update_layout(template="simple_white", font=_FONT, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=16, r=16, t=16, b=16),
                      annotations=[dict(text=message, showarrow=False, font=dict(size=14, color=MUTED))])
    return fig


def crosshair_trace(row: float, col: float, shape: tuple[int, int]) -> go.Scatter | None:
    """A white crosshair at the beam center ``(row, col)``, or None when it lies outside
    the image (Plotly would widen the axes to include it and shrink the image)."""
    h, w = shape
    if not (0 <= row < h and 0 <= col < w):
        return None
    arm = max(h, w) * 0.02
    return go.Scatter(x=[col - arm, col + arm, None, col, col], y=[row, row, None, row - arm, row + arm],
                      mode="lines", line=dict(color=CROSSHAIR, width=1.5), hoverinfo="skip", showlegend=False,
                      name="beam center")


def image_figure(arr: np.ndarray, *, colormap: str = "viridis", limits: tuple[float, float] | None = None,
                 center_vh=None, label: str = "", shapes=(), dragmode: str = "pan", newshape_mode: str = "exclusive",
                 uirevision=None, colorbar: bool = True) -> go.Figure:
    """The detector image ``arr`` (H×W) colored server-side and sent as a PNG (``go.Image``:
    a 4-megapixel detector stays small on the wire), with a color bar for ``limits``, the
    beam-center crosshair, the drawn ROI ``shapes`` (Plotly shape dicts) and the drawing
    ``dragmode`` of the Draw tab. ``uirevision`` keeps the zoom across updates."""
    if limits is None:
        limits = intensity_limits(arr)
    vmin, vmax = limits
    rgb = render_rgb(arr, colormap, vmin, vmax)
    fig = px.imshow(rgb, origin="upper", binary_string=True)
    fig.data[0].hovertemplate = "x %{x}, y %{y}<extra></extra>"
    if colorbar:
        # the bar is as tall as a wide image is likely to be drawn (equal-aspect axes leave a wide
        # image short in the plot area), centered on it; a square or tall image gets the full height
        h, w = rgb.shape[:2]
        length = min(1.0, max(0.35, 1.25 * h / w))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False, name="scale",
            marker=dict(colorscale=colorscale(colormap), cmin=vmin, cmax=vmax, showscale=True,
                        colorbar=dict(title=dict(text=label, side="right"), thickness=12, outlinewidth=0,
                                      len=length, y=0.5, yanchor="middle"))))
    if center_vh is not None:
        trace = crosshair_trace(float(center_vh[0]), float(center_vh[1]), rgb.shape[:2])
        if trace is not None:
            fig.add_trace(trace)
    fig.update_layout(
        template="simple_white", font=_FONT, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        margin=dict(l=48, r=8, t=12, b=40), uirevision=uirevision, dragmode=dragmode,
        shapes=list(shapes), showlegend=False,
        newshape=dict(line=SHAPE_STYLE.get(newshape_mode, SHAPE_STYLE["exclusive"]),
                      fillcolor="rgba(255,255,255,0.06)"),
        xaxis_title="x (column)", yaxis_title="y (row)")
    axis = dict(showline=True, linecolor=MUTED, ticks="outside", tickcolor=MUTED, showgrid=False, zeroline=False,
                showticklabels=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def outlier_figure(saxs1d, x_label: str) -> go.Figure:
    """The reference profile, the cutoff and the maximum per bin of an outlier evaluation
    (``SimpleMaskModel.compute_saxs1d`` / ``compute_adjacent_saxs1d``), intensity on a log axis."""
    fig = go.Figure()
    x = np.asarray(saxs1d[0])
    for row, name, color in ((1, "reference average", "#1baf7a"), (2, "cutoff", "#2a78d6"),
                             (3, "maximum", "#e34948")):
        y = np.asarray(saxs1d[row], dtype=np.float64)
        y = np.where(y > 0, y, np.nan)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=2),
                                 hovertemplate=f"{name}<br>%{{x:.5g}}, %{{y:.4g}}<extra></extra>"))
    fig.update_layout(template="simple_white", font=_FONT, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      margin=dict(l=56, r=12, t=8, b=44), xaxis_title=x_label, yaxis_title="intensity",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left", font=dict(size=11)))
    axis = dict(showline=True, linecolor=MUTED, ticks="outside", tickcolor=MUTED, gridcolor=GRID, zeroline=False)
    fig.update_xaxes(**axis)
    fig.update_yaxes(type="log", **axis)
    return fig
