# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""What each tool of ``pysimplemask.agent.tools`` does in the window.

``AgentTools.call(name, arguments)`` checks the arguments against the schema
of the tool and calls ``tool_<name>``, which turns them into an action of the
main window (``control/action.py``) and returns what the action returned.
Three things are done here and not in the actions, because they are a matter
of how an agent is spoken to:

* positions come and go as ``x`` (column) and ``y`` (row);
* what would throw work away needs a word of consent (``discard_current``,
  ``confirm``), where a person would simply have pressed the button;
* metadata that was edited and not updated is updated first, and the result
  says so, where a person would have been asked.
"""

from __future__ import annotations

import base64
import math
import os

import numpy as np

from pysimplemask import __version__
from pysimplemask.agent import render
from pysimplemask.agent.tools import WINDOW_TOOLS
from pysimplemask.core.probes import (
    find_shadow_edge,
    map_profile,
    radial_profile,
    region_stats,
)
from pysimplemask.core.reader.base_reader import DISPLAY_FIELD
from pysimplemask.gui.control.action import ActionError
from pysimplemask.gui.model.roi_extract import roi_outline_vertices

_SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in WINDOW_TOOLS}
_JSON_TYPES = {
    "number": (int, float),
    "integer": (int,),
    "string": (str,),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list, tuple),
}
_SHAPE_NAMES = {
    "circle": "Circle",
    "ellipse": "Ellipse",
    "rectangle": "Rectangle",
    "polygon": "Polygon",
    "line": "Rectangle",        # a line is a long, thin rectangle
}


def check_arguments(name: str, arguments: dict) -> None:
    """Check ``arguments`` against the schema of tool ``name``: the names, what
    is required, the types and the choices. An ``ActionError`` says what is
    wrong, in words a model can act on."""
    schema = _SCHEMAS[name]
    properties = schema.get("properties", {})
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ActionError(
            f"{name} has no argument {', '.join(unknown)}; "
            f"its arguments are: {', '.join(properties) or 'none'}"
        )
    missing = [key for key in schema.get("required", []) if arguments.get(key) is None]
    if missing:
        raise ActionError(f"{name} needs {', '.join(missing)}")
    for key, value in arguments.items():
        if value is None:
            continue
        spec = properties[key]
        kind = spec.get("type")
        allowed = _JSON_TYPES.get(kind)
        # bool is an int in Python, and not a number here
        wrong = allowed is not None and (
            not isinstance(value, allowed) or (kind != "boolean" and isinstance(value, bool))
        )
        if wrong:
            raise ActionError(f"{key} must be a {kind}; got {value!r}")
        if "enum" in spec and value not in spec["enum"]:
            choices = ", ".join(str(item) for item in spec["enum"])
            raise ActionError(f"{key} must be one of: {choices}; got {value!r}")
        for bound, bad, word in (
            ("minimum", lambda v, m: v < m, "at least"),
            ("maximum", lambda v, m: v > m, "at most"),
            ("exclusiveMinimum", lambda v, m: v <= m, "more than"),
        ):
            if bound in spec and bad(value, spec[bound]):
                raise ActionError(f"{key} must be {word} {spec[bound]}; got {value!r}")


def _round(value, digits=4):
    """A number with ``digits`` significant digits, or None for one that is
    not finite: short enough to send by the hundreds, and valid JSON."""
    value = float(value)
    if not math.isfinite(value):
        return None
    if value == 0:
        return 0.0
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


class AgentTools:
    """The tools of an agent, for one main window."""

    def __init__(self, window):
        self.window = window

    def call(self, name: str, arguments: dict | None) -> dict:
        if name not in _SCHEMAS:
            raise ActionError(
                f"this window has no tool {name!r}: the window and the bridge are "
                "of different versions of pysimplemask"
            )
        arguments = dict(arguments or {})
        check_arguments(name, arguments)
        given = {key: value for key, value in arguments.items() if value is not None}
        return getattr(self, f"tool_{name}")(**given)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _update_stale_metadata(self, result: dict) -> None:
        """Metadata that was edited and not updated: update it first (a person
        is asked about it by a dialog), and say so in ``result``."""
        window = self.window
        if window.sm.is_ready() and window.btn_update_parameters.isEnabled():
            window.update_parameters()
            result["metadata_updated"] = (
                "the metadata had been edited in the window and not updated: it "
                "was updated first, and q recomputed"
            )

    def _work_at_stake(self) -> list:
        """What a new dataset would throw away, in words; empty if nothing."""
        window = self.window
        if not window.sm.is_ready():
            return []
        lost = []
        steps = [
            step["target"] for step in window.sm.mask_kernel.describe_steps()
            if step["target"] != "mask_blemish"
        ]
        if steps:
            lost.append(f"{len(steps)} applied mask step(s) ({', '.join(steps)})")
        shapes = window.describe_shapes()
        if shapes:
            lost.append(f"{len(shapes)} shape(s) on the image")
        if window.sm.new_partition is not None and window._partition_unsaved:
            lost.append("a partition that was not saved")
        return lost

    # ── looking ───────────────────────────────────────────────────────────────

    def tool_get_state(self) -> dict:
        window = self.window
        state = {
            "window": {
                "pid": os.getpid(),
                "version": __version__,
                "started_in": window.work_dir,
            },
            "input": window._read_load_settings(),
        }
        if not window.sm.is_ready():
            state["dataset"] = None
            state["hint"] = "no data is loaded: use load_data"
            return state

        state["dataset"] = window.describe_dataset()
        mask = window.describe_mask()
        waiting = None
        if window.btn_mask_apply.isEnabled():
            tab = window.MaskWidget.currentIndex()
            waiting = [t for t, index in window._MASK_TARGET_TABS.items() if index == tab]
        mask["evaluated_and_not_applied"] = waiting
        state["mask"] = mask
        state["shapes"] = window.describe_shapes()
        state["mask_settings"] = {
            target: window._read_mask_settings(target)
            for target in window._MASK_TARGET_TABS
            if target != "mask_draw"        # its settings are the shapes, above
        }
        partition = window.describe_partition()
        try:
            partition["settings"] = window._read_partition_settings()
        except ActionError:
            pass
        state["partition"] = partition
        state["display"] = {
            "channel": window.plot_index.currentText(),
            "log_scale": window.plot_log.isChecked(),
            "colormap": window.plot_cmap.currentText(),
            "mask_tab": window.MaskWidget.tabText(window.MaskWidget.currentIndex()),
            "output_kind": window.comboBox_output_type.currentText(),
        }
        return state

    def _channel_image(self, channel: str):
        """The image of a channel as it is drawn, and how: (image, kind)."""
        sm = self.window.sm
        if channel == "scattering":
            return sm.dset.scat, "intensity"
        if channel == "scattering * mask":
            return np.where(sm.mask, sm.dset.scat, np.nan), "intensity"
        if channel in DISPLAY_FIELD:
            kind = "binary" if channel in ("mask", "preview") else "discrete"
            return sm.dset.data_display[DISPLAY_FIELD.index(channel)], kind
        if channel in sm.qmap:
            return sm.qmap[channel], "map"
        names = ", ".join(list(DISPLAY_FIELD) + list(sm.qmap))
        raise ActionError(f"no channel {channel!r}; the channels are: {names}")

    def tool_view_image(self, channel="scattering * mask", around_center=None,
                        x_min=None, x_max=None, y_min=None, y_max=None,
                        log_scale=True) -> dict:
        window = self.window
        window._require_ready()
        image, kind = self._channel_image(channel)
        center = window._center_xy()
        region = self._region(around_center, x_min, x_max, y_min, y_max)
        outlines = []
        for key, roi in window.mp1.roi.items():
            if key.startswith("roi_"):
                outlines.extend(roi_outline_vertices(roi, window.mp1.imageItem))
        row0, row1, col0, col1 = region
        unit = window.sm.qmap_unit.get(channel, "") if kind == "map" else ""
        png = render.render_image(
            image,
            region,
            title=f"{channel} of {os.path.basename(window.sm.dset.fname)}",
            log_scale=log_scale and kind == "intensity",
            binary=kind == "binary",
            discrete=kind == "discrete",
            center_xy=(center["x"], center["y"]),
            outlines=outlines,
            colorbar_label={"intensity": "mean counts per frame",
                            "map": f"{channel} ({unit})" if unit else channel}.get(kind, ""),
        )
        return {
            "channel": channel,
            "region": {"x_min": col0, "x_max": col1 - 1, "y_min": row0, "y_max": row1 - 1},
            "center": center,
            "center_in_view": col0 <= center["x"] < col1 and row0 <= center["y"] < row1,
            "shapes_drawn": len(outlines),
            "_images": [{"mime": "image/png", "data": base64.b64encode(png).decode()}],
        }

    def tool_radial_profile(self, max_radius=200) -> dict:
        window = self.window
        window._require_ready()
        center_vh = window.sm.get_center(mode="vh")[:2]
        mean, counts = radial_profile(window.sm.dset.scat, window.sm.mask, center_vh, max_radius)
        peak, edge = find_shadow_edge(mean)
        result = {
            "center": window._center_xy(),
            "ring_width_px": 1,
            "mean_intensity": [_round(value) for value in mean],
            "pixels": [int(value) for value in counts],
            "explanation": (
                "entry r of each list is the ring of pixels at a distance of r to r+1 "
                "pixels from the center; null where the mask leaves no pixel"
            ),
        }
        if peak is None:
            result["note"] = "no intensity within this radius: the center may be wrong"
        else:
            result["peak_radius"] = peak
            result["shadow_edge_radius"] = edge
            result["suggested_beamstop_radius"] = edge + 3
            result["suggestion"] = (
                f"the intensity first exceeds a tenth of its peak (at r = {peak} px) at "
                f"r = {edge} px: a circle of radius {edge + 3} px about the center covers "
                "the shadow of the beamstop, if the shadow is centered there"
            )
        return result

    def _region(self, around_center, x_min, x_max, y_min, y_max):
        """The rectangle a tool was asked for, as (row0, row1, col0, col1)."""
        window = self.window
        if around_center is not None:
            if any(v is not None for v in (x_min, x_max, y_min, y_max)):
                raise ActionError("give either around_center or the limits of a region, not both")
            center = window._center_xy()
            x_min, x_max = center["x"] - around_center, center["x"] + around_center
            y_min, y_max = center["y"] - around_center, center["y"] + around_center
        try:
            return render.clip_region(window.sm.shape, x_min, x_max, y_min, y_max)
        except ValueError as exc:
            raise ActionError(str(exc)) from None

    def tool_region_stats(self, x_min=None, x_max=None, y_min=None, y_max=None,
                          around_center=None, brightest=5) -> dict:
        window = self.window
        window._require_ready()
        region = self._region(around_center, x_min, x_max, y_min, y_max)
        row0, row1, col0, col1 = region
        stats = region_stats(window.sm.dset.scat, window.sm.mask, region, brightest)
        for key in ("min", "max", "mean", "median", "p01", "p99"):
            if stats[key] is not None:
                stats[key] = _round(stats[key], 5)
        stats["brightest"] = [
            {"x": col, "y": row, "value": _round(value, 5)}
            for row, col, value in stats["brightest"]
        ]
        return {
            "region": {"x_min": col0, "x_max": col1 - 1, "y_min": row0, "y_max": row1 - 1},
            "unit": "mean counts per frame, over the pixels the mask keeps",
            **stats,
        }

    def tool_q_profile(self, num_points=100, q_min=None, q_max=None) -> dict:
        window = self.window
        window._require_ready()
        sm = window.sm
        q, mean, counts = map_profile(sm.dset.scat, sm.mask, sm.qmap["q"], num_points, q_min, q_max)
        if not len(q) or not counts.any():
            raise ActionError("no unmasked pixel has a q in this range")
        valid_q = sm.qmap["q"][sm.mask]
        result = {
            "q_unit": sm.qmap_unit.get("q", ""),
            "q_covered": {"min": _round(valid_q.min(), 5), "max": _round(valid_q.max(), 5)},
            "q": [_round(value, 5) for value in q],
            "mean_intensity": [_round(value) for value in mean],
            "pixels": [int(value) for value in counts],
            "explanation": (
                "entry i of each list is one bin of q; mean_intensity is in mean counts per "
                "frame, null where the bin has no unmasked pixel"
            ),
        }
        metadata = window.describe_dataset()["metadata"]
        defaults = [
            key for key in ("energy", "detector_distance", "pixel_size")
            if metadata.get(key, {}).get("origin") == "default"
        ]
        if defaults:
            result["warning"] = (
                "q was computed with default values, which no metadata file gave, for: "
                + ", ".join(defaults)
            )
        return result

    # ── data and geometry ─────────────────────────────────────────────────────

    def tool_load_data(self, path=None, beamline=None, frame_range=None, begin_idx=None,
                       num_frames=None, discard_current=False) -> dict:
        window = self.window
        lost = self._work_at_stake()
        if lost and not discard_current:
            raise ActionError(
                "loading a file would throw away " + ", ".join(lost)
                + ". Tell the user, and call again with discard_current=true if that is meant."
            )
        if path is None and not window.fname.text():
            raise ActionError("no file is selected in the window: give a path")
        result = window.load_data(
            fname=path, beamline=beamline, frame_range=frame_range,
            begin_idx=begin_idx, num_frames=num_frames,
        )
        if lost:
            result["discarded"] = lost
        defaults = [
            key for key, item in result["metadata"].items() if item["origin"] == "default"
        ]
        if defaults:
            result["warning"] = (
                "these geometry values are defaults, which no metadata file gave: "
                + ", ".join(defaults) + ". Show them to the user before computing q with them."
            )
        return result

    def tool_set_metadata(self, values) -> dict:
        return self.window.set_metadata(values)

    def tool_find_center(self, start="current") -> dict:
        result = self.window.find_center(start=start)
        # The beam is behind the beamstop: a center that the mask keeps was
        # found with the beamstop's shadow in the pattern, which the search follows.
        mask = self.window.sm.mask
        row, col = (round(result["center"][key]) for key in ("y", "x"))
        if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]:
            result["note"] = (
                "nothing is masked at this center. If a beamstop shadows the beam, this is "
                "the center of its shadow, which is several pixels off the beam when the "
                "beamstop does not sit centered on it: mask the beamstop and its holder, "
                "apply, and call find_center again"
            )
        if self.window.sm.dset.stype != "Transmission":
            result["warning"] = (
                "this is reflection geometry: the search assumes a pattern that is "
                "symmetric about the beam, so check the result against the image"
            )
        return result

    def tool_set_center(self, x, y) -> dict:
        return self.window.set_center(x, y)

    # ── mask ──────────────────────────────────────────────────────────────────

    def tool_mask_shape(self, shape, mode="exclusive", x=None, y=None, radius=None,
                        width=None, height=None, angle=None, points=None) -> dict:
        window = self.window
        window._require_ready()
        given = {
            "x": x, "y": y, "radius": radius, "width": width, "height": height,
            "angle": angle, "points": points,
        }
        wanted = {
            "circle": ("x", "y", "radius"),
            "ellipse": ("x", "y", "width", "height"),
            "rectangle": ("x", "y", "width", "height"),
            "polygon": ("points",),
            "line": ("points", "width"),
        }[shape]
        optional = ("angle",) if shape in ("ellipse", "rectangle") else ()
        missing = [name for name in wanted if given[name] is None]
        if missing:
            raise ActionError(f"a {shape} needs {', '.join(wanted)}; missing: {', '.join(missing)}")
        extra = [
            name for name, value in given.items()
            if value is not None and name not in wanted + optional
        ]
        if extra:
            raise ActionError(
                f"a {shape} takes {', '.join(wanted + optional)}; it has no {', '.join(extra)}"
            )

        if shape == "polygon":
            if len(points) < 3:
                raise ActionError("a polygon needs three corners or more")
            geometry = {"points": [(p["x"], p["y"]) for p in points]}
        elif shape == "line":
            if len(points) != 2:
                raise ActionError("a line needs its two ends in points")
            (x0, y0), (x1, y1) = [(p["x"], p["y"]) for p in points]
            length = math.hypot(x1 - x0, y1 - y0)
            if length == 0:
                raise ActionError("the two ends of the line are the same point")
            geometry = {
                "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                "width": length, "height": width,
                "angle": math.degrees(math.atan2(y1 - y0, x1 - x0)),
            }
        else:
            geometry = {name: given[name] for name in wanted + optional if given[name] is not None}

        result = {}
        # before the shape is drawn: an update of the metadata plots anew
        self._update_stale_metadata(result)
        result["shape"] = window.add_drawing(
            shape=_SHAPE_NAMES[shape], mode=mode, geometry=geometry
        )
        result.update(self._evaluate("mask_draw"))
        return result

    def _evaluate(self, target: str, **settings) -> dict:
        """Evaluate the mask of a tab with the given settings, as its
        Evaluate button does."""
        result = {}
        self._update_stale_metadata(result)
        result.update(self.window.evaluate_mask(target, **settings))
        result["next"] = "this is a preview: mask_apply puts it into the mask"
        return result

    def tool_mask_threshold(self, low=None, high=None, low_enable=None, high_enable=None) -> dict:
        # a limit that is given is meant to act
        if low is not None and low_enable is None:
            low_enable = True
        if high is not None and high_enable is None:
            high_enable = True
        result = self._evaluate(
            "mask_threshold", low=low, high=high, low_enable=low_enable, high_enable=high_enable
        )
        used = result["settings"]
        if not used["low_enable"] and not used["high_enable"]:
            result["note"] = "both limits are switched off: this mask removes nothing"
        # the limit that was not asked for, and is on in the window, acts too
        elif low is None and low_enable is None and used["low_enable"]:
            result["note"] = (
                f"the lower limit of the window (low = {used['low']:g}) is switched on and "
                "acts too; low_enable=false leaves it out"
            )
        elif high is None and high_enable is None and used["high_enable"]:
            result["note"] = (
                f"the upper limit of the window (high = {used['high']:g}) is switched on and "
                "acts too; high_enable=false leaves it out"
            )
        return result

    def tool_mask_range(self, constraints) -> dict:
        window = self.window
        window._require_ready()
        rows = []
        for row in constraints:
            name = row["map"]
            if name not in window.sm.qmap:
                raise ActionError(f"no map {name!r}; the maps are: {', '.join(window.sm.qmap)}")
            values = window.sm.qmap[name]
            low, high = row.get("min"), row.get("max")
            if low is None and high is None:
                raise ActionError(f"the range of {name} needs min, max or both")
            # no limit on a side: the end of the map itself
            span = float(np.nanmin(values)), float(np.nanmax(values))
            low = span[0] if low is None else low
            high = span[1] if high is None else high
            one_sided = row.get("min") is None or row.get("max") is None
            if one_sided and low > high:
                unit = window.sm.qmap_unit.get(name, "")
                raise ActionError(
                    f"no pixel is within this range of {name}: on this detector it "
                    f"goes from {span[0]:.6g} to {span[1]:.6g} {unit}".rstrip()
                )
            rows.append((name, row.get("logic", "AND"), low, high))
        result = self._evaluate("mask_parameter", constraints=rows)
        if result["valid_fraction_if_applied"] < 0.01:
            result["warning"] = (
                "almost no pixel is within these ranges: applied, this would mask nearly the "
                "whole image. Check the ranges against the maps (view_image with the map as "
                "channel shows its values)."
            )
        return result

    def tool_mask_outliers(self, groups=None, method=None, cutoff=None, num=None,
                           num_blocks=None) -> dict:
        return self._evaluate(
            "mask_outlier", groups=groups, method=method, cutoff=cutoff, num=num,
            num_blocks=num_blocks,
        )

    def tool_mask_file(self, path=None, key=None, load_metadata=None) -> dict:
        window = self.window
        window._require_ready()
        if path is None and not window.maskfile_fname.text():
            raise ActionError("no mask file is selected in the window: give a path")
        result = self._evaluate("mask_file", fname=path, key=key, load_metadata=load_metadata)
        if result["settings"]["load_metadata"] and load_metadata is None:
            # the window checks the box by itself when the file has a geometry
            result["note"] = (
                "Load Metadata is checked in the window: mask_apply will also take the "
                "geometry saved in this file (beam center, distance, ...) and recompute q. "
                "Evaluate again with load_metadata=false to keep the present geometry."
            )
        return result

    def tool_mask_pixels(self, pixels, replace=True) -> dict:
        window = self.window
        window._require_ready()
        height, width = window.sm.shape
        pairs = []
        for pixel in pixels:
            x, y = round(pixel["x"]), round(pixel["y"])
            if not (0 <= x < width and 0 <= y < height):
                raise ActionError(
                    f"pixel x={x}, y={y} is outside the image, which is {width} wide and {height} high"
                )
            pairs.append((x, y))
        return self._evaluate("mask_list", pixels=pairs, replace=replace)

    def tool_remove_shape(self, key=None) -> dict:
        window = self.window
        result = window.remove_drawing(key)
        result.update(window.evaluate_mask("mask_draw"))
        result["next"] = (
            "this is a preview of the Draw mask without the removed shape(s): "
            "mask_apply puts it into the mask"
        )
        return result

    def tool_mask_apply(self) -> dict:
        result = {}
        self._update_stale_metadata(result)
        result.update(self.window.apply_mask())
        return result

    def tool_mask_history(self, action, confirm=False) -> dict:
        window = self.window
        window._require_ready()
        if action == "reset" and not confirm:
            steps = [step["target"] for step in window.sm.mask_kernel.describe_steps()]
            raise ActionError(
                "reset forgets every step of the mask, the detector blemish included, "
                "and cannot be undone"
                + (f" (now: {', '.join(steps)})" if steps else "")
                + ". Tell the user, and call again with confirm=true if that is meant."
            )
        result = window.mask_action(action)
        if not result.pop("changed"):
            result["note"] = f"nothing to {action}: the mask is as it was"
        return result

    # ── partition and output ──────────────────────────────────────────────────

    def tool_compute_partition(self, unapplied_mask="error", **settings) -> dict:
        result = {}
        self._update_stale_metadata(result)
        result.update(self.window.compute_partition(unapplied_mask=unapplied_mask, **settings))
        if result.get("default_metadata"):
            result["warning"] = (
                "computed with default geometry values, which no metadata file gave and "
                "nobody edited: " + ", ".join(result["default_metadata"])
            )
        return result

    def tool_save_qmap(self, path, overwrite=False) -> dict:
        result = self.window.save_output(
            path, kind="Nexus-XPCS", overwrite=overwrite, make_folder=True
        )
        if result.get("default_metadata"):
            result["warning"] = (
                "the q-map was computed with default values, which no metadata file gave "
                "and nobody edited, for: " + ", ".join(result["default_metadata"])
                + ". The file marks them as defaults."
            )
        return result

    def tool_save_mask(self, path, overwrite=False) -> dict:
        return self.window.save_output(
            path, kind="Mask-Only", overwrite=overwrite, make_folder=True
        )
