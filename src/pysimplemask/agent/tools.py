# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The tools an LLM client is offered: names, descriptions, argument schemas.

This is the contract between a model and the window, and the only place it is
written down. The bridge lists these to the client; the window carries them
out (``gui/control/agent_tools.py`` has one method per tool, and a test checks
that the two agree). ``INSTRUCTIONS`` is sent to the client with the list.

Conventions, which the descriptions repeat where a model needs them:

* A position is ``x`` and ``y`` in pixels of the detector image, ``x`` the
  column and ``y`` the row, (0, 0) at the upper left: the numbers the window
  shows under the cursor. Never a bare pair.
* An argument that is left out keeps the value the window shows.
* A ``mask_*`` tool evaluates: it shows a preview and says how many pixels it
  would take. ``mask_apply`` puts the preview into the mask.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SERVER_NAME = "pysimplemask"

INSTRUCTIONS = """\
These tools drive a pySimpleMask window that the user has open and is looking at: every call \
changes what they see, exactly as if they had pressed the button. pySimpleMask makes the mask and \
the q-partition map (qmap) that XPCS/SAXS data reduction needs.

Conventions
- Positions are x and y in detector pixels: x is the column, y is the row, (0, 0) is the upper \
left corner. They are the numbers the window shows under the cursor. Angles are in degrees.
- An argument you leave out keeps the value the window currently shows, so pass what the user \
asked for and nothing else; every result lists the settings that were actually used.
- Masks take two steps, as in the window. A mask_* tool only evaluates: the window shows a \
preview and the result says how many pixels it would remove. mask_apply then puts it into the \
mask. Apply right away when the user gave exact numbers. When you chose the numbers yourself, or \
the preview removes more than you expected, show or describe the preview and ask first.
- The user can act in the window between your calls. When they did, the result carries \
user_changes: read it, and call get_state before relying on what you knew.
- Look before you act: get_state for the numbers, view_image for a picture with pixel axes, \
radial_profile to measure the beamstop, region_stats for the values of a region, q_profile for \
I(q). Do not guess a position or a radius.
- Nothing is written to disk except by save_qmap and save_mask, to the path you give. Never \
write into the folder of the raw data unless the user says so.

A usual order of work: load_data, check the geometry in get_state (energy, detector distance, \
pixel size: wrong values make every q wrong), mask the beamstop and its holder and apply, \
find_center and look at it with view_image, mask whatever else shadows the detector, \
compute_partition, save_qmap.
- The beamstop comes before find_center because the search is drawn to its shadow: while the \
shadow is not masked the search returns the center of the shadow, which is several pixels off \
the beam whenever the beamstop does not sit centered on it. The holder counts too: left \
unmasked, it pulls the center toward itself.
- If the center was searched first (the user asked for it first, or you needed it to place the \
circle), search again once the beamstop and its holder are masked and applied. The center to \
keep is the one found with them masked.
"""

_XY = {
    "x": {"type": "number", "description": "Column, in pixels of the image."},
    "y": {"type": "number", "description": "Row, in pixels of the image (0 at the top)."},
}


def _tool(name: str, description: str, properties: dict | None = None,
          required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties or {},
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return {"name": name, "description": description, "inputSchema": schema}


# Answered by the bridge itself, about the windows it can reach.
BRIDGE_TOOLS = [
    _tool(
        "list_windows",
        "List the pySimpleMask windows that are running for this user on this host: process id, "
        "the folder each was started in and the file each has loaded. Use it when a tool says "
        "that several windows are open.",
    ),
    _tool(
        "use_window",
        "Choose the window that the other tools act on, by the pid that list_windows gives. "
        "Needed only when several windows are open and the tools cannot tell which one is meant.",
        {"pid": {"type": "integer", "description": "Process id of the window."}},
        ["pid"],
    ),
]

# Carried out in the window.
WINDOW_TOOLS = [
    _tool(
        "get_state",
        "Everything about the session in the window, as numbers: the loaded file and the frames "
        "it averages, the geometry (each value with its unit and whether it came from the "
        "metadata file, is a default or was edited), the beam center, the mask (valid fraction "
        "and the steps it is made of), the shapes on the image, the settings each tab shows, the "
        "partition, and what is on screen. Read-only. Call it first, and again whenever a result "
        "carries user_changes.",
    ),
    _tool(
        "load_data",
        "Load a raw detector file into the window (APS 8-ID-I / 9-ID-D .h5/.hdf, .imm, Rigaku "
        ".bin/.bix, .tif, Timepix). The image shown is the mean over the chosen frames. This "
        "replaces the current dataset: its mask, shapes and partition are gone. If the session "
        "has applied mask steps or an unsaved partition the call is refused unless "
        "discard_current is true; tell the user what would be lost before you set it.",
        {
            "path": {"type": "string", "description": "The file. A relative path is taken from your working directory."},
            "beamline": {"type": "string", "enum": ["APS_8IDI", "APS_9IDD", "NativeFiles"],
                         "description": "Reader to use. APS_8IDI is transmission, APS_9IDD reflection (GIXS), NativeFiles is for plain TIFF/HDF images."},
            "frame_range": {"type": "string", "enum": ["All frames", "1/5 of frames", "1/2 of frames", "Custom"],
                            "description": "Which frames to average, from the first one."},
            "begin_idx": {"type": "integer", "minimum": 0, "description": "First frame of a custom range (selects Custom)."},
            "num_frames": {"type": "integer", "minimum": 0, "description": "Number of frames of a custom range; 0 means to the end (selects Custom)."},
            "discard_current": {"type": "boolean", "description": "Go ahead although the current session has mask steps or an unsaved partition."},
        },
    ),
    _tool(
        "set_metadata",
        "Set geometry values and recompute q for every pixel. Keys are the names get_state lists "
        "under metadata (for example energy in keV, detector_distance in m, pixel_size in m, "
        "beam_center_x, beam_center_y). An existing partition is recomputed with the new geometry.",
        {"values": {"type": "object", "additionalProperties": {"type": "number"},
                    "description": "Name of each value to change, and its new number."}},
        ["values"],
    ),
    _tool(
        "find_center",
        "Search for the beam center from the symmetry of the scattering pattern and make it the "
        "center. It refines a starting point, so it needs one that is roughly right: use "
        "start=\"brightest\" when the center in the metadata is off the detector or plainly wrong. "
        "The search is drawn to the shadow of the beamstop and of its holder: with those not "
        "masked it returns the center of the shadow, several pixels off the beam when the "
        "beamstop does not sit centered on it. Mask and apply them first, or search again once "
        "they are. Transmission geometry only. Returns the new and the previous center; check "
        "the new one with view_image(around_center=...).",
        {"start": {"type": "string", "enum": ["current", "brightest"],
                   "description": "Start from the present center (default) or from the brightest spot of the smoothed image."}},
    ),
    _tool(
        "set_center",
        "Put the beam center at a given pixel and recompute q. What Shift + double click does in "
        "the window.",
        dict(_XY),
        ["x", "y"],
    ),
    _tool(
        "view_image",
        "A picture of the detector image with pixel axes, the beam center marked (+) and the "
        "outlines of the shapes drawn on it, so that positions can be read off. Returns a PNG. "
        "Give a region to zoom in; without one the whole image is shown.",
        {
            "channel": {"type": "string",
                        "description": "What to show: \"scattering\", \"scattering * mask\" (default), \"mask\", \"preview\" (the mask last evaluated), \"dqmap_partition\", \"sqmap_partition\", or a map such as \"q\" or \"phi\"."},
            "around_center": {"type": "number", "exclusiveMinimum": 0,
                              "description": "Show the square of this half-width, in pixels, about the beam center."},
            "x_min": {"type": "number"}, "x_max": {"type": "number"},
            "y_min": {"type": "number"}, "y_max": {"type": "number"},
            "log_scale": {"type": "boolean", "description": "Logarithmic color scale for the scattering channels (default true)."},
        },
    ),
    _tool(
        "radial_profile",
        "Mean intensity against distance from the beam center, in rings one pixel wide, over the "
        "pixels the mask keeps. Read-only. Use it to measure the beamstop: its shadow is the "
        "stretch of low intensity before the profile rises. Returns the profile, the radius of "
        "its peak and the radius where it first exceeds a tenth of the peak.",
        {"max_radius": {"type": "integer", "minimum": 5, "maximum": 2000,
                        "description": "How far out to go, in pixels (default 200)."}},
    ),
    _tool(
        "region_stats",
        "Numbers of a rectangle of the scattering image (mean counts per frame), over the "
        "pixels the mask keeps: minimum, maximum, mean, median, 1st and 99th percentile, how "
        "many are zero, and the positions of the brightest pixels. Read-only. Use it to find a "
        "hot pixel, or to choose the limits of mask_threshold. Without limits it covers the "
        "whole image.",
        {
            "x_min": {"type": "number"}, "x_max": {"type": "number"},
            "y_min": {"type": "number"}, "y_max": {"type": "number"},
            "around_center": {"type": "number", "exclusiveMinimum": 0,
                              "description": "The square of this half-width, in pixels, about the beam center."},
            "brightest": {"type": "integer", "minimum": 0, "maximum": 50,
                          "description": "How many of the brightest pixels to list (default 5)."},
        },
    ),
    _tool(
        "q_profile",
        "I(q): the mean intensity in equal bins of q, over the pixels the mask keeps, with the "
        "number of pixels in each bin and the range of q that the unmasked detector covers. "
        "Read-only. Use it to choose the q range and the number of bins of a partition, or to "
        "see where the signal ends. Its q values are only as good as the geometry and the "
        "beam center.",
        {
            "num_points": {"type": "integer", "minimum": 5, "maximum": 500,
                           "description": "Number of bins (default 100)."},
            "q_min": {"type": "number", "description": "Lower end of the bins (default: the smallest q)."},
            "q_max": {"type": "number", "description": "Upper end of the bins (default: the largest q)."},
        },
    ),
    _tool(
        "mask_shape",
        "Draw a shape on the image and evaluate the Draw mask (a preview; mask_apply applies it). "
        "The shape stays on the image as an outline the user can drag. All shapes on the image "
        "count together, and applying the Draw mask again replaces what the shapes masked "
        "before. mode \"exclusive\" masks the inside of the shape; \"inclusive\" keeps only the "
        "inside of the inclusive shapes. To mask the beamstop, use a circle that covers its "
        "shadow with a few pixels to spare (the shadow is where view_image shows it, not "
        "always centered on the beam) and a line or a rectangle over its holder.",
        {
            "shape": {"type": "string", "enum": ["circle", "ellipse", "rectangle", "polygon", "line"]},
            "mode": {"type": "string", "enum": ["exclusive", "inclusive"], "description": "Default exclusive."},
            "x": {"type": "number", "description": "Center column (circle, ellipse, rectangle)."},
            "y": {"type": "number", "description": "Center row (circle, ellipse, rectangle)."},
            "radius": {"type": "number", "exclusiveMinimum": 0, "description": "Circle: radius in pixels."},
            "width": {"type": "number", "exclusiveMinimum": 0, "description": "Ellipse, rectangle: full extent along x before rotation. Line: its thickness."},
            "height": {"type": "number", "exclusiveMinimum": 0, "description": "Ellipse, rectangle: full extent along y before rotation."},
            "angle": {"type": "number", "description": "Ellipse, rectangle: rotation about the center in degrees, turning the x axis toward the y axis (clockwise on screen)."},
            "points": {"type": "array", "minItems": 2,
                       "items": {"type": "object", "properties": dict(_XY), "required": ["x", "y"], "additionalProperties": False},
                       "description": "Polygon: its corners, three or more. Line: its two ends."},
        },
        ["shape"],
    ),
    _tool(
        "remove_shape",
        "Take a shape off the image by its key (get_state lists them), or all shapes without a "
        "key, and evaluate the Draw mask again with the shapes that remain. The mask keeps what "
        "was applied before until mask_apply is called.",
        {"key": {"type": "string", "description": "Key of the shape, such as roi_000002. Omit to remove all."}},
    ),
    _tool(
        "mask_threshold",
        "Evaluate a mask by intensity (a preview; mask_apply applies it): a pixel is kept when "
        "its mean counts per frame are at least low and below high. Giving low or high "
        "switches that limit on; a limit you do not give stays as the window shows it, on or "
        "off, and acts if it is on (the result says so; low_enable=false or high_enable=false "
        "leaves it out). To drop dead pixels, which count zero, use a small positive low.",
        {
            "low": {"type": "number", "description": "Keep pixels with intensity >= low."},
            "high": {"type": "number", "description": "Keep pixels with intensity < high."},
            "low_enable": {"type": "boolean", "description": "Switch the lower limit on or off."},
            "high_enable": {"type": "boolean", "description": "Switch the upper limit on or off."},
        },
    ),
    _tool(
        "mask_range",
        "Evaluate a mask from the values of a map (a preview; mask_apply applies it): pixels "
        "whose q, phi, x, y, ... lies within the range are kept, all others are masked. For "
        "example, to mask everything below q = 0.002: {map: \"q\", min: 0.002}. Leave out min "
        "or max for no limit on that side. Several rows are taken in order, each joined to the "
        "ones before it with AND (default) or OR. A range of phi may cross 180 degrees (170 to "
        "190). The rows replace those of the Parametrization tab, and applying this mask again "
        "replaces what it masked before. get_state lists the maps and their units.",
        {
            "constraints": {
                "type": "array", "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "map": {"type": "string", "description": "Name of the map, such as q or phi."},
                        "min": {"type": "number"},
                        "max": {"type": "number"},
                        "logic": {"type": "string", "enum": ["AND", "OR"]},
                    },
                    "required": ["map"],
                    "additionalProperties": False,
                },
                "description": "The ranges to keep.",
            },
        },
        ["constraints"],
    ),
    _tool(
        "mask_outliers",
        "Evaluate a mask of outlier pixels (a preview; mask_apply applies it): pixels that "
        "differ from the group they belong to, such as hot, dead or flickering pixels. groups "
        "\"CircularRings\" compares the pixels of a ring of equal q (it needs a correct beam "
        "center); \"AdjacentPixels\" compares the pixels of a square box (no center needed). "
        "num is the number of rings, or the side of a box in pixels: changing groups resets it "
        "to the default of that choice, so give both together. method: "
        "\"median_absolute_deviation\" and \"percentile\" use the spread of the intensities; "
        "\"poisson\" uses photon statistics, works on sparse data and finds dead pixels (photon "
        "counting detectors); \"temporal_dispersion\" reads the frames again in num_blocks time "
        "blocks and finds pixels that flicker (as slow as the load was). cutoff is in standard "
        "deviations: larger masks fewer pixels (choosing poisson or temporal_dispersion sets "
        "it to 5 unless you give one).",
        {
            "groups": {"type": "string", "enum": ["CircularRings", "AdjacentPixels"]},
            "method": {"type": "string",
                       "enum": ["median_absolute_deviation", "percentile", "poisson", "temporal_dispersion"]},
            "cutoff": {"type": "number", "minimum": 0},
            "num": {"type": "integer", "minimum": 0, "description": "Number of rings, or box size in pixels."},
            "num_blocks": {"type": "integer", "minimum": 2, "maximum": 128,
                           "description": "temporal_dispersion only: number of time blocks."},
        },
    ),
    _tool(
        "mask_file",
        "Evaluate a mask read from a file (a preview; mask_apply applies it): a TIFF mask, or "
        "a dataset of an HDF file, such as the mask of a qmap made earlier (key /qmap/mask, "
        "which is chosen when the file has it). The mask must have the shape of the image. "
        "With load_metadata, mask_apply also takes the geometry (beam center, distance, ...) "
        "saved in that file and recomputes q. The window switches this on by itself for a "
        "file that has a geometry: the result says so, and load_metadata=false keeps the "
        "present geometry.",
        {
            "path": {"type": "string", "description": "The mask file. A relative path is taken from your working directory."},
            "key": {"type": "string", "description": "HDF files: path of the dataset in the file."},
            "load_metadata": {"type": "boolean", "description": "Also take the geometry saved in the file, when the mask is applied."},
        },
    ),
    _tool(
        "mask_pixels",
        "Evaluate a mask of single pixels given by position (a preview; mask_apply applies "
        "it). By default the list replaces the pixels of the window's list; with replace=false "
        "they are added to it.",
        {
            "pixels": {"type": "array", "minItems": 1,
                       "items": {"type": "object", "properties": dict(_XY), "required": ["x", "y"],
                                 "additionalProperties": False},
                       "description": "The pixels to mask."},
            "replace": {"type": "boolean", "description": "Replace the list (default) or add to it."},
        },
        ["pixels"],
    ),
    _tool(
        "mask_apply",
        "Put the mask that was last evaluated (the preview) into the mask. Returns how many "
        "pixels the step removed and the mask as it is then. Fails when nothing is waiting to be "
        "applied.",
    ),
    _tool(
        "mask_history",
        "Undo or redo one step of the mask, or reset it. Reset forgets every step, the "
        "detector blemish included (as the Reset button does), and cannot be undone: it needs "
        "confirm=true, and you should tell the user what will be lost before you set it. The "
        "result lists the steps that remain.",
        {
            "action": {"type": "string", "enum": ["undo", "redo", "reset"]},
            "confirm": {"type": "boolean", "description": "Required for reset."},
        },
        ["action"],
    ),
    _tool(
        "compute_partition",
        "Compute the q-partition of the masked image: a coarse dynamic map (one g2 curve per "
        "bin) and a fine static map (the points of I(q)). Static numbers are raised to a "
        "multiple of the dynamic ones. kind selects the tab: \"q-phi\" (the usual one), "
        "\"xy-mesh\" (rectangular blocks), \"ellipse\" (elliptical rings), \"general\" (any two "
        "maps, map0 and map1). Refused while an evaluated mask has not been applied, unless "
        "unapplied_mask says what to do with it.",
        {
            "kind": {"type": "string", "enum": ["q-phi", "xy-mesh", "ellipse", "general"]},
            "dq_num": {"type": "integer", "minimum": 1, "description": "Dynamic bins along the first map (q)."},
            "sq_num": {"type": "integer", "minimum": 1, "description": "Static bins along the first map (q)."},
            "dp_num": {"type": "integer", "minimum": 1, "description": "Dynamic bins along the second map (phi)."},
            "sp_num": {"type": "integer", "minimum": 1, "description": "Static bins along the second map (phi)."},
            "style": {"type": "string", "enum": ["linear", "logarithmic"], "description": "q-phi only: spacing of the q bins."},
            "phi_offset": {"type": "number", "description": "q-phi only: rotation of the phi bins, in degrees."},
            "symmetry_fold": {"type": "integer", "minimum": 1, "description": "q-phi only: fold phi into 1/n of the circle."},
            "map0": {"type": "string", "description": "general only: name of the first map."},
            "map1": {"type": "string", "description": "general only: name of the second map."},
            "unapplied_mask": {"type": "string", "enum": ["error", "apply", "ignore"],
                               "description": "What to do with a mask that was evaluated and not applied (default error)."},
        },
    ),
    _tool(
        "save_qmap",
        "Write the mask and the partition to an HDF5 qmap file, the file boost_corr takes with "
        "-q. Needs a computed partition. An existing file is refused unless overwrite is true; "
        "a folder that does not exist yet is made (created_folder in the result). "
        "The result names the file written and warns when the geometry used default values.",
        {
            "path": {"type": "string", "description": "Where to write (.hdf is added if missing). A relative path is taken from your working directory."},
            "overwrite": {"type": "boolean"},
        },
        ["path"],
    ),
    _tool(
        "save_mask",
        "Write the mask alone to a TIFF file (1 = pixel used, 0 = masked). An existing file is "
        "refused unless overwrite is true; a folder that does not exist yet is made.",
        {
            "path": {"type": "string", "description": "Where to write (.tif is added if missing). A relative path is taken from your working directory."},
            "overwrite": {"type": "boolean"},
        },
        ["path"],
    ),
]

TOOLS = BRIDGE_TOOLS + WINDOW_TOOLS
BRIDGE_TOOL_NAMES = frozenset(tool["name"] for tool in BRIDGE_TOOLS)
WINDOW_TOOL_NAMES = frozenset(tool["name"] for tool in WINDOW_TOOLS)

# Arguments that name a file: the bridge makes a relative one absolute, from
# the folder the client works in, before the window sees it (the folder the
# window was started in is usually another one).
PATH_ARGUMENTS = {
    "load_data": ("path",),
    "mask_file": ("path",),
    "save_qmap": ("path",),
    "save_mask": ("path",),
}

# Tools that only look: a model may call them freely.
READ_ONLY_TOOLS = frozenset({
    "list_windows", "get_state", "view_image", "radial_profile", "region_stats", "q_profile",
})


def _digest(tools: list[dict[str, Any]]) -> str:
    text = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# Changes whenever a tool of the window, its description or its arguments
# change: a bridge and a window of different versions tell each other apart.
TOOLS_HASH = _digest(WINDOW_TOOLS)
