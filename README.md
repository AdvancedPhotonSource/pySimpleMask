# pySimpleMask

[![PyPI version](https://img.shields.io/pypi/v/pysimplemask.svg)](https://pypi.python.org/pypi/pysimplemask)

**pySimpleMask** is a tool for creating masks and Q-partition maps for X-ray scattering
patterns, supporting SAXS, WAXS, and XPCS data reduction. It ships both a desktop GUI
and a **headless Python API** that can drive the full pipeline from scripts.

## Features

- **Versatile data support** — HDF5 (NeXus/XPCS), IMM, Rigaku 500k/3M binary,
  Timepix4 raw files (aeon750k `.tpx.000`, tempus `_TOP.bin`/`_BOT.bin`), TIFF,
  native TIFF images (NativeFiles beamline with editable placeholder metadata).
  Supported beamlines: APS 8-ID-I (transmission) and APS 9-ID-D (reflection/GISAXS).
  XPCS result HDF5 files (containing an `/xpcs` group) are auto-detected and their
  saved partition is restored on load.
  On free-threaded Python (CPython 3.13+ `--disable-gil`), LZ4-chunked HDF5 files are
  read with a thread-parallel HDF5-bypass path (no GIL, no HDF5 mutex) for faster
  frame averaging; standard Python falls back automatically.
- **Interactive masking**
  - Drawing tools: polygons, circles, ellipses, rectangles, line-width ROIs.
  - Binary threshold (low / high intensity limits with dtype presets).
  - Blemish/bad-pixel maps (TIFF or HDF5).
  - Additional mask file import (TIFF or HDF5). The mask of the selected file (and
    HDF path) is shown in a preview below the file box as soon as it is selected,
    masked pixels in red, with its shape and the number of masked pixels; a mask
    that does not have the shape of the image is said not to fit. When the file has
    geometry values — a q-map or a result file — **Load Metadata** (on by default,
    next to the HDF path) also takes them
    when the mask is applied, so a geometry that was refined for one scan carries
    over to the next. A part of the values is enough: a q-map of an older
    pySimpleMask gives its beam center, distance, energy and pixel size, and the
    swing angles of the image are kept. What the file does not have is left as it
    is. The box is greyed out only for a file that has none of the values (a TIFF,
    an HDF file of something else); its tooltip lists what the file gives.
    **Evaluate** loads nothing, but with the box checked it marks with a red **×**
    where the beam center of the file would be, so it can be compared with the
    image before Apply. A center further than one image size off the image is
    not marked; the status bar gives its position instead.
  - Manual pixel selection by click or coordinate list.
  - **Outlier removal** — two ways to group the pixels that should look alike:
    - *CircularRings*: SAXS 1-D azimuthal average comparison per q-ring.
    - *AdjacentPixels*: fixed-size spatial boxes, sorted brightest-first.
    - and four statistics to compare them by:
      - *percentile* and *median_absolute_deviation*: the spread of the group's
        intensities; the cutoff multiplies that spread.
      - *poisson*: the photon statistics of the group (Poisson noise plus the
        excess spread the group itself shows). The cutoff is a significance in
        Gaussian σ, so it means the same at every intensity; it holds for sparse
        data, where most pixels count nothing, and it finds **dead pixels**: an
        empty pixel is an outlier only where its neighbours make that improbable.
      - *temporal_dispersion*: how each pixel's counts vary over the frames,
        compared with its group. Finds **flickering, bursting and stuck pixels**,
        which can have a perfectly ordinary mean, and tells a hot pixel from a
        bright speckle of a slow sample. Reads the frames a second time, cut in
        time order into the number of **Time blocks** set on the tab (16 by
        default, never more than the loaded frames); pixels with fewer than 10
        photons per block are not tested, so fewer blocks test more of a dim
        detector and more blocks resolve shorter bursts.
  - Parametric masking by q-map range (q, phi, x, y, …); each constraint row gets a
    1-based group-index, so a set of non-overlapping ranges can double as an explicit
    dynamic-q grouping for partitioning (see below).
  - Undo / redo / reset mask history.
- **Beam-center finding** — iterative centro-symmetry cross-correlation, converges
  in 1–2 passes; bounded crop for speed on large detectors.
- **Partition generation**
  - Q-Phi (dynamic + static resolution pair).
  - X-Y spatial partitions.
  - Ellipse-corrected Q-Phi (eq-ephi).
  - Custom axis pair from any q-map channel.
  - **Group-index sub-partitioning** — treat the parametrization/draw tab's
    constraint groups as independent pixel groups and compute independent
    sub-partitions per group on both axes (for ellipse mode, each group also gets
    its own ellipse fit, so rho and phi stay geometrically consistent within a
    group), then combine them into one overall dynamic/static partition. Works on
    any partition mode (q-phi, x-y, ellipse, general). Requires non-overlapping
    constraint ranges (validated — overlapping or empty groups raise a descriptive
    error rather than silently mis-binning). GUI: the "Use group-index for
    sub-partitions" checkbox in the Partition groupbox, showing the current active
    group count. Script/CLI: `use_groupindex_for_subpartition=True` /
    `--use-groupindex-for-subpartition`.
- **Visualization** — real-time display of scattering, mask, preview, and partition
  maps; adjustable colormap, log scale, beam-center marker; raw-frame browser with
  per-frame or averaged display for multi-frame HDF5 files.
- **Web viewer** — browser-based interface (Dash/Plotly) exposing the full mask and
  partition workflow; launch with `pysimplemask web`.
- **Output** — TIFF mask, Nexus-compatible HDF5 partition (stamped with its hash and
  with `creator = "pysimplemask"` and the version, as attributes of `/qmap`),
  one-page PDF/PNG summary report (`pysimplemask report`), `pysimplemask-combine-qmaps` CLI to merge two partition files.
  The partition file also tells how it was made:
  - `/qmap/metadata` — the geometry exactly as in the parameter tree (energy,
    distance, **swing angles**, the beam center at zero swing, …), one dataset per
    value with its `unit` and its `origin`: `file` (read from the metadata file named
    in the group's `metadata_file` attribute), `default` (no file gave it), `edited`
    (changed after loading: typed in, or a center that was searched for) or `image`.
    `/qmap/beam_center_x/y` are unchanged: where the direct beam meets the detector
    plane, the shift of the swing angles included.
  - `/qmap/processing` — JSON text: the frames that were averaged and the steps the
    mask is made of, each with its settings (threshold limits, mask file, outlier
    method / cutoff / rings or boxes, constraints, …) and the pixels it masks.

  Saving a q-map whose geometry still has unedited defaults warns about it (log,
  GUI dialog, web status). Both additions are ignored by existing readers and are
  not part of the hash; boost_corr copies them into its result files with the rest
  of `/qmap`, and loading such a result file restores the swing angles.
- **Blemish builder** — `pysimplemask blemish` searches several scans for outlier
  pixels and keeps those that recur, which are the detector's and not a sample's.
- **Agent control (MCP)** — an LLM client such as Claude Code or Pi can drive the open
  window in plain language ("find the beam center", "mask the beamstop", "make a q-phi
  partition with 36 dynamic q bins"); see [Driving the GUI from an LLM client](#driving-the-gui-from-an-llm-client-mcp).

## Installation

### From PyPI
```bash
pip install "pysimplemask[gui]"   # the desktop app (PySide6, pyqtgraph)
pip install pysimplemask          # the library and command-line tools only, no Qt
pip install "pysimplemask[gui,timepix]"   # the desktop app with numba, which reads Timepix4 raw files faster
```

A Timepix4 detector records photon hits, not frames. pySimpleMask sorts the hits into
frames of 100 µs when it loads the file: that is the frame that `rawdata` shows, and
the one that frame numbers count. Give any raw file of the acquisition, the others are
found. A single 100 µs frame is nearly empty; raise **Average** to see the pattern.
Loading takes about a second for 10 million hits, or a third of that with numba. The
packaged desktop apps are built without numba unless asked for, see
[building releases](docs/releases/building-releases.md#timepix4-files-and-numba).

### From Source
```bash
git clone https://github.com/AdvancedPhotonSource/pySimpleMask.git
cd pySimpleMask
pip install ".[gui]"
pip install ".[gui,mcp]"          # with the bridge for LLM clients (`pysimplemask mcp`)
```

## GUI Usage

Launch the desktop application:

```bash
pysimplemask                          # or: pysimplemask gui
pysimplemask --path /path/to/data    # open at a specific directory; its dataset, if any, is selected (not loaded)
pysimplemask --path /path/to/scan.h5 # load that dataset at launch (any other file: open at its directory)
```

### Workflow

1. **Load data** — select a raw file and click **Load**. Beam center, energy, detector
   distance and pixel size are read from the NeXus metadata; defaults are used if metadata
   is absent.
2. **Define mask** — use the Mask tabs (Blemish/Files, Draw, Binary, Manual, Outlier,
   Parametrization). Click **Evaluate** to preview, **Apply** to commit each layer.
   Undo/Redo/Reset are always available.
3. **Compute partition** — go to the Partition panel, choose a mode and bin counts,
   click **Compute Partition**.
4. **Save** — export as *Mask-Only* (TIFF) or *Nexus-XPCS* (HDF5, includes mask,
   partition maps, instrument metadata, and a record of how the mask was made).

GUI state (splitter positions, beamline selection) is persisted in
`~/.pysimplemask/config.json`.

## Driving the GUI from an LLM client (MCP)

The window can take commands from an LLM client (Claude Code, Pi) over the
[Model Context Protocol](https://modelcontextprotocol.io). You keep working in the
window as usual; the agent presses the same buttons, and everything it does shows there.

```
LLM client  --MCP (stdio)-->  pysimplemask mcp  --local socket-->  the open window
```

1. Install the `mcp` extra where pySimpleMask is installed: `pip install "pysimplemask[gui,mcp]"`.
2. Tell the client how to start the bridge. `pysimplemask mcp config --agent claude`
   (or `--agent pi`) prints the entry and says where it goes (`.mcp.json` for Claude
   Code, `.pi/mcp.json` for Pi), with the interpreter of this installation:

   ```json
   {"mcpServers": {"pysimplemask": {"type": "stdio", "command": "/path/to/python", "args": ["-m", "pysimplemask", "mcp"]}}}
   ```
3. Start the window (`pysimplemask`) and the client, in any order, on the same host and
   as the same user. Then ask: *"load scan.h5, find the beam center and show me"*.

**What the agent can do.** Domain tools only; it cannot run code or reach arbitrary
widgets.

| | Tools |
|---|---|
| Look (read-only) | `get_state`, `view_image` (a picture with pixel axes, the center and the shapes), `radial_profile`, `region_stats`, `q_profile`, `list_windows` |
| Data and geometry | `load_data`, `set_metadata`, `find_center`, `set_center` |
| Mask (evaluate, a preview) | `mask_shape` (circle, ellipse, rectangle, polygon, line), `remove_shape`, `mask_threshold`, `mask_range` (q, phi, ... within a range), `mask_outliers`, `mask_file`, `mask_pixels` |
| Mask (commit, history) | `mask_apply`, `mask_history` (undo, redo, reset) |
| Partition and output | `compute_partition`, `save_qmap`, `save_mask` |

**How it behaves.**

- Positions are `x` (column) and `y` (row) in detector pixels, as the window shows them
  under the cursor.
- A setting the agent does not state keeps the value the window shows, and every result
  lists the settings used. A mask tool is the **Evaluate** button; `mask_apply` is **Apply**.
- The window is shared, never locked: when you changed something between two commands,
  the agent is told what, with its next result.
- Where the window would ask you, the agent has to say: loading over applied mask steps
  or an unsaved partition needs `discard_current`, a reset needs `confirm`, an existing
  file needs `overwrite`, and a partition over an evaluated but unapplied mask needs
  `unapplied_mask`. While a dialog is open in the window, commands are refused.
- Nothing is written except by `save_qmap` / `save_mask`, to the path given (a relative
  path is that of the folder the client works in; a folder that does not exist yet is
  made, and the result says so).
- A mask step or partition made by the agent is marked in the q-map file
  (`"actor": "agent"` and the client's name in `/qmap/processing`).

**Seeing and limiting it.** The top bar shows `Agent ready` / `Agent connected` /
`Agent: <tool>`; a click lists the last commands and what came of them. `pysimplemask
--no-agent` starts a window that takes no commands, and `"agent_control": false` in
`~/.pysimplemask/config.json` makes that the default. The window listens on a Unix
socket in `/tmp/pysimplemask-<uid>/` (mode 700; `PYSIMPLEMASK_RUNTIME_DIR` moves it, for
window and bridge alike): only processes of the same user on the same host can reach
it, and there is no network port.

With several windows open the agent uses the one started in the folder it works in, and
otherwise asks which (`list_windows`, `use_window`). It cannot start a window. Linux,
source or pip installs; the packaged apps and the web viewer do not take commands.

None of this is needed to use or to distribute pySimpleMask. `pip install
pysimplemask[gui]` installs no MCP package (only the bridge, `pysimplemask mcp`, needs
the `mcp` extra), and the packaged apps are built without the bridge, do not listen,
and show nothing about agents.

## Headless / Scripted Usage

`import pysimplemask` is **Qt-free**. The full masking and partition pipeline is
available without a display:

```python
from pysimplemask.core import SimpleMaskModel

m = SimpleMaskModel()
m.read_data("scan.h5", beamline="APS_8IDI", begin_idx=0, num_frames=-1)

# threshold mask
m.mask_evaluate("mask_threshold", low=0, high=65535, low_enable=False, high_enable=True)
m.mask_apply("mask_threshold")

# geometric mask (polygon)
m.add_polygon([(r0, c0), (r1, c1), (r2, c2)], mode="exclusive")
m.evaluate_draw()
m.mask_apply("mask_draw")

# bad pixels: hot and dead ones by photon statistics within q-rings, then
# flickering and stuck ones by how their counts vary over the frames
_, zero_loc = m.compute_saxs1d(method="poisson", cutoff=5.0, num=180)
m.mask_evaluate("mask_outlier", zero_loc=zero_loc)
m.mask_apply("mask_outlier")
_, zero_loc = m.compute_saxs1d(method="temporal", cutoff=5.0, num=180, num_blocks=16)
m.mask_evaluate("mask_outlier", zero_loc=zero_loc)
m.mask_apply("mask_outlier")

# q-phi partition
m.compute_partition(mode="q-phi", dq_num=10, sq_num=100, dp_num=36, sp_num=360)
m.save_partition("qmap.hdf")
m.save_mask("mask.tif")
```

`compute_adjacent_saxs1d(method=..., box_size=32)` does the same within adjacent
boxes instead of q-rings, which needs no beam center.

Geometry helpers available on the model: `add_polygon`, `add_circle`, `add_ellipse`,
`add_rectangle`, `add_line` (all accept `mode="exclusive"` or `"inclusive"`).

To treat explicit, non-overlapping q-ranges as independent pixel groups (instead of
a linear/log rebin), evaluate/apply a parametrization mask, then pass
`use_groupindex_for_subpartition=True`; `dq_num`/`sq_num`/`dp_num`/`sp_num` all
become each group's own dynamic/static bin counts (per axis):

```python
m.mask_evaluate("mask_parameter", constraints=[
    ("q", "AND", "A^-1", 0.01, 0.05),   # group 1
    ("q", "OR",  "A^-1", 0.05, 0.10),   # group 2
])
m.mask_apply("mask_parameter")
m.compute_partition(mode="q-phi", use_groupindex_for_subpartition=True,
                     dq_num=1, sq_num=50, dp_num=1, sp_num=9)
```

#### How group-index sub-partitioning combines partitions

- **Both axes, independently.** Each group gets its own dynamic/static bins on
  *both* axis0 (q/x) and axis1 (phi/y) — `dq_num`/`sq_num`/`dp_num`/`sp_num` are all
  **per-group** bin counts, not global totals. A group's bin edges come from that
  group's own pixel value range on each axis, not the whole detector.
- **Ellipse mode fits geometry per group.** For `eq-ephi`, each group also gets its
  own ellipse fit (instead of reusing one whole-mask fit), so a group's rho and phi
  values come from that same local fit and stay geometrically consistent with each
  other. Groups with too few pixels to fit fall back to the whole-mask fit.
  A group's constraint axis doesn't need to match the partition axis — e.g. groups
  defined on `q` can drive a sub-partition on an `x-y` or ellipse-mode partition.
- **How the combine works.** Within each group, bin labels are offset so group 2's
  labels never collide with group 1's, and so on; the two axes are then merged with
  the ordinary two-axis `combine_partitions` product — no group-aware logic is
  needed there, because a pixel's axis0 and axis1 labels are always confined to
  that same pixel's own group block, so groups can never collide in the combined
  index.
- **Keep `sq_num`/`sp_num` a multiple of `dq_num`/`dp_num`** (per axis), so the
  static partition remains a strict refinement of the dynamic one. The GUI enforces
  this automatically when computing a partition; script/CLI callers should pick
  compatible values themselves.
- **Validation.** Requires at least one non-empty, non-overlapping set of
  constraint groups (from whichever of Parametrization/Draw was evaluated more
  recently) — overlapping or empty groups raise a descriptive error instead of
  silently mis-binning.
- **GUI.** The checkbox label shows the number of currently active groups (e.g.
  "Use group-index for sub-partitions (2 groups)") and is only enabled once groups
  exist; checking it defaults all four bin-count spinboxes to 1/9 (both remain
  editable afterward).

## Web Viewer

```bash
pysimplemask web                     # start the Dash web server (default port 8050)
pysimplemask web --port 8080
```

Open `http://localhost:8050` in a browser. The web viewer exposes the same mask
and partition workflow as the desktop GUI, including all six mask tabs, four
partition modes, and partition/mask save.

## CLI Tools

```bash
# Build a qmap from a raw scattering file (full headless pipeline).
# A PDF summary report is written alongside the qmap by default.
pysimplemask-build-qmap scan.hdf --output-qmap qmap.hdf --output-mask mask.tif

# Key options (see --help for all):
pysimplemask-build-qmap scan.hdf \
    --beamline APS_8IDI \
    --num-frames 0 \
    --blemish blemish.tif \
    --threshold-high 65535 \
    --param-constraint q:AND:0.01:0.15 \   # geometry-based mask: keep q in [0.01, 0.15]
    --param-constraint phi:AND:-30:30 \     # and phi in [-30°, 30°]
    --mode q-phi \
    --dq-num 10 --sq-num 100 \
    --dp-num 36 --sp-num 360 \
    --output-qmap qmap.hdf \
    --output-mask mask.tif \
    --report summary.pdf              # omit to auto-name, pass "" to skip

# Group-index sub-partitioning: each --param-constraint becomes an independent
# pixel group; --dq-num/--sq-num/--dp-num/--sp-num all become each group's own
# dynamic/static bin counts (per axis).
pysimplemask-build-qmap scan.hdf \
    --param-constraint q:AND:0.01:0.05 \
    --param-constraint q:OR:0.05:0.10 \
    --use-groupindex-for-subpartition \
    --dq-num 1 --sq-num 50 --dp-num 1 --sp-num 9 \
    --output-qmap qmap.hdf

# Merge two existing qmap files
pysimplemask-combine-qmaps file1.hdf file2.hdf output.hdf

# Build a blemish from the bad pixels that recur in several scans of one detector.
# Each scan is searched for hot, dead, flickering and stuck pixels; a pixel is bad
# when it is an outlier in at least --min-votes scans (default 2) and in at least
# --min-fraction (default 0.5) of the scans in which it counted photons at all.
# Use scans of different samples: a Bragg spot recurs if the sample does.
pysimplemask blemish scan_a.hdf scan_b.hdf scan_c.hdf -o blemish.tif
pysimplemask blemish *.hdf -o blemish.tif --blemish old_blemish.tif --output-votes votes.tif

# Generate a PDF or PNG summary report from an existing qmap file
pysimplemask report qmap.hdf -o report.png
# or via standalone script (specify raw dataset, frame range, orientation):
pysimplemask-report qmap.hdf -o report.pdf --dataset scan.hdf --begin-idx 0 --num-frames 500 --orientation landscape
```

## Development

```bash
pip install -e ".[dev,gui]"   # ruff, pytest, mypy, and the Qt of the desktop app

make test                 # run tests
make lint                 # ruff check
```

The layout of the window is Python, written by hand: edit
`src/pysimplemask/gui/view/ui_mask.py` directly (its look comes from `theme.py`
and `kit.py` beside it). `mask.ui` there is a backup of the layout before that;
nothing reads it and nothing is generated from it.

The project follows an MVC layout: `src/pysimplemask/core/` (Qt-free, scriptable engine)
and `src/pysimplemask/gui/` (PySide6 + pyqtgraph view/model/control). See `CLAUDE.md`
for the full architecture reference.

## Docker

Build (Docker or Podman):
```bash
docker build -t pysimplemask .
podman build -t pysimplemask .
```

Run on Linux (requires X11 forwarding for the GUI):
```bash
xhost +local:   # allow local X11 connections

# Docker
docker run -it --rm -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v $(pwd):/data pysimplemask

# Podman (SELinux systems)
podman run -it --rm -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    --security-opt label=type:container_runtime_t \
    -v $(pwd):/data pysimplemask
```

A convenience script that auto-detects Docker/Podman, builds if needed, and
launches with X11 forwarding is provided at `scripts/run_container.sh`.

## Credits

- **Author**: Miaoqi Chu (mqichu@anl.gov)
- **License**: Apache 2.0 — Copyright © UChicago Argonne LLC
