# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

pySimpleMask creates **masks** and **Q-partition maps** for X-ray scattering patterns
(SAXS / WAXS / XPCS data reduction), primarily for APS beamlines 8-ID-I and 9-ID-D. Input
is raw detector data in many formats (HDF5, IMM, Rigaku 500k/3M binary, RigakuExtend,
TIFF, Timepix4); output is a TIFF mask and a Nexus/XPCS-compatible HDF5 partition file.

It is split into a **Qt-free `core/`** (the masking/partition engine, usable headless from
Python scripts) and a **PySide6 + pyqtgraph `gui/`** (view/model/control). `import
pysimplemask` pulls in **no Qt** — the GUI is imported lazily only when launched.

## Environment & commands

Use the project conda environment for all test/development work:

```bash
/local/MQICHU/envs/l2612_simplemask_mcp/bin/<tool>     # python, pytest, ruff, pysimplemask
# or: conda activate /local/MQICHU/envs/l2612_simplemask_mcp
```

This env (Python 3.12) has the dev tools (pytest, ruff), the `mcp` SDK (v2) and an
editable install of the package bound to the `dev` checkout. The older env
`l2606_simplemask_refact` is bound to the same checkout but has no `mcp`: the bridge
(`pysimplemask mcp`) does not start from it and `tests/gui/test_agent_mcp.py` is
skipped there. If `import pysimplemask` ever resolves elsewhere, reinstall from the
repo root:

```bash
/local/MQICHU/envs/l2612_simplemask_mcp/bin/pip install -e ".[dev,gui,mcp,web,timepix]"   # gui: PySide6 and pyqtgraph; mcp: the bridge; web: the Dash tests; timepix: numba
```

Common commands (prefix each with the env's `bin/` or activate the env first):

```bash
pysimplemask                       # launch the GUI (needs an X11/Wayland display)
pysimplemask --path /data/dir      # launch with a starting directory; its dataset is put in the fname box, not loaded
pysimplemask --path /data/scan.h5  # launch and load that dataset (a file that fails to load: start in its directory)
pysimplemask-combine-qmaps a.h5 b.h5 out.h5   # merge two qmap HDF5 files
pysimplemask report qmap.h5 -o report.png     # generate PDF/PNG report from qmap
pysimplemask blemish a.h5 b.h5 c.h5 -o blemish.tif   # blemish from the bad pixels that recur in several scans
pysimplemask mcp                   # the MCP bridge (stdio); an LLM client starts it, not a person
pysimplemask mcp config --agent claude   # the entry for the client's .mcp.json (--agent pi: .pi/mcp.json)
pysimplemask --no-agent            # a window that takes no commands from an agent


make test                          # pytest tests   (or: pytest tests)
make lint                          # ruff check src tests
mypy                               # strict type check (config in pyproject.toml; see note)
```

The core runs **headless** — drive the whole pipeline from a script without a display:

```python
from pysimplemask.core import SimpleMaskModel
m = SimpleMaskModel()
m.read_data("scan.h5", beamline="APS_8IDI", begin_idx=0, num_frames=-1)
m.mask_evaluate("mask_threshold", low=0, high=1e7, low_enable=True, high_enable=True)
m.mask_apply("mask_threshold")
m.add_polygon([(r0, c0), (r1, c1), (r2, c2)], mode="exclusive"); m.evaluate_draw(); m.mask_apply("mask_draw")
m.compute_partition(mode="q-phi", dq_num=10, sq_num=100, dp_num=36, sp_num=360)
m.save_partition("out.hdf"); m.save_mask("mask.tif")
```

**Tests** live in `tests/core/` (synthetic fixtures, no external data): `reader/` (52),
plus io, rasterize, partition helpers, find-center, outlier removal (spread-based,
photon-statistics and temporal, the last two on simulated Poisson counts), the blemish
builder, and a headless model test asserting `import pysimplemask` stays Qt-free.
`tests/gui/` has offscreen GUI regression tests (find-center button path,
update_parameters, the Outlier tab), `tests/cli/` and `tests/web/` the subcommands and
the web callbacks. `tests/agent/` (no Qt: runtime directory, tool contract, bridge
against fake windows on real sockets, the picture) and `tests/gui/test_agent.py` (the
tools on an offscreen window) cover agent control; `tests/gui/test_agent_mcp.py` goes
the whole way with the SDK's client and a bridge subprocess, and is skipped without
the `mcp` extra.
Verify GUI changes by launching, or with an offscreen construct smoke
(`QT_QPA_PLATFORM=offscreen`).

**mypy `strict` is aspirational, not passing.** The config in `pyproject.toml` sets
`strict = true`, but the codebase is largely untyped (even untouched modules like
`qmap.py` fail it), so a clean `mypy` run is not a realistic gate today. `ruff` is the
enforced linter.

Releases publish to PyPI automatically on pushing a git tag (`.github/workflows/publish.yml`).
Version is derived from git tags via `setuptools_scm` — there is no hardcoded version string.

## Architecture

MVC: **`core/` (Qt-free) ← `gui/` (Qt)**. The GUI talks to one model object
(`SimpleMaskModel`) and renders the numpy it produces; it never reaches into readers or
geometry directly. `core/` imports no Qt and is fully scriptable.

**`core/` — Qt-free engine** (`src/pysimplemask/core/`)
- `model.py` — `SimpleMaskModel`: the central façade/model. Holds the active dataset
  (`dset`), `qmap`, `mask`, `mask_kernel`, and draw-ROI list. Orchestrates
  read_data → mask → qmap → partition → save. No widget handles; produces plain numpy.
- `file_handler.get_handler(beamline, fname)` / `reader/` — see Readers below.
  `file_handler.find_dataset(folder, max_files=10)` is what `--path <folder>` selects:
  the first file directly in the folder (name order, no subfolders) that
  `looks_like_dataset` — a look at the name and at what locates the data, no frame
  read; `*_metadata.hdf` sidecars never qualify. A folder of more than `max_files`
  files is not searched.
- `qmap.py` — pure, `lru_cache`d geometry. `compute_qmap(stype, metadata)` →
  `compute_transmission_qmap` / `compute_reflection_qmap`, per-pixel `q/phi/x/y` maps via
  3D rotation matrices (swing angles). Reflection: the beam-center→specular line is the
  projected sample normal (sets the detector rotation); exact alpha_f/tth (no small-angle form).
- `mask.py` — `MaskAssemble` composes independent mask `workers` keyed by type
  (`mask_blemish`, `mask_file`, `mask_threshold`, `mask_list`, `mask_draw`, `mask_outlier`,
  `mask_parameter`). Each `.evaluate()` proposes a candidate; `.apply(target)` ANDs it into
  the running mask. Undo/redo/reset = `mask_record` stack + `mask_ptr`. A default blemish
  is auto-loaded by detector shape from `~/Documents/areaDetectorBlemish`.
  Each worker keeps an `info` dict (plain values) of what its last `evaluate` was asked
  for; `evaluate(target, info=...)` adds what the arguments do not tell (the model
  passes the outlier settings, the draw ROIs, the beamstop). `apply` stores it in the
  `(target, mask, info)` contributions, and `describe_steps()` lists those of the
  current mask. An apply that changes nothing is not a step.
- `rasterize.py` — turns ROI geometry (`RoiPolygon` + `circle/ellipse/rectangle/line`
  vertex helpers) into a boolean keep-mask via `skimage` (no Qt). Used by both the GUI
  (geometry extracted from pyqtgraph ROIs) and scripts (`SimpleMaskModel.add_*`).
- `partition.py` — `generate_partition`, `combine_partitions`, `check_consistency`,
  `optimize_integer_array`, `hash_numpy_dict`, `least_multiple`, `combine_qmap_files`.
- `io.py` — `text_to_array`, `load_pixel_list` (json/txt/csv pixel parsing).
- `find_center.py` — `find_center(img, mask, center_guess, tol, max_iter, max_radius)`:
  iterative centro-symmetry cross-correlation (1–2 passes typical); `max_radius=384`
  default in `SimpleMaskModel.find_center` caps the crop for speed on large detectors.
  Masked pixels are left out of the correlation only when they are more than 2 % of
  the crop (`estimate_center_cross_correlation`); below that they count as dark
  pixels. So the search follows the shadow of an unmasked beamstop (the result is the
  center of the shadow, not of the beam), and masking the beamstop first helps only
  where the mask reaches 2 % (a detector with module gaps in its blemish: about 4 px
  off before, under 1 px after in simulations, holder masked too and with tens of
  counts per pixel). On a detector without gaps a beamstop mask changes nothing.
- `outlier_removal.py` — two strategies: `outlier_removal_with_saxs` (circular q-rings)
  and `outlier_removal_adjacent_boxes` (fixed-size spatial tiles, sorted brightest-first).
  Both share the per-group statistics `compute_outlier_percentile` / `compute_outlier_mad`
  (spread of the intensities) and `compute_outlier_poisson` (`method="poisson"`): the
  mean image times `num_frames` is photon counts, whose limits come from Poisson noise
  plus the excess variance the group shows (negative binomial), at a tail probability
  set by the cutoff in Gaussian sigmas. It keeps empty pixels as data, so it works on
  sparse data and flags dead pixels; negative/non-finite values are neither used nor
  flagged. The limits are fitted to the majority of the group; when more than 2 % of it
  ends up as non-empty outliers the group is taken for two populations (a ring that a
  shadow crosses) and gets the wide limits of its central 90 % instead — without this
  a real scan lost 10 % of its pixels. `box_label_map` labels pixels by box, for the
  temporal test.
  `outlier_removal_adjacent_boxes` takes an optional boolean `region` (the GUI's
  Outlier-tab rectangle ROI, `OUTLIER_ROI_KEY` on the canvas) that restricts the
  removal to part of the image; the tile grid is then anchored at the region's
  bounding box with clipped edge tiles.
- `temporal_outlier.py` — `temporal_dispersion_outliers(block_sums, block_frames,
  labels, mask)`: chi-square of each pixel's counts over K blocks of frames against
  its group's share per block, as a z-score among the group (a per-group `beta`
  absorbs speckle dynamics; two passes so a burst cannot distort its group's
  expectation). Finds flickering, bursting and stuck pixels. Pixels below
  `min_block_counts` (10) photons per block are not tested. The blocks come from
  `FileReader.get_block_sums` (K calls of the loader's `get_scattering` over
  `frame_range`, the frames `scat` is the mean of), which reads the frames again;
  `SimpleMaskModel.get_block_sums` keeps the last result. `compute_saxs1d` and
  `compute_adjacent_saxs1d` take `method="poisson"` / `"temporal"`.
- `blemish.py` — `build_blemish(fnames, ...)`: `detect_bad_pixels` on each scan (the
  poisson test in boxes and in q-rings, the temporal test in boxes; boxes need no beam
  center but are blind where the intensity falls steeply, rings see there, and an
  off center costs them detections, not false ones), then `vote_bad_pixels`: bad if
  an outlier in `min_votes` scans and in `min_fraction` of the scans where the pixel
  was an outlier or counted photons (an empty, unflagged pixel has no say, so a dead
  pixel is not outvoted by dim scans). Behind `pysimplemask blemish`.
- `ellipse_util.py` — ellipse-fit q-correction for the eq-ephi partition mode.
- `report.py` — `generate_report(model, output_path)` and `generate_report_from_qmap(qmap_file, ...)`:
  generates a 2×3 PDF/PNG summary report (blemish, masked scattering, mask, beam-center crop with
  intertwined black/white crosshair, static/dynamic maps, and processing parameters footer). Supports
  `begin_idx`, `num_frames`, and landscape/portrait orientation.


**Readers** (`src/pysimplemask/core/reader/`)
- `get_reader(beamline, fname)` (re-exported via `core/file_handler.get_handler`) →
  `beamlines/aps_8idi.APS8IDIReader` or `beamlines/aps_9idd.APS9IDDReader`.
- Readers subclass `reader/base_reader.FileReader` (owns `metadata`, `scat`, the
  `data_display` channel stack, mask state, centers, `compute_qmap()`) and pick a format
  loader from `reader/formats/` (`get_format_loader` by extension: hdf/imm/rigaku/rigaku_extend/timepix4). `stype`
  selects the qmap geometry. All loaders return the per-pixel **mean** over the frame range.
- `reader/io_utils.average_frames_parallel` (the HDF mean) reads one-frame-per-chunk
  bitshuffle / LZ4 / Blosc (or uncompressed) datasets with **threads that bypass h5py**:
  chunk offsets come from h5py, then each thread `readinto`s its chunks and decompresses
  them with the hdf5plugin filter libraries through ctypes (all of which release the GIL).
  Any other layout (gzip, multi-frame chunks, virtual datasets) falls back to an h5py
  process pool.
- `formats/rigaku.py` (500k and 3M) does **not hold the file in memory**. A Rigaku file
  lists its events (64-bit words) in frame order, so a range of frames is one stretch of
  the file: it is found by bisection, then read and summed (`np.bincount`) in 8 MiB
  chunks, by threads when the range is long (`gc_paused` as for HDF). A full 3M load
  (373 M events, 2.9 GB) takes ~0.8 s. Chunks much smaller than that make the numpy
  calls short and the threads queue for the GIL. `rigaku_extend.py` still decodes the
  whole file into memory and sums it through a CSR matrix.
- `formats/timepix4.py` reads the raw files of the Timepix4 detectors: aeon750k
  (`.tpx.00N`, three chips, 512 x 1352) and tempus (`_TOP.bin` + `_BOT.bin`, one chip,
  512 x 448). The detector writes hits, not frames: they are sorted into frames of
  `DEFAULT_BIN_TIME_S` (100 us) at load and kept as one (pixel, count) table with the
  first row of each frame. The last, partial frame is left out, as in boost_corr. A
  tempus file ends in `.bin` as a Rigaku file does and is told by its header
  (`is_timepix4_raw`), so ask that before the extension. The loader's `pixel_size`
  (55 um) replaces that of the metadata, which has 75 um for tempus (origin
  `"detector"`). `formats/timepix4_reader.py` is a **copy** of the reader of boost_corr,
  which owns it: do not edit it here (`test_timepix4_reader_copy.py` compares them). It
  has each inner loop twice: compiled by numba (the `timepix` extra) where that is
  installed, else in numpy, with the same result in about 3 times the time. Import it
  only where a file is read, since it imports numba. A packaged app has numba only if
  built with `PYSIMPLEMASK_NUMBA=1`.
- **Frame browsing** (the GUI's `rawdata` and `rawdata * mask` channels; the latter
  multiplies each frame by `sm.mask`, the blemish until a mask is applied): a loader that can read a few frames
  quickly sets `num_browsable_frames` and implements `get_frames_mean(begin_idx, end_idx)`
  — `HdfDataset` (h5py slice), `RigakuDataset` (the same read as its mean, above),
  `RigakuExtendDataset` (a `searchsorted` slice of its in-memory events),
  `Rigaku3MDataset` (stitched modules) and `Timepix4Dataset`. `default_frame_average` is
  the browser's default window: 1, or 100 for the Rigaku loaders, whose single frames are
  too sparse to show (those of Timepix4 are too, but it opens on one, 100 us, by choice).
  `FileReader` forwards all three, so the GUI calls `sm.dset.get_frames_mean(...)` and
  never opens the file itself. IMM and TIFF have no frame browsing
  (`num_browsable_frames == 0`).

**`gui/` — Qt only** (`src/pysimplemask/gui/`)
- `view/ui_mask.py` — the widgets of the window and their layout, **written by hand:
  edit it directly**. It is the source; `view/mask.ui` is a backup of the layout the
  first version was generated from, read by nothing and not kept in step (there is
  no `make ui` and no `compile_ui.py` any more: running `pyside6-uic` over it would
  throw the layout away). `Ui_SimpleMask.setupUi` builds, top to bottom: the top bar
  (logo, name, the status line, the agent indicator `btn_agent`, the version), then `splitter_2` with the left column
  and the image panel (toolbar of the plot settings above the image, the `infobar`
  readout of the pixel under the cursor below it). The controller and the tests reach
  widgets by attribute name (`btn_load`, `groupBox_8`, `gridLayout_12`, ...; the
  Designer names were kept), so a widget keeps its name when it is moved or restyled,
  and some tests fix where a widget is (the rows of `gridLayout_12`, the parents of
  the mask-file preview).
- `view/theme.py` — the look, after gixsu's desktop app: the `Tokens` (warm greys,
  one blue accent), the app-wide style sheet, the bundled Inter font and the
  pyqtgraph colors. Inter is four static files in `resources/` (`inter-regular`,
  `-medium`, `-semibold`, `-bold.ttf`, one family): a style sheet's `font-weight`
  does not reach the weight axis of a variable font (titles, tabs and primary
  buttons were all drawn regular), and Qt loads TrueType, not WOFF2. Hierarchy is
  by weight and size: section title 14 px / 600, sub-title 12 px / 600, labels
  13 px / 400, hints 12 px muted. Tabs have one weight, current or not (a heavier
  current name is wider than its tab). `apply_theme()` (Fusion + palette + font + style sheet, once per
  QApplication) is called by `SimpleMaskGUI.__init__` before `setupUi`, so tests and
  scripts get the same window as `pysimplemask`. Take colors from `theme.TOKENS` /
  `theme.SERIES` and pens from `theme.pen`; no `setStyleSheet` on single widgets.
  The style sheet selects on object names used as classes (`panel`, `topbar`,
  `toolbar`, `hint`, `fieldLabel`, `sectionTitle`, `readout`, ...) and on the
  `primary` / `quiet` properties of buttons.
- `view/kit.py` — the building blocks `ui_mask.py` is made of: `Section` (a titled
  group without a frame, `header` / `body` layouts, `title()` as a QGroupBox),
  `FlowLayout` (a line of widgets that wraps), `Splitter` (grip handles), `Combo`
  (narrower than its longest item, popup as wide as it), `field_label`, `hint`,
  `rule`, and `set_primary(button, on)`. The accent marks the action to take, one
  per section, at its bottom right: Load, Compute Partition, Save, and in Mask
  Evaluate until something is evaluated, then Apply (`_set_apply_state` moves it);
  Update Metadata once the metadata was edited (`_set_update_parameters_state`).
  It replaced the bold font. Do not add a second filled button to a section.
  `FlowLayout` centers every item on its line; `Combo` ends a name too long for it
  in an ellipsis. Plots: `theme.style_plot`, `theme.legend_above` (the legend as a
  line over a small plot, not on its curves), `theme.style_image_histogram`.
  Alignment is tested: the Static / Dynamic columns of the Partition tabs are at
  the same x in every tab (`_even_columns`; an empty grid column has no gap before
  it, hence the placeholder widget).
- `view/widgets.py` is the custom pyqtgraph `ImageViewROI`, a `pg.ImageView` (sets
  `imageAxisOrder="row-major"`); its ROI and Menu buttons are hidden.
- The status line is a `QStatusBar` (`statusbar.showMessage` as before) that sits in
  the top bar: the window has no bar at the bottom. A styled spin box is given its
  width in `ui_mask._fit_number` (Qt asks for far more than the number needs);
  the room of the arrows is `SPIN_CHROME`, to change with their rule in the style
  sheet.
- `model/table_model.py` (Qt table model for param constraints) + `model/roi_extract.py`
  (pyqtgraph ROI items → `core.rasterize` polygons).
- `control/main_window.py` — `SimpleMaskGUI(QMainWindow, Ui)`: wires widgets to
  `SimpleMaskModel`, renders `dset.data_display`, handles mouse/ROI input. GUI settings
  persist to `~/.pysimplemask/config.json`. `gui/app.py::main_gui()` is the entry point.
  The saved splitter sizes carry `layout_version` (`_LAYOUT_VERSION`): raise it when
  the panes change, and sizes saved by another layout are not restored.
- The left column (Input / Mask / Partition / Output, the vertical `splitter`) is in
  `scrollArea_left`, pane 0 of the horizontal `splitter_2` and not collapsible. A
  splitter never makes a pane narrower than its widest line of widgets and collapses
  it when dragged further; in the scroll area the column follows the handle and
  scrolls. With no saved splitter state, `_fit_left_column` (after `show()`, when the
  size hints are final) gives the column the width its widgets need, since the size
  hint of a scroll area is capped by Qt. That width is set by the widest line in the
  column (now the six tabs of the Mask section, 467 px): a line added there should
  wrap (`kit.FlowLayout`, as the beam-center buttons do), not widen it. The column
  is also made to fit the default window height (890 px) without a vertical
  scrollbar, which would add its width: check both after a change there.

To add a beamline: add a branch in `core/reader/__init__.get_reader` plus a `FileReader`
subclass under `core/reader/beamlines/`.

## Actions (how the controller is driven)

An **action** is a method of `SimpleMaskGUI` that does one step of the work with the
settings it is given and returns a dict of plain values (`control/action.py` states the
rules): `load_data`, `set_center`, `goto_max`, `find_center`, `set_metadata`,
`update_parameters`, `mask_evaluate` / `evaluate_mask` (what the Evaluate button does
for a target), `apply_mask`, `mask_apply`, `mask_action`, `add_drawing`,
`remove_drawing`, `compute_partition`, `save_output`.
- A setting that is given is written to its widget first (`_write_*_settings`, through
  `set_combo_text` / `set_spin_value`, which refuse what a widget would silently clip),
  then all settings are read from the widgets (`_read_*_settings`): the window always
  shows what was done, and a setting that is not given keeps what the window shows.
- An action **never opens a dialog**. What it cannot do it says with `ActionError`.
  The questions a person is asked (file pickers, "unapplied mask", "metadata not
  updated", overwrite) live in the button handlers (`load`, `save_mask`,
  `_on_compute_partition_clicked`, ...), which then call the action through
  `_run_action` (an `ActionError` goes to the status line). The action takes the answer
  as an argument (`unapplied_mask="error"|"apply"|"ignore"`, `overwrite`,
  `make_folder`: the save tools make a missing folder, the button's action does not).
- `describe_dataset()`, `describe_mask()`, `describe_shapes()`, `describe_partition()`
  give the state in plain values.
- Changes are counted: `_acting(what)` around the changing part of an action records
  `(revision, actor, what)` in `_changes` when it succeeds (only the outermost action
  of a nest); `_note_change` does the same for what is not an action (a shape dragged,
  metadata edited). `_actor` is `"user"` except while an agent's tool runs.
A new button gets an action and a handler; do not put a dialog into an action.

## Agent control (MCP)

An LLM client drives the open window: `client --MCP/stdio--> pysimplemask mcp (bridge)
--Unix socket--> window`. The GUI has no HTTP server and does not import `mcp`.

**`agent/` — Qt-free** (`src/pysimplemask/agent/`)
- `tools.py` — the contract: every tool's name, description and JSON schema
  (`BRIDGE_TOOLS` answered by the bridge, `WINDOW_TOOLS` carried out in the window),
  `INSTRUCTIONS` (sent to the client as the MCP server instructions),
  `PATH_ARGUMENTS`, `READ_ONLY_TOOLS`, and `TOOLS_HASH`. **A tool is added here
  first**; a test checks that the window has a `tool_<name>` with the same arguments.
- `runtime.py` — stdlib only. The runtime directory (`/tmp/pysimplemask-<uid>`, mode
  700, `PYSIMPLEMASK_RUNTIME_DIR` overrides; deliberately not `XDG_RUNTIME_DIR` or
  `TMPDIR`, which window and bridge often do not share), the instance files
  (`<pid>.json` beside `<pid>.sock`), and `Connection`: one line of JSON per message,
  `{"id","method":"hello"|"info"|"call","params"}` → `{"id","ok","result"|"error"}`.
- `bridge.py` — `Bridge.call(tool, arguments) -> Reply`: chooses the window (the only
  one; of several the one started in the client's folder; else it tells the model to
  use `list_windows` / `use_window`; a window in use is never replaced silently),
  makes relative paths absolute from the client's folder, warns when window and bridge
  have different `TOOLS_HASH`. No `mcp` import: tested with fake windows.
- `stdio.py` — the only module that imports `mcp` (SDK **v2**: `Server(...,
  on_list_tools=, on_call_tool=)`, snake_case types). Blocking socket calls run in a
  thread (`anyio.to_thread`).
- `render.py` — `view_image`'s PNG, drawn from the data with matplotlib's Agg canvas
  (never pyplot: it would start a GUI backend in the window's process), axes in
  detector pixels, row 0 on top.
- `config.py` — the `mcpServers` entry `pysimplemask mcp config` prints
  (`python -m pysimplemask mcp` with this interpreter; `src/pysimplemask/__main__.py`).
- `core/probes.py` — the read-only measurements (`radial_profile`,
  `find_shadow_edge`, `region_stats`, `map_profile`).

**The window's half** (`src/pysimplemask/gui/control/`)
- `agent_server.py` — `AgentServer`: a `QLocalServer` (`UserAccessOption`) handled on
  the Qt main thread, so a command runs as a click would. `dispatch()` is the whole of
  it without the socket: refuses while another command runs or a modal dialog is open,
  makes the agent the actor for the time of one tool, adds `revision` and, when the
  person changed something since that client's last command, `user_changes`. Keeps the
  `history` behind the top-bar indicator (`btn_agent`).
- `agent_tools.py` — `AgentTools.tool_<name>`: arguments checked against the schema,
  `x`/`y` to the model's (row, col), consent arguments (`discard_current`, `confirm`),
  stale metadata updated first and reported. It calls actions; it holds no logic of
  the window.
- `SimpleMaskGUI.start_agent_server()` is called by `main_gui`, **not by the window**:
  a window built by a test or a script opens no socket. `--no-agent` and
  `"agent_control": false` in the config turn it off.

Rules: tools are of the domain (no code execution, no generic widget access);
positions are named `x` (column) and `y` (row), never a bare pair; a `mask_*` tool
evaluates and `mask_apply` applies; nothing is written to disk except by the save
tools to an explicit path; steps made by an agent carry `actor: "agent"` and
`agent_client` in `/qmap/processing` (`_mark_actor`; absent for a person's steps).
Scope: Linux, source/pip installs, the desktop window (not the PyInstaller apps, not
the web viewer). The packaged apps have no agent control at all:
`packaging/entrypoint.py` calls `main_gui(path, agent=False, agent_indicator=False)`
(no listener, no indicator) and the spec excludes `mcp` and `agent/stdio.py`. A plain
`pip install pysimplemask[gui]` has the listener but not the `mcp` SDK, which only
the bridge needs. Where there are no Unix sockets (Windows) `runtime_dir()` raises
`RuntimeDirError` and `AgentServer.start()` returns False: a listener that cannot
start is a line in the log, never a window that does not open.

## Partition model (important domain concept)

`SimpleMaskModel.compute_partition(mode, ...)` builds **two** partition resolutions for the same
axes and saves both: a coarse **dynamic** map (`dq_num` × `dp_num`) and a fine **static**
map (`sq_num` × `sp_num`). `mode` is `"<axis0>-<axis1>"`, e.g. `q-phi`, `x-y`, or
`eq-ephi` (ellipse-corrected q/phi — temporarily swaps `qmap["q"]`/`["phi"]` for the
ellipse gradient, then restores). Results are written to HDF5 under group `/qmap` with a
content `hash`, `creator` (`"pysimplemask"`) and package `version` attribute; large
integer arrays are lzf-compressed.
When changing partition output, keep the dynamic/static pair and the
`check_consistency(dqmap, sqmap, mask)` invariant intact.

**Provenance** is captured with the partition (`_provenance`, in
`compute_partition_general`) and written by `save_partition` next to it, outside the
hash, which stays that of the partition dict: group `/qmap/metadata` (the reader's
`describe_metadata()`: every geometry value as in the parameter tree, with `unit` and
`origin` = `file` / `default` / `edited` / `image`) and `/qmap/processing` (json of
`describe_processing()`: the averaged frames and `MaskAssemble.describe_steps()`).
`/qmap/beam_center_x/y` remain the *display* center (`get_center`, swing shift
included); the swing angles and the zero-swing center are only in `/qmap/metadata`.
Downstream reads `/qmap` by fixed keys and boost_corr copies the whole group to
`/xpcs/qmap`, so additions there are safe and travel into the result files;
`XPCSResultReader` reads the geometry back from `/xpcs/qmap/metadata` when present.
A reader marks defaults in `metadata_defaults` (its `_get_metadata` adds the keys no
file gave); `metadata_loaded` is the snapshot that tells an edited value. A partition
that was loaded, not computed, has no provenance and is saved without one.

`reader/metadata.read_saved_metadata(fname)` reads that geometry back, from `/qmap` or
`/xpcs/qmap`, as far as the file has it: the `metadata` subgroup, and the scalars next
to the partition for what that lacks (all that a q-map of an older pySimpleMask has).
Neither the `creator` mark nor a complete set is required. The scalar
`beam_center_x/y` is the *display* center, so it is returned apart
(`display_center`) and `FileReader.take_saved_metadata` turns it into the
parameter-tree center with the swing angles that then hold (those of the file if it has
them, else the image's). `SimpleMaskModel.find_qmap_metadata(fname)` tells which of
the values the loaded image takes (`keys`; none → the reason) and
`load_qmap_metadata(fname)` sets them and recomputes the q-map; what the file lacks
stays, and a value that was a default in the file stays one. There is no check of
detector shape or scattering geometry: any file with a key is offered. In the GUI this
is the **Load Metadata** checkbox of the Blemish/Files tab: enabled by
`_sync_maskfile_metadata_box` (on a new file name and on a new dataset) whenever the
file has a key, acted on in `mask_apply("mask_file")`, never on Evaluate.
Evaluate of `mask_file` only previews the center: with the box enabled and checked,
`_preview_maskfile_center` asks `SimpleMaskModel.find_qmap_center(fname)` (the display
center that loading would give; `FileReader.resolve_saved_metadata` is the
non-mutating half of `take_saved_metadata`) and, if `_near_canvas` (within one image
size, the rule of the `+` marker too), keeps it in `_maskfile_center` and draws an `×`
(canvas label `center_maskfile`), which `plot()` redraws. It is dropped by any Apply,
an Evaluate of another target, a new file name or dataset, and unchecking the box.
The tab also previews the selected mask before any Evaluate: `mask.read_mask_file(fname,
key, shape)` (a TIFF or an HDF dataset → boolean keep-mask or the reason there is
none; a one-image stack is that image, a transpose of `shape` is turned) is what the
`MaskFile` worker evaluates and what `SimpleMaskModel.read_mask_file` hands to
`_update_maskfile_preview`, which shows it in the `maskfile_preview` PlotWidget (a
`pg.ImageItem`, summary or reason in the plot title) on a new file name, HDF path or
dataset. It remembers what it shows (file, path, mtime, image shape) so a file is read
once; `select_maskfile` fills the HDF paths with signals blocked before it sets the name.
`XPCSResultReader` still takes the subgroup only when it is complete and of its own
scattering geometry, else the scalars as before.

## Conventions

- Keep `core/` Qt-free: never import PySide6/pyqtgraph there. The headless test
  (`tests/core/test_model_headless.py`) fails if `import pysimplemask` pulls in Qt.
- Overlays on the image are not themed: a marker left to pyqtgraph's defaults takes
  the color of the plots' text, dark in this theme and lost on a dark image. The `+`
  of the beam center (`_draw_center`, canvas label `center`) is a white fill in a dark
  outline, and is drawn by the **Center** box itself (`toggled`) as well as by
  `plot()`, which also calls it on the frame channels, where it draws no image.
- Every control of the image toolbar acts by itself; there is no Plot button (it was
  the only way to apply a colormap, and did nothing on the frame channels). The
  colormap box calls `mp1.set_colormap` (the colors alone: levels and zoom stay), the
  Log scale box `plot()`. `plot()` sets the levels to the range of the image again:
  what resets levels dragged on the histogram is now Log scale or another Target.
  A new control there gets its own signal.
- pyqtgraph is configured `imageAxisOrder="row-major"` (in `gui/view/widgets.py`); arrays
  are indexed (row=v=y, col=h=x). Centers come in two conventions — `vh` (row, col) and
  `xy` — converted via `get_center(mode=...)`. Mismatching these is a common bug source.
- Metadata flows reader → `qmap`: editing parameters in the GUI ParameterTree calls
  `SimpleMaskModel.update_parameters()`, which recomputes the qmap and refreshes the mask
  kernel's qmap. Don't recompute geometry inline elsewhere.
- The layout is Python: add or move a widget in `view/ui_mask.py` by hand (it is
  linted as any module), then wire it in `control/main_window.py`. Do not edit
  `view/mask.ui` and do not regenerate anything from it; it is a backup only.
- `agent/` imports neither Qt nor (outside `stdio.py`) `mcp`: a test fails otherwise.
  Tests that open a socket use a short runtime directory under `/tmp` (a socket path
  has to fit in about 100 bytes; pytest's `tmp_path` can be longer), and an MCP client
  started in a test must be given `PYSIMPLEMASK_RUNTIME_DIR` in `env` (the SDK's
  client hands on only a few variables).
