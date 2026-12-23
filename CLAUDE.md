# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

pySimpleMask creates **masks** and **Q-partition maps** for X-ray scattering patterns
(SAXS / WAXS / XPCS data reduction), primarily for APS beamlines 8-ID-I and 9-ID-D. Input
is raw detector data in many formats (HDF5, IMM, Rigaku 500k/3M binary, RigakuExtend,
TIFF, Timepix); output is a TIFF mask and a Nexus/XPCS-compatible HDF5 partition file.

It is split into a **Qt-free `core/`** (the masking/partition engine, usable headless from
Python scripts) and a **PySide6 + pyqtgraph `gui/`** (view/model/control). `import
pysimplemask` pulls in **no Qt** — the GUI is imported lazily only when launched.

## Environment & commands

Use the project conda environment for all test/development work:

```bash
/local/MQICHU/envs/l2606_simplemask_refact/bin/<tool>     # python, pytest, ruff, mypy, pysimplemask
# or: conda activate l2606_simplemask_refact
```

This env has the dev tools (pytest, ruff, mypy) and an editable install of the package
bound to *this* checkout. If `import pysimplemask` ever resolves elsewhere (the editable
`.pth` once pointed at a sibling `pySimpleMask-refactor` path), reinstall from the repo root:

```bash
/local/MQICHU/envs/l2606_simplemask_refact/bin/pip install -e ".[dev,gui]"   # gui: PySide6 and pyqtgraph (the base package has no Qt)
```

Common commands (prefix each with the env's `bin/` or activate the env first):

```bash
pysimplemask                       # launch the GUI (needs an X11/Wayland display)
pysimplemask --path /data/dir      # launch with a starting directory; its dataset is put in the fname box, not loaded
pysimplemask --path /data/scan.h5  # launch and load that dataset (a file that fails to load: start in its directory)
pysimplemask-combine-qmaps a.h5 b.h5 out.h5   # merge two qmap HDF5 files
pysimplemask report qmap.h5 -o report.png     # generate PDF/PNG report from qmap
pysimplemask blemish a.h5 b.h5 c.h5 -o blemish.tif   # blemish from the bad pixels that recur in several scans


make test                          # pytest tests   (or: pytest tests)
make lint                          # ruff check src tests
make ui                            # regenerate gui/view/ui_mask.py from gui/view/mask.ui
python src/pysimplemask/gui/view/compile_ui.py   # same as make ui, portable (no make needed)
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
the web callbacks.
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
  loader from `reader/formats/` (`get_format_loader` by extension: hdf/imm/rigaku/rigaku_extend). `stype`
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
- **Frame browsing** (the GUI's `rawdata` and `rawdata * mask` channels; the latter
  multiplies each frame by `sm.mask`, the blemish until a mask is applied): a loader that can read a few frames
  quickly sets `num_browsable_frames` and implements `get_frames_mean(begin_idx, end_idx)`
  — `HdfDataset` (h5py slice), `RigakuDataset` (the same read as its mean, above),
  `RigakuExtendDataset` (a `searchsorted` slice of its in-memory events) and
  `Rigaku3MDataset` (stitched modules). `default_frame_average` is the browser's default
  window: 1, or 100 for the Rigaku loaders, whose single frames are too sparse to show.
  `FileReader` forwards all three, so the GUI calls `sm.dset.get_frames_mean(...)` and
  never opens the file itself. IMM, Timepix and TIFF have no frame browsing
  (`num_browsable_frames == 0`).

**`gui/` — Qt only** (`src/pysimplemask/gui/`)
- `view/mask.ui` (Designer source) → `view/ui_mask.py` (**generated** by `pyside6-uic`,
  never hand-edited; run `make ui` after editing the `.ui`). `view/widgets.py` is the
  custom pyqtgraph `ImageViewROI` (sets `imageAxisOrder="row-major"`).
- `model/table_model.py` (Qt table model for param constraints) + `model/roi_extract.py`
  (pyqtgraph ROI items → `core.rasterize` polygons).
- `control/main_window.py` — `SimpleMaskGUI(QMainWindow, Ui)`: wires widgets to
  `SimpleMaskModel`, renders `dset.data_display`, handles mouse/ROI input. GUI settings
  persist to `~/.pysimplemask/config.json`. `gui/app.py::main_gui()` is the entry point.
- The left column (Input / Mask / Partition / Output, the vertical `splitter`) is in
  `scrollArea_left`, pane 0 of the horizontal `splitter_2` and not collapsible. A
  splitter never makes a pane narrower than its widest line of widgets and collapses
  it when dragged further; in the scroll area the column follows the handle and
  scrolls. With no saved splitter state, `_fit_left_column` (after `show()`, when the
  size hints are final) gives the column the width its widgets need, since the size
  hint of a scroll area is capped by Qt. That width is set by the widest line in the
  column (now the BeamCenter buttons): a line added there should wrap, not widen it.

To add a beamline: add a branch in `core/reader/__init__.get_reader` plus a `FileReader`
subclass under `core/reader/beamlines/`.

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
- pyqtgraph is configured `imageAxisOrder="row-major"` (in `gui/view/widgets.py`); arrays
  are indexed (row=v=y, col=h=x). Centers come in two conventions — `vh` (row, col) and
  `xy` — converted via `get_center(mode=...)`. Mismatching these is a common bug source.
- Metadata flows reader → `qmap`: editing parameters in the GUI ParameterTree calls
  `SimpleMaskModel.update_parameters()`, which recomputes the qmap and refreshes the mask
  kernel's qmap. Don't recompute geometry inline elsewhere.
- `view/ui_mask.py` is generated and excluded from ruff. Edit `view/mask.ui` in Qt
  Designer, run `make ui`, then wire new widgets in `control/main_window.py`.
