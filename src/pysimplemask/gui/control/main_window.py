# Copyright © UChicago Argonne LLC
# See LICENSE file for details
import json
import logging
import os
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager
from enum import IntEnum
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyqtgraph as pg
from pyqtgraph.parametertree import Parameter
from PySide6.QtCore import QByteArray, QSortFilterProxyModel, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
)

from pyqtgraph.Qt import QtCore

from pysimplemask import __version__
from pysimplemask.core.file_handler import find_dataset
from pysimplemask.core.io import load_pixel_list, text_to_array
from pysimplemask.core.mask import is_periodic_angle_map
from pysimplemask.core.model import SimpleMaskModel
from pysimplemask.core.partition import hash_numpy_dict, least_multiple
from pysimplemask.core.reader.base_reader import DISPLAY_FIELD
from pysimplemask.core.reader.formats import count_frames
from pysimplemask.core.reader.io_utils import resolve_frame_range
from pysimplemask.core.reader.metadata import METADATA_SUFFIX
from pysimplemask.gui.control.action import ActionError, set_combo_text, set_spin_value
from pysimplemask.gui.model.roi_extract import (
    extract_roi_geometry,
    roi_outline_vertices,
    roi_region,
)
from pysimplemask.gui.model.table_model import (
    DrawGroupTableModel,
    XmapConstraintsTableModel,
)
from pysimplemask.gui.view import theme
from pysimplemask.gui.view.kit import set_primary
from pysimplemask.gui.view.ui_mask import Ui_SimpleMask as Ui
from pysimplemask.gui.view.widgets import OUTLIER_ROI_KEY

HOME_DIR = Path.home()
CONFIG_FILE = HOME_DIR / ".pysimplemask" / "config.json"
# The saved sizes of the splitters belong to one arrangement of the window:
# raise this when the panes change, and sizes saved before are left aside
# (the window then starts with the sizes that fit its widgets).
_LAYOUT_VERSION = 2

# plot_index lists the raw frames first ("rawdata", then "rawdata * mask"),
# then data_display's channels in order: DISPLAY_FIELD, then the qmap keys
# appended at load.
_RAWDATA_IDX = 0
_RAWDATA_MASK_IDX = 1
_RAW_PLOT_INDICES = (_RAWDATA_IDX, _RAWDATA_MASK_IDX)   # read frame by frame, not from data_display
_CHANNEL_OFFSET = len(_RAW_PLOT_INDICES)   # plot_index position of data_display[0]
_QMAP_START_IDX = _CHANNEL_OFFSET + len(DISPLAY_FIELD)


def _plot_index(field):
    """plot_index position of the DISPLAY_FIELD channel named `field`."""
    return _CHANNEL_OFFSET + DISPLAY_FIELD.index(field)


_BINARY_PLOT_INDICES = (_plot_index("mask"), _plot_index("preview"))   # shown on fixed 0/1 levels


class _MaskTab(IntEnum):
    """MaskWidget tab positions, in the order view/ui_mask.py adds them."""

    FILES = 0
    DRAW = 1
    BINARY = 2
    MANUAL = 3
    OUTLIER = 4
    PARAMETER = 5


# comboBox_frame_range item → the num_frames it loads from the first frame
# (see resolve_frame_range); _FRAME_RANGE_CUSTOM takes the range from the
# begin / number-of-frames spin boxes instead.
_FRAME_RANGE_NUM_FRAMES = {
    "All frames": 0,
    "1/5 of frames": 1 / 5,
    "1/2 of frames": 1 / 2,
}
_FRAME_RANGE_CUSTOM = "Custom"


_XY_LABEL_OFFSET_PX = 12   # screen pixels between the cursor and the floating (x, y) label
# List only extensions a reader handles (core/reader/formats.get_format_loader,
# plus TIFF through the NativeFiles reader): the dialog offers whatever is here.
_RAW_FILE_FILTER = (
    "Supported Formats(*.hdf *.h5 *.hdf5 *.imm *.bin *.bix *.tif *.tiff *.bin.* *.tpx *.tpx.*)"
)
CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s][%(module)s]: %(message)s",
    handlers=[logging.StreamHandler()],
)

logger = logging.getLogger(__name__)


def exception_hook(exc_type, exc_value, exc_traceback):
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


sys.excepthook = exception_hook


PVMAP = {
    "beam_center_x": "db_cenx",
    "beam_center_y": "db_ceny",
    "energy": "db_energy",
    "pixel_size": "db_pix_dim",
    "detector_distance": "db_det_dist",
}


# Maps MaskWidget tab index → mask target(s) applied by btn_mask_apply.
# Tab 0 (Blemish/Files) applies both; an unevaluated worker is a safe no-op.
class _HideMetadataFilesProxyModel(QSortFilterProxyModel):
    """File-dialog proxy that hides ``*_metadata.hdf`` companion files.

    A raw data folder holds the data file(s) plus a ``<prefix>_metadata.hdf``
    sidecar. The sidecar is picked up automatically by the reader
    (``find_metadata_file``) and is never the file to load, so keep it out of
    the "Select raw file" list. Directories always pass so the user can still
    navigate into a folder whose name happens to end with the suffix.

    Only effective with the non-native Qt dialog: native dialogs ignore
    :meth:`QFileDialog.setProxyModel`.
    """

    def filterAcceptsRow(self, source_row, source_parent):
        model = self.sourceModel()
        index = model.index(source_row, 0, source_parent)
        if model.isDir(index):
            return True
        return not model.fileName(index).endswith(METADATA_SUFFIX)


def _find_hdf_datasets_matching_shape(fname, target_shape, max_depth=5):
    """Return HDF5 dataset paths whose shape matches target_shape (H, W).

    Also matches (1, H, W) stacks.  Traverses at most *max_depth* group levels.
    """
    import h5py
    h, w = target_shape
    matching = []

    def _visit(group, depth):
        if depth > max_depth:
            return
        for key in group:
            obj = group[key]
            if isinstance(obj, h5py.Dataset):
                s = obj.shape
                if s == (h, w) or (
                    len(s) == 3 and s[0] == 1 and s[1] == h and s[2] == w
                ):
                    matching.append(obj.name)
            elif isinstance(obj, h5py.Group):
                _visit(obj, depth + 1)

    with h5py.File(fname, "r") as f:
        _visit(f, 0)
    return matching


# colors of the preview of the selected mask file: masked, kept
_MASKFILE_PREVIEW_LUT = np.array([[215, 40, 40], [215, 215, 215]], dtype=np.uint8)

# curves of the Outlier tab's plot: what a group of pixels looks like, the
# limit above which a pixel is an outlier, and the brightest pixel of the group
_OUTLIER_CURVE_COLORS = {
    "reference": theme.SERIES[2],   # green
    "cutoff": theme.SERIES[0],      # blue
    "maximum": theme.SERIES[7],     # red
}

# canvas label of the × that Evaluate puts at the beam center of the mask file
_MASKFILE_CENTER_KEY = "center_maskfile"

# The + at the beam center of the image (canvas label "center"). It is on the
# data, not on the surface of the app: a light fill in a dark outline is seen on
# the dark and on the bright end of every colormap, and in a gap of the detector.
# pyqtgraph's default is the color of the text of the plots, dark in this theme.
_CENTER_KEY = "center"
_CENTER_MARKER_FILL = "#ffffff"
_CENTER_MARKER_EDGE = "#14161a"
_CENTER_MARKER_SIZE = 17

_APPLY_TIP_READY = "Apply the evaluated mask for the currently active tab into the working mask"
_APPLY_TIP_DISABLED = "Evaluate a mask first — Apply will become available after Evaluate"

_GROUPINDEX_CHECKBOX_LABEL = "Use group-index for sub-partitions"

_TAB_MASK_TARGETS: dict = {
    _MaskTab.FILES: ("mask_file",),  # blemish section removed from UI
    _MaskTab.DRAW: ("mask_draw",),
    _MaskTab.BINARY: ("mask_threshold",),
    _MaskTab.MANUAL: ("mask_list",),
    _MaskTab.OUTLIER: ("mask_outlier",),
    _MaskTab.PARAMETER: ("mask_parameter",),
}

# Maps MaskWidget tab → mask target(s) evaluated by btn_mask_evaluate.
_TAB_MASK_EVALUATE_TARGETS: dict = {
    _MaskTab.FILES: ("mask_file",),  # blemish section removed from UI
    _MaskTab.DRAW: ("mask_draw",),
    _MaskTab.BINARY: ("mask_threshold",),
    _MaskTab.MANUAL: ("mask_list",),
    _MaskTab.OUTLIER: ("mask_outlier",),
    _MaskTab.PARAMETER: ("mask_parameter",),
}


class SimpleMaskGUI(QMainWindow, Ui):
    def __init__(self, path=None):
        super(SimpleMaskGUI, self).__init__()

        # the look of the app, before any widget is made (once per application)
        theme.apply_theme()
        self.setupUi(self)
        self.setWindowTitle(f"pySimpleMask {__version__}")
        # The left column is in a scroll area (scrollArea_left), so the splitter
        # can make it narrower than its widest line of widgets; it then scrolls.
        # Not collapsible: a drag below its minimum would snap it to zero width.
        self.splitter_2.setCollapsible(
            self.splitter_2.indexOf(self.scrollArea_left), False
        )

        # Who runs the action under way ("user", or "agent" while a command
        # of an agent is carried out), and the record of what changed the
        # session: (revision, actor, what). An agent is told what the person
        # at the window did since its last command (see agent_tools).
        self._actor = "user"
        self._actor_client = None    # the name of the agent's client, e.g. "claude-code"
        self._action_depth = 0
        self._revision = 0
        self._changes = deque(maxlen=200)
        # True from Compute Partition until the partition is saved
        self._partition_unsaved = False
        self._agent_server = None    # set by start_agent_server
        self._agent_history_popup = None

        # Frame controls are disabled until a rawdata channel is active
        self._raw_total_frames = 0   # set by load() for frame-average range calculation
        # (row, col) of the × at the beam center of the mask file, while the
        # preview that Evaluate made of that file holds
        self._maskfile_center = None
        # the preview of the selected mask file: its image, and what it shows
        # (file, HDF path, time of the file, shape of the loaded image)
        self._maskfile_preview_img = pg.ImageItem()
        self._maskfile_preview_state = None
        self._selected_total_frames = 0   # frames of the file in the fname box; 0 if not known
        self.label_frame.setEnabled(False)
        self.horizontalSlider_frame.setEnabled(False)
        self.spinBox_current_frame.setEnabled(False)
        self.spinBox_frame_average.setEnabled(False)
        self.label_average.setEnabled(False)

        # rawdata items start disabled (grayed) until a compatible file is loaded
        self._set_rawdata_enabled(False)

        # No metadata loaded yet — nothing to update until a file is loaded and
        # a metadata field is edited (re-enabled in update_parameter_to_dset).
        self._set_update_parameters_state(False)
        
        # Set application icon
        try:
            from PySide6.QtGui import QIcon
            icon_path = os.path.join(
                os.path.dirname(__file__), "..", "..", "resources", "logo.svg"
            )
            if os.path.exists(icon_path):
                self.setWindowIcon(QIcon(icon_path))
        except Exception:
            pass
            
        self.btn_agent.clicked.connect(self._show_agent_history)
        self._show_agent_state("off", "")
        self.btn_load.clicked.connect(self.load)
        self.comboBox_frame_range.currentIndexChanged.connect(
            self._on_frame_range_selected
        )
        self.fname.textChanged.connect(self._update_selected_total_frames)
        self._on_frame_range_selected()  # sync the inputs with the initial selection
        self.btn_compute_qpartition.clicked.connect(self._on_compute_partition_clicked)

        self.btn_select_raw.clicked.connect(self.select_raw)
        # self.btn_select_txt.clicked.connect(self.select_txt)
        self.btn_update_parameters.clicked.connect(self.update_parameters)
        self.btn_swapxy.clicked.connect(lambda: self.update_parameters(swapxy=True))
        self.pushButton_goto_max.clicked.connect(
            lambda *_: self._run_action(self.goto_max)
        )
        self.btn_find_center.clicked.connect(
            lambda *_: self._run_action(self.find_center)
        )

        # need a function for save button -- simple_mask_ui
        self.pushButton.clicked.connect(self.save_mask)

        self.plot_index.currentIndexChanged.connect(self._on_plot_index_changed)
        self.horizontalSlider_frame.valueChanged.connect(self._on_frame_changed)
        self.spinBox_current_frame.valueChanged.connect(self._on_frame_changed)
        self.spinBox_frame_average.valueChanged.connect(self._on_frame_average_changed)

        # reset, redo, undo botton for mask
        self.btn_mask_reset.clicked.connect(
            lambda *_: self._run_action(self.mask_action, "reset")
        )
        self.btn_mask_redo.clicked.connect(
            lambda *_: self._run_action(self.mask_action, "redo")
        )
        self.btn_mask_undo.clicked.connect(
            lambda *_: self._run_action(self.mask_action, "undo")
        )
        self.btn_mask_apply.clicked.connect(self.mask_apply_current_tab)
        self._set_apply_state(False)
        self.MaskWidget.currentChanged.connect(lambda _: self._set_apply_state(False))

        # headless core model + view-side mouse hover
        self.sm = SimpleMaskModel()
        self.mp1.scene.sigMouseMoved.connect(self.show_location)
        self.metadata_parameter = None
        # no sigTimeChanged — image view holds a single 2D array now
        self.state = "lock"
        self._xy_text_item = None   # pg.TextItem shown next to cursor when checkBox_showxy is on
        self.checkBox_showxy.setChecked(True)
        self.plot_log.setChecked(True)   # log scale on by default
        self.plot_log.stateChanged.connect(lambda _: self.plot())
        # the marker alone: the image is not drawn again for it
        self.plot_center.toggled.connect(self._draw_center)
        # the colors alone, on any channel: the levels set on the histogram stay
        self.plot_cmap.currentTextChanged.connect(self.mp1.set_colormap)

        # mask_list
        self.btn_mask_list_load.clicked.connect(self.mask_list_load)
        self.btn_mask_list_clear.clicked.connect(self.mask_list_clear)
        self.btn_mask_list_add.clicked.connect(self.mask_list_add)

        # mask_file
        self.btn_select_maskfile.clicked.connect(self.select_maskfile)
        self.maskfile_fname.textChanged.connect(self._sync_maskfile_metadata_box)
        self.checkBox_maskfile_metadata.toggled.connect(
            self._on_maskfile_metadata_toggled
        )
        self.maskfile_fname.textChanged.connect(self._update_maskfile_preview)
        self.comboBox_hdffile_path.currentTextChanged.connect(
            self._update_maskfile_preview
        )
        self._setup_maskfile_preview()

        # draw method / array
        self.model_draw = DrawGroupTableModel()
        self.tableView_draw.setModel(self.model_draw)
        draw_header = self.tableView_draw.horizontalHeader()
        draw_header.setSectionResizeMode(QHeaderView.Stretch)
        draw_header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tableView_draw.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tableView_draw.customContextMenuRequested.connect(
            self._show_draw_table_context_menu
        )
        self.mp1.sigRoiRemoved.connect(self.model_draw.removeRoiKey)
        self.mp1.sigRoiRemoved.connect(self._on_shape_removed)
        self.btn_mask_draw_add.clicked.connect(
            lambda *_: self._run_action(self.add_drawing)
        )
        self.cb_selector_type.currentTextChanged.connect(
            self._on_selector_type_changed
        )
        self._on_selector_type_changed(self.cb_selector_type.currentText())

        # binary threshold
        self.checkBox_threshold_low_preset.currentIndexChanged.connect(
            lambda: self.update_threshold_preset("low")
        )
        self.checkBox_threshold_high_preset.currentIndexChanged.connect(
            lambda: self.update_threshold_preset("high")
        )

        # outlier
        self.btn_outlier_roi.clicked.connect(self.toggle_outlier_roi)
        self.mp1.sigRoiRemoved.connect(self._on_canvas_roi_removed)
        self.comboBox_outlier_target.currentIndexChanged.connect(
            self._on_outlier_target_changed
        )
        self.comboBox_outlier_method.currentIndexChanged.connect(
            self._update_outlier_info
        )
        self.comboBox_outlier_method.currentTextChanged.connect(
            self._on_outlier_method_changed
        )
        self._on_outlier_target_changed()  # sync label/default for the initial selection
        self._sync_outlier_num_blocks()
        self.comboBox_outlier_target.currentIndexChanged.connect(
            self._update_outlier_info
        )
        self.mp1.scene.sigMouseClicked.connect(self.mouse_clicked)

        # xmap constraint
        self.model = XmapConstraintsTableModel()
        self.tableView.setModel(self.model)
        self.btn_mask_param_add.clicked.connect(self.add_param_constraint)
        self.btn_mask_param_delete.clicked.connect(self.delete_param_constraint)
        self.btn_mask_param_save.clicked.connect(self.save_param_constraints)
        self.btn_mask_param_load.clicked.connect(self.load_param_constraints)
        self.checkBox_use_groupindex_for_subpartition.toggled.connect(
            self._on_use_groupindex_for_subpartition_toggled
        )
        self.tabWidget.currentChanged.connect(
            lambda _: self._update_groupindex_checkbox_enabled()
        )

        self.btn_mask_evaluate.clicked.connect(self.mask_evaluate_current_tab)

        # Rawdata frame browser state
        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.setInterval(100)   # 100 ms debounce
        self._frame_timer.timeout.connect(self._read_and_show_frame)
        self._pending_frame_idx = 0

        # Directory every file dialog opens in. It is fixed at launch (the
        # --path argument, or the cwd pysimplemask was started from) and is
        # deliberately never updated when the user browses elsewhere, so each
        # new browse starts back at the original folder. A --path that names
        # a file stands for the folder of that file; the file itself is
        # loaded once the window is up (_load_launch_file). A --path that
        # names a folder also offers the dataset of that folder for loading
        # (_offer_dataset_of).
        self.work_dir = os.getcwd()
        self._launch_file = None
        launch_dir = None
        if path is not None:
            path = os.path.abspath(path)
            if os.path.isfile(path):
                self._launch_file = path
                self.work_dir = os.path.dirname(path)
            elif os.path.isdir(path):
                self.work_dir = launch_dir = path

        self.MaskWidget.setCurrentIndex(_MaskTab.FILES)
        header = self.tableView.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        # group-index, logic and unit hold a word: the room goes to the name of
        # the map and to the two values, which were cut short
        for column in (0, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.tabWidget.setCurrentIndex(0)
        self._update_groupindex_checkbox_enabled()

        self.comboBox_partition_mapname0.currentIndexChanged.connect(
            self.update_partition_mapname
        )
        self.comboBox_partition_mapname1.currentIndexChanged.connect(
            self.update_partition_mapname
        )
        # ~/.pysimplemask/config.json may say "agent_control": false
        self.agent_control = True
        # the saved settings give the width of the left column, if there are any
        self._left_column_restored = False
        self.save_load_settings(mode="load")
        self._setup_tooltips()
        self.show()
        if not self._left_column_restored:
            self._fit_left_column()
        if self._launch_file is not None:
            # from the event loop, so the window comes up before the load
            QTimer.singleShot(0, self._load_launch_file)
        elif launch_dir is not None:
            self._offer_dataset_of(launch_dir)

    def _fit_left_column(self) -> None:
        """Make the left column as wide as its widgets need; the canvas gets the rest.

        Left to the splitter, the column would start at the size hint of its
        scroll area, which Qt caps (36 x 24 lines of text): too narrow, and so
        with a scrollbar. Only after show() are the hints of the widgets final.
        """
        area = self.scrollArea_left
        need = area.widget().minimumSizeHint()
        width = need.width() + 2 * area.frameWidth()
        if need.height() > area.viewport().height():
            # a window too short for the column brings the vertical scrollbar
            width += area.verticalScrollBar().sizeHint().width()
        total = sum(self.splitter_2.sizes())
        self.splitter_2.setSizes([width, total - width])

    def _setup_tooltips(self):
        # ── Input file & data loading ─────────────────────────────────────────
        self.btn_select_raw.setToolTip(
            "Browse for a scattering data file (.h5, .hdf, .tiff, .imm, .bin, .bix)"
        )
        self.fname.setToolTip("Path to the scattering data file")
        self.comboBox_beamline.setToolTip(
            "Select the beamline configuration that matches your data source"
        )
        self.comboBox_frame_range.setToolTip(
            "Frames to load and average.\n"
            "  All frames: the whole file\n"
            "  1/5 or 1/2 of frames: that share of the file, counted from its\n"
            "      first frame, but at least 1000 frames\n"
            "  Custom: the range set by Begin and Frames"
        )
        self.spinBox_begin_idx.setToolTip(
            "Index of the first frame to load (0-based).\n"
            "Set it with the Custom range; the other ranges start at frame 0."
        )
        self.spinBox_num_frames.setToolTip(
            "Number of frames to load from Begin (clamped to the end of the file);\n"
            '"to end" loads every frame from Begin on.\n'
            "Set it with the Custom range; for the other ranges it shows how many\n"
            "frames they load from the selected file."
        )
        self.btn_load.setToolTip(
            "Load and average the selected frame range from the data file"
        )

        # ── Metadata & parameters ─────────────────────────────────────────────
        self.metadata_tree.setToolTip(
            "Edit detector geometry (distance, pixel size, energy, beam center).\n"
            "Changes take effect after clicking Update Parameters."
        )
        self.btn_update_parameters.setToolTip(
            "Recompute the q/φ geometry from the current metadata values.\n"
            "Activated automatically when you edit a metadata field."
        )

        # ── Beam center ───────────────────────────────────────────────────────
        self.btn_find_center.setToolTip(
            "Auto-detect beam center using centro-symmetry cross-correlation"
        )
        self.pushButton_goto_max.setToolTip(
            "Jump to the frame with the highest total intensity"
        )
        self.btn_swapxy.setToolTip("Swap the X and Y coordinates of the beam center")

        # ── Mask history ──────────────────────────────────────────────────────
        self.btn_mask_undo.setToolTip("Undo the last mask apply operation")
        self.btn_mask_redo.setToolTip("Redo the last undone mask operation")
        self.btn_mask_reset.setToolTip(
            "Reset the mask to its initial state (blemish map only)"
        )
        # ── Mask file tab ─────────────────────────────────────────────────────
        self.btn_select_maskfile.setToolTip(
            "Browse for an external mask file (HDF5 or TIFF)"
        )
        self.maskfile_fname.setToolTip("Path to the external mask file")
        self.comboBox_hdffile_path.setToolTip(
            "HDF5 dataset path — populated automatically when an HDF file is loaded;\n"
            "only datasets whose shape matches the scattering image are listed"
        )
        self._sync_maskfile_metadata_box()

        # ── Draw tab ──────────────────────────────────────────────────────────
        self.cb_selector_type.setToolTip(
            "Shape to draw: Circle, Polygon, Ellipse, or Rectangle"
        )
        self.cb_selector_mode.setToolTip(
            "Exclusive: mask pixels inside the shape\n"
            "Inclusive: unmask pixels inside the shape"
        )
        self.cb_selector_color.setToolTip("Overlay color for the drawn ROI shape")
        self.plot_width.setToolTip("Line width (px) of the drawn shape outline")
        self.spinBox_num_edges.setToolTip("Number of vertices for polygon shapes")
        self.btn_mask_draw_add.setToolTip(
            "Add a new draggable ROI shape to the image"
        )
        # ── Threshold tab ─────────────────────────────────────────────────────
        self.checkBox_threshold_low_enable.setToolTip(
            "Enable lower threshold — pixels below the value will be masked"
        )
        self.binary_threshold_low.setToolTip(
            "Lower intensity threshold; pixels below this value are masked"
        )
        self.checkBox_threshold_high_enable.setToolTip(
            "Enable upper threshold — pixels above the value will be masked"
        )
        self.binary_threshold_high.setToolTip(
            "Upper intensity threshold; pixels above this value are masked"
        )
        self.checkBox_threshold_low_preset.setToolTip(
            "Quick-set the lower threshold to a preset value"
        )
        self.checkBox_threshold_high_preset.setToolTip(
            "Quick-set the upper threshold to a preset value"
        )
        self.pushButton_5.setToolTip(
            "Erode: shrink masked regions by one pixel layer"
        )
        self.pushButton_9.setToolTip(
            "Dilate: expand masked regions by one pixel layer"
        )
        self.pushButton_16.setToolTip(
            "Morphological open: erode then dilate — removes small masked islands"
        )
        self.pushButton_15.setToolTip(
            "Morphological close: dilate then erode — fills small masked holes"
        )
        # ── Manual list tab ───────────────────────────────────────────────────
        self.mask_list_1based.setToolTip(
            "Treat coordinates as 1-indexed (MATLAB/SPEC convention) instead of 0-indexed"
        )
        self.mask_list_rowcol.setToolTip(
            "Treat coordinates as (row, col) instead of (x, y)"
        )
        self.btn_mask_list_load.setToolTip(
            "Load pixel coordinates from a CSV, JSON, or text file"
        )
        self.mask_list_input.setToolTip(
            "Type pixel coordinates manually, e.g.  (x1,y1),(x2,y2)"
        )
        self.btn_mask_list_add.setToolTip(
            "Add the typed coordinates to the pixel list"
        )
        self.mask_list_include.setToolTip(
            "When double-clicking the image, also select neighboring pixels\n"
            "with similar intensity (within Radius and Variation limits)"
        )
        self.mask_list_radius.setToolTip(
            "Search radius (px) around a double-clicked pixel for intensity matching"
        )
        self.mask_list_variation.setToolTip(
            "Maximum intensity difference (%) to include a neighboring pixel"
        )
        self.mask_list_xylist.setToolTip(
            "Pixel coordinates queued to be masked — double-click the image to add points"
        )
        self.btn_mask_list_clear.setToolTip("Remove all entries from the pixel list")

        # ── Outlier tab ───────────────────────────────────────────────────────
        self.comboBox_outlier_target.setToolTip(
            "CircularRings: detect outliers within q-annuli\n"
            "AdjacentPixels: detect outliers within fixed spatial tiles"
        )
        self.outlier_num_roi.setToolTip(
            "Number of q-rings (CircularRings) or tile size in pixels (AdjacentPixels)"
        )
        self.comboBox_outlier_method.setToolTip(
            "Detection statistic:\n"
            "  median_absolute_deviation — robust to non-Gaussian tails\n"
            "  percentile — simpler rank-based cutoff\n"
            "  poisson — photon statistics of the group: works on sparse data,\n"
            "    finds hot and dead pixels\n"
            "  temporal_dispersion — how each pixel's counts vary over the frames:\n"
            "    finds flickering, bursting and stuck pixels (reads the frames again)"
        )
        self.outlier_cutoff.setToolTip(
            "Threshold in σ (MAD mode) or percentile above which pixels are flagged.\n"
            "poisson and temporal_dispersion: significance in Gaussian σ; 5 flags\n"
            "about one good pixel in a million, 3 about three in a thousand."
        )
        self.outlier_num_blocks.setToolTip(
            "temporal_dispersion only: the loaded frames are cut, in time order,\n"
            "into this many blocks of equal length (never more than the frames).\n"
            "A pixel is tested if it collected about 10 photons per block.\n"
            "Fewer blocks test more of a dim detector; more blocks resolve\n"
            "shorter bursts, and hold one image per block in memory."
        )
        self.btn_outlier_roi.setToolTip(
            "AdjacentPixels only: draw a rectangle on the image to restrict the\n"
            "outlier removal to that region. Move/resize it, then Evaluate.\n"
            "Apply removes the rectangle once the mask is applied."
        )
        # ── Parametrization tab ───────────────────────────────────────────────
        self.comboBox_param_xmap_name.setToolTip(
            "Select a geometry map (q, phi, x, y, chi…) to constrain"
        )
        self.doubleSpinBox_param_vbeg.setToolTip(
            "Minimum value of the selected map to keep unmasked.\n"
            "For phi/chi/alpha in degrees the range may cross the ±180° seam,\n"
            "e.g. 170 to 190 (or -190 to -170) keeps a 20° pie around 180°;\n"
            "one of the two bounds must stay within [-180, 180]."
        )
        self.doubleSpinBox_param_vend.setToolTip(
            "Maximum value of the selected map to keep unmasked.\n"
            "For phi/chi/alpha in degrees the range may cross the ±180° seam,\n"
            "e.g. 170 to 190 (or -190 to -170) keeps a 20° pie around 180°;\n"
            "one of the two bounds must stay within [-180, 180]."
        )
        self.comboBox_param_logic.setToolTip(
            "Logical operator combining multiple constraint rows: AND / OR / NOT"
        )
        self.btn_mask_param_add.setToolTip("Add a new constraint row to the table")
        self.btn_mask_param_delete.setToolTip("Remove the selected constraint row")
        self.btn_mask_param_save.setToolTip(
            "Save the constraint rows to a JSON file"
        )
        self.btn_mask_param_load.setToolTip(
            "Load constraint rows from a JSON file (replaces the current rows)"
        )
        self.btn_mask_evaluate.setToolTip(
            "Evaluate the mask for the currently active tab (preview without committing)"
        )
        self.tableView.setToolTip(
            "Geometry constraints — rows are combined with the selected logic operator"
        )

        # ── Display controls ──────────────────────────────────────────────────
        self.plot_index.setToolTip(
            "What to display: the raw frames (rawdata, as read or with the current mask\n"
            "applied), scattering image, mask, dynamic/static partition, or preview"
        )
        self.plot_center.setToolTip("Show or hide the beam center crosshair")
        self.checkBox_showxy.setToolTip(
            "Show (x, y) pixel coordinates next to the cursor while hovering over the image.\n"
            "Shift + double-click on the image to set a new beam center."
        )
        self.plot_log.setToolTip("Use logarithmic color scale")
        self.plot_cmap.setToolTip("Colormap for intensity display")
        self.infobar.setToolTip("Pixel coordinates and intensity value under the cursor")

        # ── Q-phi partition ───────────────────────────────────────────────────
        self.sb_sqnum.setToolTip("Number of q-rings in the static (fine) partition")
        self.sb_dqnum.setToolTip("Number of q-rings in the dynamic (coarse) partition")
        self.checkBox_use_groupindex_for_subpartition.setToolTip(
            "Use the parametrization/draw tab's constraint groups as independent "
            "pixel groups: each group gets its own dynamic/static sub-partition "
            "on BOTH axes (for ellipse mode, each group also gets its own ellipse "
            "fit), combined into the overall dynamic/static partition. Works on "
            "any partition mode (q-phi, x-y, ellipse, general). Sets all four "
            "dynamic/static bin counts to 1/9 when first checked; all remain "
            "editable afterward. "
            "Requires evaluating and applying a parametrization or draw mask first."
        )
        self.sb_spnum.setToolTip("Number of φ sectors in the static partition")
        self.sb_dpnum.setToolTip("Number of φ sectors in the dynamic partition")
        self.doubleSpinBox_phi_offset.setToolTip(
            "Rotate the φ=0 reference direction by this angle (degrees).\n"
            "Useful to avoid pixels along horizontal or vertical lines\n"
            "being split across two different azimuthal sectors."
        )
        self.partition_style.setToolTip(
            "Radial bin spacing: Linear (uniform Δq) or Logarithmic (uniform Δq/q)"
        )
        self.spinBox_symmetry_fold.setToolTip(
            "Assume N-fold symmetry around the beam center (1 = none).\n"
            "At N > 1, azimuthal sectors separated by 360°/N are treated as equivalent."
        )
        self.btn_compute_qpartition.setToolTip(
            "Compute the partition map for the currently active tab"
        )

        # ── X-Y mesh partition ────────────────────────────────────────────────
        self.sb_sxnum.setToolTip("Number of x bins in the static partition")
        self.sb_dxnum.setToolTip("Number of x bins in the dynamic partition")
        self.sb_synum.setToolTip("Number of y bins in the static partition")
        self.sb_dynum.setToolTip("Number of y bins in the dynamic partition")

        # ── Ellipse (eq-ephi) partition ───────────────────────────────────────
        self.sb_sxnum_2.setToolTip(
            "Static equivalent-q rings (ellipse-corrected radial bins)"
        )
        self.sb_dxnum_2.setToolTip("Dynamic equivalent-q rings")
        self.sb_synum_2.setToolTip(
            "Static equivalent-φ sectors (ellipse-corrected azimuthal bins)"
        )
        self.sb_dynum_2.setToolTip("Dynamic equivalent-φ sectors")

        # ── General two-axis partition ────────────────────────────────────────
        self.comboBox_partition_mapname0.setToolTip(
            "Primary map axis for the custom partition (q, phi, x, y…)"
        )
        self.comboBox_partition_mapname1.setToolTip(
            "Secondary map axis for the custom partition"
        )
        self.sb_partition_sn0.setToolTip("Static bins for the primary axis")
        self.sb_partition_dn0.setToolTip("Dynamic bins for the primary axis")
        self.sb_partition_sn1.setToolTip("Static bins for the secondary axis")
        self.sb_partition_dn1.setToolTip("Dynamic bins for the secondary axis")
        self.comboBox_partition_style0.setToolTip(
            "Bin spacing for the primary axis: Linear or Logarithmic"
        )
        self.comboBox_partition_style1.setToolTip(
            "Bin spacing for the secondary axis: Linear or Logarithmic"
        )

        # ── Output ────────────────────────────────────────────────────────────
        self.comboBox_output_type.setToolTip(
            "Export format:\n"
            "  Nexus-XPCS — HDF5 with mask and partition maps\n"
            "  Mask-Only  — TIFF mask file only"
        )
        self.pushButton.setToolTip(
            "Save the current mask and partition to disk"
        )

    # ── actions: what they have in common (see control/action.py) ─────────────

    def _require_ready(self) -> None:
        if not self.is_ready():
            raise ActionError("no data is loaded: load a file first")

    def _run_action(self, action, *args, **kwargs):
        """Call an action for a button or the mouse: what it cannot do goes
        to the status line. Returns what the action returned, or None."""
        try:
            return action(*args, **kwargs)
        except ActionError as exc:
            logger.warning("%s", exc)
            self.statusbar.showMessage(str(exc), 8000)
            return None

    @contextmanager
    def _acting(self, what: str):
        """Around the part of an action that changes the session: when it
        ends without an error, the change is recorded. An action called by
        another one is part of that one, and is not recorded by itself."""
        self._action_depth += 1
        try:
            yield
        finally:
            self._action_depth -= 1
        if self._action_depth == 0:
            self._note_change(what)

    def _note_change(self, what: str) -> None:
        if self._action_depth:
            return      # a part of the action under way, which records itself
        self._revision += 1
        self._changes.append((self._revision, self._actor, what))

    def _center_xy(self) -> dict:
        """The beam center as the window shows it: x is the column, y the row."""
        x, y = self.sm.get_center(mode="xy")[:2]
        return {"x": float(x), "y": float(y)}

    def goto_max(self) -> dict:
        """Action: move the beam center to the brightest spot of the masked,
        smoothed image. Returns the new center and the one before."""
        self._require_ready()
        before = self._center_xy()
        with self._acting("moved the beam center to the brightest spot"):
            self.sm.goto_max()
            # the q-map of the new center too, not only its marker
            self.update_parameters()
        return {"center": self._center_xy(), "previous_center": before}

    def set_center(self, x: float, y: float) -> dict:
        """Action: put the beam center at column ``x``, row ``y`` (what
        Shift + double click does). Returns the new center and the one before."""
        self._require_ready()
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            raise ActionError(f"x and y must be numbers; got {x!r}, {y!r}") from None
        before = self._center_xy()
        with self._acting("set the beam center"):
            self.update_parameters(new_center_vh=(y, x))
        return {"center": self._center_xy(), "previous_center": before}

    def set_metadata(self, values: dict) -> dict:
        """Action: set geometry values (energy, detector_distance, pixel_size,
        ...) by the names the metadata tree shows, and recompute the q-map.
        Returns the values that were changed, with what they were before."""
        self._require_ready()
        if not isinstance(values, dict) or not values:
            raise ActionError("values must name at least one metadata key")
        metadata = self.sm.dset.metadata
        new_values, changed = {}, {}
        for key, value in values.items():
            if not self.sm.dset.takes_metadata(key):
                known = ", ".join(k for k in metadata if self.sm.dset.takes_metadata(k))
                raise ActionError(f"{key!r} is not a metadata value that can be set; they are: {known}")
            try:
                new_values[key] = float(value)
            except (TypeError, ValueError):
                raise ActionError(f"{key} must be a number; got {value!r}") from None
            changed[key] = {"value": new_values[key], "previous": metadata[key]}
        with self._acting("changed the metadata"):
            self.sm.dset.update_metadata(new_values)
            self.update_parameters()
        return {"changed": changed, "center": self._center_xy()}

    def update_partition_mapname(self):
        idx0 = self.comboBox_partition_mapname0.currentIndex()
        idx1 = self.comboBox_partition_mapname1.currentIndex()
        if idx0 == idx1:
            total_size = self.comboBox_partition_mapname1.count()
            new_idx = (idx0 + 1) % total_size
            self.comboBox_partition_mapname1.setCurrentIndex(new_idx)

    def mouse_clicked(self, event):
        if not event.double():
            return

        if not self.mp1.scene.itemsBoundingRect().contains(event.pos()):
            return

        mouse_point = self.mp1.getView().mapSceneToView(event.pos())
        col = int(mouse_point.x())
        row = int(mouse_point.y())

        # Shift + double-click → set beam center to the clicked pixel
        if event.modifiers() & QtCore.Qt.ShiftModifier:
            if self.is_ready():
                self._run_action(self.set_center, col, row)
            return

        if self.MaskWidget.currentIndex() == _MaskTab.MANUAL:
            # manual mode; select the dead pixel with mouse click
            if not self.mask_list_include.isChecked():
                self.mask_list_add_pts([np.array([col, row])])
            else:
                kwargs = {
                    "radius": self.mask_list_radius.value(),
                    "variation": self.mask_list_variation.value(),
                    "cen": (row, col),
                }
                pos = self.sm.get_pts_with_similar_intensity(**kwargs)
                self.mask_list_add_pts(pos)

    def mask_action(self, action: str) -> dict:
        """Action: ``"undo"`` or ``"redo"`` one step of the mask, or ``"reset"``
        it to the blemish (which forgets the steps: it cannot be undone).
        Returns the mask as it is then."""
        self._require_ready()
        if action not in ("undo", "redo", "reset"):
            raise ActionError(f'action must be "undo", "redo" or "reset"; got {action!r}')
        before = self.sm.mask_kernel.mask_ptr
        with self._acting(f"mask {action}"):  # "mask undo", "mask redo", "mask reset"
            self.sm.mask_action(action)
            self.plot()
            self.plot_index.setCurrentIndex(_plot_index("scattering * mask"))
        result = self.describe_mask()
        result["changed"] = action == "reset" or self.sm.mask_kernel.mask_ptr != before
        return result

    def describe_mask(self) -> dict:
        """The mask as it is, in plain values: how much of the image it
        keeps, the steps it is made of, and whether there is a step to undo
        or to redo."""
        kernel = self.sm.mask_kernel
        mask = self.sm.mask
        return {
            "valid_pixels": int(np.count_nonzero(mask)),
            "total_pixels": int(mask.size),
            "valid_fraction": round(float(np.count_nonzero(mask) / mask.size), 5),
            "steps": kernel.describe_steps(),
            "can_undo": kernel.mask_ptr > kernel.mask_ptr_min,
            "can_redo": kernel.mask_ptr < len(kernel.mask_record) - 1,
        }

    def mask_apply_current_tab(self):
        """Apply the mask(s) for the currently active MaskWidget tab."""
        if not self.is_ready():
            return
        self._maybe_prompt_metadata_update()
        self._apply_current_tab_targets()

    def _apply_current_tab_targets(self):
        """Apply the mask(s) for the currently active MaskWidget tab.

        Shared by mask_apply_current_tab (after the metadata-staleness prompt)
        and _maybe_prompt_unapplied_mask's "Apply & Continue" (which
        deliberately skips that prompt — the user is mid-decision on the
        partition dialog and already saw it during Evaluate/Apply).
        """
        targets = _TAB_MASK_TARGETS.get(self.MaskWidget.currentIndex())
        if targets is None:
            return
        for target in targets:
            self.mask_apply(target)
        self._set_apply_state(False)

    def mask_evaluate_current_tab(self):
        """Evaluate (preview) the mask(s) for the currently active MaskWidget tab."""
        if not self.is_ready():
            return
        self._maybe_prompt_metadata_update()
        targets = _TAB_MASK_EVALUATE_TARGETS.get(self.MaskWidget.currentIndex())
        if targets is None:
            return
        for target in targets:
            if self._run_action(self.mask_evaluate, target) is None:
                return
        self._set_apply_state(True)

    def find_center(self, start: str = "current") -> dict:
        """Action: search for the beam center by the symmetry of the pattern
        and make it the center. The search starts from the center as it is
        (``start="current"``) or from the brightest spot of the image
        (``"brightest"``: when the center of the metadata is far off). Returns
        the center that was found and the one before."""
        self._require_ready()
        if start not in ("current", "brightest"):
            raise ActionError(f'start must be "current" or "brightest"; got {start!r}')
        before = self._center_xy()
        metadata = self.sm.dset.metadata
        kept = (metadata["beam_center_y"], metadata["beam_center_x"])
        self.btn_find_center.setText("Finding Center ...")
        self.btn_find_center.setDisabled(True)
        self.centralwidget.repaint()
        try:
            if start == "brightest":
                self.sm.goto_max()
            center_vh = self.sm.find_center(beamstop_diameter=0)
        except Exception as exc:
            traceback.print_exc()
            self.sm.dset.set_center_vh(kept)     # the brightest spot is not kept either
            raise ActionError(f"failed to find the center: {exc}") from exc
        finally:
            self.btn_find_center.setText("Find Center")
            self.btn_find_center.setEnabled(True)
        with self._acting("searched for the beam center"):
            self.update_parameters(new_center_vh=center_vh)
        after = self._center_xy()
        logger.info(f"found center: {before} --> {after}")
        return {"center": after, "previous_center": before}

    _OUTLIER_INFO = {
        ("CircularRings", "median_absolute_deviation"): (
            "Divides the image into concentric q-rings. "
            "Within each ring, flags pixels whose intensity deviates from the "
            "median by more than cutoff × MAD."
        ),
        ("CircularRings", "percentile"): (
            "Divides the image into concentric q-rings. "
            "Within each ring, clips extremes to the 5–95th percentile range, "
            "then flags pixels more than cutoff × std from the clipped mean."
        ),
        ("AdjacentPixels", "median_absolute_deviation"): (
            "Divides the image, or the drawn rectangle ROI, into fixed-size "
            "square boxes (brightest first). "
            "Within each box, flags pixels whose intensity deviates from the "
            "median by more than cutoff × MAD."
        ),
        ("AdjacentPixels", "percentile"): (
            "Divides the image, or the drawn rectangle ROI, into fixed-size "
            "square boxes (brightest first). "
            "Within each box, clips extremes to the 5–95th percentile range, "
            "then flags pixels more than cutoff × std from the clipped mean."
        ),
        ("CircularRings", "poisson"): (
            "Divides the image into concentric q-rings. Within each ring, flags "
            "pixels whose photon count is less likely than a cutoff-σ tail under "
            "Poisson noise plus the spread the ring itself shows. Finds dead pixels."
        ),
        ("AdjacentPixels", "poisson"): (
            "Divides the image, or the drawn rectangle ROI, into fixed-size "
            "square boxes. Within each box, flags pixels whose photon count is "
            "less likely than a cutoff-σ tail under Poisson noise plus the spread "
            "the box itself shows. Finds dead pixels."
        ),
        ("CircularRings", "temporal_dispersion"): (
            "Reads the frames again, in consecutive time blocks. Flags pixels whose "
            "counts vary over the blocks unlike the other pixels of their q-ring: "
            "flickering, bursting or stuck. Dim pixels are not tested."
        ),
        ("AdjacentPixels", "temporal_dispersion"): (
            "Reads the frames again, in consecutive time blocks. Flags pixels whose "
            "counts vary over the blocks unlike the other pixels of their box: "
            "flickering, bursting or stuck. Dim pixels are not tested."
        ),
    }

    # Outlier-tab method name -> SimpleMaskModel method.
    _OUTLIER_METHODS = {
        "percentile": "percentile",
        "median_absolute_deviation": "mad",
        "poisson": "poisson",
        "temporal_dispersion": "temporal",
    }
    # Default cutoff of the methods whose cutoff is a significance: at the 3
    # of the spread-based methods they would flag thousands of good pixels.
    _OUTLIER_SIGNIFICANCE_CUTOFF = 5.0

    def _on_outlier_method_changed(self, method):
        if method in ("poisson", "temporal_dispersion"):
            self.outlier_cutoff.setValue(self._OUTLIER_SIGNIFICANCE_CUTOFF)
        self._sync_outlier_num_blocks()

    def _sync_outlier_num_blocks(self):
        # the time blocks are those of the temporal method only
        temporal = self.comboBox_outlier_method.currentText() == "temporal_dispersion"
        self.outlier_num_blocks.setEnabled(temporal)

    def _on_outlier_target_changed(self):
        target = self.comboBox_outlier_target.currentText()
        if target == "CircularRings":
            self.label_outlier_target_info.setText("Rings")
            self.outlier_num_roi.setValue(180)
            # The region rectangle only applies to AdjacentPixels; drop a stale one.
            self._remove_outlier_roi()
        elif target == "AdjacentPixels":
            self.label_outlier_target_info.setText("Box size (px)")
            self.outlier_num_roi.setValue(32)
        self._sync_outlier_roi_button()

    # ── Outlier tab: region rectangle ──────────────────────────────────────
    # One rectangle ROI (OUTLIER_ROI_KEY) that restricts AdjacentPixels outlier
    # removal to its interior. It is not a draw ROI: extract_roi_geometry()
    # ignores it, and ImageViewROI.clear() keeps it across preview redraws.
    # It is a one-shot selection — Apply consumes it.
    def _outlier_roi(self):
        return self.mp1.roi.get(OUTLIER_ROI_KEY)

    def toggle_outlier_roi(self):
        """Draw the Outlier tab's rectangle, or remove it if one is on the canvas."""
        if self._outlier_roi() is not None:
            self._remove_outlier_roi()
            return
        if not self.is_ready():
            self.statusbar.showMessage("Load a scattering image first.", 3000)
            return
        h, w = self.sm.shape
        # Start as a third of the current view, centered in it, so the
        # rectangle is in sight even when zoomed in; clamped to the image.
        (x0, x1), (y0, y1) = self.mp1.getView().viewRange()
        size_x = float(np.clip((x1 - x0) / 3, 8, w))
        size_y = float(np.clip((y1 - y0) / 3, 8, h))
        cx = float(np.clip((x0 + x1) / 2, size_x / 2, w - size_x / 2))
        cy = float(np.clip((y0 + y1) / 2, size_y / 2, h - size_y / 2))
        pen = pg.mkPen(color="m", width=2, style=QtCore.Qt.DashLine)
        roi = pg.RectROI(
            (cx - size_x / 2, cy - size_y / 2),
            (size_x, size_y),
            pen=pen, hoverPen=pen, handlePen=pen, removable=True, movable=True,
        )
        for hdl in ([0, 0], [0, 0.5], [0, 1], [0.5, 0],
                    [0.5, 1], [1, 0], [1, 0.5], [1, 1]):
            roi.addScaleHandle(hdl, [1 - hdl[0], 1 - hdl[1]])
        self.mp1.add_item(roi, label=OUTLIER_ROI_KEY)
        roi.sigRemoveRequested.connect(lambda: self.mp1.remove_item(OUTLIER_ROI_KEY))
        self._sync_outlier_roi_button()
        self.statusbar.showMessage(
            "Move/resize the rectangle, then Evaluate. Apply removes it.", 5000
        )

    def _remove_outlier_roi(self):
        # No-op when absent; otherwise fires sigRoiRemoved -> button resync.
        self.mp1.remove_item(OUTLIER_ROI_KEY)

    def _on_canvas_roi_removed(self, key):
        if key == OUTLIER_ROI_KEY:
            self._sync_outlier_roi_button()

    def _sync_outlier_roi_button(self):
        adjacent = self.comboBox_outlier_target.currentText() == "AdjacentPixels"
        self.btn_outlier_roi.setEnabled(adjacent)
        self.btn_outlier_roi.setText(
            "Remove ROI" if self._outlier_roi() is not None else "Draw ROI"
        )

    def _outlier_roi_region(self):
        """Boolean image-shaped array that is True inside the Outlier tab's
        rectangle, or None when none is drawn (process the whole image)."""
        roi = self._outlier_roi()
        if roi is None or self.sm.shape is None:
            return None
        return roi_region(roi, self.mp1.imageItem, self.sm.shape)

    def _update_outlier_info(self):
        target = self.comboBox_outlier_target.currentText()
        method = self.comboBox_outlier_method.currentText()
        text = self._OUTLIER_INFO.get((target, method), "")
        self.statusbar.showMessage(text)

    # The tab of each mask target, and the names of the outlier methods as
    # the Outlier tab lists them.
    _MASK_TARGET_TABS: ClassVar[dict] = {
        "mask_file": _MaskTab.FILES,
        "mask_draw": _MaskTab.DRAW,
        "mask_threshold": _MaskTab.BINARY,
        "mask_list": _MaskTab.MANUAL,
        "mask_outlier": _MaskTab.OUTLIER,
        "mask_parameter": _MaskTab.PARAMETER,
    }

    def _check_mask_target(self, target) -> None:
        if target not in self._MASK_TARGET_TABS:
            names = ", ".join(self._MASK_TARGET_TABS)
            raise ActionError(f"target must be one of: {names}; got {target!r}")

    def _write_mask_settings(self, target: str, settings: dict) -> None:
        """Put the given settings of a mask target into the widgets of its
        tab; what is not given stays as it is."""
        known = {
            "mask_file": ("fname", "key", "load_metadata"),
            "mask_draw": (),
            "mask_threshold": ("low", "high", "low_enable", "high_enable"),
            "mask_list": ("pixels", "replace"),
            "mask_outlier": ("groups", "method", "cutoff", "num", "num_blocks"),
            "mask_parameter": ("constraints",),
        }[target]
        unknown = sorted(set(settings) - set(known))
        if unknown:
            raise ActionError(
                f"{target} has no setting {', '.join(unknown)}; it has: {', '.join(known) or 'none'}"
            )
        given = {key: value for key, value in settings.items() if value is not None}

        if target == "mask_threshold":
            if "low" in given:
                set_spin_value(self.binary_threshold_low, given["low"], "low")
            if "high" in given:
                set_spin_value(self.binary_threshold_high, given["high"], "high")
            if "low_enable" in given:
                self.checkBox_threshold_low_enable.setChecked(bool(given["low_enable"]))
            if "high_enable" in given:
                self.checkBox_threshold_high_enable.setChecked(bool(given["high_enable"]))

        elif target == "mask_file":
            if "fname" in given:
                fname = str(given["fname"])
                if not os.path.isfile(fname):
                    raise ActionError(f"not a file: {fname}")
                self._set_maskfile(fname)
            if "key" in given and self.comboBox_hdffile_path.isEnabled():
                set_combo_text(self.comboBox_hdffile_path, str(given["key"]), "key")
            if "load_metadata" in given:
                box = self.checkBox_maskfile_metadata
                if given["load_metadata"] and not box.isEnabled():
                    raise ActionError(
                        "the mask file has no geometry that this image takes: "
                        "load_metadata cannot be set"
                    )
                if box.isEnabled():
                    box.setChecked(bool(given["load_metadata"]))

        elif target == "mask_list":
            if "pixels" in given:
                try:
                    pts = np.asarray(given["pixels"], dtype=np.int64).reshape(-1, 2)
                except (TypeError, ValueError):
                    raise ActionError("pixels must be a list of (x, y) pairs") from None
                if given.get("replace", True):
                    self.mask_list_clear()
                self.mask_list_add_pts(pts)

        elif target == "mask_outlier":
            if "groups" in given:
                # resets the number of rings / the box size to the default of the choice
                set_combo_text(self.comboBox_outlier_target, str(given["groups"]), "groups")
            if "method" in given:
                set_combo_text(self.comboBox_outlier_method, str(given["method"]), "method")
            if "cutoff" in given:
                set_spin_value(self.outlier_cutoff, given["cutoff"], "cutoff")
            if "num" in given:
                set_spin_value(self.outlier_num_roi, given["num"], "num")
            if "num_blocks" in given:
                set_spin_value(self.outlier_num_blocks, given["num_blocks"], "num_blocks")

        elif target == "mask_parameter":
            if "constraints" in given:
                rows = []
                for row in given["constraints"]:
                    try:
                        name, logic, begin, end = row
                        begin, end = float(begin), float(end)
                    except (TypeError, ValueError):
                        raise ActionError(
                            "each constraint is (map_name, logic, begin, end)"
                        ) from None
                    if name not in self.sm.qmap:
                        raise ActionError(
                            f"no map {name!r}; the maps are: {', '.join(self.sm.qmap)}"
                        )
                    if logic not in ("AND", "OR"):
                        raise ActionError(f'logic must be "AND" or "OR"; got {logic!r}')
                    if begin > end:
                        begin, end = end, begin
                    rows.append([name, logic, self.sm.qmap_unit[name], begin, end])
                self.model.clear()
                for row in rows:
                    self.model.addRow(row)

    def _read_mask_settings(self, target: str) -> dict:
        """The settings of a mask target as the widgets of its tab show them,
        in plain values."""
        if target == "mask_file":
            box = self.checkBox_maskfile_metadata
            return {
                "fname": self.maskfile_fname.text(),
                "key": self.comboBox_hdffile_path.currentText(),
                "load_metadata": box.isEnabled() and box.isChecked(),
            }
        if target == "mask_threshold":
            return {
                "low": self.binary_threshold_low.value(),
                "high": self.binary_threshold_high.value(),
                "low_enable": self.checkBox_threshold_low_enable.isChecked(),
                "high_enable": self.checkBox_threshold_high_enable.isChecked(),
            }
        if target == "mask_list":
            return {"num_pixels": self.mask_list_xylist.count()}
        if target == "mask_outlier":
            return {
                "groups": self.comboBox_outlier_target.currentText(),
                "method": self.comboBox_outlier_method.currentText(),
                "cutoff": self.outlier_cutoff.value(),
                "num": self.outlier_num_roi.value(),
                "num_blocks": self.outlier_num_blocks.value(),
                "inside_roi": self._outlier_roi() is not None,
            }
        if target == "mask_parameter":
            return {"constraints": [list(row) for row in self.model._data]}
        if target == "mask_draw":
            return {"shapes": self.describe_shapes()}
        return {}

    def mask_evaluate(self, target=None, **settings) -> dict:
        """Action: evaluate the mask of ``target`` (``mask_file``,
        ``mask_draw``, ``mask_threshold``, ``mask_list``, ``mask_outlier``,
        ``mask_parameter``) and show it as the preview; nothing is masked
        until it is applied. ``settings`` are those of the tab of the target
        (see ``_write_mask_settings``); one that is not given keeps what its
        widget shows. Returns the settings that were used and how many pixels
        the mask would take.

        This is the evaluation alone: the Evaluate button is
        ``mask_evaluate_current_tab``, and ``evaluate_mask`` does for a given
        target what the button does."""
        self._require_ready()
        self._check_mask_target(target)
        with self._acting(f"evaluated {target}"):
            self._write_mask_settings(target, settings)
            used = self._read_mask_settings(target)
            msg, note = self._mask_evaluate(target, used)
        result = {"target": target, "message": msg, "settings": used}
        if note:
            result["note"] = note
        result.update(self._describe_candidate(target))
        return result

    def _describe_candidate(self, target: str) -> dict:
        """What applying the evaluated mask of ``target`` would do to the
        mask as it is now."""
        kernel = self.sm.mask_kernel
        candidate = kernel.get_one_mask(target)
        after = kernel.mask_if_applied(target)
        valid_now = int(np.count_nonzero(self.sm.mask))
        valid_after = int(np.count_nonzero(after))
        total = int(after.size)
        return {
            "masked_by_this_alone": int(candidate.size - np.count_nonzero(candidate)),
            "valid_pixels_now": valid_now,
            "valid_pixels_if_applied": valid_after,
            "pixels_removed_if_applied": valid_now - valid_after,
            "valid_fraction_if_applied": round(valid_after / total, 5),
        }

    def _mask_evaluate(self, target: str, used: dict):
        """Evaluate ``target`` with the settings ``used`` (those of
        ``_read_mask_settings``). Returns the message of the model and a note
        of what could not be done, if any."""
        unavailable = None   # why the evaluation could not run, if it could not
        blocks_used = ""     # how the temporal method cut the frames

        if target == "mask_file":
            kwargs = {"fname": used["fname"], "key": used["key"]}
        elif target == "mask_list":
            num_row = self.mask_list_xylist.count()
            val = [str(self.mask_list_xylist.item(i).text()) for i in range(num_row)]
            val = " ".join(val)
            xy = text_to_array(val)
            xy = xy[0 : xy.size // 2 * 2].reshape(-1, 2).T
            xy = np.roll(xy, shift=1, axis=0)
            kwargs = {"zero_loc": xy}
        elif target == "mask_draw":
            # ROIs are never auto-removed by evaluate/apply — only explicit
            # user actions (the ROI's own remove handle, right-click > Remove
            # on the draw table, or a replot) take them off the canvas. Rows
            # removed that way stay out of the lookup, so a row whose ROI is
            # gone (e.g. removed after a previous evaluate) doesn't break the
            # 1..N contiguity that group_index_map/num_groups rely on.
            # Exclusive rows are tracked in the table too but never grouped.
            live_inclusive_roi_keys = [
                key for key in self.model_draw.inclusive_roi_keys() if key in self.mp1.roi
            ]
            group_index_lookup = {
                key: idx + 1 for idx, key in enumerate(live_inclusive_roi_keys)
            }
            rois = extract_roi_geometry(
                self.mp1.roi, self.mp1.imageItem, group_index_lookup=group_index_lookup
            )
            self.sm.set_draw_rois(rois)
            keep = self.sm.evaluate_draw_mask()
            group_index_map = self.sm.evaluate_draw_group_index_map()
            kwargs = {
                "arr": np.logical_not(keep),
                "group_index_map": group_index_map,
                "info": self.sm.describe_draw_rois(),
            }
        elif target == "mask_threshold":
            kwargs = {
                "low": used["low"],
                "high": used["high"],
                "low_enable": used["low_enable"],
                "high_enable": used["high_enable"],
            }

        elif target == "mask_outlier":
            num = used["num"]
            cutoff = used["cutoff"]
            method = self._OUTLIER_METHODS[used["method"]]
            outlier_target = used["groups"]
            temporal = method == "temporal"
            num_blocks = used["num_blocks"]
            if temporal:
                # the frames are read again: as slow as the load was
                self.statusbar.showMessage("reading the frames in blocks...")
                self.centralwidget.repaint()

            try:
                if outlier_target == "CircularRings":
                    saxs1d, zero_loc = self.sm.compute_saxs1d(
                        num=num, cutoff=cutoff, method=method, num_blocks=num_blocks
                    )
                    x_label = "q (Å⁻¹)"
                else:  # AdjacentPixels
                    region = self._outlier_roi_region()
                    saxs1d, zero_loc = self.sm.compute_adjacent_saxs1d(
                        box_size=num,
                        cutoff=cutoff,
                        method=method,
                        region=region,
                        num_blocks=num_blocks,
                    )
                    x_label = "box index (sorted by mean)"
                    if region is not None:
                        x_label += " — inside ROI"
                        if not region.any():
                            logger.warning("the outlier ROI lies outside the image")
                if temporal:
                    # kept by the model: not read again. Fewer blocks than
                    # asked for when there are fewer frames.
                    _, frames = self.sm.get_block_sums(num_blocks)
                    shortest, longest = int(frames.min()), int(frames.max())
                    length = (
                        f"{shortest}-{longest} frames"
                        if shortest != longest
                        else "1 frame" if longest == 1 else f"{longest} frames"
                    )
                    blocks_used = f"; {len(frames)} time blocks of {length}"
            except ValueError as exc:
                if method not in ("poisson", "temporal"):
                    raise
                # A file without frames to count photons in, or to read in
                # blocks. Evaluate to nothing, so that Apply does not apply
                # what an earlier Evaluate found.
                logger.warning("outlier method %s is not available: %s", method, exc)
                unavailable = f"Not available for this file: {exc}"
                saxs1d = np.zeros((5, 0))
                zero_loc = np.zeros((2, 0), dtype=int)
                x_label = ""

            self.mask_outlier_hdl.clear()
            p = self.mask_outlier_hdl
            theme.legend_above(p.getPlotItem())     # the plot is small: not on the curves
            p.plot(
                saxs1d[0],
                saxs1d[1],
                name="median" if temporal else "average_ref",
                pen=theme.pen(_OUTLIER_CURVE_COLORS["reference"], 2),
            )
            # p.plot(saxs1d[0], saxs1d[4], name='average_raw',
            #        pen=pg.mkPen(color='m', width=2))
            p.plot(
                saxs1d[0], saxs1d[2], name="cutoff",
                pen=theme.pen(_OUTLIER_CURVE_COLORS["cutoff"], 2),
            )
            p.plot(
                saxs1d[0],
                saxs1d[3],
                name="maximum value",
                pen=theme.pen(_OUTLIER_CURVE_COLORS["maximum"], 2),
            )
            p.setLabel("bottom", x_label, **theme.axis_label_style())
            p.setLabel(
                "left",
                "Index of dispersion" if temporal else "Intensity (a.u.)",
                **theme.axis_label_style(),
            )
            p.setLogMode(y=True)
            kwargs = {"zero_loc": zero_loc}

        elif target == "mask_parameter":
            kwargs = {"constraints": self.model._data}

        msg = self.sm.mask_evaluate(target, **kwargs)
        if target == "mask_file":
            center_note = self._preview_maskfile_center()
        else:
            # the preview is no longer that of the mask file
            self._clear_maskfile_center()
            center_note = ""
        self.statusbar.showMessage(
            unavailable or f"{msg}{blocks_used}{center_note}", 10000
        )
        self._show_channel("preview")
        return f"{msg}{blocks_used}{center_note}", unavailable

    def evaluate_mask(self, target: str, **settings) -> dict:
        """Action: what the Evaluate button does, for the tab of ``target``
        and with the given settings: the tab comes to the front, the mask is
        evaluated and shown as the preview, and Apply is offered. See
        ``mask_evaluate`` for the settings and for what is returned."""
        self._require_ready()
        self._check_mask_target(target)
        self.MaskWidget.setCurrentIndex(self._MASK_TARGET_TABS[target])
        result = self.mask_evaluate(target, **settings)
        self._set_apply_state(True)
        return result

    def apply_mask(self) -> dict:
        """Action: what the Apply button does: the mask that was evaluated on
        the tab in front goes into the mask. Returns the mask as it is then
        and the number of pixels that the step took."""
        self._require_ready()
        if not self.btn_mask_apply.isEnabled():
            raise ActionError(
                "no evaluated mask is waiting to be applied: evaluate one first "
                "(a change of tab drops an evaluation)"
            )
        targets = _TAB_MASK_TARGETS.get(self.MaskWidget.currentIndex(), ())
        before = int(np.count_nonzero(self.sm.mask))
        self._apply_current_tab_targets()
        result = self.describe_mask()
        result["applied"] = list(targets)
        result["pixels_removed"] = before - result["valid_pixels"]
        return result


    def update_threshold_preset(self, target="low"):
        preset_value_mapping = {
            "None": None,
            "0": 0,
            "1": 1,
            "-1": -1,
            "uint8": 255,
            "int8": 127,
            "uint16": 65535,
            "int16": 32767,
            "uint32": 4294967295,
            "int32": 2147483647,
            "uint24": 16777215,
            "int24": 8388607,
        }
        if target == "low":
            key = self.checkBox_threshold_low_preset.currentText()
            if key != "None":
                self.binary_threshold_low.setValue(preset_value_mapping[key])
        elif target == "high":
            key = self.checkBox_threshold_high_preset.currentText()
            if key != "None":
                self.binary_threshold_high.setValue(preset_value_mapping[key])

    def mask_apply(self, target) -> dict:
        """Action: put the evaluated mask of ``target`` into the mask. Returns
        the mask as it is then. (The Apply button is ``mask_apply_current_tab``;
        ``apply_mask`` does what the button does.)"""
        self._require_ready()
        self._check_mask_target(target)
        with self._acting(f"applied {target}"):
            self._mark_actor(self.sm.mask_kernel.workers[target].info)
            self.sm.mask_apply(target)
            # perform evaluate again so the saxs1d shows the new results;
            if target == "mask_file":
                self._load_maskfile_metadata()
            elif target == "mask_outlier":
                self.mask_evaluate(target=target)
                # The region rectangle is a one-shot selection, consumed by Apply.
                self._remove_outlier_roi()
            elif target == "mask_list":
                self.mask_list_clear()
            elif target in ("mask_parameter", "mask_draw"):
                # Draw ROIs are never auto-removed from the canvas by
                # evaluate/apply — the user removes them explicitly (the ROI's
                # own remove handle, or right-click > Remove on the draw table).
                self._update_groupindex_checkbox_enabled()

            # the preview is used up: a loaded center is the center of the image now
            self._clear_maskfile_center()
            self.plot()
            self.plot_index.setCurrentIndex(_plot_index("scattering * mask"))
        return self.describe_mask()

    def _mark_actor(self, info: dict) -> None:
        """Mark in ``info``, the record of a step of the mask or of the
        partition, that an agent made it: ``actor`` is ``"agent"`` and
        ``agent_client`` the name of its client. A step of the person at the
        window has neither key."""
        info.pop("actor", None)
        info.pop("agent_client", None)
        if self._actor == "agent":
            info["actor"] = "agent"
            if self._actor_client:
                info["agent_client"] = str(self._actor_client)

    def _on_plot_index_changed(self, idx):
        """Update the displayed 2D slice when the channel selector changes."""
        show_frame_controls = idx in _RAW_PLOT_INDICES
        self.label_frame.setEnabled(show_frame_controls)
        self.horizontalSlider_frame.setEnabled(show_frame_controls)
        self.spinBox_current_frame.setEnabled(show_frame_controls)
        self.spinBox_frame_average.setEnabled(show_frame_controls)
        self.label_average.setEnabled(show_frame_controls)

        if idx in _RAW_PLOT_INDICES:
            self._read_and_show_frame()   # show the current frame immediately
            return   # rawdata display handled by frame browser callbacks

        if not self.is_ready():
            return
        channel = idx - _CHANNEL_OFFSET
        vb = self.mp1.getView()
        saved_range = vb.viewRange() if self.mp1.image is not None else None
        self.mp1.setImage(self.sm.dset.data_display[channel])
        if saved_range is not None:
            vb.setRange(xRange=saved_range[0], yRange=saved_range[1], padding=0)
        if idx in _BINARY_PLOT_INDICES:
            self.mp1.setLevels(0, 1)

    def _show_channel(self, field):
        """Select the DISPLAY_FIELD channel `field` and redraw it even when
        already selected: setCurrentIndex on the current index emits no
        currentIndexChanged, and the channel's data_display slice may have
        been updated in place."""
        idx = _plot_index(field)
        if self.plot_index.currentIndex() == idx:
            self._on_plot_index_changed(idx)
        else:
            self.plot_index.setCurrentIndex(idx)

    def is_ready(self):
        if not self.sm.is_ready():
            self.statusbar.showMessage("No scattering image is loaded.", 500)
            return False
        return True

    def _set_rawdata_enabled(self, enabled: bool) -> None:
        """Enable or gray out the rawdata items in plot_index."""
        model = self.plot_index.model()
        for idx in _RAW_PLOT_INDICES:
            item = model.item(idx)
            if item:
                item.setEnabled(enabled)
        if not enabled and self.plot_index.currentIndex() in _RAW_PLOT_INDICES:
            self.plot_index.setCurrentIndex(_plot_index("scattering"))

    def _set_apply_state(self, ready: bool) -> None:
        """Enable/disable btn_mask_apply; enabled, it is the primary button
        (the accent color) and its tooltip says so."""
        self.btn_mask_apply.setEnabled(ready)
        self.btn_mask_apply.setToolTip(_APPLY_TIP_READY if ready else _APPLY_TIP_DISABLED)
        # the accent is on the step to take: Evaluate, then Apply
        set_primary(self.btn_mask_apply, ready)
        set_primary(self.btn_mask_evaluate, not ready)

    def _set_update_parameters_state(self, stale: bool) -> None:
        """Enable/disable btn_update_parameters; enabled (the metadata was
        edited), it is the primary button (the accent color)."""
        self.btn_update_parameters.setEnabled(stale)
        set_primary(self.btn_update_parameters, stale)

    def _maybe_prompt_metadata_update(self) -> None:
        """If metadata was edited but not applied to the qmap, offer to update it.

        Advisory only — declining proceeds with the mask action against the current
        (possibly stale) qmap.
        """
        if not self.btn_update_parameters.isEnabled():
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Metadata Changed")
        box.setText(
            "Metadata has been edited but not applied to the q/φ geometry.\n"
            "Update metadata before creating this mask?"
        )
        update_btn = box.addButton("Update Metadata", QMessageBox.AcceptRole)
        box.addButton("Continue Without Updating", QMessageBox.RejectRole)
        box.setDefaultButton(update_btn)
        box.exec()
        if box.clickedButton() is update_btn:
            self.update_parameters()

    def _maybe_prompt_unapplied_mask(self) -> bool:
        """If a mask was evaluated but not applied, confirm before computing a partition.

        Returns True if compute_partition should proceed, False to abort.
        """
        if not self.btn_mask_apply.isEnabled():
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Unapplied Mask")
        box.setText(
            "A mask was evaluated but not applied to the working mask.\n"
            "Apply it before computing the partition?"
        )
        apply_btn = box.addButton("Apply && Continue", QMessageBox.AcceptRole)
        continue_btn = box.addButton("Continue Anyway", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(apply_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is apply_btn:
            self._apply_current_tab_targets()
            return True
        return clicked is continue_btn

    def _detect_rawdata(self) -> tuple:
        """Return (has_rawdata, num_frames) for the currently loaded file.

        It has rawdata when it holds more than one frame in a format whose
        frames can be read a few at a time: an HDF stack, a Rigaku 500k, 3M
        or RigakuExtend file, or a Timepix4 file.
        """
        if not self.sm.is_ready():
            return False, 0
        num_frames = self.sm.dset.num_browsable_frames
        if num_frames <= 1:
            return False, 0
        return True, num_frames

    def _update_frame_range(self) -> None:
        """Recompute slider/spinbox range from raw frame count and frame_average."""
        n_avg = max(1, self.spinBox_frame_average.value())
        n_available = max(1, self._raw_total_frames // n_avg)
        current = min(self._pending_frame_idx, n_available - 1)
        self.horizontalSlider_frame.setRange(0, n_available - 1)
        self.spinBox_current_frame.setRange(0, n_available - 1)
        self.horizontalSlider_frame.blockSignals(True)
        self.spinBox_current_frame.blockSignals(True)
        self.horizontalSlider_frame.setValue(current)
        self.spinBox_current_frame.setValue(current)
        self.horizontalSlider_frame.blockSignals(False)
        self.spinBox_current_frame.blockSignals(False)
        self._pending_frame_idx = current

    def _on_frame_average_changed(self, _value: int) -> None:
        """Called when spinBox_frame_average changes; adjusts range and re-reads."""
        if not self.sm.is_ready() or self._raw_total_frames == 0:
            return
        self._update_frame_range()
        self._read_and_show_frame()

    def _on_frame_changed(self, value: int) -> None:
        """Called by slider or spinbox; syncs the other widget and restarts debounce."""
        self._pending_frame_idx = value
        # Sync the other control without triggering a second signal
        sender = self.sender()
        if sender is self.horizontalSlider_frame:
            self.spinBox_current_frame.blockSignals(True)
            self.spinBox_current_frame.setValue(value)
            self.spinBox_current_frame.blockSignals(False)
        else:
            self.horizontalSlider_frame.blockSignals(True)
            self.horizontalSlider_frame.setValue(value)
            self.horizontalSlider_frame.blockSignals(False)
        self._frame_timer.start()   # restart: cancel pending read, schedule new one

    def _read_and_show_frame(self) -> None:
        """Timer callback: read (and average) raw frames and display them."""
        if not self.sm.is_ready():
            return
        idx = self._pending_frame_idx
        n_avg = max(1, self.spinBox_frame_average.value())
        start = idx * n_avg
        end = min(start + n_avg, self._raw_total_frames if self._raw_total_frames > 0 else start + 1)
        fname = self.sm.dset.fname
        try:
            frame = self.sm.dset.get_frames_mean(start, end)
        except Exception as exc:
            logger.error("Failed to read frames %d-%d from %s: %s", start, end, fname, exc)
            return
        if self.plot_index.currentIndex() == _RAWDATA_MASK_IDX:
            # The current mask, as in "scattering * mask": the blemish until
            # a mask is applied on top of it. Masked pixels are left empty.
            frame = frame * self.sm.mask
        if self.plot_log.isChecked():
            positive = frame[frame > 0]
            floor = float(positive.min()) if positive.size else 1.0
            frame = np.log10(np.maximum(frame, floor))
        vb = self.mp1.getView()
        saved_range = vb.viewRange() if self.mp1.image is not None else None
        self.mp1.setImage(frame)
        if saved_range is not None:
            vb.setRange(xRange=saved_range[0], yRange=saved_range[1], padding=0)

    def update_parameters(self, swapxy=False, new_center_vh=None):
        if not self.is_ready():
            return

        with self._acting("updated the metadata"):
            if swapxy:
                self.sm.dset.swapxy()
            if new_center_vh is not None:
                self.sm.dset.set_center_vh(new_center_vh)
            self.sm.update_parameters()
            self.display_metadata()
            if self._maskfile_center is not None:
                # where a file that gives a part of the geometry puts the beam
                # depends on the values of the image
                self._preview_maskfile_center()
            self.plot()

    def _dialog_dir(self) -> str:
        """Start directory for every file dialog: the launch directory."""
        if self.work_dir and os.path.isdir(self.work_dir):
            return self.work_dir
        return os.getcwd()

    def _raw_file_dialog(self) -> QFileDialog:
        """Build the "Select raw file" dialog (not shown yet).

        A QFileDialog instance rather than the static ``getOpenFileName`` so
        a proxy model can hide the ``*_metadata.hdf`` sidecars: Qt name
        filters can only include patterns, never exclude them. The proxy only
        works with Qt's own (non-native) dialog.
        """
        dlg = QFileDialog(self)
        # Qt docs: set DontUseNativeDialog before any other property or the
        # widgets may be (re)built against a native helper.
        dlg.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dlg.setWindowTitle("Select raw file hdf")
        dlg.setDirectory(self._dialog_dir())
        dlg.setNameFilter(_RAW_FILE_FILTER)
        dlg.setFileMode(QFileDialog.FileMode.ExistingFile)
        dlg.setProxyModel(_HideMetadataFilesProxyModel(dlg))
        return dlg

    def select_raw(self):
        dlg = self._raw_file_dialog()
        try:
            if dlg.exec() and dlg.selectedFiles():
                self.fname.setText(dlg.selectedFiles()[0])
        finally:
            dlg.deleteLater()

    def select_maskfile(self):
        if not self.is_ready():
            self.statusbar.showMessage(
                "Load a scattering image first before selecting a mask file.", 3000
            )
            return
        fname = QFileDialog.getOpenFileName(
            self,
            "Select mask file",
            dir=self._dialog_dir(),
            filter="Supported Formats(*.tiff *.tif *.h5 *.hdf *.hdf5)",
        )[0]
        if not fname:
            return
        self._set_maskfile(fname)

    def _set_maskfile(self, fname: str) -> None:
        """Make ``fname`` the mask file of the Blemish/Files tab."""
        # The HDF paths are filled in before the file name is set, and without
        # signals: what follows the name and the path (the Load Metadata box,
        # the preview) then sees the file once, with its path.
        combo = self.comboBox_hdffile_path
        combo.blockSignals(True)
        try:
            combo.clear()
            if fname.endswith((".tif", ".tiff")):
                combo.setEnabled(False)
            else:
                # HDF file: populate comboBox with datasets matching the scattering shape
                try:
                    paths = _find_hdf_datasets_matching_shape(fname, self.sm.shape)
                except Exception as exc:
                    logger.warning("Failed to scan %s: %s", fname, exc)
                    paths = []
                combo.addItems(paths)
                combo.setEnabled(bool(paths))
                if not paths:
                    self.statusbar.showMessage(
                        f"No datasets matching shape {self.sm.shape} found in {fname}",
                        5000,
                    )
                else:
                    for preferred in ("/qmap/mask", "/xpcs/qmap/mask"):
                        if preferred in paths:
                            combo.setCurrentText(preferred)
                            break
        finally:
            combo.blockSignals(False)
        self.maskfile_fname.setText(fname)
        # the same file again sets no new name: look at it once more
        self._update_maskfile_preview()

    def _setup_maskfile_preview(self) -> None:
        """The preview of the selected mask file: an image in a plot, with
        row 0 on top and square pixels, as on the main canvas."""
        plot = self.maskfile_preview.getPlotItem()
        plot.addItem(self._maskfile_preview_img)
        plot.setAspectLocked(True)
        plot.invertY(True)
        self.maskfile_preview.setToolTip(
            "The mask of the selected file (for an HDF file: of the selected\n"
            "HDF path), before anything is evaluated.\n"
            "Red: masked pixels. Grey: kept pixels."
        )
        self._update_maskfile_preview()

    def _update_maskfile_preview(self, *_args) -> None:
        """Show the mask of the selected file and HDF path in the preview,
        or say in its title why there is none to show."""
        fname = self.maskfile_fname.text()
        key = self.comboBox_hdffile_path.currentText()
        try:
            modified = os.path.getmtime(fname) if fname else None
        except OSError:
            modified = None
        shape = None if self.sm.shape is None else tuple(self.sm.shape)
        state = (fname, key, modified, shape)
        if state == self._maskfile_preview_state:
            return          # shown already
        self._maskfile_preview_state = state

        if fname:
            keep, reason = self.sm.read_mask_file(fname, key)
        else:
            keep, reason = None, "no mask file is selected"
        plot = self.maskfile_preview.getPlotItem()
        for axis in ("left", "bottom"):      # pixel axes, of a mask only
            plot.showAxis(axis, keep is not None)
        if keep is None:
            self._maskfile_preview_img.clear()
            plot.setTitle(reason[:1].upper() + reason[1:], size="9pt")
            return

        self._maskfile_preview_img.setImage(
            keep.astype(np.uint8), levels=(0, 1), lut=_MASKFILE_PREVIEW_LUT
        )
        plot.autoRange()
        masked = int(keep.size - np.count_nonzero(keep))
        title = (
            f"{keep.shape[0]} × {keep.shape[1]}: {masked:,} masked "
            f"({100.0 * masked / keep.size:.2f} %)"
        )
        if shape is not None and keep.shape != shape:
            title += f" - not the shape of the image, {shape[0]} × {shape[1]}"
        plot.setTitle(title, size="9pt")

    _MASKFILE_METADATA_TIP = (
        "When the mask is applied, also take the geometry that the file has\n"
        "(beam center, distance, energy, pixel size, swing angles, ...) into\n"
        "the metadata, and recompute the q-map with it.\n"
        "A q-map or result file gives what it has, which can be a part:\n"
        "a q-map of an older pySimpleMask has no swing angles, so those of\n"
        "the image are kept. What the file does not have is left as it is.\n"
        "Evaluate loads nothing, but marks with an × where the beam center\n"
        "of the file would be, if that is on the image or near it."
    )

    def _sync_maskfile_metadata_box(self, *_args) -> None:
        """Enable "Load Metadata" for a mask file that has any of the
        geometry values of the image, be it a part of them. A file that has
        none (a TIFF, an HDF file of something else) greys it out. The
        tooltip tells what the file gives, or why it gives nothing."""
        # another file or another image: the × is not of them
        self._clear_maskfile_center()
        fname = self.maskfile_fname.text()
        saved, reason = None, "no mask file is selected"
        if fname:
            saved, reason = self.sm.find_qmap_metadata(fname)
        self.checkBox_maskfile_metadata.setEnabled(saved is not None)
        if saved is not None:
            note = "The file gives: " + ", ".join(saved["keys"]) + "."
        else:
            note = f"Not available: {reason}."
        self.checkBox_maskfile_metadata.setToolTip(
            f"{self._MASKFILE_METADATA_TIP}\n\n{note}"
        )

    def _near_canvas(self, row, col) -> bool:
        """Whether the point is on the image or within one image size of it.
        A marker further off is not drawn."""
        h, w = self.sm.shape
        return -w < col < 2 * w and -h < row < 2 * h

    def _preview_maskfile_center(self) -> str:
        """On Evaluate of the mask file: mark with an × where the beam center
        will be once the geometry of the file is loaded, if "Load Metadata"
        is on, the file has a beam center, and that is not far from the
        image. Returns a note on it for the status bar."""
        self._clear_maskfile_center()
        box = self.checkBox_maskfile_metadata
        if not (box.isEnabled() and box.isChecked()):
            return ""
        center = self.sm.find_qmap_center(self.maskfile_fname.text(), mode="vh")
        if center is None:
            return ""
        row, col = center
        where = f"x = {col:.2f}, y = {row:.2f}"
        if not self._near_canvas(row, col):
            return f"; the beam center of the file ({where}) is too far off to be marked"
        self._maskfile_center = (row, col)
        self._draw_maskfile_center()
        return f"; × marks the beam center of the file ({where})"

    def _draw_maskfile_center(self) -> None:
        if self._maskfile_center is None:
            return
        row, col = self._maskfile_center
        t = pg.ScatterPlotItem()
        t.addPoints(
            x=[col], y=[row], symbol="x", size=18,
            pen=pg.mkPen("w"), brush=pg.mkBrush("r"),
        )
        self.mp1.add_item(t, label=_MASKFILE_CENTER_KEY)

    def _clear_maskfile_center(self) -> None:
        self._maskfile_center = None
        self.mp1.remove_item(_MASKFILE_CENTER_KEY)

    def _on_maskfile_metadata_toggled(self, checked: bool) -> None:
        # unchecked: Apply will not take the center that the × stands for
        if not checked:
            self._clear_maskfile_center()

    def _load_maskfile_metadata(self) -> None:
        """When the mask of the file is applied: take the geometry of the
        file too, if "Load Metadata" is on (which it can only be for a file
        that has some)."""
        box = self.checkBox_maskfile_metadata
        if not (box.isEnabled() and box.isChecked()):
            return
        fname = self.maskfile_fname.text()
        taken = self.sm.load_qmap_metadata(fname)
        if not taken:
            return
        self.display_metadata()
        self.statusbar.showMessage(
            f"Metadata loaded from {os.path.basename(fname)}: " + ", ".join(taken),
            10000,
        )

    def _update_selected_total_frames(self) -> None:
        """Count the frames of the file in the fname box, and show what the
        selected frame range loads from it."""
        self._selected_total_frames = count_frames(self.fname.text())
        self._on_frame_range_selected()

    def _on_frame_range_selected(self) -> None:
        """Enable the begin / number-of-frames inputs for a custom range; for a
        preset, show in them (disabled) the range it loads."""
        choice = self.comboBox_frame_range.currentText()
        custom = choice == _FRAME_RANGE_CUSTOM
        for widget in (
            self.label_begin_idx,
            self.spinBox_begin_idx,
            self.label_num_frames,
            self.spinBox_num_frames,
        ):
            widget.setEnabled(custom)
        if custom:
            # start from the range last shown; setValue redisplays a cleared box
            self.spinBox_num_frames.setValue(self.spinBox_num_frames.value())
            return

        num_frames = _FRAME_RANGE_NUM_FRAMES[choice]
        self.spinBox_begin_idx.setValue(0)
        if self._selected_total_frames > 0:
            self.spinBox_num_frames.setValue(
                resolve_frame_range(self._selected_total_frames, 0, num_frames)
            )
        elif num_frames == 0:
            self.spinBox_num_frames.setValue(0)   # displayed as "to end"
        else:
            self.spinBox_num_frames.clear()   # a share of an unknown frame count

    def _selected_frame_range(self) -> dict:
        """The begin_idx / num_frames of read_data for the selected frame range."""
        choice = self.comboBox_frame_range.currentText()
        if choice == _FRAME_RANGE_CUSTOM:
            return {
                "begin_idx": self.spinBox_begin_idx.value(),
                "num_frames": self.spinBox_num_frames.value(),
            }
        return {"begin_idx": 0, "num_frames": _FRAME_RANGE_NUM_FRAMES[choice]}

    def _offer_dataset_of(self, folder: str) -> None:
        """Put the dataset of the folder that ``--path`` named in the fname
        box, ready for the Load button. It is not loaded: the beamline and the
        frame range can still be set first.

        The dataset is the first file of the folder that looks like one
        (``find_dataset``); a folder without one leaves the box empty.
        """
        fname = find_dataset(folder)
        if fname is None:
            return
        self.fname.setText(fname)
        logger.info("found dataset %s in %s", os.path.basename(fname), folder)
        self.statusbar.showMessage(
            f"Found {os.path.basename(fname)} in the launch folder. Press Load to read it.",
            8000,
        )

    def _load_launch_file(self) -> None:
        """Load the file that ``--path`` named at launch.

        A file that does not load as a dataset (with the beamline the last
        session left selected) is dropped: the fname box stays empty, as if
        ``--path`` had named its folder, which work_dir already is.
        """
        fname, self._launch_file = self._launch_file, None
        if not os.path.isfile(fname):   # gone since launch; load() would ask for another
            return
        self.fname.setText(fname)
        try:
            self.load_data()
            return
        except ActionError as exc:
            logger.warning("%s; starting in the folder %s", exc, self.work_dir)
            message = f"Not a dataset: {fname}. Browsing starts in its folder."
            if isinstance(exc.__cause__, ImportError):   # it may well be one
                message = str(exc)
        self.fname.clear()
        self.statusbar.showMessage(message, 8000)

    def load(self) -> bool:
        """The Load button: load the file in the fname box (asking for one if
        it holds none). Returns whether a dataset was loaded."""
        if not os.path.isfile(self.fname.text()):
            self.select_raw()
        if not os.path.isfile(self.fname.text()):
            self.statusbar.showMessage("select a valid file")
            return False
        return self._run_action(self.load_data) is not None

    def _write_load_settings(self, settings: dict) -> None:
        """Put the given settings of a load into the widgets of the Input
        section; what is not given stays as it is."""
        given = {key: value for key, value in settings.items() if value is not None}
        if "fname" in given:
            fname = os.path.abspath(os.path.expanduser(str(given["fname"])))
            if not os.path.isfile(fname):
                raise ActionError(f"not a file: {fname}")
            self.fname.setText(fname)
        if "beamline" in given:
            set_combo_text(self.comboBox_beamline, str(given["beamline"]), "beamline")
        if "frame_range" in given:
            set_combo_text(self.comboBox_frame_range, str(given["frame_range"]), "frame_range")
        if "begin_idx" in given or "num_frames" in given:
            # a range of one's own: the Custom choice, which enables the two boxes
            set_combo_text(self.comboBox_frame_range, _FRAME_RANGE_CUSTOM, "frame_range")
            if "begin_idx" in given:
                set_spin_value(self.spinBox_begin_idx, given["begin_idx"], "begin_idx")
            if "num_frames" in given:
                set_spin_value(self.spinBox_num_frames, given["num_frames"], "num_frames")

    def _read_load_settings(self) -> dict:
        """The settings of a load as the Input section shows them."""
        return {
            "fname": self.fname.text(),
            "beamline": self.comboBox_beamline.currentText(),
            "frame_range": self.comboBox_frame_range.currentText(),
            **self._selected_frame_range(),
        }

    def load_data(self, **settings) -> dict:
        """Action: load a dataset, which becomes the image of the window. The
        mask, the shapes and the partition of the dataset before it are gone.

        ``settings`` are those of the Input section: ``fname`` (the file),
        ``beamline`` (``"APS_8IDI"``, ``"APS_9IDD"``, ``"NativeFiles"``),
        ``frame_range`` (``"All frames"``, ``"1/5 of frames"``,
        ``"1/2 of frames"``, ``"Custom"``) and, for a range of one's own,
        ``begin_idx`` and ``num_frames`` (0: to the end). One that is not
        given keeps what its widget shows. Returns what was loaded."""
        self._write_load_settings(settings)
        used = self._read_load_settings()
        fname = used["fname"]
        if not os.path.isfile(fname):
            raise ActionError("no file to load: give the path of a dataset")

        self.btn_load.setText("loading...")
        self.statusbar.showMessage("loading data...", 120000)
        self.centralwidget.repaint()

        kwargs = {
            "begin_idx": used["begin_idx"],
            "num_frames": used["num_frames"],
            "beamline": used["beamline"],
        }
        reason = ""
        try:
            ok = self.sm.read_data(fname, **kwargs)
        except ImportError as exc:
            # a package that is not installed: say so first, the status line
            # may have no room for it behind a long path
            logger.error("Failed to load %s: %s", fname, exc)
            self.btn_load.setText("Load")
            self.statusbar.showMessage(str(exc), 8000)
            raise ActionError(str(exc)) from exc
        except Exception as exc:
            ok = False
            reason = f": {exc}"
            logger.error("Failed to load %s: %s", fname, exc)
        if not ok:
            self.btn_load.setText("Load")
            self.statusbar.showMessage(f"Failed to load: {fname}", 8000)
            raise ActionError(
                f"failed to load {fname} as {used['beamline']}{reason}"
            )
        with self._acting("loaded a file"):
            self._after_load()
        return {"settings": used, **self.describe_dataset()}

    def _after_load(self) -> None:
        """Bring the window in line with the dataset that was just loaded."""
        self._partition_unsaved = False
        # drawn ROIs belong to the previous dataset (fires sigRoiRemoved, which
        # also drops their draw-table rows)
        self.mp1.remove_rois("roi_")
        self._remove_outlier_roi()
        # else:
        #     stype = self.sm.dset.stype

        for key in (
            "comboBox_param_xmap_name",
            "comboBox_partition_mapname0",
            "comboBox_partition_mapname1",
        ):
            widget = getattr(self, key)
            widget.clear()
            widget.addItems(list(self.sm.qmap.keys()))

        self.comboBox_param_xmap_name.currentIndexChanged.connect(
            self.update_xmap_limits
        )
        self.update_xmap_limits()

        while self.plot_index.count() > _QMAP_START_IDX:
            self.plot_index.removeItem(_QMAP_START_IDX)
        for key in self.sm.qmap.keys():
            self.plot_index.addItem(key)

        self.display_metadata()
        # whether the mask file has a geometry for this image depends on it,
        # and which way a mask that is its transpose is turned
        self._sync_maskfile_metadata_box()
        self._update_maskfile_preview()
        self._update_selected_total_frames()   # the file may have grown since it was selected
        has_rawdata, num_frames = self._detect_rawdata()
        self._set_rawdata_enabled(has_rawdata)
        if has_rawdata:
            self._raw_total_frames = num_frames
            # no valueChanged: it would read and show a frame, and load ends
            # on another channel
            self.spinBox_frame_average.blockSignals(True)
            self.spinBox_frame_average.setValue(self.sm.dset.default_frame_average)
            self.spinBox_frame_average.blockSignals(False)
            self._update_frame_range()
        else:
            self._raw_total_frames = 0
        self.plot_index.setCurrentIndex(_plot_index("scattering * mask"))  # default after load
        self.plot(reset_view=True)
        self.statusbar.showMessage("data is loaded", 500)
        self.btn_load.setText("Load")
        self.btn_load.repaint()

    def describe_dataset(self) -> dict:
        """The dataset of the window in plain values: the file, the image, the
        frames it is the mean of, the geometry and the beam center."""
        dset = self.sm.dset
        height, width = self.sm.shape
        described = dset.describe_metadata()
        processing = self.sm.describe_processing()
        return {
            "file": os.path.realpath(dset.fname),
            "beamline": described["beamline"],
            "scattering_geometry": described["scattering_geometry"],
            "image": {"width": int(width), "height": int(height)},
            "frames": processing["frames"],
            "metadata_file": described["metadata_file"],
            "metadata": {
                key: item for key, item in described["values"].items()
                if item["origin"] != "image"
            },
            "metadata_not_updated": self.btn_update_parameters.isEnabled(),
            "center": self._center_xy(),
            "maps": {name: self.sm.qmap_unit.get(name, "") for name in self.sm.qmap},
        }


    def display_metadata(self):
        param_struct = self.sm.dset.get_parametertree_structure()
        self.metadata_parameter = Parameter.create(**param_struct)
        self.metadata_parameter.sigTreeStateChanged.connect(
            self.update_parameter_to_dset
        )
        self.metadata_tree.setParameters(self.metadata_parameter, showTop=False)
        # Metadata and qmap are now in sync — grey out Update Parameters.
        self._set_update_parameters_state(False)

    def update_parameter_to_dset(self, param, changes):
        self.sm.dset.update_metadata_from_changes(changes)
        # Metadata changed → qmap is stale → activate Update Parameters.
        self._set_update_parameters_state(True)
        self._note_change("edited the metadata (not yet updated)")

    def _remove_xy_label(self):
        """Remove the floating (x, y) text item from the view."""
        if self._xy_text_item is not None:
            try:
                self.mp1.getView().removeItem(self._xy_text_item)
            except Exception:
                pass
            self._xy_text_item = None

    def show_location(self, pos):
        if self.sm.shape is None:
            return
        if not self.mp1.scene.itemsBoundingRect().contains(pos):
            self._remove_xy_label()
            return
        vb = self.mp1.getView()
        mouse_point = vb.mapSceneToView(pos)
        idx = self.plot_index.currentIndex()
        col = int(np.floor(mouse_point.x()))
        row = int(np.floor(mouse_point.y()))
        if idx == _RAWDATA_IDX:
            # use scattering channel for coordinates when rawdata active
            channel = DISPLAY_FIELD.index("scattering")
        elif idx == _RAWDATA_MASK_IDX:
            channel = DISPLAY_FIELD.index("scattering * mask")
        else:
            channel = idx - _CHANNEL_OFFSET
        msg = self.sm.dset.get_coordinates(col, row, channel)
        if msg:
            self.infobar.clear()
            self.infobar.setText(msg)

        # Floating (x, y) label next to the cursor
        h, w = self.sm.shape
        show_xy = self.checkBox_showxy.isChecked()
        if show_xy and 0 <= col < w and 0 <= row < h:
            if self._xy_text_item is None:
                self._xy_text_item = pg.TextItem(
                    color=(255, 255, 255),
                    anchor=(0, 0),
                    fill=pg.mkBrush(0, 0, 0, 160),
                )
                self.mp1.getView().addItem(self._xy_text_item)
            self._xy_text_item.setText(f"({col}, {row})")
            # Anchor the label a fixed number of *screen* pixels to the
            # lower-right of the cursor.  Offsetting in scene (screen) space and
            # then mapping into view coordinates keeps the gap constant at every
            # zoom level; an offset in image-pixel units would scale with the
            # zoom and push the label far away from the cursor when zoomed in.
            label_pt = vb.mapSceneToView(
                pos + QtCore.QPointF(_XY_LABEL_OFFSET_PX, _XY_LABEL_OFFSET_PX)
            )
            self._xy_text_item.setPos(label_pt.x(), label_pt.y())
            self.statusbar.showMessage("Shift + double click to set the new beam center")
        else:
            self._remove_xy_label()
            self.statusbar.clearMessage()

    def plot(self, reset_view=False):
        if not self.is_ready():
            return
        cmap = self.plot_cmap.currentText()

        # Refresh scattering channels to match the current log/linear selection.
        mode = "log" if self.plot_log.isChecked() else "linear"
        dset = self.sm.dset
        dset.data_display[DISPLAY_FIELD.index("scattering")] = (
            dset.get_scat_with_mask(None, mode=mode)
        )
        dset.data_display[DISPLAY_FIELD.index("scattering * mask")] = (
            dset.get_scat_with_mask(self.sm.mask, mode=mode)
        )

        # Save view range before clearing so we can restore it when not resetting.
        vb = self.mp1.getView()
        saved_range = None if reset_view else (
            vb.viewRange() if self.mp1.image is not None else None
        )

        idx = self.plot_index.currentIndex()
        if idx in _RAW_PLOT_INDICES:
            # the frames are shown by the frame browser, which leaves the marker
            # alone: it is moved here, to a center that may be a new one
            self._draw_center()
            return
        channel = idx - _CHANNEL_OFFSET
        self.mp1.clear()
        self.mp1.setImage(self.sm.dset.data_display[channel])
        self.mp1.adjust_viewbox()
        self.mp1.set_colormap(cmap)

        if saved_range is not None:
            vb.setRange(xRange=saved_range[0], yRange=saved_range[1], padding=0)
        # mp1.clear() above took the + of the beam center off, and the × of the
        # mask file's center as well
        self._draw_center()
        self._draw_maskfile_center()

    def _draw_center(self, *_args) -> None:
        """Put the + at the beam center of the image, or take it off: what the
        Center box asks for. Called by the box itself too, so that it acts at
        once and not only when the image is drawn again."""
        self.mp1.remove_item(_CENTER_KEY)
        if not self.plot_center.isChecked() or not self.sm.is_ready():
            return
        row, col = self.sm.get_center(mode="vh")[:2]
        # Only draw if the center is within ±1 image dimension of the canvas.
        if not self._near_canvas(row, col):
            return
        t = pg.ScatterPlotItem()
        t.addPoints(
            x=[col], y=[row], symbol="+", size=_CENTER_MARKER_SIZE,
            pen=pg.mkPen(_CENTER_MARKER_EDGE, width=1),
            brush=pg.mkBrush(_CENTER_MARKER_FILL),
        )
        self.mp1.add_item(t, label=_CENTER_KEY)

    def _on_selector_type_changed(self, sl_type):
        self.spinBox_num_edges.setEnabled(sl_type == "Polygon")

    def _show_draw_table_context_menu(self, pos):
        index = self.tableView_draw.indexAt(pos)
        if not index.isValid():
            return
        menu = QMenu(self.tableView_draw)
        remove_action = menu.addAction("Remove")
        action = menu.exec(self.tableView_draw.viewport().mapToGlobal(pos))
        if action == remove_action:
            self._remove_draw_row(index.row())

    def _remove_draw_row(self, row):
        """Remove a tracked draw-group row and its ROI from the canvas, if
        still live there (mirrors the ROI's own remove handle)."""
        if not (0 <= row < self.model_draw.rowCount()):
            return
        roi_key = self.model_draw.roi_keys()[row]
        self.mp1.remove_item(roi_key)  # also fires sigRoiRemoved -> removes the row
        self.model_draw.removeRoiKey(roi_key)  # defensive: row survives even if already gone

    # the shapes of the Draw tab, and the values that place each on the image
    _SHAPE_GEOMETRY: ClassVar[dict] = {
        "Circle": ("x", "y", "radius"),
        "Ellipse": ("x", "y", "width", "height", "angle"),
        "Rectangle": ("x", "y", "width", "height", "angle"),
        "Polygon": ("points",),
    }

    def add_drawing(self, shape=None, mode=None, geometry=None) -> dict:
        """Action: put a shape on the image, for the mask of the Draw tab.

        ``shape`` is ``"Circle"``, ``"Polygon"``, ``"Ellipse"`` or
        ``"Rectangle"`` and ``mode`` ``"exclusive"`` (its inside is masked) or
        ``"inclusive"`` (only the inside of the inclusive shapes is kept);
        without them, what the Draw tab shows. ``geometry`` places it, in
        pixels of the image with x the column and y the row: ``x``, ``y``
        (the center) and ``radius`` for a circle; ``x``, ``y``, ``width``,
        ``height`` and optionally ``angle`` (degrees, turning the x axis
        toward the y axis) for an ellipse or a rectangle; ``points``, a list
        of (x, y), for a polygon. Without it the shape is put at the beam
        center in a default size, to be dragged, as the Add button does.

        Returns the key of the shape and where it is."""
        self._require_ready()
        if shape is not None:
            set_combo_text(self.cb_selector_type, str(shape), "shape")
        if mode is not None:
            set_combo_text(self.cb_selector_mode, str(mode), "mode")
        self.MaskWidget.setCurrentIndex(_MaskTab.DRAW)
        color = ("r", "g", "y", "b", "c", "m", "k", "w")[
            self.cb_selector_color.currentIndex()
        ]
        sl_type = self.cb_selector_type.currentText()
        sl_mode = self.cb_selector_mode.currentText()
        width = self.plot_width.value()
        num_edges = self.spinBox_num_edges.value()
        if geometry is not None:
            geometry = self._check_shape_geometry(sl_type, geometry)

        cen = self.sm.get_center(mode="xy")
        shape = self.sm.shape
        if cen[0] < 0 or cen[1] < 0 or cen[0] > shape[1] or cen[1] > shape[0]:
            if geometry is None:
                logger.warning("beam center is out of range, use image center instead")
            cen = (shape[1] // 2, shape[0] // 2)

        if sl_mode == "inclusive":
            pen = pg.mkPen(color=color, width=width, style=QtCore.Qt.DotLine)
        else:
            pen = pg.mkPen(color=color, width=width)
        handle_pen = pg.mkPen(color=color, width=width)
        kwargs = {"pen": pen, "removable": True, "hoverPen": pen,
                  "handlePen": handle_pen, "movable": True}

        if sl_type == "Ellipse":
            size = (120, 160)
            pos = (cen[0] - size[0] // 2, cen[1] - size[1] // 2)
            if geometry is not None:
                size = (geometry["width"], geometry["height"])
                pos = (geometry["x"] - size[0] / 2, geometry["y"] - size[1] / 2)
            new_roi = pg.EllipseROI(pos, size, **kwargs)
            new_roi.addScaleHandle([0.5, 0], [0.5, 0.5])
            new_roi.addScaleHandle([0.5, 1], [0.5, 0.5])
            new_roi.addScaleHandle([0, 0.5], [0.5, 0.5])
        elif sl_type == "Circle":
            radius = 60
            pos = [cen[0] - radius, cen[1] - radius]
            if geometry is not None:
                radius = geometry["radius"]
                pos = [geometry["x"] - radius, geometry["y"] - radius]
            new_roi = pg.CircleROI(pos=pos, radius=radius, **kwargs)
            new_roi.addScaleHandle([0.5, 0], [0.5, 0.5])
            new_roi.addScaleHandle([0.5, 1], [0.5, 0.5])
        elif sl_type == "Polygon":
            if geometry is not None:
                points = geometry["points"]
            else:
                offset = np.random.randint(0, 360)
                theta = np.linspace(0, np.pi * 2, num_edges + 1) + offset
                x = 60 * np.cos(theta) + cen[0]
                y = 60 * np.sin(theta) + cen[1]
                points = np.vstack([x, y]).T
            new_roi = pg.PolyLineROI(points, closed=True, **kwargs)
        elif sl_type == "Rectangle":
            pos, size = cen, [200, 150]
            if geometry is not None:
                size = [geometry["width"], geometry["height"]]
                pos = (geometry["x"] - size[0] / 2, geometry["y"] - size[1] / 2)
            new_roi = pg.RectROI(pos, size, **kwargs)
            for h in ([0, 0], [0, 0.5], [0, 1], [0.5, 0],
                      [0.5, 1], [1, 0], [1, 0.5], [1, 1]):
                new_roi.addScaleHandle(h, [1 - h[0], 1 - h[1]])
        else:
            raise ActionError(f"unsupported ROI type {sl_type} for button add")
        if geometry is not None and geometry.get("angle"):
            # about its center, not about its corner
            new_roi.setAngle(geometry["angle"], center=(0.5, 0.5))
        new_roi.sl_mode = sl_mode
        with self._acting("added a shape"):
            roi_key = self.mp1.add_item(new_roi)
            new_roi.sigRemoveRequested.connect(lambda: self.mp1.remove_item(roi_key))
            center = new_roi.mapToItem(self.mp1.imageItem, new_roi.boundingRect().center())
            self.model_draw.addRow(roi_key, sl_type, (center.y(), center.x()), sl_mode)
            new_roi.sigRegionChangeFinished.connect(
                lambda: self._on_draw_roi_changed(roi_key, new_roi)
            )
        return next(item for item in self.describe_shapes() if item["key"] == roi_key)

    def _check_shape_geometry(self, sl_type: str, geometry) -> dict:
        """The geometry of a shape to add, with its numbers checked."""
        names = self._SHAPE_GEOMETRY[sl_type]
        if not isinstance(geometry, dict):
            raise ActionError(f"the geometry of a {sl_type} is: {', '.join(names)}")
        unknown = sorted(set(geometry) - set(names))
        if unknown:
            raise ActionError(
                f"a {sl_type} has no {', '.join(unknown)}; its geometry is: {', '.join(names)}"
            )
        checked = {}
        for name in names:
            value = geometry.get(name)
            if name == "angle":
                value = 0.0 if value is None else value
            if value is None:
                raise ActionError(f"a {sl_type} needs {name}; its geometry is: {', '.join(names)}")
            try:
                if name == "points":
                    value = np.asarray(value, dtype=float).reshape(-1, 2)
                    if len(value) < 3:
                        raise ValueError
                else:
                    value = float(value)
                    if name in ("radius", "width", "height") and value <= 0:
                        raise ValueError
            except (TypeError, ValueError):
                want = "at least three (x, y) points" if name == "points" else "a positive number"
                if name in ("x", "y", "angle"):
                    want = "a number"
                raise ActionError(f"{name} must be {want}") from None
            checked[name] = value
        return checked

    def describe_shapes(self) -> list:
        """The shapes of the Draw tab that are on the image, in plain values:
        for each its ``key``, ``shape``, ``mode``, the ``center`` and the
        ``bounds`` of its outline (x the column, y the row)."""
        rows = {row["roi_key"]: row for row in self.model_draw._data}
        shapes = []
        for key, roi in self.mp1.roi.items():
            if not key.startswith("roi_"):
                continue
            outlines = roi_outline_vertices(roi, self.mp1.imageItem)
            if not outlines:
                continue
            verts = np.vstack(outlines)          # (row, col)
            row = rows.get(key, {})
            shapes.append({
                "key": key,
                "shape": row.get("shape", type(roi).__name__),
                "mode": getattr(roi, "sl_mode", "exclusive"),
                # to a hundredth of a pixel: the outline is made of floats
                "center": {
                    "x": round(float(verts[:, 1].min() + verts[:, 1].max()) / 2, 2),
                    "y": round(float(verts[:, 0].min() + verts[:, 0].max()) / 2, 2),
                },
                "bounds": {
                    "x_min": round(float(verts[:, 1].min()), 2),
                    "x_max": round(float(verts[:, 1].max()), 2),
                    "y_min": round(float(verts[:, 0].min()), 2),
                    "y_max": round(float(verts[:, 0].max()), 2),
                },
            })
        return shapes

    def remove_drawing(self, key=None) -> dict:
        """Action: take the shape ``key`` off the image, or all the shapes of
        the Draw tab without a key. A mask already applied keeps them until
        the Draw mask is evaluated and applied again. Returns the keys that
        were removed and the shapes that remain."""
        self._require_ready()
        present = [k for k in self.mp1.roi if k.startswith("roi_")]
        if key is None:
            keys = present
        elif key in present:
            keys = [key]
        else:
            raise ActionError(
                f"no shape {key!r}; the shapes are: {', '.join(present) or 'none'}"
            )
        with self._acting("removed a shape"):
            for k in keys:
                self.mp1.remove_item(k)
        return {"removed": keys, "shapes": self.describe_shapes()}


    def _on_shape_removed(self, key: str) -> None:
        if key.startswith("roi_"):
            self._note_change("removed a shape")

    def _on_draw_roi_changed(self, roi_key, roi):
        """Keep the draw table's displayed center in sync while the ROI is
        dragged/resized on the canvas."""
        center = roi.mapToItem(self.mp1.imageItem, roi.boundingRect().center())
        self.model_draw.updateCenter(roi_key, (center.y(), center.x()))
        self._note_change("moved or resized a shape")

    def update_xmap_limits(self):
        xmap_name = self.comboBox_param_xmap_name.currentText()
        if not xmap_name:
            return
        xmap = self.sm.qmap[xmap_name]
        mask = self.sm.mask
        valid = xmap[mask] if mask is not None and mask.any() else xmap
        vmin, vmax = float(valid.min()), float(valid.max())
        unit = self.sm.qmap_unit[xmap_name]
        self.label_param_info.setText(f"(min, max)=({vmin:.7f}, {vmax:.7f}) {unit}")
        if is_periodic_angle_map(xmap_name, unit):
            # MaskParameter wraps an angular range that crosses the ±180° seam
            # (e.g. [170, 190] or [-190, -170]) as long as one bound stays
            # within [-180, 180]. Clamping the spin boxes to the map's own
            # min/max would make such a pie impossible to type in, so allow a
            # full extra turn on either side instead.
            lo, hi = -360.0, 360.0
        else:
            lo, hi = vmin, vmax
        for spinbox in (self.doubleSpinBox_param_vbeg, self.doubleSpinBox_param_vend):
            spinbox.setMinimum(lo)
            spinbox.setMaximum(hi)
        self.doubleSpinBox_param_vbeg.setValue(vmin)
        self.doubleSpinBox_param_vend.setValue(vmax)

    def add_param_constraint(self):
        xmap_name = self.comboBox_param_xmap_name.currentText()
        if not xmap_name:
            return
        vbeg = self.doubleSpinBox_param_vbeg.value()
        vend = self.doubleSpinBox_param_vend.value()
        if vbeg > vend:
            vbeg, vend = vend, vbeg
            self.doubleSpinBox_param_vbeg.setValue(vbeg)
            self.doubleSpinBox_param_vend.setValue(vend)
        logic = self.comboBox_param_logic.currentText()
        unit = self.sm.qmap_unit[xmap_name]
        self.model.addRow([xmap_name, logic, unit, vbeg, vend])

    def delete_param_constraint(self):
        idx = self.tableView.currentIndex().row()
        self.model.removeRow(idx)

    def save_param_constraints(self):
        save_fname = QFileDialog.getSaveFileName(
            self,
            caption="Save constraints as",
            dir=self._dialog_dir(),
            filter="JSON (*.json)",
        )[0]
        if not save_fname:
            return
        if not save_fname.endswith(".json"):
            save_fname += ".json"
        try:
            with open(save_fname, "w") as f:
                json.dump(self.model._data, f, indent=4)
        except Exception:
            error_message = traceback.format_exc()
            traceback.print_exc()
            error_dialog = QMessageBox(self)
            error_dialog.setIcon(QMessageBox.Critical)
            error_dialog.setText("Failed to save constraints to file")
            error_dialog.setDetailedText(error_message)
            error_dialog.setWindowTitle("Error")
            error_dialog.exec()
        else:
            self.statusbar.showMessage(f"Saved constraints to {save_fname}", 5000)

    def load_param_constraints(self):
        fname = QFileDialog.getOpenFileName(
            self,
            caption="Load constraints",
            dir=self._dialog_dir(),
            filter="JSON (*.json)",
        )[0]
        if not fname:
            return
        try:
            with open(fname) as f:
                rows = json.load(f)
        except Exception:
            error_message = traceback.format_exc()
            traceback.print_exc()
            error_dialog = QMessageBox(self)
            error_dialog.setIcon(QMessageBox.Critical)
            error_dialog.setText("Failed to load constraints from file")
            error_dialog.setDetailedText(error_message)
            error_dialog.setWindowTitle("Error")
            error_dialog.exec()
            return
        self.model.clear()
        for row in rows:
            self.model.addRow(row)
        self.statusbar.showMessage(f"Loaded constraints from {fname}", 5000)

    def _update_groupindex_checkbox_enabled(self):
        """use_groupindex_for_subpartition works on any partition mode/tab — it
        just needs constraint groups to sub-partition both axes by."""
        num_groups = self.sm.get_active_group_count()
        self.checkBox_use_groupindex_for_subpartition.setEnabled(num_groups > 0)
        suffix = "s" if num_groups != 1 else ""
        self.checkBox_use_groupindex_for_subpartition.setText(
            f"{_GROUPINDEX_CHECKBOX_LABEL} ({num_groups} group{suffix})"
        )

    def _on_use_groupindex_for_subpartition_toggled(self, checked):
        if not checked:
            return
        num_groups = self.sm.get_active_group_count()
        if not num_groups:
            self.statusbar.showMessage(
                "No parametrization or draw constraint groups found — evaluate "
                "and apply constraints on the parametrization tab, or inclusive "
                "groups on the draw tab, first.",
                5000,
            )
            self.checkBox_use_groupindex_for_subpartition.setChecked(False)
            return
        # Both axes become per-group sub-partitions, so both pairs of
        # dynamic/static spinboxes get the same 1/9 default.
        tab_name = self._current_partition_tab()
        if tab_name == "q-phi":
            self.sb_dqnum.setValue(1)
            self.sb_sqnum.setValue(9)
            self.sb_dpnum.setValue(1)
            self.sb_spnum.setValue(9)
        elif tab_name == "ellipse":
            self.sb_dxnum_2.setValue(1)
            self.sb_sxnum_2.setValue(9)
            self.sb_dynum_2.setValue(1)
            self.sb_synum_2.setValue(9)
        elif tab_name == "xy-mesh":
            self.sb_dxnum.setValue(1)
            self.sb_sxnum.setValue(9)
            self.sb_dynum.setValue(1)
            self.sb_synum.setValue(9)
        elif tab_name == "general":
            self.sb_partition_dn0.setValue(1)
            self.sb_partition_sn0.setValue(9)
            self.sb_partition_dn1.setValue(1)
            self.sb_partition_sn1.setValue(9)

    # Partition tabs keyed by widget rather than by their label, so renaming
    # a tab in view/ui_mask.py (e.g. "general" -> "general (GIXS)") cannot
    # silently break the dispatch in the methods below.
    _PARTITION_TABS = (
        ("tab_9", "q-phi"),
        ("tab_10", "xy-mesh"),
        ("tab", "ellipse"),
        ("tab_8", "general"),
    )

    def _current_partition_tab(self) -> str | None:
        current = self.tabWidget.currentWidget()
        for attr, key in self._PARTITION_TABS:
            if current is getattr(self, attr):
                return key
        return None

    # The tab of each kind of partition, the widget of each of its settings,
    # and the mode of the model that the tab stands for (None: the two maps
    # that the tab names).
    _PARTITION_WIDGETS: ClassVar[dict] = {
        "q-phi": {
            "sq_num": "sb_sqnum", "dq_num": "sb_dqnum",
            "sp_num": "sb_spnum", "dp_num": "sb_dpnum",
            "phi_offset": "doubleSpinBox_phi_offset",
            "style": "partition_style",
            "symmetry_fold": "spinBox_symmetry_fold",
        },
        "xy-mesh": {
            "sq_num": "sb_sxnum", "sp_num": "sb_synum",
            "dq_num": "sb_dxnum", "dp_num": "sb_dynum",
        },
        "ellipse": {
            "sq_num": "sb_sxnum_2", "sp_num": "sb_synum_2",
            "dq_num": "sb_dxnum_2", "dp_num": "sb_dynum_2",
        },
        "general": {
            "map0": "comboBox_partition_mapname0", "map1": "comboBox_partition_mapname1",
            "sq_num": "sb_partition_sn0", "sp_num": "sb_partition_sn1",
            "dq_num": "sb_partition_dn0", "dp_num": "sb_partition_dn1",
        },
    }
    _PARTITION_MODES: ClassVar[dict] = {"q-phi": "q-phi", "xy-mesh": "x-y", "ellipse": "eq-ephi", "general": None}

    def _write_partition_settings(self, settings: dict) -> None:
        """Put the given settings of the partition into the widgets; ``kind``
        brings its tab to the front. What is not given stays as it is."""
        given = {key: value for key, value in settings.items() if value is not None}
        kind = given.pop("kind", None)
        if kind is not None:
            if kind not in self._PARTITION_WIDGETS:
                raise ActionError(
                    f"kind must be one of: {', '.join(self._PARTITION_WIDGETS)}; got {kind!r}"
                )
            attr = next(a for a, key in self._PARTITION_TABS if key == kind)
            self.tabWidget.setCurrentWidget(getattr(self, attr))
        kind = self._current_partition_tab()
        if "use_groupindex_for_subpartition" in given:
            box = self.checkBox_use_groupindex_for_subpartition
            wanted = bool(given.pop("use_groupindex_for_subpartition"))
            if wanted and not box.isEnabled():
                raise ActionError(
                    "no groups to partition by: evaluate a mask of the Parameter "
                    "tab or inclusive shapes of the Draw tab first"
                )
            if box.isEnabled():
                box.setChecked(wanted)
        widgets = self._PARTITION_WIDGETS.get(kind, {})
        unknown = sorted(set(given) - set(widgets))
        if unknown:
            raise ActionError(
                f"the {kind} partition has no setting {', '.join(unknown)}; "
                f"it has: {', '.join(widgets)}"
            )
        for name, value in given.items():
            widget = getattr(self, widgets[name])
            if isinstance(widget, QComboBox):
                set_combo_text(widget, str(value), name)
            else:
                set_spin_value(widget, value, name)

    def _read_partition_settings(self) -> dict:
        """The settings of the partition as the tab in front shows them: the
        ``kind`` of the tab and the arguments of the model."""
        kind = self._current_partition_tab()
        if kind is None:
            raise ActionError("the tab in front is not one of a partition")
        values = {}
        for name, attr in self._PARTITION_WIDGETS[kind].items():
            widget = getattr(self, attr)
            values[name] = (
                widget.currentText() if isinstance(widget, QComboBox) else widget.value()
            )
        mode = self._PARTITION_MODES[kind]
        if mode is None:
            mode = f"{values.pop('map0')}-{values.pop('map1')}"
        values["mode"] = mode
        values["use_groupindex_for_subpartition"] = (
            self.checkBox_use_groupindex_for_subpartition.isChecked()
        )
        return {"kind": kind, **values}

    def _on_compute_partition_clicked(self, *_args) -> None:
        """The Compute Partition button: the question about a mask that was
        evaluated and not applied, then the partition."""
        if not self.is_ready():
            return
        if not self._maybe_prompt_unapplied_mask():
            return
        self._run_action(self.compute_partition, unapplied_mask="ignore")

    def compute_partition(self, unapplied_mask: str = "error", **settings) -> dict:
        """Action: compute the dynamic and the static partition of the masked
        image, and show the dynamic one.

        ``settings`` are those of the Partition tabs: ``kind`` (``"q-phi"``,
        ``"xy-mesh"``, ``"ellipse"`` or ``"general"``; it brings its tab to
        the front), the numbers of bins ``dq_num``, ``sq_num``, ``dp_num``,
        ``sp_num`` (dynamic and static, first and second map), and for q-phi
        ``style`` (``"linear"``, ``"logarithmic"``), ``phi_offset`` and
        ``symmetry_fold``, for general ``map0`` and ``map1``. One that is not
        given keeps what its widget shows. The static numbers are raised to a
        multiple of the dynamic ones, as needed.

        ``unapplied_mask`` says what to do when a mask was evaluated and not
        applied: ``"error"`` (refuse), ``"apply"`` it first, or ``"ignore"``
        it. Returns the settings that were used and the partition they gave."""
        self._require_ready()
        if unapplied_mask not in ("error", "apply", "ignore"):
            raise ActionError(
                f'unapplied_mask must be "error", "apply" or "ignore"; got {unapplied_mask!r}'
            )
        if self.btn_mask_apply.isEnabled():
            if unapplied_mask == "error":
                raise ActionError(
                    "a mask was evaluated but not applied: apply it first, or say "
                    'what to do with it (unapplied_mask="apply" or "ignore")'
                )
            if unapplied_mask == "apply":
                self._apply_current_tab_targets()
        self._write_partition_settings(settings)
        used = self._read_partition_settings()
        kind = used.pop("kind")
        kwargs = dict(used)

        widgets = self._PARTITION_WIDGETS[kind]
        for static, dynamic in (("sq_num", "dq_num"), ("sp_num", "dp_num")):
            number = least_multiple(kwargs[dynamic], kwargs[static])
            if number != kwargs[static]:
                getattr(self, widgets[static]).setValue(number)
                kwargs[static] = number

        self.btn_compute_qpartition.setDisabled(True)
        self.statusbar.showMessage("Computing partition ... ", 10000)
        self.centralwidget.repaint()

        try:
            with self._acting("computed a partition"):
                self.sm.compute_partition(**kwargs)
                self._partition_unsaved = True
                made_by = {}
                self._mark_actor(made_by)
                if made_by and self.sm._provenance is not None:
                    # in the record that is saved with the partition
                    self.sm._provenance["processing"]["partition"] = made_by
                self.statusbar.showMessage("New partition is generated.", 1000)
                self._show_channel("dqmap_partition")
        except ActionError:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise ActionError(f"failed to compute the partition: {exc}") from exc
        finally:
            self.btn_compute_qpartition.setEnabled(True)
            # self.btn_compute_qpartition.setStyleSheet("background-color: green")
        return {"settings": {"kind": kind, **kwargs}, **self.describe_partition()}

    def describe_partition(self) -> dict:
        """The partition that was computed (or came with the file), in plain
        values; ``{"computed": False}`` when there is none."""
        partition = self.sm.new_partition
        if partition is None:
            return {"computed": False}
        result = {"computed": True, "unsaved": self._partition_unsaved}
        for name in ("dynamic", "static"):
            roi_map = partition.get(f"{name}_roi_map")
            if roi_map is None:
                continue
            counts = np.bincount(np.asarray(roi_map).ravel())[1:]
            counts = counts[counts > 0]
            result[name] = {
                "bins": int(counts.size),
                "pixels_per_bin_min": int(counts.min()) if counts.size else 0,
                "pixels_per_bin_max": int(counts.max()) if counts.size else 0,
            }
        for key in ("map_names", "map_units"):
            if key in partition:
                result[key] = [str(v) for v in np.atleast_1d(partition[key])]
        defaults = self.sm.default_metadata_keys()
        if defaults:
            result["default_metadata"] = defaults
        return result


    def save_mask(self):
        """The Save button: ask where to save, then save the mask and the
        partition (or the mask alone), and say how it went."""
        if not self.is_ready():
            return
        save_type = self.comboBox_output_type.currentText()
        if save_type == "Nexus-XPCS":
            save_fname = QFileDialog.getSaveFileName(
                self,
                caption="Save mask/qmap as",
                dir=self._dialog_dir(),
                filter="HDF (*.hdf)",
            )[0]
            if save_fname == "":
                logger.warning("received empty filename; exit without saving")
                return
            if self.sm.new_partition is None:
                self._on_compute_partition_clicked()
                if self.sm.new_partition is None:
                    return  # user cancelled the unapplied-mask prompt, or compute failed
        else:
            save_fname = QFileDialog.getSaveFileName(
                self,
                caption="Save mask as tif",
                dir=self._dialog_dir(),
                filter="TIF (*.tif)",
            )[0]
            if save_fname == "":
                logger.warning("received empty filename; exit without saving")
                return

        try:
            # the dialog has asked about a file that exists
            result = self.save_output(save_fname, overwrite=True)
        except ActionError as exc:
            cause = exc.__cause__
            error_message = (
                "".join(traceback.format_exception(type(cause), cause, cause.__traceback__))
                if cause is not None else str(exc)
            )
            error_dialog = QMessageBox(self)
            error_dialog.setIcon(QMessageBox.Critical)
            error_dialog.setText("Failed to save mask/qmap to file")
            error_dialog.setInformativeText(str(exc))
            error_dialog.setDetailedText(error_message)
            error_dialog.setWindowTitle("Error")
            error_dialog.exec()
            return

        save_fname = result["path"]
        success_dialog = QMessageBox(self)
        success_dialog.setIcon(QMessageBox.Information)
        if save_type == "Nexus-XPCS":
            success_dialog.setText(
                f"Successfully saved mask/qmap to file: {save_fname}"
            )
            defaults = result.get("default_metadata")
            if defaults:
                success_dialog.setIcon(QMessageBox.Warning)
                success_dialog.setInformativeText(
                    "The q-map was computed with default values, which no "
                    "metadata file gave and nobody edited, for: "
                    + ", ".join(defaults)
                    + ". The file marks them as defaults."
                )
        else:
            success_dialog.setText(f"Successfully saved mask to file: {save_fname}")
        success_dialog.setDetailedText(save_fname)
        success_dialog.setWindowTitle("Success")
        success_dialog.exec()

    # the kinds of output, and the extensions of their files (the first is
    # added to a name that has none of them)
    _OUTPUT_EXTENSIONS: ClassVar[dict] = {
        "Nexus-XPCS": (".hdf",),
        "Mask-Only": (".tif", ".tiff"),
    }

    def save_output(
        self, path, kind=None, overwrite: bool = False, make_folder: bool = False
    ) -> dict:
        """Action: save the mask and the partition as a q-map file (``kind``
        ``"Nexus-XPCS"``, an HDF file that boost_corr reads) or the mask alone
        (``"Mask-Only"``, a TIFF) to ``path``; without ``kind``, what the
        Output section shows. A file that exists is replaced only with
        ``overwrite``; a folder that does not exist is made only with
        ``make_folder``, once nothing else stands in the way, and named in the
        result (``created_folder``). Returns the path that was written."""
        self._require_ready()
        if kind is not None:
            set_combo_text(self.comboBox_output_type, str(kind), "kind")
        kind = self.comboBox_output_type.currentText()
        if not path:
            raise ActionError("no path to save to")
        path = os.path.abspath(os.path.expanduser(str(path)))
        extensions = self._OUTPUT_EXTENSIONS[kind]
        if not path.endswith(extensions):
            path += extensions[0]
        folder = os.path.dirname(path)
        if not os.path.isdir(folder) and not make_folder:
            raise ActionError(f"no such directory: {folder}")
        if os.path.exists(path) and not overwrite:
            raise ActionError(f"{path} exists: give another name, or say that it may be replaced")
        if kind == "Nexus-XPCS" and self.sm.new_partition is None:
            raise ActionError("no partition to save: compute one first")

        result = {"path": path, "kind": kind}
        if not os.path.isdir(folder):
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError as exc:
                raise ActionError(f"cannot make the folder {folder}: {exc}") from exc
            result["created_folder"] = folder
        try:
            if kind == "Nexus-XPCS":
                self.sm.save_partition(path)
                self._partition_unsaved = False
                result["hash"] = hash_numpy_dict(self.sm.new_partition)
                defaults = self.sm.default_metadata_keys()
                if defaults:
                    result["default_metadata"] = defaults
            else:
                self.sm.save_mask(path)
        except ActionError:
            raise
        except Exception as exc:
            traceback.print_exc()
            raise ActionError(f"failed to save {path}: {exc}") from exc
        result.update(self.describe_mask())
        self.statusbar.showMessage(f"saved {path}", 8000)
        return result


    def mask_list_load(self):
        if not self.is_ready():
            return

        fname = QFileDialog.getOpenFileName(
            self,
            "Select mask file",
            dir=self._dialog_dir(),
            filter="Text/Json (*.txt *.csv *.json);;All files(*.*)",
        )[0]
        if fname in ["", None]:
            return

        try:
            xy = load_pixel_list(fname)
        except Exception:
            self.statusbar.showMessage(
                "only support json, csv and space separated file", 500
            )
            return

        if self.mask_list_rowcol.isChecked():
            xy = np.roll(xy, shift=1, axis=1)
        if self.mask_list_1based.isChecked():
            xy = xy - 1

        xy = xy.astype(np.int64)
        self.mask_list_add_pts(xy)

    def mask_list_add(self):
        pts = self.mask_list_input.text()
        self.mask_list_input.clear()
        if len(pts) < 1:
            self.statusbar.showMessage("Input list is almost empty.", 500)
            return

        xy = text_to_array(pts)
        xy = xy[0 : xy.size // 2 * 2].reshape(-1, 2)
        self.mask_list_add_pts(xy)

    def mask_list_add_pts(self, pts):
        for xy in pts:
            xy_str = str(xy)
            if xy_str not in self.sm.bad_pixel_set:
                self.mask_list_xylist.addItem(xy_str)
                self.sm.bad_pixel_set.add(xy_str)
        self.groupBox_11.setTitle("xy list: %d" % len(self.sm.bad_pixel_set))

    def mask_list_clear(self):
        self.sm.bad_pixel_set.clear()
        self.mask_list_xylist.clear()
        self.groupBox_11.setTitle("xy list")

    def save_load_settings(self, mode="save"):
        keys = [
            "comboBox_beamline",
        ]

        if mode == "save":
            config = {}
            # Save widget states
            for key in keys:
                widget = getattr(self, key, None)
                if isinstance(widget, QLineEdit):
                    config[key] = widget.text()
                elif isinstance(widget, QRadioButton):
                    config[key] = widget.isChecked()
                elif isinstance(widget, (QDoubleSpinBox, QSpinBox)):
                    config[key] = widget.value()
                elif isinstance(widget, QComboBox):
                    config[key] = widget.currentIndex()
                elif isinstance(widget, QCheckBox):
                    config[key] = widget.isChecked()
                elif isinstance(widget, QTabWidget):
                    config[key] = widget.currentIndex()

            config["layout_version"] = _LAYOUT_VERSION
            config["agent_control"] = self.agent_control
            if hasattr(self, "splitter"):
                config["splitter_state"] = (
                    self.splitter.saveState().toBase64().data().decode()
                )
            if hasattr(self, "splitter_2"):
                config["splitter_2_state"] = (
                    self.splitter_2.saveState().toBase64().data().decode()
                )

            with open(CONFIG_FILE, "w") as f:
                json.dump(config, f, indent=4)
            logger.info(f"Saved configuration to [{CONFIG_FILE}]")

        elif mode == "load":
            if CONFIG_FILE.is_file():
                logger.info(f"Loading configuration from [{CONFIG_FILE}]")
                with open(CONFIG_FILE, "r") as f:
                    config = json.load(f)

                same_layout = config.get("layout_version") == _LAYOUT_VERSION
                self.agent_control = bool(config.get("agent_control", True))
                for key, value in config.items():
                    widget = getattr(self, key, None)
                    if key == "main_geometry":
                        self.restoreGeometry(QByteArray.fromBase64(value.encode()))
                    elif key in ("splitter_state", "splitter_2_state") and not same_layout:
                        continue    # sizes of another arrangement of the window
                    elif key == "splitter_state" and hasattr(self, "splitter"):
                        self.splitter.restoreState(
                            QByteArray.fromBase64(value.encode())
                        )
                    elif key == "splitter_2_state" and hasattr(self, "splitter_2"):
                        self.splitter_2.restoreState(
                            QByteArray.fromBase64(value.encode())
                        )
                        self._left_column_restored = True
                    elif isinstance(widget, QLineEdit):
                        widget.setText(value)
                    elif isinstance(widget, QRadioButton):
                        widget.setChecked(value)
                    elif isinstance(widget, (QDoubleSpinBox, QSpinBox)):
                        widget.setValue(value)
                    elif isinstance(widget, QComboBox):
                        widget.setCurrentIndex(value)
                    elif isinstance(widget, QCheckBox):
                        widget.setChecked(value)
                    elif isinstance(widget, QTabWidget):
                        widget.setCurrentIndex(value)
            else:
                logger.error(f"Configuration file [{CONFIG_FILE}] not found.")

    def closeEvent(self, event):
        self.stop_agent_server()
        self.save_load_settings(mode="save")
        event.accept()

    # ── agent control (see pysimplemask.agent) ────────────────────────────────

    def start_agent_server(self, directory=None) -> bool:
        """Let agents (LLM clients, through ``pysimplemask mcp``) drive this
        window: listen on the local socket of this process and announce it.
        ``directory`` is the runtime directory, for tests. Returns whether the
        window listens. Not done by the window itself: ``main_gui`` calls it,
        so a window made by a script or a test takes no commands."""
        from pysimplemask.gui.control.agent_server import AgentServer

        if self._agent_server is None:
            self._agent_server = AgentServer(self, directory=directory)
            self._agent_server.state_changed.connect(self._show_agent_state)
        return self._agent_server.start()

    def stop_agent_server(self) -> None:
        if self._agent_server is not None:
            self._agent_server.stop()

    _AGENT_STATE_TEXT: ClassVar[dict] = {
        "off": "Agent off",
        "ready": "Agent ready",
        "connected": "Agent connected",
        "acting": "Agent working",
    }
    _AGENT_STATE_TIP: ClassVar[dict] = {
        "off": "This window takes no commands from an agent.",
        "ready": (
            "An LLM client (Claude Code, Pi) can drive this window through "
            "`pysimplemask mcp`. None is connected."
        ),
        "connected": "An agent is connected and can drive this window.",
        "acting": "An agent is carrying out a command.",
    }

    def _show_agent_state(self, state: str, text: str) -> None:
        """The indicator of the top bar: whether an agent can drive the
        window, and what it is doing."""
        label = self._AGENT_STATE_TEXT.get(state, state)
        if state == "acting" and text:
            label = f"Agent: {text}"
        self.btn_agent.setText(label)
        tip = self._AGENT_STATE_TIP.get(state, "")
        if state == "connected" and text:
            tip = f"Connected: {text}. It can drive this window."
        self.btn_agent.setToolTip(tip + " Click for its last commands.")
        if self.btn_agent.property("agent") != state:
            self.btn_agent.setProperty("agent", state)
            theme.repolish(self.btn_agent)
        if state == "acting":
            # a command blocks the event loop: show it before it starts
            self.btn_agent.repaint()

    def agent_history_lines(self) -> list:
        """The last commands of agents, newest first, one line each."""
        if self._agent_server is None:
            return []
        lines = []
        for entry in reversed(self._agent_server.history):
            clock = time.strftime("%H:%M:%S", time.localtime(entry["time"]))
            mark = "" if entry["ok"] else "  REFUSED"
            outcome = entry["outcome"]
            if len(outcome) > 160:
                outcome = outcome[:157] + "..."
            lines.append(f"{clock}  {entry['command']}{mark}\n            {outcome}")
        return lines

    def _show_agent_history(self) -> None:
        """What a click on the indicator shows: the state, and the last
        commands with what came of them, in a popup under the indicator. It
        is not modal: an agent goes on while it is open."""
        popup = QFrame(self, QtCore.Qt.WindowType.Popup)
        popup.setObjectName("panel")
        popup.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(popup)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        state = self._agent_server.state if self._agent_server is not None else "off"
        head = QLabel(self._AGENT_STATE_TIP.get(state, ""))
        head.setObjectName("hint")
        head.setWordWrap(True)
        layout.addWidget(head)
        entries = QListWidget()
        entries.setObjectName("agent_history")
        entries.setWordWrap(True)
        entries.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        entries.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        entries.addItems(self.agent_history_lines() or ["No command of an agent so far."])
        layout.addWidget(entries)
        popup.resize(560, 340)
        corner = self.btn_agent.mapToGlobal(self.btn_agent.rect().bottomRight())
        popup.move(corner.x() - popup.width(), corner.y() + 4)
        popup.show()
        self._agent_history_popup = popup

