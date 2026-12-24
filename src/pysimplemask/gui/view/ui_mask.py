# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The widgets of the main window and where they are.

This module is written by hand and is the source of the layout: edit it
directly. (``mask.ui`` beside it is the Qt Designer file the first version was
generated from; it is kept as a backup and is not read or regenerated.)

``Ui_SimpleMask.setupUi(window)`` builds the window, top to bottom:

* a top bar: the name, the status line (``statusbar``), whether an agent can
  drive the window (``btn_agent``) and the version;
* ``splitter_2``, left to right:

  * ``scrollArea_left``, the column of the steps of the work, one pane of
    ``splitter`` each: Input, Mask, Partition and Output;
  * the image: its toolbar, the ``ImageViewROI`` (``mp1``) and the readout of
    the pixel under the cursor (``infobar``).

The controller (``control/main_window.py``) and the tests reach the widgets by
attribute name, so a widget keeps its name when it is moved or restyled. Colors,
fonts and the style sheet are in ``theme.py``; the building blocks (sections,
the wrapping layout, the splitter) in ``kit.py``. No signal is connected here
but those between widgets of this module.
"""

from pyqtgraph import PlotWidget
from pyqtgraph.parametertree import ParameterTree
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStatusBar,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pysimplemask import __version__
from pysimplemask.gui.view import theme
from pysimplemask.gui.view.kit import (
    Combo,
    FlowLayout,
    Section,
    Splitter,
    field_label,
    frame,
    hint,
    primary,
    quiet,
    rule,
)
from pysimplemask.gui.view.widgets import ImageViewROI

Policy = QSizePolicy.Policy

TOPBAR_H = 34
PAD = 12                    # between the edge of a panel and its widgets
SECTION_MARGINS = (PAD, 6, PAD, 8)
SPIN_CHROME = 36            # of a spin box, beside its number: border, padding, the two arrows
ACTION_W = 104              # Evaluate and Apply: one width, so the accent moves between equals


# ── small builders ────────────────────────────────────────────────────────────

def _button(text: str) -> QPushButton:
    button = QPushButton(text)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def _fit_number(box: QtWidgets.QAbstractSpinBox, digits: int | None) -> None:
    """Let ``box`` be as narrow as its longest number (``digits``: of a number
    this long, for a range that is set later). Qt asks for much more room in a
    styled spin box, which is what made the left column wide."""
    if digits is None:
        texts = [box.textFromValue(box.minimum()), box.textFromValue(box.maximum())]
    else:
        texts = ["8" * digits]
    text = max(box.fontMetrics().horizontalAdvance(t) for t in texts)
    box.setMinimumWidth(text + SPIN_CHROME)


def _spin(minimum: int, maximum: int, value: int, *, step: int = 1,
          digits: int | None = None) -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setValue(value)
    _fit_number(box, digits)
    return box


def _dspin(minimum: float, maximum: float, value: float, *, decimals: int = 2,
           step: float = 1.0, digits: int | None = None) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(minimum, maximum)
    box.setSingleStep(step)
    box.setValue(value)
    _fit_number(box, digits)
    return box


def _row(*items, spacing: int = 6) -> QHBoxLayout:
    """Widgets side by side; None is a stretch, an int a fixed gap."""
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for item in items:
        if item is None:
            layout.addStretch(1)
        elif isinstance(item, int):
            layout.addSpacing(item)
        elif isinstance(item, QtWidgets.QLayout):
            layout.addLayout(item)
        else:
            layout.addWidget(item)
    return layout


def _grid(hspacing: int = 8, vspacing: int = 6) -> QGridLayout:
    layout = QGridLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setHorizontalSpacing(hspacing)
    layout.setVerticalSpacing(vspacing)
    return layout


def _tabs() -> QTabWidget:
    """Tabs as a line of names with the current one underlined; the bar is as
    wide as its names (no scroll buttons), which the left column then fits."""
    tabs = QTabWidget()
    tabs.setDocumentMode(False)             # the pane draws the line under the names
    tabs.tabBar().setExpanding(False)       # the names keep their width, at the left
    tabs.tabBar().setUsesScrollButtons(False)
    tabs.tabBar().setCursor(Qt.CursorShape.PointingHandCursor)
    return tabs


def _page(tabs: QTabWidget, title: str) -> tuple[QWidget, QVBoxLayout]:
    """A new tab of ``tabs``: the page and the layout its widgets go in."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 6, 0, 0)
    layout.setSpacing(6)
    tabs.addTab(page, title)
    return page, layout


def _plot(min_height: int) -> PlotWidget:
    plot = PlotWidget()
    plot.setMinimumHeight(min_height)
    plot.setSizePolicy(Policy.Expanding, Policy.Expanding)
    theme.style_plot(plot.getPlotItem())
    return plot


def _partition_label_width() -> int:
    """The width of the names of the rows in the Partition tabs: that of the
    longest, so the Static and Dynamic columns stay put from tab to tab."""
    return QtGui.QFontMetrics(theme.font()).horizontalAdvance("phi offset (deg)") + 2


def _even_columns(grid: QGridLayout, columns=(1, 2, 3)) -> None:
    """Give ``columns`` of ``grid`` one width, whatever is in them.

    Equal stretch is not enough: a grid first gives a column the width its
    widgets ask for, so the Dynamic column was 2 px further right in one tab
    than in the next. The widgets ask for nothing here, and the columns have
    the room of the widest number of these tabs (the phi offset)."""
    least = QtGui.QFontMetrics(theme.font()).horizontalAdvance("-180.00") + SPIN_CHROME + 2
    for index in range(grid.count()):
        widget = grid.itemAt(index).widget()
        _row_, column, _rows, _columns = grid.getItemPosition(index)
        if column in columns and isinstance(widget, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox)):
            widget.setSizePolicy(Policy.Ignored, Policy.Fixed)
    for column in columns:
        grid.setColumnStretch(column, 1)
        grid.setColumnMinimumWidth(column, least)


def _column_heads(grid: QGridLayout, row: int, heads: dict[int, str]) -> None:
    """Small names over the columns of a grid of controls: {column: name}."""
    for column, text in heads.items():
        grid.addWidget(hint(text), row, column)


class Ui_SimpleMask:        # noqa: N801 — the name the controller imports
    def setupUi(self, window):       # noqa: N802 — as a generated Ui class
        if not window.objectName():
            window.setObjectName("SimpleMask")
        window.setWindowTitle("SimpleMask")
        window.resize(1728, 890)
        window.setMinimumSize(800, 600)

        self.centralwidget = QWidget(window)
        root = QVBoxLayout(self.centralwidget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_topbar(window))

        # the steps of the work, top to bottom, each a pane that can be resized
        self.splitter = Splitter(Qt.Orientation.Vertical)
        self.splitter.addWidget(self._build_input())
        self.splitter.addWidget(self._build_mask())
        self.splitter.addWidget(self._build_partition_and_output())
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setStretchFactor(2, 0)

        # in a scroll area, so the column can be made narrower than its widgets
        self.scrollAreaWidgetContents_left = frame("panel")
        self.verticalLayout_left = QVBoxLayout(self.scrollAreaWidgetContents_left)
        self.verticalLayout_left.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_left.addWidget(self.splitter)
        self.scrollArea_left = QScrollArea()
        self.scrollArea_left.setFrameShape(QFrame.Shape.NoFrame)
        self.scrollArea_left.setWidgetResizable(True)
        self.scrollArea_left.setWidget(self.scrollAreaWidgetContents_left)

        self.splitter_2 = Splitter(Qt.Orientation.Horizontal)
        self.splitter_2.addWidget(self.scrollArea_left)
        self.splitter_2.addWidget(self._build_image_panel())
        self.splitter_2.setStretchFactor(0, 0)
        self.splitter_2.setStretchFactor(1, 1)
        root.addWidget(self.splitter_2, 1)
        window.setCentralWidget(self.centralwidget)

        self.mask_list_include.toggled.connect(self.mask_list_radius.setEnabled)
        self.mask_list_include.toggled.connect(self.mask_list_variation.setEnabled)

        # a widget is named after its attribute, as Designer would, unless it has
        # the name of a rule of the style sheet ("panel", "hint", "readout", ...)
        self.mp1.setObjectName("mp1")           # pyqtgraph names its image views "Form"
        for name, obj in list(vars(self).items()):
            if isinstance(obj, QtCore.QObject) and not obj.objectName():
                obj.setObjectName(name)

    # ── top bar ───────────────────────────────────────────────────────────────

    def _build_topbar(self, window) -> QFrame:
        bar = frame("topbar")
        bar.setFixedHeight(TOPBAR_H)
        logo = QLabel()
        icon = QtGui.QIcon(theme.resource("logo.svg"))
        logo.setPixmap(icon.pixmap(QtCore.QSize(18, 18), window.devicePixelRatioF()))
        brand = QLabel("pySimpleMask")
        brand.setObjectName("brand")

        # the status line: messages of the app, in the bar and not under the window
        self.statusbar = QStatusBar()
        self.statusbar.setSizeGripEnabled(False)
        self.statusbar.setSizePolicy(Policy.Ignored, Policy.Preferred)

        # whether an agent (an LLM client, over MCP) can drive the window, and
        # what it is doing; a click lists its last commands
        self.btn_agent = quiet(_button("Agent off"))
        self.btn_agent.setProperty("agent", "off")

        self.label_version = QLabel(f"v{__version__}")
        self.label_version.setObjectName("muted")

        layout = _row(logo, brand, 6, rule(vertical=True), self.statusbar, self.btn_agent,
                      self.label_version, spacing=8)
        layout.setContentsMargins(PAD, 0, PAD, 0)
        layout.setStretchFactor(self.statusbar, 1)
        bar.setLayout(layout)
        return bar

    # ── Input ─────────────────────────────────────────────────────────────────

    def _build_input(self) -> QWidget:
        self.groupBox = Section("Input", level=1, margins=SECTION_MARGINS)

        self.fname = QLineEdit()
        self.fname.setReadOnly(True)
        self.fname.setPlaceholderText("Scattering data file")
        self.btn_select_raw = _button("Browse…")
        self.comboBox_beamline = Combo(["APS_8IDI", "APS_9IDD", "NativeFiles"], width=104)
        self.label_frame_range = field_label("Frame range")
        self.comboBox_frame_range = Combo(
            ["All frames", "1/5 of frames", "1/2 of frames", "Custom"]
        )
        self.label_begin_idx = field_label("Begin")
        self.spinBox_begin_idx = _spin(0, 99999, 0)
        self.label_num_frames = field_label("Frames")
        self.spinBox_num_frames = _spin(0, 9999999, 1000, step=100)
        self.spinBox_num_frames.setSpecialValueText("to end")
        self.btn_load = primary(_button("Load"))

        self.horizontalLayout_2 = _row(self.fname, self.btn_select_raw)
        self.groupBox.body.addLayout(self.horizontalLayout_2)
        grid = _grid()
        grid.addWidget(field_label("Beamline"), 0, 0)
        grid.addWidget(self.comboBox_beamline, 0, 1)
        grid.addWidget(self.label_frame_range, 0, 2)
        grid.addWidget(self.comboBox_frame_range, 0, 3, 1, 2)
        grid.addWidget(self.label_begin_idx, 1, 0)
        grid.addWidget(self.spinBox_begin_idx, 1, 1)
        grid.addWidget(self.label_num_frames, 1, 2)
        grid.addWidget(self.spinBox_num_frames, 1, 3)
        grid.addWidget(self.btn_load, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.groupBox.body.addLayout(grid)

        # the geometry of the measurement; the button takes the edits into the q-map
        self.groupBox_15 = Section("Metadata")
        self.btn_update_parameters = _button("Update Metadata")
        self.groupBox_15.header.addWidget(self.btn_update_parameters)
        self.metadata_tree = ParameterTree(showHeader=False)
        self.metadata_tree.setAlternatingRowColors(False)   # plain rows, as the other lists
        self.metadata_tree.setMinimumHeight(70)
        self.metadata_tree.setSizePolicy(Policy.Expanding, Policy.Expanding)
        self.groupBox_15.body.addWidget(self.metadata_tree)
        self.groupBox.body.addWidget(self.groupBox_15, 1)

        # a line that wraps: it must not make the column wider
        self.label_3 = field_label("Beam center")
        self.btn_swapxy = _button("Swap X-Y")
        self.pushButton_goto_max = _button("Goto Maximal")
        self.btn_find_center = _button("Find Center")       # as the controller names it after a search
        self.horizontalLayout_5 = FlowLayout()
        for widget in (self.label_3, self.btn_swapxy, self.pushButton_goto_max,
                       self.btn_find_center):
            self.horizontalLayout_5.addWidget(widget)
        self.groupBox.body.addLayout(self.horizontalLayout_5)
        return self.groupBox

    # ── Mask ──────────────────────────────────────────────────────────────────

    def _build_mask(self) -> QWidget:
        self.groupBox_2 = Section("Mask", level=1, margins=SECTION_MARGINS)

        # the history of the mask, beside the title
        self.btn_mask_undo = quiet(_button("Undo"))
        self.btn_mask_redo = quiet(_button("Redo"))
        self.btn_mask_reset = quiet(_button("Reset"))
        for button in (self.btn_mask_undo, self.btn_mask_redo, self.btn_mask_reset):
            self.groupBox_2.header.addWidget(button)

        # one tab per way to mask; _MaskTab in the controller names their order
        self.MaskWidget = _tabs()
        self._tab_files()
        self._tab_draw()
        self._tab_binary()
        self._tab_manual()
        self._tab_outlier()
        self._tab_parameter()
        self.groupBox_2.body.addWidget(self.MaskWidget, 1)

        # Evaluate shows what the current tab would mask, Apply takes it
        # (at the right and of one width, as the action of every section; the
        # controller moves the accent from Evaluate to Apply and back)
        self.btn_mask_evaluate = _button("Evaluate")
        self.btn_mask_apply = _button("Apply")
        for button in (self.btn_mask_evaluate, self.btn_mask_apply):
            button.setMinimumWidth(ACTION_W)
        self.groupBox_2.body.addLayout(_row(None, self.btn_mask_evaluate, self.btn_mask_apply))
        return self.groupBox_2

    def _tab_files(self) -> None:
        self.tab_6, layout = _page(self.MaskWidget, "Blemish/Files")

        self.groupBox_8 = Section(parent=self.tab_6)
        self.label_18 = field_label("File")
        self.maskfile_fname = QLineEdit()
        self.maskfile_fname.setPlaceholderText("Mask or q-map file (HDF, TIFF, MAT)")
        self.btn_select_maskfile = _button("Browse…")
        self.label_32 = field_label("HDF path")
        self.comboBox_hdffile_path = Combo(width=90)
        self.checkBox_maskfile_metadata = QCheckBox("Load Metadata")
        self.checkBox_maskfile_metadata.setEnabled(False)
        self.checkBox_maskfile_metadata.setChecked(True)
        self.horizontalLayout_maskfile_path = _row(
            self.comboBox_hdffile_path, self.checkBox_maskfile_metadata, spacing=10
        )
        self.horizontalLayout_maskfile_path.setStretch(0, 1)
        self.gridLayout_12 = _grid()
        self.gridLayout_12.addWidget(self.label_18, 0, 0)
        self.gridLayout_12.addWidget(self.maskfile_fname, 0, 1)
        self.gridLayout_12.addWidget(self.btn_select_maskfile, 0, 2)
        self.gridLayout_12.addWidget(self.label_32, 1, 0)
        self.gridLayout_12.addLayout(self.horizontalLayout_maskfile_path, 1, 1, 1, 2)
        self.gridLayout_12.setColumnStretch(1, 1)
        self.groupBox_8.body.addLayout(self.gridLayout_12)
        layout.addWidget(self.groupBox_8)

        # the mask of the selected file; its title says what it shows
        self.groupBox_maskfile_preview = Section(parent=self.tab_6)
        self.maskfile_preview = _plot(110)
        self.groupBox_maskfile_preview.body.addWidget(self.maskfile_preview)
        layout.addWidget(self.groupBox_maskfile_preview, 1)

    def _tab_draw(self) -> None:
        self.tab_2, layout = _page(self.MaskWidget, "Draw")

        self.cb_selector_type = Combo(["Circle", "Polygon", "Ellipse", "Rectangle"])
        self.cb_selector_mode = Combo(["exclusive", "inclusive"])
        self.cb_selector_color = Combo(
            ["red", "green", "yellow", "blue", "cyan", "magenta", "black", "white"]
        )
        self.plot_width = _spin(1, 99, 3)
        self.spinBox_num_edges = _spin(3, 12, 6)
        self.btn_mask_draw_add = _button("Draw")

        grid = _grid()
        grid.addWidget(field_label("Shape"), 0, 0)
        grid.addWidget(self.cb_selector_type, 0, 1)
        grid.addWidget(field_label("Mode"), 0, 2)
        grid.addWidget(self.cb_selector_mode, 0, 3)
        grid.addWidget(field_label("Color"), 1, 0)
        grid.addWidget(self.cb_selector_color, 1, 1)
        grid.addWidget(field_label("Line width"), 1, 2)
        grid.addWidget(self.plot_width, 1, 3)
        grid.addWidget(field_label("Edges"), 2, 0)
        grid.addWidget(self.spinBox_num_edges, 2, 1)
        grid.addWidget(self.btn_mask_draw_add, 2, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)

        self.tableView_draw = QTableView()
        self.tableView_draw.setMinimumHeight(70)
        layout.addWidget(self.tableView_draw, 1)

    def _tab_binary(self) -> None:
        self.tab_4, layout = _page(self.MaskWidget, "Binary")

        self.groupBox_9 = Section("Threshold (acts on the scattering image)")
        # a limit reads as it acts: [x] Low  >=  value, and the presets beside it
        self.checkBox_threshold_low_enable = QCheckBox("Low")
        self.checkBox_threshold_low_enable.setChecked(True)
        self.checkBox_threshold_low_preset = Combo(["None", "-1", "0", "1"])
        self.binary_threshold_low = _dspin(-9999.0, 10000.0, 0.0)
        self.checkBox_threshold_high_enable = QCheckBox("High")
        self.checkBox_threshold_high_enable.setChecked(True)
        self.checkBox_threshold_high_preset = Combo(
            ["None", "uint8", "int8", "uint16", "int16", "uint24", "int24", "uint32", "int32"]
        )
        self.binary_threshold_high = _dspin(0.0, 4294967296.0, 1024.0)
        grid = _grid()
        _column_heads(grid, 0, {2: "Value", 3: "Preset"})
        for row, (enable, sign, value, preset) in enumerate((
            (self.checkBox_threshold_low_enable, "≥", self.binary_threshold_low,
             self.checkBox_threshold_low_preset),
            (self.checkBox_threshold_high_enable, "<", self.binary_threshold_high,
             self.checkBox_threshold_high_preset),
        ), start=1):
            grid.addWidget(enable, row, 0)
            grid.addWidget(field_label(sign), row, 1, Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(value, row, 2)
            grid.addWidget(preset, row, 3)
        grid.setColumnStretch(2, 3)
        grid.setColumnStretch(3, 2)
        self.groupBox_9.body.addLayout(grid)
        layout.addWidget(self.groupBox_9)

        # not available yet
        self.groupBox_10 = Section("Binary operation (acts on the mask)")
        self.pushButton_5 = _button("Erode")
        self.pushButton_9 = _button("Dilate")
        self.pushButton_16 = _button("Open")
        self.pushButton_15 = _button("Close")
        self.groupBox_10.body.addLayout(_row(
            self.pushButton_5, self.pushButton_9, self.pushButton_16, self.pushButton_15, None
        ))
        self.groupBox_10.setEnabled(False)
        layout.addSpacing(4)
        layout.addWidget(self.groupBox_10)
        layout.addStretch(1)

    def _tab_manual(self) -> None:
        self.tab_3, layout = _page(self.MaskWidget, "Manual")

        # pixels from a file, typed, or double-clicked on the image
        self.mask_list_1based = QCheckBox("1-based")
        self.mask_list_rowcol = QCheckBox("row-col")
        self.btn_mask_list_load = _button("Load File")
        self.mask_list_input = QLineEdit()
        self.mask_list_input.setPlaceholderText("(x1, y1), (x2, y2), ...")
        self.mask_list_input.setMinimumWidth(120)
        self.btn_mask_list_add = _button("Add")
        self.mask_list_include = QCheckBox("Include points with similar intensity")
        self.label_19 = field_label("Radius")
        self.mask_list_radius = _dspin(10.0, 1000.0, 50.0)
        self.mask_list_radius.setEnabled(False)
        self.label_24 = field_label("Variation (%)")
        self.mask_list_variation = _dspin(1.0, 99.99, 80.0)
        self.mask_list_variation.setEnabled(False)

        sources = QVBoxLayout()
        sources.setContentsMargins(0, 0, 0, 0)
        sources.setSpacing(6)
        sources.addLayout(_row(
            self.mask_list_1based, self.mask_list_rowcol, None, self.btn_mask_list_load,
            spacing=10,
        ))
        sources.addLayout(_row(self.mask_list_input, self.btn_mask_list_add))
        sources.addWidget(hint("Double-click the image to pick pixels"))
        sources.addWidget(self.mask_list_include)
        similar = _grid()
        similar.addWidget(self.label_19, 0, 0)
        similar.addWidget(self.mask_list_radius, 0, 1)
        similar.addWidget(self.label_24, 0, 2)
        similar.addWidget(self.mask_list_variation, 0, 3)
        similar.setColumnStretch(1, 1)
        similar.setColumnStretch(3, 1)
        sources.addLayout(similar)
        sources.addStretch(1)

        # the pixels picked so far; the controller counts them in the title
        self.groupBox_11 = Section("xy list")
        self.mask_list_xylist = QListWidget()
        self.mask_list_xylist.setMinimumSize(96, 60)
        self.btn_mask_list_clear = _button("Clear List")
        self.groupBox_11.body.addWidget(self.mask_list_xylist, 1)
        self.groupBox_11.body.addWidget(self.btn_mask_list_clear)

        columns = _row(sources, self.groupBox_11, spacing=PAD)
        columns.setStretch(0, 3)
        columns.setStretch(1, 2)
        layout.addLayout(columns, 1)

    def _tab_outlier(self) -> None:
        self.tab_5, layout = _page(self.MaskWidget, "Outlier")

        self.comboBox_outlier_target = Combo(["CircularRings", "AdjacentPixels"], width=110)
        self.label_outlier_target_info = field_label("Rings")
        self.outlier_num_roi = _spin(0, 2000, 400)
        self.comboBox_outlier_method = Combo(
            ["median_absolute_deviation", "percentile", "poisson", "temporal_dispersion"],
            width=110,
        )
        self.label_15 = field_label("Cutoff (±std)")
        self.outlier_cutoff = _dspin(0.0, 999.0, 10.0, step=0.1)
        self.label_outlier_roi = field_label("Region")
        self.btn_outlier_roi = _button("Draw ROI")          # AdjacentPixels only
        self.btn_outlier_roi.setEnabled(False)
        self.label_outlier_num_blocks = field_label("Time blocks")
        self.outlier_num_blocks = _spin(2, 128, 16)         # temporal_dispersion only
        self.outlier_num_blocks.setEnabled(False)

        grid = _grid()
        grid.addWidget(field_label("Target"), 0, 0)
        grid.addWidget(self.comboBox_outlier_target, 0, 1)
        grid.addWidget(self.label_outlier_target_info, 0, 2)
        grid.addWidget(self.outlier_num_roi, 0, 3)
        grid.addWidget(field_label("Method"), 1, 0)
        grid.addWidget(self.comboBox_outlier_method, 1, 1)
        grid.addWidget(self.label_15, 1, 2)
        grid.addWidget(self.outlier_cutoff, 1, 3)
        grid.addWidget(self.label_outlier_roi, 2, 0)
        grid.addWidget(self.btn_outlier_roi, 2, 1)
        grid.addWidget(self.label_outlier_num_blocks, 2, 2)
        grid.addWidget(self.outlier_num_blocks, 2, 3)
        grid.setColumnStretch(1, 1)
        # the numbers are short and the names of the methods long: the column of
        # the numbers stays as narrow as its widest, the rest goes to the names
        numbers = (self.outlier_num_roi, self.outlier_cutoff, self.outlier_num_blocks)
        width = max(box.minimumWidth() for box in numbers) + 8
        for box in numbers:
            box.setMaximumWidth(width)
        layout.addLayout(grid)

        # what the groups of pixels look like, and the cutoff
        self.mask_outlier_hdl = _plot(80)
        layout.addWidget(self.mask_outlier_hdl, 1)

    def _tab_parameter(self) -> None:
        self.tab6, layout = _page(self.MaskWidget, "Parametrization")

        self.label_29 = field_label("Map")
        self.comboBox_param_xmap_name = Combo(width=100)
        self.label_param_info = hint()                      # the range of the map
        self.label_param_info.setSizePolicy(Policy.Ignored, Policy.Preferred)
        self.horizontalLayout_4 = _row(
            self.label_29, self.comboBox_param_xmap_name, self.label_param_info, spacing=8
        )
        self.horizontalLayout_4.setStretch(2, 1)
        layout.addLayout(self.horizontalLayout_4)

        self.doubleSpinBox_param_vbeg = _dspin(-99999.0, 99999.0, 0.0, decimals=5)
        self.doubleSpinBox_param_vend = _dspin(-9999.0, 9999.0, 0.0042, decimals=5)
        self.horizontalLayout_param_range = _row(
            field_label("Range  ["), self.doubleSpinBox_param_vbeg, field_label("–"),
            self.doubleSpinBox_param_vend, field_label(")"), spacing=8,
        )
        self.horizontalLayout_param_range.setStretch(1, 1)
        self.horizontalLayout_param_range.setStretch(3, 1)
        layout.addLayout(self.horizontalLayout_param_range)

        self.label_42 = hint("Mask = True [logic 1] mask 1 [logic 2] mask 2 … [logic n] mask n")
        layout.addWidget(self.label_42)
        self.tableView = QTableView()
        self.tableView.setMinimumHeight(64)
        layout.addWidget(self.tableView, 1)

        self.comboBox_param_logic = Combo(["AND", "OR", "NOT"])
        self.btn_mask_param_add = _button("Add")
        self.btn_mask_param_save = _button("Save")
        self.btn_mask_param_load = _button("Load")
        self.btn_mask_param_delete = _button("Delete")
        layout.addLayout(_row(
            field_label("Logic"), self.comboBox_param_logic, self.btn_mask_param_add, None,
            self.btn_mask_param_save, self.btn_mask_param_load, self.btn_mask_param_delete,
        ))

    # ── Partition and Output ──────────────────────────────────────────────────

    def _build_partition_and_output(self) -> QWidget:
        self.layoutWidget = QWidget()
        self.verticalLayout = QVBoxLayout(self.layoutWidget)
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.addWidget(self._build_partition(), 1)
        self.verticalLayout.addWidget(rule())
        self.verticalLayout.addWidget(self._build_output())
        return self.layoutWidget

    def _build_partition(self) -> QWidget:
        self.groupBox_3 = Section("Partition", level=1, margins=SECTION_MARGINS)

        # holds for every tab, so it is beside the title; the controller adds the
        # number of groups to its text, which has room to grow here
        self.checkBox_use_groupindex_for_subpartition = QCheckBox(
            "Use group-index for sub-partitions"
        )
        self.groupBox_3.header.addWidget(self.checkBox_use_groupindex_for_subpartition)

        # one tab per pair of axes; _PARTITION_TABS in the controller names them.
        # Each has a coarse (dynamic) and a fine (static) number of bins per axis.
        self.tabWidget = _tabs()
        self._tab_qphi()
        self._tab_xy()
        self._tab_ellipse()
        self._tab_general()
        self.groupBox_3.body.addWidget(self.tabWidget)
        self.groupBox_3.body.addStretch(1)

        self.btn_compute_qpartition = primary(_button("Compute Partition"))
        self.groupBox_3.body.addLayout(_row(None, self.btn_compute_qpartition))
        return self.groupBox_3

    def _tab_qphi(self) -> None:
        self.tab_9, layout = _page(self.tabWidget, "q-phi")
        self.sb_sqnum = _spin(2, 9999, 360)
        self.sb_dqnum = _spin(1, 999, 36)
        self.partition_style = Combo(["linear", "logarithmic"])
        self.sb_spnum = _spin(1, 9999, 1)
        self.sb_dpnum = _spin(1, 999, 1)
        self.doubleSpinBox_phi_offset = _dspin(-180.0, 180.0, 0.0)
        self.spinBox_symmetry_fold = _spin(1, 12, 1)

        self.gridLayout_6 = _grid()
        _column_heads(self.gridLayout_6, 0, {1: "Static", 2: "Dynamic", 3: "Spacing"})
        self.gridLayout_6.addWidget(field_label("q"), 1, 0)
        self.gridLayout_6.addWidget(self.sb_sqnum, 1, 1)
        self.gridLayout_6.addWidget(self.sb_dqnum, 1, 2)
        self.gridLayout_6.addWidget(self.partition_style, 1, 3)
        self.gridLayout_6.addWidget(field_label("phi"), 2, 0)
        self.gridLayout_6.addWidget(self.sb_spnum, 2, 1)
        self.gridLayout_6.addWidget(self.sb_dpnum, 2, 2)
        self.gridLayout_6.addWidget(field_label("phi offset (deg)"), 3, 0)
        self.gridLayout_6.addWidget(self.doubleSpinBox_phi_offset, 3, 1)
        self.gridLayout_6.addWidget(
            field_label("Symmetry"), 3, 2,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        self.gridLayout_6.addWidget(self.spinBox_symmetry_fold, 3, 3)
        _even_columns(self.gridLayout_6)
        self.gridLayout_6.setColumnMinimumWidth(0, _partition_label_width())
        layout.addLayout(self.gridLayout_6)
        layout.addStretch(1)

    def _bin_grid(self, layout: QVBoxLayout, rows) -> QGridLayout:
        """Static and dynamic bin numbers of two axes: rows of (name, static, dynamic)."""
        grid = _grid()
        _column_heads(grid, 0, {1: "Static", 2: "Dynamic"})
        for row, (name, static, dynamic) in enumerate(rows, start=1):
            grid.addWidget(field_label(name), row, 0)
            grid.addWidget(static, row, 1)
            grid.addWidget(dynamic, row, 2)
        # a third column as in the q-phi tab (its Spacing). An empty column, or
        # one of a spacer, has no gap before it: the two others would be that
        # much wider, and Dynamic not where it is in the q-phi tab
        grid.addWidget(QWidget(), 1, 3)
        _even_columns(grid)
        grid.setColumnMinimumWidth(0, _partition_label_width())
        layout.addLayout(grid)
        layout.addStretch(1)
        return grid

    def _tab_xy(self) -> None:
        self.tab_10, layout = _page(self.tabWidget, "xy-mesh")
        self.sb_sxnum = _spin(1, 9999, 6)
        self.sb_dxnum = _spin(1, 999, 1)
        self.sb_synum = _spin(1, 9999, 8)
        self.sb_dynum = _spin(1, 999, 1)
        self.gridLayout_33 = self._bin_grid(layout, (
            ("x", self.sb_sxnum, self.sb_dxnum),
            ("y", self.sb_synum, self.sb_dynum),
        ))

    def _tab_ellipse(self) -> None:
        self.tab, layout = _page(self.tabWidget, "ellipse")
        self.sb_sxnum_2 = _spin(1, 9999, 6)
        self.sb_dxnum_2 = _spin(1, 999, 1)
        self.sb_synum_2 = _spin(1, 9999, 8)
        self.sb_dynum_2 = _spin(1, 999, 1)
        self.gridLayout_35 = self._bin_grid(layout, (
            ("radial", self.sb_sxnum_2, self.sb_dxnum_2),
            ("azimuthal", self.sb_synum_2, self.sb_dynum_2),
        ))

    def _tab_general(self) -> None:
        self.tab_8, layout = _page(self.tabWidget, "general (GIXS)")
        self.comboBox_partition_mapname0 = Combo(width=90)
        self.sb_partition_sn0 = _spin(2, 9999, 360)
        self.sb_partition_dn0 = _spin(1, 999, 36)
        self.comboBox_partition_style0 = Combo(["Linear", "Logarithmic"])
        self.comboBox_partition_mapname1 = Combo(width=90)
        self.sb_partition_sn1 = _spin(1, 9999, 1)
        self.sb_partition_dn1 = _spin(1, 999, 1)
        self.comboBox_partition_style1 = Combo(["Linear", "Logarithmic"])

        self.gridLayout_30 = _grid()
        _column_heads(self.gridLayout_30, 0, {0: "Map", 1: "Static", 2: "Dynamic", 3: "Spacing"})
        for row, widgets in enumerate((
            (self.comboBox_partition_mapname0, self.sb_partition_sn0,
             self.sb_partition_dn0, self.comboBox_partition_style0),
            (self.comboBox_partition_mapname1, self.sb_partition_sn1,
             self.sb_partition_dn1, self.comboBox_partition_style1),
        ), start=1):
            for column, widget in enumerate(widgets):
                self.gridLayout_30.addWidget(widget, row, column)
        for column in range(4):
            self.gridLayout_30.setColumnStretch(column, 1)
        layout.addLayout(self.gridLayout_30)
        layout.addStretch(1)

    def _build_output(self) -> QWidget:
        self.groupBox_6 = Section("Output", level=1, margins=(PAD, 6, PAD, 6))
        self.label_47 = field_label("Format")
        self.comboBox_output_type = Combo(["Nexus-XPCS", "Mask-Only"])
        self.pushButton = primary(_button("Save"))          # saves the mask or the partition
        header = self.groupBox_6.header
        header.addWidget(self.label_47)
        header.addWidget(self.comboBox_output_type)
        header.addWidget(self.pushButton)
        return self.groupBox_6

    # ── the image ─────────────────────────────────────────────────────────────

    def _build_image_panel(self) -> QWidget:
        self.groupBox_5 = frame("panel")
        self.groupBox_5.setMinimumWidth(300)
        layout = QVBoxLayout(self.groupBox_5)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_image_toolbar())

        self.mp1 = ImageViewROI()
        self.mp1.setMinimumWidth(200)
        self.mp1.setSizePolicy(Policy.Expanding, Policy.Expanding)
        layout.addWidget(self.mp1, 1)

        # what is under the cursor: pixel, q, angles and value
        bar = frame("readoutBar")
        bar.setFixedHeight(theme.CONTROL_H)
        self.infobar = QLabel("Move the mouse over the image to read a pixel")
        self.infobar.setObjectName("readout")
        self.infobar.setFont(theme.font(12, numbers=True))
        self.infobar.setSizePolicy(Policy.Ignored, Policy.Preferred)
        self.infobar.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        readout = _row(self.infobar)
        readout.setContentsMargins(PAD, 0, PAD, 0)
        bar.setLayout(readout)
        layout.addWidget(bar)
        return self.groupBox_5

    def _build_image_toolbar(self) -> QFrame:
        self.groupBox_4 = frame("toolbar")

        # what is shown, and how
        self.label_6 = field_label("Target")
        self.plot_index = Combo([
            "rawdata", "rawdata * mask", "scattering", "scattering * mask", "mask",
            "dynamic_q_partition", "static_q_partition", "preview",
        ])
        self.plot_center = QCheckBox("Center")
        self.plot_center.setChecked(True)
        self.checkBox_showxy = QCheckBox("Cursor XY")
        self.checkBox_showxy.setChecked(True)
        self.plot_log = QCheckBox("Log scale")
        self.plot_log.setChecked(True)
        self.label_45 = field_label("Colormap")
        self.plot_cmap = Combo([
            "jet", "cool", "ocean", "prism", "coolwarm", "seismic", "gray",
            "viridis", "inferno", "plasma", "magma",
        ])
        # no button to draw the image again: each of these acts by itself
        display = FlowLayout(spacing=8)
        for widget in (
            self.label_6, self.plot_index, rule(vertical=True),
            self.plot_center, self.checkBox_showxy, self.plot_log, rule(vertical=True),
            self.label_45, self.plot_cmap,
        ):
            display.addWidget(widget)

        # the raw frames, for the files that can be read frame by frame
        self.label_frame = field_label("Frame")
        self.horizontalSlider_frame = QSlider(Qt.Orientation.Horizontal)
        self.spinBox_current_frame = _spin(0, 99, 0, digits=6)
        self.label_average = field_label("Average")
        self.spinBox_frame_average = _spin(1, 2500, 1)
        frames = _row(
            self.label_frame, self.horizontalSlider_frame, self.spinBox_current_frame, 8,
            self.label_average, self.spinBox_frame_average, spacing=8,
        )
        frames.setStretch(1, 1)

        layout = QVBoxLayout(self.groupBox_4)
        layout.setContentsMargins(PAD, 8, PAD, 8)
        layout.setSpacing(6)
        layout.addLayout(display)
        layout.addLayout(frames)
        return self.groupBox_4
