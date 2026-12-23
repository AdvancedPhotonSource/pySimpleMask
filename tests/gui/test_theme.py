# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The look of the GUI: the theme (gui/view/theme.py), its widgets (kit.py) and
what the hand-written view (ui_mask.py) owes the controller."""

import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pyqtgraph as pg
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtWidgets import QApplication

from pysimplemask.gui.control.main_window import SimpleMaskGUI
from pysimplemask.gui.view import kit, theme


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


# ── theme ─────────────────────────────────────────────────────────────────────

def test_the_window_gives_the_application_the_theme(qapp):
    SimpleMaskGUI()

    assert qapp.property("pysimplemask_theme")
    assert qapp.styleSheet() == theme.stylesheet()
    assert qapp.font().family() == theme.family()


def test_apply_theme_is_done_once(qapp):
    theme.apply_theme(qapp)
    qapp.setStyleSheet("")                  # as another part of an application might

    theme.apply_theme(qapp)

    assert qapp.styleSheet() == ""          # not put back: the theme was applied before
    qapp.setStyleSheet(theme.stylesheet())


def test_the_bundled_font_is_the_interface_font(qapp):
    """Qt's font loader takes TrueType, not WOFF2: a font it cannot read would
    leave the window in the platform's font without a word."""
    assert theme.family() == "Inter"


def test_the_font_has_the_weights_the_style_sheet_asks_for(qapp):
    """Titles, the current tab and the primary button are told apart by their
    weight. A variable font gave them all the regular one: the style sheet's
    font-weight needs a file per weight."""
    from PySide6.QtGui import QFontDatabase, QFontInfo

    asked = {int(w) for w in re.findall(r"font-weight:\s*(\d+)", theme.stylesheet())}
    assert asked and asked <= {400, 500, 600, 700}

    theme.family()
    weights = {
        QFontDatabase.weight("Inter", style) for style in QFontDatabase.styles("Inter")
    }
    assert asked <= weights
    for weight in sorted(asked):
        assert QFontInfo(theme.font(13, weight)).weight() == weight


def test_the_font_has_a_point_size(qapp):
    """pyqtgraph's parameter tree makes the fonts of its groups from the point
    size of the widget's font; a font sized in pixels has none (-1)."""
    assert theme.font().pointSizeF() > 0


def test_every_image_of_the_style_sheet_is_a_file(qapp):
    images = re.findall(r'url\("([^"]+)"\)', theme.stylesheet())

    assert images
    for path in images:
        assert os.path.isfile(path), path


def test_repolish_shows_a_changed_primary_button(qapp):
    """The style sheet selects on the ``primary`` property, which Qt reads only
    when it polishes the widget."""
    theme.apply_theme(qapp)
    button = QtWidgets.QPushButton("Apply")
    plain = button.palette().color(button.foregroundRole()).name()

    kit.set_primary(button, True)
    assert button.property("primary") is True
    kit.set_primary(button, False)
    assert button.property("primary") is False
    assert button.palette().color(button.foregroundRole()).name() == plain


# ── kit ───────────────────────────────────────────────────────────────────────

def test_section_has_a_title_like_a_group_box(qapp):
    section = kit.Section("Mask", level=1)
    assert section.title() == "Mask"

    section.setTitle("Partition")

    assert section.title() == "Partition"
    child = QtWidgets.QPushButton("Evaluate")
    section.body.addWidget(child)
    assert child.parentWidget() is section      # no wrapper between: the tests look for it


def test_flow_layout_wraps_instead_of_asking_for_width(qapp):
    """The left column is as wide as its widest line: a line that wraps does
    not widen it."""
    host = QtWidgets.QWidget()
    flow = kit.FlowLayout(host, spacing=6)
    buttons = [QtWidgets.QPushButton(text) for text in ("Swap X-Y", "Goto Maximal", "Find Center")]
    for button in buttons:
        button.setFixedSize(100, 26)
        flow.addWidget(button)

    assert flow.minimumSize().width() == 100            # its widest item, not their sum
    assert flow.sizeHint().width() == 3 * 100 + 2 * 6   # on one line when there is room
    assert flow.heightForWidth(400) == 26
    assert flow.heightForWidth(250) > 26                # the third goes to a second line
    assert flow.heightForWidth(250) < flow.heightForWidth(120)


def test_flow_layout_centers_a_label_that_comes_first(qapp):
    """A name before its controls ("Beam center", "Target") is on their
    center line; it used to sit at the top of the line, the height of which
    was not known when the first item was placed."""
    host = QtWidgets.QWidget()
    flow = kit.FlowLayout(host, spacing=6)
    label, button = QtWidgets.QLabel("Beam center"), QtWidgets.QPushButton("Swap X-Y")
    label.setFixedSize(80, 16)
    button.setFixedSize(100, 26)
    flow.addWidget(label)
    flow.addWidget(button)

    flow.setGeometry(QtCore.QRect(0, 0, 400, 26))

    assert label.geometry().center().y() == button.geometry().center().y()
    assert label.geometry().top() == 5


def test_flow_layout_leaves_out_hidden_widgets(qapp):
    host = QtWidgets.QWidget()
    flow = kit.FlowLayout(host, spacing=6)
    shown, hidden = QtWidgets.QPushButton("a"), QtWidgets.QPushButton("b")
    for button in (shown, hidden):
        button.setFixedSize(100, 26)
        flow.addWidget(button)
    host.show()
    hidden.hide()

    assert flow.sizeHint().width() == 100


def test_splitter_keeps_its_handle_width_when_a_state_is_restored(qapp):
    """A saved state holds the handle width of the splitter that saved it."""
    old = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
    new = kit.Splitter(QtCore.Qt.Orientation.Horizontal)
    for splitter in (old, new):
        splitter.addWidget(QtWidgets.QWidget())
        splitter.addWidget(QtWidgets.QWidget())
    old.setHandleWidth(17)

    assert new.restoreState(old.saveState())

    assert new.handleWidth() == kit.Splitter.HANDLE


def test_combo_can_be_narrower_than_its_longest_item(qapp):
    long_item = "median_absolute_deviation_of_the_group"
    plain = QtWidgets.QComboBox()
    plain.addItem(long_item)
    narrow = kit.Combo([long_item], width=110)

    assert narrow.minimumSizeHint().width() < plain.minimumSizeHint().width()
    assert narrow.minimumWidth() == 110


def test_legend_above_is_over_the_plot_not_on_the_curves(qapp):
    """The outlier plot is small: a legend in its view box covers the curves."""
    widget = pg.PlotWidget()
    plot = widget.getPlotItem()

    legend = theme.legend_above(plot)

    assert legend.parentItem() is plot              # a legend of addLegend is in the view box
    assert plot.layout.getContentsMargins()[1] == theme.LEGEND_H
    assert theme.legend_above(plot) is legend       # made once: Evaluate calls it every time
    for name in ("average_ref", "cutoff", "maximum value"):
        plot.plot([0, 1], [0, 1], name=name)
    assert legend.layout.rowCount() == 1            # the three names on one line


def test_the_histogram_of_the_image_has_the_colors_of_the_app(qapp):
    gui = SimpleMaskGUI()
    hist = gui.mp1.ui.histogram.item

    assert hist.region.lines[0].pen.color().name() == theme.TOKENS.accent
    assert hist.region.brush.color().name() == theme.TOKENS.accent


# ── the view ──────────────────────────────────────────────────────────────────

def test_the_actions_of_the_mask_section_take_turns_as_primary(qapp):
    """The accent is on the step to take: Evaluate, then Apply, and never on both."""
    gui = SimpleMaskGUI()
    evaluate, apply_ = gui.btn_mask_evaluate, gui.btn_mask_apply

    assert evaluate.property("primary") and not apply_.property("primary")
    gui._set_apply_state(True)
    assert apply_.property("primary") and not evaluate.property("primary")
    gui._set_apply_state(False)
    assert evaluate.property("primary") and not apply_.property("primary")
    assert evaluate.minimumWidth() == apply_.minimumWidth()


def test_tabs_keep_the_weight_of_their_name_when_current(qapp):
    """A current tab in a heavier weight is wider than the room Qt gives it:
    the names shifted and were cut when the tab changed."""
    sheet = theme.stylesheet()
    selected = sheet[sheet.index("QTabBar::tab:selected"):]
    selected = selected[: selected.index("}}") if "}}" in selected else selected.index("}")]

    assert "font-weight" not in selected
    gui = SimpleMaskGUI()
    bar = gui.MaskWidget.tabBar()
    widths = [bar.tabRect(i).width() for i in range(bar.count())]
    gui.MaskWidget.setCurrentIndex(bar.count() - 1)
    qapp.processEvents()
    assert [bar.tabRect(i).width() for i in range(bar.count())] == widths


def test_partition_tabs_keep_their_columns_in_place(qapp):
    """Static and Dynamic are at the same place in the q-phi, xy-mesh and
    ellipse tabs, and the phi offset and symmetry are on those columns."""
    gui = SimpleMaskGUI()
    gui.show()
    qapp.processEvents()
    lefts = set()
    for page, static, dynamic in ((0, gui.sb_sqnum, gui.sb_dqnum),
                                  (1, gui.sb_sxnum, gui.sb_dxnum),
                                  (2, gui.sb_sxnum_2, gui.sb_dxnum_2)):
        gui.tabWidget.setCurrentIndex(page)
        qapp.processEvents()
        lefts.add((static.x(), dynamic.x()))
    assert len(lefts) == 1

    gui.tabWidget.setCurrentIndex(0)
    qapp.processEvents()
    assert gui.doubleSpinBox_phi_offset.x() == gui.sb_sqnum.x()
    assert gui.spinBox_symmetry_fold.x() == gui.partition_style.x()

def test_the_image_is_still_a_pyqtgraph_image_view(qapp):
    gui = SimpleMaskGUI()

    assert isinstance(gui.mp1, pg.ImageView)
    # its ROI and Menu buttons have no use in this window
    assert gui.mp1.ui.roiBtn.isHidden()
    assert gui.mp1.ui.menuBtn.isHidden()


def test_widgets_of_the_view_are_named_after_their_attribute(qapp):
    """The view is written by hand: a widget is found (by findChild, in a
    debugger) under the name the controller uses for it. The image view too,
    which pyqtgraph names "Form"."""
    gui = SimpleMaskGUI()

    for name in ("btn_load", "MaskWidget", "splitter_2", "scrollArea_left",
                 "metadata_tree", "tableView", "mp1", "statusbar"):
        assert getattr(gui, name).objectName() == name


def test_the_status_line_is_in_the_top_bar(qapp):
    """The window has no status bar at its bottom; the messages are shown
    beside the name, by the same QStatusBar the controller writes to."""
    gui = SimpleMaskGUI()

    assert isinstance(gui.statusbar, QtWidgets.QStatusBar)
    assert gui.statusbar.parentWidget().objectName() == "topbar"
    gui.statusbar.showMessage("data is loaded")
    assert gui.statusbar.currentMessage() == "data is loaded"


def test_spin_boxes_have_room_for_their_longest_number(qapp):
    """A styled spin box is given its width here (Qt asks for far more than
    the number needs), so that width must hold the number."""
    gui = SimpleMaskGUI()
    gui.show()
    qapp.processEvents()

    for page in range(gui.MaskWidget.count()):
        gui.MaskWidget.setCurrentIndex(page)
        qapp.processEvents()
        for box in gui.MaskWidget.currentWidget().findChildren(QtWidgets.QAbstractSpinBox):
            if not isinstance(box, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
                continue
            edit = box.lineEdit()
            longest = max(
                edit.fontMetrics().horizontalAdvance(box.textFromValue(value))
                for value in (box.minimum(), box.maximum())
            )
            assert edit.width() >= longest, box.objectName()
