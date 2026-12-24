# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The look of the desktop app: design tokens, the Qt style sheet, the font and plot styling.

The tokens are those of gixsu's desktop app: warm paper greys, one blue accent
kept for primary actions, selection and focus, a red for errors, and Inter as
the interface font (the subset in ``resources/``). Everything that draws takes
its colors from :data:`TOKENS`.

:func:`apply_theme` gives a QApplication the look. The main window calls it
before it builds its widgets, so the app looks the same however it is started
(``pysimplemask``, a test, a script).
"""

from dataclasses import dataclass
from pathlib import Path

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = [
    "CONTROL_H",
    "SERIES",
    "TOKENS",
    "Tokens",
    "apply_theme",
    "font",
    "pen",
    "repolish",
    "resource",
    "style_axis",
    "style_plot",
]


@dataclass(frozen=True)
class Tokens:
    """Colors of the app (hex)."""

    surface: str = "#ffffff"          # panels
    surface_2: str = "#f7f6f3"        # the window behind the panels, headers
    surface_3: str = "#efeee9"        # pressed
    surface_alt: str = "#fbfaf8"      # every other row of a list
    line: str = "#e5e4df"             # separators
    line_soft: str = "#efeee9"        # between table rows
    line_strong: str = "#d2d0c9"      # control borders
    line_hover: str = "#bdbbb3"
    ink: str = "#1f1f1d"
    ink_2: str = "#4b4a46"
    muted: str = "#77766f"
    faint: str = "#a3a29b"
    accent: str = "#2a78d6"
    accent_hover: str = "#1f68c0"
    accent_pressed: str = "#1a5aa8"
    accent_soft: str = "#e8f0fb"
    accent_disabled: str = "#a9c6ec"
    danger: str = "#c43d3d"
    grip: str = "#cfcdc6"
    scroll: str = "#cdcbc4"
    brand: str = "#0b2559"            # the name in the top bar


TOKENS = Tokens()
CONTROL_H = 26      # inputs, combo boxes and buttons (px)
RADIUS = 6
FONT_PX = 13

# categorical series colors in a fixed order (validated for color-vision
# deficiency as ordered); a color follows what it draws, never its rank
SERIES = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100",
    "#e87ba4", "#008300", "#4a3aa7", "#e34948",
)

_RESOURCES = Path(__file__).resolve().parents[2] / "resources"
_THEMED = "pysimplemask_theme"      # property of a QApplication that has the look
_family = None                      # the interface font family, once loaded
# Inter, one file per weight the style sheet asks for. Not the variable font
# they were made from: a style sheet's font-weight does not reach the weight
# axis of a variable font (every title, tab and button was drawn regular).
_INTER_FILES = ("inter-regular.ttf", "inter-medium.ttf", "inter-semibold.ttf", "inter-bold.ttf")


def resource(name: str) -> str:
    """Path of a file in ``pysimplemask/resources``, with forward slashes (for a style sheet)."""
    return (_RESOURCES / name).as_posix()


# ── font ──────────────────────────────────────────────────────────────────────

def _load_inter() -> str | None:
    """Inter (the subset in ``resources``, a file per weight): its family name,
    or None when a file or the platform's font loader is not there."""
    name = None
    for file in _INTER_FILES:
        path = _RESOURCES / file
        font_id = QtGui.QFontDatabase.addApplicationFont(str(path)) if path.is_file() else -1
        families = QtGui.QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        if not families:
            return None
        name = name or families[0]
    return name


def family() -> str:
    """The interface font family (Inter, or the platform's interface font)."""
    global _family
    if _family is None:
        _family = _load_inter() or QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.GeneralFont
        ).family()
    return _family


def _points(size_px: float) -> float:
    """``size_px`` pixels in points, on the screen the app is on."""
    screen = QtGui.QGuiApplication.primaryScreen()
    dpi = screen.logicalDotsPerInch() if screen is not None else 96.0
    return size_px * 72.0 / (dpi or 96.0)


def font(size: float = FONT_PX, weight: int = 400, *, numbers: bool = False) -> QtGui.QFont:
    """The interface font at ``size`` px; ``numbers``: tabular figures, for numbers that change in place."""
    f = QtGui.QFont(family())
    # given in points: pyqtgraph's parameter tree makes its fonts from the point
    # size of this one, which a font sized in pixels does not have
    f.setPointSizeF(max(_points(size), 1.0))
    f.setWeight(QtGui.QFont.Weight(weight))
    if numbers:
        try:
            f.setFeature(QtGui.QFont.Tag("tnum"), 1)
        except (AttributeError, TypeError):     # Qt < 6.7
            pass
    return f


# ── the style sheet ───────────────────────────────────────────────────────────

def stylesheet(t: Tokens = TOKENS) -> str:
    h = CONTROL_H
    inner = h - 2                         # a control's height inside its 1 px border
    check = resource("ui-check.svg")
    radio = resource("ui-radio.svg")
    down = resource("ui-chevron-down.svg")
    up = resource("ui-chevron-up.svg")
    return f"""
QMainWindow, QDialog, QWidget#app {{ background: {t.surface_2}; }}
QFrame#panel, QFrame#topbar, QFrame#toolbar, QFrame#readoutBar {{ background: {t.surface}; }}
QFrame#topbar, QFrame#toolbar {{ border: none; border-bottom: 1px solid {t.line}; }}
QFrame#readoutBar {{ border: none; border-top: 1px solid {t.line}; }}
QScrollArea {{ border: none; background: transparent; }}
QLabel {{ background: transparent; }}
QToolTip {{ background: {t.ink}; color: #ffffff; border: none; padding: 4px 7px; }}

/* text */
QLabel#brand {{ color: {t.brand}; font-size: 14px; font-weight: 700; }}
QLabel#dataset {{ color: {t.ink}; font-weight: 600; }}
QLabel#muted, QLabel#hint {{ color: {t.muted}; font-size: 12px; }}
QLabel#fieldLabel {{ color: {t.ink_2}; }}
QLabel#fieldLabel:disabled, QLabel#hint:disabled {{ color: {t.faint}; }}
QLabel#sectionTitle {{ color: {t.ink}; font-size: 14px; font-weight: 600; }}
QLabel#subTitle {{ color: {t.ink_2}; font-size: 12px; font-weight: 600; }}
QLabel#sectionTitle:disabled, QLabel#subTitle:disabled {{ color: {t.faint}; }}
QLabel#readout {{ color: {t.ink_2}; font-size: 12px; }}
QFrame#rule {{ background: {t.line}; border: none; }}

/* buttons */
QPushButton {{
    min-height: {inner}px; padding: 0 12px; border: 1px solid {t.line_strong}; border-radius: {RADIUS}px;
    background: {t.surface}; color: {t.ink}; font-weight: 500;
}}
QPushButton:hover {{ background: {t.surface_2}; border-color: {t.line_hover}; }}
QPushButton:pressed {{ background: {t.surface_3}; }}
QPushButton:focus {{ border-color: {t.accent}; }}
QPushButton:disabled {{ color: {t.faint}; background: {t.surface}; border-color: {t.line}; }}
QPushButton[primary="true"] {{ background: {t.accent}; border-color: {t.accent}; color: #ffffff; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[primary="true"]:pressed {{ background: {t.accent_pressed}; }}
QPushButton[primary="true"]:focus {{ border-color: {t.accent_pressed}; }}
QPushButton[primary="true"]:disabled {{
    background: {t.accent_disabled}; border-color: {t.accent_disabled}; color: #ffffff;
}}
QPushButton[quiet="true"] {{ border-color: transparent; background: transparent; color: {t.ink_2}; padding: 0 8px; }}
QPushButton[quiet="true"]:hover {{ color: {t.ink}; background: {t.surface_2}; border-color: {t.line}; }}
QPushButton[quiet="true"]:pressed {{ background: {t.surface_3}; }}
QPushButton[quiet="true"]:disabled {{ color: {t.faint}; background: transparent; border-color: transparent; }}
/* the agent indicator of the top bar: muted while nothing is connected */
QPushButton[agent] {{ font-size: 12px; }}
QPushButton[agent="off"], QPushButton[agent="ready"] {{ color: {t.muted}; }}
QPushButton[agent="acting"] {{ color: {t.accent}; font-weight: 600; }}

/* inputs */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    min-height: {inner}px; border: 1px solid {t.line_strong}; border-radius: {RADIUS}px; padding: 0 7px;
    background: {t.surface}; color: {t.ink};
    selection-background-color: {t.accent_soft}; selection-color: {t.ink};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t.line_hover}; }}
QLineEdit:focus, QComboBox:focus, QComboBox:on, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t.accent}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {t.faint}; background: {t.surface_2}; border-color: {t.line};
}}
QLineEdit[readOnly="true"] {{ background: {t.surface_2}; }}
/* the chevron takes its own room beside the text, as the arrows of a spin box */
QComboBox {{ padding-right: 4px; }}
QComboBox::drop-down {{ border: none; width: 20px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url("{down}"); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{
    border: 1px solid {t.line_strong}; border-radius: 0; background: {t.surface}; padding: 3px; outline: none;
    selection-background-color: {t.accent_soft}; selection-color: {t.ink};
}}
/* the arrows take their own room beside the number: no padding for them */
QSpinBox, QDoubleSpinBox {{ padding-right: 2px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; width: 16px; border: none; border-left: 1px solid {t.line};
    background: transparent; margin-right: 1px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right; margin-top: 1px; border-top-right-radius: {RADIUS - 1}px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right; margin-bottom: 1px; border-bottom-right-radius: {RADIUS - 1}px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {t.surface_3}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{up}"); width: 8px; height: 8px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{down}"); width: 8px; height: 8px; }}

/* check boxes and radio buttons */
QCheckBox, QRadioButton {{ spacing: 6px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 14px; height: 14px; border: 1px solid {t.line_strong}; background: {t.surface};
}}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url("{check}"); }}
QRadioButton::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; image: url("{radio}"); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
    border-color: {t.line}; background: {t.surface_2};
}}
QCheckBox::indicator:checked:disabled {{ background: {t.accent_disabled}; border-color: {t.accent_disabled}; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {t.faint}; }}

/* the frame slider */
QSlider:horizontal {{ min-height: 20px; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {t.line}; }}
QSlider::sub-page:horizontal {{ border-radius: 2px; background: {t.accent}; }}
QSlider::sub-page:horizontal:disabled {{ background: {t.line_strong}; }}
QSlider::handle:horizontal {{
    width: 12px; height: 12px; margin: -5px 0; border-radius: 7px;
    background: #ffffff; border: 1px solid {t.accent};
}}
QSlider::handle:horizontal:hover {{ background: {t.accent_soft}; }}
QSlider::handle:horizontal:disabled {{ border-color: {t.line_strong}; background: {t.surface_2}; }}

/* tabs */
QTabWidget::pane {{ border: none; border-top: 1px solid {t.line}; background: {t.surface}; top: -1px; }}
QTabWidget::tab-bar {{ left: 0; }}
QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
/* a line runs under all the names (the pane draws the rest of it, to the
   right); the current name has the accent on that line */
QTabBar::tab {{
    padding: 5px 8px 6px 8px; margin: 0; border: none; border-bottom: 1px solid {t.line};
    background: transparent; color: {t.muted}; font-weight: 500;
}}
QTabBar::tab:hover {{ color: {t.ink}; }}
/* the same weight as the others: a heavier name is wider than its tab */
QTabBar::tab:selected {{ color: {t.ink}; padding-bottom: 5px; border-bottom: 2px solid {t.accent}; }}
QTabBar::tab:disabled {{ color: {t.faint}; }}
QTabBar QToolButton {{ background: {t.surface}; border: none; }}

/* tables, lists and trees */
QTableView, QListView, QTreeView {{
    border: 1px solid {t.line}; border-radius: {RADIUS}px; background: {t.surface};
    alternate-background-color: {t.surface_alt}; gridline-color: {t.line_soft};
    selection-background-color: {t.accent_soft}; selection-color: {t.ink}; outline: none;
}}
QTableView::item {{ padding: 0 4px; }}
QTableView::item:selected, QListView::item:selected {{ background: {t.accent_soft}; color: {t.ink}; }}
QHeaderView {{ background: {t.surface}; border: none; }}
QHeaderView::section {{
    background: {t.surface_2}; color: {t.ink_2}; font-weight: 500; font-size: 11px; border: none;
    border-bottom: 1px solid {t.line}; padding: 4px 3px;
}}
QTableCornerButton::section {{ background: {t.surface_2}; border: none; }}
/* the editors of a tree's rows (the metadata tree) keep the height of a row */
QTreeView QLineEdit, QTreeView QComboBox, QTreeView QSpinBox, QTreeView QDoubleSpinBox {{
    min-height: 0; border-radius: 3px; padding: 0 3px;
}}
/* pyqtgraph's number editor in the metadata tree is as high as its text: no
   frame, which would cut the text; the accent tint says it is being edited */
QTreeView QAbstractSpinBox {{
    min-height: 0; border: none; border-radius: 3px; padding: 0 2px;
    background: {t.accent_soft}; color: {t.ink};
    selection-background-color: {t.accent}; selection-color: {t.surface};
}}
QTreeView QAbstractSpinBox::up-button, QTreeView QAbstractSpinBox::down-button {{
    subcontrol-origin: border; width: 12px; border: none; background: transparent;
}}
QTreeView QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QTreeView QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QTreeView QAbstractSpinBox::up-arrow {{ image: url("{up}"); width: 7px; height: 7px; }}
QTreeView QAbstractSpinBox::down-arrow {{ image: url("{down}"); width: 7px; height: 7px; }}
QTreeView QPushButton {{ min-height: 0; padding: 0; border: none; background: transparent; }}
QTreeView QPushButton:hover {{ background: {t.surface_3}; }}

/* scroll bars: thin, no arrows */
QScrollBar:vertical {{ width: 10px; background: transparent; margin: 0; }}
QScrollBar:horizontal {{ height: 10px; background: transparent; margin: 0; }}
QScrollBar::handle {{ background: {t.scroll}; border-radius: 3px; margin: 2px; }}
QScrollBar::handle:vertical {{ min-height: 24px; }}
QScrollBar::handle:horizontal {{ min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.line_hover}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

/* the status line is in the top bar, not a bar of its own */
QStatusBar {{ background: transparent; border: none; color: {t.ink_2}; font-size: 12px; }}
QStatusBar::item {{ border: none; }}

QMenu {{ background: {t.surface}; border: 1px solid {t.line_strong}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px 5px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {t.accent_soft}; color: {t.ink}; }}
QMenu::item:disabled {{ color: {t.faint}; }}
"""


def _palette(t: Tokens) -> QtGui.QPalette:
    pal = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    for role, color in (
        (roles.Window, t.surface_2), (roles.Base, t.surface), (roles.AlternateBase, t.surface_alt),
        (roles.Text, t.ink), (roles.WindowText, t.ink), (roles.Button, t.surface),
        (roles.ButtonText, t.ink), (roles.Highlight, t.accent_soft), (roles.HighlightedText, t.ink),
        (roles.ToolTipBase, t.ink), (roles.ToolTipText, "#ffffff"), (roles.PlaceholderText, t.faint),
        (roles.Link, t.accent), (roles.Mid, t.line_strong), (roles.Midlight, t.line),
    ):
        pal.setColor(role, QtGui.QColor(color))
    disabled = QtGui.QPalette.ColorGroup.Disabled
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        pal.setColor(disabled, role, QtGui.QColor(t.faint))
    return pal


def apply_theme(app: QtWidgets.QApplication | None = None, t: Tokens = TOKENS) -> None:
    """Give ``app`` (default: the running QApplication) the look: Fusion with the
    app's palette, font and style sheet, and pyqtgraph's colors. Done once per
    application; call it before the widgets are made."""
    app = app or QtWidgets.QApplication.instance()
    if app is None or app.property(_THEMED):
        return
    app.setStyle("Fusion")
    app.setPalette(_palette(t))
    app.setFont(font())
    app.setStyleSheet(stylesheet(t))
    pg.setConfigOptions(antialias=True, background=t.surface, foreground=t.ink_2)
    app.setProperty(_THEMED, True)


def repolish(widget: QtWidgets.QWidget) -> None:
    """Have the style sheet look at ``widget`` again, after a property its rules
    select on (``primary``) changed."""
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


# ── plots ─────────────────────────────────────────────────────────────────────

def pen(color: str, width: float = 1.5, style=QtCore.Qt.PenStyle.SolidLine) -> QtGui.QPen:
    p = pg.mkPen(color=color, width=width, style=style)
    p.setCosmetic(True)
    return p


def style_axis(axis: pg.AxisItem, tick_px: float = 11, t: Tokens = TOKENS) -> None:
    """An axis with a muted line and ink numbers of ``tick_px`` px."""
    axis.setPen(pen(t.muted, 1))
    axis.setTextPen(pg.mkPen(t.ink_2))
    axis.setStyle(tickFont=font(tick_px, numbers=True))


def axis_label_style(t: Tokens = TOKENS) -> dict[str, str]:
    """The style of the name of an axis: ``plot.setLabel("left", text, **axis_label_style())``."""
    return {"font-size": "11px", "color": t.ink_2}


LEGEND_H = 22       # the line a legend_above() takes over its plot (px)


def legend_above(plot: pg.PlotItem, columns: int = 3, t: Tokens = TOKENS) -> pg.LegendItem:
    """The legend of ``plot`` as one line over the plot, at the right: in a
    small plot a legend inside covers the curves it names."""
    if plot.legend is None:
        legend = plot.addLegend(
            offset=(-2, 1), colCount=columns, frame=False,      # at the top right
            labelTextSize="11px", labelTextColor=t.ink_2, horSpacing=14,
        )
        legend.setParentItem(plot)      # not its view box, which clips to the axes
        left, _top, right, bottom = plot.layout.getContentsMargins()
        plot.layout.setContentsMargins(left, LEGEND_H, right, bottom)
    return plot.legend


def style_image_histogram(hist: pg.HistogramLUTItem, t: Tokens = TOKENS) -> None:
    """The histogram beside an image in the app's colors: grey counts, the
    levels as an accent band (pyqtgraph's are two blues of its own)."""
    style_axis(hist.axis, t=t)
    hist.fillHistogram(True, color=QtGui.QColor(t.line_strong))
    hist.plot.setPen(pen(t.faint, 1))
    band = QtGui.QColor(t.accent)
    band.setAlpha(34)
    hover = QtGui.QColor(t.accent)
    hover.setAlpha(60)
    hist.region.setBrush(band)
    hist.region.setHoverBrush(hover)
    for line in hist.region.lines:
        line.setPen(pen(t.accent, 1))
        line.setHoverPen(pen(t.accent, 2.5))


def style_plot(plot: pg.PlotItem, t: Tokens = TOKENS) -> pg.PlotItem:
    """The axes of ``plot`` in the app's colors and font, with room at the top
    and right for the number of the last tick."""
    for name in ("left", "bottom", "right", "top"):
        style_axis(plot.getAxis(name), t=t)
    plot.layout.setContentsMargins(2, 8, 10, 2)
    return plot
