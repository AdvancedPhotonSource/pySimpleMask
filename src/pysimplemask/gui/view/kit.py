# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The building blocks of the window: labels, rules, sections, a wrapping layout
and a splitter with grips. No pySimpleMask logic here; the look of each block is
in :mod:`pysimplemask.gui.view.theme`."""

from PySide6 import QtCore, QtGui, QtWidgets

from pysimplemask.gui.view import theme

__all__ = [
    "Combo",
    "FlowLayout",
    "Section",
    "Splitter",
    "field_label",
    "frame",
    "hint",
    "primary",
    "quiet",
    "rule",
    "set_primary",
]

Policy = QtWidgets.QSizePolicy.Policy


# ── labels, rules and frames ──────────────────────────────────────────────────

def field_label(text: str, parent=None) -> QtWidgets.QLabel:
    """The label of a control."""
    label = QtWidgets.QLabel(text, parent)
    label.setObjectName("fieldLabel")
    return label


def hint(text: str = "", parent=None) -> QtWidgets.QLabel:
    """Muted help text."""
    label = QtWidgets.QLabel(text, parent)
    label.setObjectName("hint")
    return label


def rule(vertical: bool = False, length: int = 16) -> QtWidgets.QFrame:
    """A thin line between groups of controls."""
    line = QtWidgets.QFrame()
    line.setObjectName("rule")
    if vertical:
        line.setFixedSize(1, length)
    else:
        line.setFixedHeight(1)
    return line


def frame(name: str, parent=None) -> QtWidgets.QFrame:
    """A plain frame that the style sheet colors by its name ("panel", "toolbar", ...)."""
    widget = QtWidgets.QFrame(parent)
    widget.setObjectName(name)
    return widget


# ── buttons ───────────────────────────────────────────────────────────────────

def set_primary(button: QtWidgets.QAbstractButton, on: bool = True) -> None:
    """Show ``button`` as the action to take now (the accent color), or as any other button."""
    if bool(button.property("primary")) != bool(on):
        button.setProperty("primary", bool(on))
        theme.repolish(button)


def primary(button: QtWidgets.QAbstractButton) -> QtWidgets.QAbstractButton:
    button.setProperty("primary", True)
    return button


def quiet(button: QtWidgets.QAbstractButton) -> QtWidgets.QAbstractButton:
    """A button without a border until the mouse is over it (secondary actions)."""
    button.setProperty("quiet", True)
    return button


class Combo(QtWidgets.QComboBox):
    """A combo box that may be narrower than its longest item (``width``: the
    least it is given, in px); its popup still shows every item whole."""

    def __init__(self, items=(), parent=None, *, width: int | None = None):
        super().__init__(parent)
        self.addItems([str(item) for item in items])
        if width is not None:
            self.setMinimumContentsLength(1)
            self.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            self.setMinimumWidth(width)

    def paintEvent(self, _event) -> None:               # noqa: N802 — Qt API
        """As QComboBox, but a name too long for the box ends in an ellipsis
        (Qt cuts it off in the middle of a letter)."""
        style = QtWidgets.QStyle
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(style.ComplexControl.CC_ComboBox, option)
        field = self.style().subControlRect(
            style.ComplexControl.CC_ComboBox, option, style.SubControl.SC_ComboBoxEditField, self
        )
        option.currentText = self.fontMetrics().elidedText(
            option.currentText, QtCore.Qt.TextElideMode.ElideRight, field.width()
        )
        painter.drawControl(style.ControlElement.CE_ComboBoxLabel, option)

    def showPopup(self) -> None:                        # noqa: N802 — Qt API
        view = self.view()
        bar = view.verticalScrollBar().sizeHint().width() if self.count() > self.maxVisibleItems() else 0
        view.setMinimumWidth(view.sizeHintForColumn(0) + 2 * view.frameWidth() + bar + 8)
        super().showPopup()


# ── sections ──────────────────────────────────────────────────────────────────

class Section(QtWidgets.QWidget):
    """A titled part of a panel: its title, then what is put in :attr:`body`.

    ``level`` 1 is a part of the window (Input, Mask, ...), 2 a group within one;
    a section without a title is a plain group. The widgets of a section are its
    direct children.
    """

    def __init__(self, title: str = "", parent=None, *, level: int = 2, margins=(0, 0, 0, 0)):
        super().__init__(parent)
        self._title = QtWidgets.QLabel(title, self)
        self._title.setObjectName("sectionTitle" if level == 1 else "subTitle")
        self._title.setVisible(bool(title))
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(*margins)
        outer.setSpacing(4)
        self.header = QtWidgets.QHBoxLayout()      # the title; a section may add an action at its right
        self.header.setContentsMargins(0, 0, 0, 0)
        self.header.setSpacing(6)
        self.header.addWidget(self._title, 1)
        outer.addLayout(self.header)
        self.body = QtWidgets.QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(6)
        outer.addLayout(self.body, 1)

    def title(self) -> str:
        return self._title.text()

    def setTitle(self, title: str) -> None:      # noqa: N802 — as QGroupBox
        self._title.setText(title)
        self._title.setVisible(bool(title))


# ── layout ────────────────────────────────────────────────────────────────────

class FlowLayout(QtWidgets.QLayout):
    """Lays its widgets left to right and wraps them onto new lines, so a row of
    controls never makes its panel wider than its widest control."""

    def __init__(self, parent=None, *, spacing: int = 6, line_spacing: int | None = None):
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h = spacing
        self._v = spacing if line_spacing is None else line_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:                    # noqa: N802 — Qt API
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index):                            # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):                            # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):                      # noqa: N802
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:                # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:        # noqa: N802
        return self._arrange(QtCore.QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect) -> None:                # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def sizeHint(self):                                 # noqa: N802
        """Everything on one line."""
        items = self._shown()
        width = sum(i.sizeHint().width() for i in items) + self._h * max(len(items) - 1, 0)
        height = max((i.sizeHint().height() for i in items), default=0)
        m = self.contentsMargins()
        return QtCore.QSize(width + m.left() + m.right(), height + m.top() + m.bottom())

    def minimumSize(self):                              # noqa: N802
        """The widest item on a line of its own."""
        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _shown(self) -> list:
        parent = self.parentWidget()
        return [
            i for i in self._items
            if i.widget() is None or parent is None or i.widget().isVisibleTo(parent)
        ]

    def _arrange(self, rect, *, apply: bool) -> int:
        m = self.contentsMargins()
        area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        lines, line, x = [], [], area.x()
        for item in self._shown():
            width = item.sizeHint().width()
            if line and x + width > area.right() + 1:
                lines.append(line)
                line, x = [], area.x()
            line.append(item)
            x += width + self._h
        if line:
            lines.append(line)

        y = area.y()
        for index, line in enumerate(lines):
            # the height of a line is known once all its items are: a label that
            # comes first is centered beside the taller controls after it
            height = max(item.sizeHint().height() for item in line)
            if apply:
                x = area.x()
                for item in line:
                    size = item.sizeHint()
                    top = y + (height - size.height()) // 2
                    item.setGeometry(QtCore.QRect(QtCore.QPoint(x, top), size))
                    x += size.width() + self._h
            y += height + (self._v if index < len(lines) - 1 else 0)
        return y - rect.y() + m.bottom()


# ── splitter with grips ───────────────────────────────────────────────────────

class _GripHandle(QtWidgets.QSplitterHandle):
    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self._hover = False
        self.setToolTip("Drag to resize")

    def enterEvent(self, event) -> None:
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = theme.TOKENS
        p = QtGui.QPainter(self)
        r = self.rect()
        p.fillRect(r, QtGui.QColor(t.surface_2))
        p.setPen(QtGui.QPen(QtGui.QColor(t.line), 1))
        if self.orientation() == QtCore.Qt.Orientation.Horizontal:
            p.drawLine(r.left(), r.top(), r.left(), r.bottom())
            p.drawLine(r.right(), r.top(), r.right(), r.bottom())
            grip = QtCore.QRectF(r.left() + 1, r.center().y() - 16, r.width() - 2, 32)
        else:
            p.drawLine(r.left(), r.top(), r.right(), r.top())
            p.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
            grip = QtCore.QRectF(r.center().x() - 16, r.top() + 1, 32, r.height() - 2)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(t.accent if self._hover else t.grip))
        p.drawRoundedRect(grip, 1.5, 1.5)
        p.end()


class Splitter(QtWidgets.QSplitter):
    """A splitter whose handles are thin bars with a grip."""

    HANDLE = 5

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setHandleWidth(self.HANDLE)

    def createHandle(self):                             # noqa: N802 — Qt API
        return _GripHandle(self.orientation(), self)

    def restoreState(self, state) -> bool:              # noqa: N802
        """The saved sizes; a state also holds the width of the handles, which is this splitter's own."""
        ok = super().restoreState(state)
        self.setHandleWidth(self.HANDLE)
        return ok
