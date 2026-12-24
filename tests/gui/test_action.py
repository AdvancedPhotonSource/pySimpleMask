# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The helpers that write a setting to a widget for an action."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QSpinBox

from pysimplemask.gui.control.action import ActionError, set_combo_text, set_spin_value


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_set_combo_text_selects_or_lists_the_choices(qapp):
    combo = QComboBox()
    combo.addItems(["linear", "logarithmic"])
    set_combo_text(combo, "logarithmic", "style")
    assert combo.currentText() == "logarithmic"
    with pytest.raises(ActionError, match="linear, logarithmic") as refused:
        set_combo_text(combo, "cubic", "style")
    assert "style" in str(refused.value)
    assert combo.currentText() == "logarithmic"      # left as it was


def test_set_spin_value_refuses_what_the_box_would_silently_clip(qapp):
    """A spin box clips a value to its range without a word: the action then
    ran with a number the caller never gave."""
    spin = QSpinBox()
    spin.setRange(1, 100)
    set_spin_value(spin, 36, "dp_num")
    assert spin.value() == 36
    for bad in (0, 101, "many", None):
        with pytest.raises(ActionError, match="dp_num"):
            set_spin_value(spin, bad, "dp_num")
    assert spin.value() == 36


def test_set_spin_value_keeps_the_type_of_the_box(qapp):
    whole, real = QSpinBox(), QDoubleSpinBox()
    real.setDecimals(3)
    real.setRange(-10, 10)
    set_spin_value(whole, 7.0, "n")
    set_spin_value(real, 2, "offset")
    assert whole.value() == 7 and isinstance(whole.value(), int)
    assert real.value() == 2.0
    set_spin_value(real, -3.125, "offset")
    assert real.value() == -3.125
