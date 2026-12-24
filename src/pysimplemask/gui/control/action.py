# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""What the actions of the main window have in common.

An *action* is a method of ``SimpleMaskGUI`` that does one step of the work
with the settings it is given: ``find_center(start="brightest")``,
``compute_partition(dq_num=36)``. A setting that is not given keeps the value
its widget shows, and a setting that is given is written to its widget first,
so the window always shows what was done. An action never opens a dialog:
what it cannot do as asked it says by raising ``ActionError``, and what it did
it returns as a dict of plain values.

A button calls its action through ``SimpleMaskGUI._run_action`` (the message
of an ``ActionError`` goes to the status line), after whatever question the
person at the window has to be asked. An agent calls the same action through
``agent_tools``, and gets the message or the dict back.
"""

from __future__ import annotations


class ActionError(Exception):
    """An action cannot be done as asked. The message says why, in words that
    make sense on the status line and to an agent alike."""


def set_combo_text(combo, text: str, what: str) -> None:
    """Select ``text`` in a combo box; an ``ActionError`` naming the choices
    if it has no such item."""
    index = combo.findText(text)
    if index < 0:
        choices = ", ".join(combo.itemText(i) for i in range(combo.count()))
        raise ActionError(f"{what} must be one of: {choices}; got {text!r}")
    combo.setCurrentIndex(index)


def set_spin_value(spin, value, what: str) -> None:
    """Set a spin box; an ``ActionError`` if the value is outside its range
    (Qt would clamp it without a word)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ActionError(f"{what} must be a number; got {value!r}") from None
    if not spin.minimum() <= number <= spin.maximum():
        raise ActionError(
            f"{what} must be between {spin.minimum():g} and {spin.maximum():g}; got {number:g}"
        )
    spin.setValue(type(spin.value())(number))
