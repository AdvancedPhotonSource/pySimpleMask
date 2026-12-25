# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""``formats/timepix4_reader.py`` is a copy of the reader of boost_corr, so that
the mask is made on the hits that boost_corr correlates. This compares it with
the original where there is one: that of an installed boost_corr, or that of a
checkout next to this one. Elsewhere (as in CI) it is skipped."""

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
COPY = REPO_ROOT / "src/pysimplemask/core/reader/formats/timepix4_reader.py"
IN_PACKAGE = "xpcs_aps_8idi/dataset/timepix4_reader.py"


def _original():
    # the checkouts are <toolchain>/<project>/<branch>
    folders = [REPO_ROOT.parents[1] / "boost_corr" / REPO_ROOT.name / "src/boost_corr"]
    spec = importlib.util.find_spec("boost_corr")
    if spec is not None and spec.origin:
        folders.insert(0, Path(spec.origin).parent)
    return next((f / IN_PACKAGE for f in folders if (f / IN_PACKAGE).is_file()), None)


def _without_header(text):
    """The text from its docstring on: the copy has a comment of its own first."""
    return text[text.index('"""') :]


def test_reader_is_the_one_of_boost_corr():
    original = _original()
    if original is None:
        pytest.skip("there is no boost_corr with a Timepix4 reader here")
    same = _without_header(COPY.read_text("utf-8")) == _without_header(
        original.read_text("utf-8")
    )
    assert same, (
        f"{COPY} differs from {original}: replace what is below the comment at "
        "its top with the file of boost_corr"
    )
