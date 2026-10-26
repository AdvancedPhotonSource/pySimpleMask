# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The manual pixel list (Manual tab): parsing typed or uploaded coordinates."""

from __future__ import annotations

import os
import tempfile

import numpy as np

from pysimplemask.core.io import load_pixel_list, text_to_array


def _adjust(xy: np.ndarray, rowcol: bool, one_based: bool) -> list[list[int]]:
    xy = np.asarray(xy, dtype=np.int64).reshape(-1, 2)
    if rowcol:
        xy = xy[:, ::-1]
    if one_based:
        xy = xy - 1
    return [[int(x), int(y)] for x, y in xy]


def parse_pixel_text(text: str, *, rowcol: bool = False, one_based: bool = False) -> list[list[int]]:
    """``[[x, y], …]`` of the numbers in ``text`` taken in pairs (brackets, commas and line
    breaks are separators): ``(x, y)`` pairs, or ``(row, col)`` pairs with ``rowcol``, 1-based
    with ``one_based``. A trailing odd number is dropped."""
    text = (text or "").replace("\n", " ").replace("\r", " ").replace("\t", " ").replace(";", " ")
    values = text_to_array(text)
    values = values[: values.size // 2 * 2]
    if values.size == 0:
        return []
    return _adjust(values.reshape(-1, 2), rowcol, one_based)


def parse_pixel_file(filename: str, content: bytes, *, rowcol: bool = False, one_based: bool = False) -> list:
    """The pixels of an uploaded ``.json``, ``.txt`` or ``.csv`` file (``core.io.load_pixel_list``)."""
    suffix = os.path.splitext(filename or "")[1].lower() or ".txt"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(content)
        path = f.name
    try:
        xy = load_pixel_list(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return _adjust(xy, rowcol, one_based)


def add_pixels(current, new) -> list[list[int]]:
    """``current`` with the pixels of ``new`` appended, each pixel once."""
    out = [[int(x), int(y)] for x, y in (current or [])]
    seen = {tuple(p) for p in out}
    for x, y in new or []:
        p = (int(x), int(y))
        if p not in seen:
            seen.add(p)
            out.append(list(p))
    return out


def pixels_to_zero_loc(pixels) -> np.ndarray:
    """The pixels as the ``(2, N)`` ``[rows, cols]`` array ``mask_list`` takes."""
    if not pixels:
        return np.empty((2, 0), dtype=np.int64)
    xy = np.asarray(pixels, dtype=np.int64).reshape(-1, 2)
    return np.vstack([xy[:, 1], xy[:, 0]])


def pixel_list_text(pixels, limit: int = 400) -> str:
    """The pixels as ``x, y`` lines (the first ``limit`` of them)."""
    lines = [f"{x}, {y}" for x, y in (pixels or [])[:limit]]
    if pixels and len(pixels) > limit:
        lines.append(f"… {len(pixels) - limit} more")
    return "\n".join(lines)
