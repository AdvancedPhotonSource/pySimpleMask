# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The folder listing of the data column: dataset files and sub-folders of one folder."""

from __future__ import annotations

import fnmatch
import os
import re
import time

EXTENSIONS = (".hdf", ".h5", ".hdf5", ".imm", ".bin", ".bix", ".tif", ".tiff", ".fits", ".raw", ".tpx")
_NUMBERED = re.compile(r"\.(bin|tpx)\.\d+$", re.IGNORECASE)     # Rigaku 3M .bin.000, Timepix .tpx.000


def is_dataset_file(name: str) -> bool:
    """True for a file name the readers can open."""
    lower = name.lower()
    return lower.endswith(EXTENSIONS) or bool(_NUMBERED.search(lower))


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000.0
    return f"{value:.1f} TB"


def _matches(name: str, pattern: str) -> bool:
    if not pattern:
        return True
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatch(name.lower(), pattern.lower())
    return pattern.lower() in name.lower()


def list_entries(folder: str, pattern: str = "", limit: int = 500) -> list[dict]:
    """Rows of the file table for ``folder``: the parent folder, the sub-folders (name with
    a trailing slash), then the dataset files matching ``pattern`` (a substring, or a glob
    with ``*``/``?``), newest first, at most ``limit`` of them. A row is ``{"id": path,
    "name", "modified", "size", "kind": "up" | "dir" | "file"}``."""
    folder = os.path.abspath(os.path.expanduser(folder or os.getcwd()))
    rows: list[dict] = []
    parent = os.path.dirname(folder)
    if parent and parent != folder:
        rows.append({"id": parent, "name": "../", "modified": "", "size": "", "kind": "up"})
    if not os.path.isdir(folder):
        return rows
    dirs, files = [], []
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir():
                        dirs.append(entry)
                    elif entry.is_file() and is_dataset_file(entry.name) and _matches(entry.name, pattern):
                        files.append((entry, entry.stat()))
                except OSError:
                    continue
    except OSError:
        return rows
    for entry in sorted(dirs, key=lambda e: e.name.lower()):
        rows.append({"id": entry.path, "name": entry.name + "/", "modified": "", "size": "", "kind": "dir"})
    files.sort(key=lambda item: item[1].st_mtime, reverse=True)
    for entry, stat in files[:limit]:
        rows.append({"id": entry.path, "name": entry.name,
                     "modified": time.strftime("%m-%d %H:%M", time.localtime(stat.st_mtime)),
                     "size": human_size(stat.st_size), "kind": "file"})
    return rows


def count_files(folder: str, pattern: str = "") -> int:
    """How many dataset files of ``folder`` match ``pattern`` (the table shows the newest)."""
    return sum(1 for row in list_entries(folder, pattern, limit=10 ** 9) if row["kind"] == "file")
