# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The folder listing, the pixel-list parsing and the metadata/readout helpers."""

import json
import os
import time

import numpy as np
import pytest

dash = pytest.importorskip("dash")

from pysimplemask.web.browse import (  # noqa: E402
    count_files,
    human_size,
    is_dataset_file,
    list_entries,
)
from pysimplemask.web.info import (  # noqa: E402
    RAWDATA,
    changed_metadata,
    channel_names,
    channel_options,
    metadata_rows,
    pixel_readout,
)
from pysimplemask.web.pixels import (  # noqa: E402
    add_pixels,
    parse_pixel_file,
    parse_pixel_text,
    pixel_list_text,
    pixels_to_zero_loc,
)


def test_is_dataset_file():
    assert is_dataset_file("a.h5") and is_dataset_file("b.BIX") and is_dataset_file("c.bin.003")
    assert not is_dataset_file("notes.txt") and not is_dataset_file("x.h5.bak")


def test_list_entries(tmp_path):
    (tmp_path / "sub").mkdir()
    old = tmp_path / "old.h5"
    old.write_bytes(b"0" * 10)
    os.utime(old, (time.time() - 100, time.time() - 100))
    (tmp_path / "new.hdf").write_bytes(b"0" * 2500)
    (tmp_path / "ignore.txt").write_text("x")
    rows = list_entries(str(tmp_path))
    assert [r["kind"] for r in rows] == ["up", "dir", "file", "file"]
    assert rows[0]["id"] == str(tmp_path.parent) and rows[1]["name"] == "sub/"
    assert [r["name"] for r in rows[2:]] == ["new.hdf", "old.h5"]          # newest first
    assert rows[2]["size"] == "2.5 kB" and rows[2]["modified"]
    assert [r["name"] for r in list_entries(str(tmp_path), "old") if r["kind"] == "file"] == ["old.h5"]
    assert [r["name"] for r in list_entries(str(tmp_path), "*.hdf") if r["kind"] == "file"] == ["new.hdf"]
    assert count_files(str(tmp_path)) == 2
    assert len([r for r in list_entries(str(tmp_path), limit=1) if r["kind"] == "file"]) == 1
    assert list_entries(str(tmp_path / "missing"))[0]["kind"] == "up"
    assert human_size(0) == "0 B" and human_size(2_500_000) == "2.5 MB"


def test_parse_pixel_text():
    assert parse_pixel_text("(1, 2), (3, 4) 5") == [[1, 2], [3, 4]]
    assert parse_pixel_text("1 2\n3 4", rowcol=True) == [[2, 1], [4, 3]]
    assert parse_pixel_text("[1, 2]", one_based=True) == [[0, 1]]
    assert parse_pixel_text("") == [] and parse_pixel_text("7") == []


def test_parse_pixel_file_and_list_helpers():
    content = json.dumps({"Bad pixels": [{"Pixel": [3, 4]}, {"Pixel": [5, 6]}]}).encode()
    assert parse_pixel_file("bad.json", content) == [[3, 4], [5, 6]]
    assert parse_pixel_file("bad.csv", b"1,2\n3,4\n") == [[1, 2], [3, 4]]
    assert parse_pixel_file("bad.txt", b"1 2\n", one_based=True) == [[0, 1]]
    assert add_pixels([[1, 2]], [[1, 2], [3, 4]]) == [[1, 2], [3, 4]]
    zero = pixels_to_zero_loc([[1, 2], [3, 4]])
    assert zero.shape == (2, 2) and zero[0].tolist() == [2, 4] and zero[1].tolist() == [1, 3]
    assert pixels_to_zero_loc([]).shape == (2, 0)
    assert pixel_list_text([[1, 2]]) == "1, 2"
    assert pixel_list_text([[i, i] for i in range(5)], limit=2).endswith("… 3 more")


def test_metadata_rows_and_changes(loaded):
    rows = metadata_rows(loaded.dset)
    keys = [r["key"] for r in rows]
    assert "beam_center_x" in keys and "energy" in keys
    assert "detector_shape_x" not in keys
    by_key = {r["key"]: r for r in rows}
    assert by_key["energy"]["unit"] == "keV" and by_key["beam_center_x"]["decimals"] == 4
    shown = {r["key"]: r["value"] for r in rows}
    assert changed_metadata({"energy": shown["energy"], "pixel_size": shown["pixel_size"] * 2}, shown) == {
        "pixel_size": shown["pixel_size"] * 2}
    assert changed_metadata({"energy": None}, shown) == {}


def test_channels_and_readout(loaded):
    names = channel_names(loaded)
    assert names[:3] == ["scattering", "scattering * mask", "mask"] and "q" in names
    options = channel_options(loaded, raw_frames=0)
    assert options[-1]["value"] == RAWDATA and options[-1]["disabled"]
    assert not channel_options(loaded, raw_frames=4)[-1]["disabled"]
    text = pixel_readout(loaded, 3, 5, "scattering")
    assert text.startswith("x 3, y 5") and "q " in text and "phi " in text
    assert pixel_readout(loaded, 999, 5) == ""
    loaded.mask[5, 3] = False
    assert "masked" in pixel_readout(loaded, 3, 5)
    assert np.isfinite(float(loaded.qmap["q"][5, 3]))
