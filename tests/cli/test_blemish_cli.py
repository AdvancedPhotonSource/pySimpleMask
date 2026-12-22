# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Tests for the ``pysimplemask blemish`` subcommand."""

import sys

import h5py
import numpy as np
import pytest
import tifffile

from pysimplemask import cli

H, W = 64, 96
HOT = (20, 30)


def _scan(tmp_path, name, seed, extra=None):
    rng = np.random.default_rng(seed)
    frames = rng.poisson(5.0, (32, H, W)).astype(np.uint16)
    frames[:, HOT[0], HOT[1]] = 500
    if extra is not None:
        frames[:, extra[0], extra[1]] = 500
    path = tmp_path / name
    with h5py.File(path, "w") as f:
        f["/entry/data/data"] = frames
    return str(path)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["pysimplemask", "blemish", *argv])
    cli.main()


def test_blemish_writes_the_recurring_bad_pixels(tmp_path, monkeypatch):
    scans = [
        _scan(tmp_path, "a.h5", 0, extra=(5, 5)),   # a one-off bright spot
        _scan(tmp_path, "b.h5", 1),
    ]
    out, votes = tmp_path / "blemish.tif", tmp_path / "votes.tif"
    _run(
        monkeypatch, *scans, "-o", str(out), "--output-votes", str(votes),
        "--box-size", "32",
    )

    blemish = tifffile.imread(out)
    assert blemish.dtype == np.uint8 and blemish.shape == (H, W)
    assert list(zip(*np.nonzero(blemish == 0))) == [HOT]
    counted = tifffile.imread(votes)
    assert counted[HOT] == 2 and counted[5, 5] == 1 and counted.sum() == 3


def test_blemish_defaults(tmp_path):
    import argparse

    parser = argparse.ArgumentParser()
    cli._add_blemish_args(parser)
    args = parser.parse_args(["a.h5", "b.h5"])
    assert args.datasets == ["a.h5", "b.h5"]
    assert args.output == "blemish.tif"
    assert args.num_frames == 0         # all the frames, unlike build
    assert args.cutoff == 5.0 and args.box_size == 32 and args.num_rings == 180
    assert args.min_votes == 2 and args.min_fraction == 0.5
    assert args.no_temporal is False and args.num_blocks == 16


def test_blemish_with_too_few_scans_exits_with_an_error(tmp_path, monkeypatch, caplog):
    scan = _scan(tmp_path, "a.h5", 0)
    out = tmp_path / "blemish.tif"
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, scan, "-o", str(out))
    assert exc.value.code == 1
    assert not out.exists()


def test_blemish_of_one_scan_with_one_vote(tmp_path, monkeypatch):
    scan = _scan(tmp_path, "a.h5", 0, extra=(5, 5))
    out = tmp_path / "blemish.tif"
    _run(
        monkeypatch, scan, "-o", str(out), "--min-votes", "1", "--no-temporal",
        "--box-size", "32",
    )
    assert sorted(zip(*np.nonzero(tifffile.imread(out) == 0))) == [(5, 5), HOT]
