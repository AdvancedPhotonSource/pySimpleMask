# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Console scripts for pysimplemask."""

import argparse
import logging
import os
import sys

from pysimplemask import __version__
from pysimplemask.core.partition import combine_qmap_files


# ---------------------------------------------------------------------------
# Shared build-qmap argument definitions
# ---------------------------------------------------------------------------


def _add_build_args(parser: argparse.ArgumentParser) -> None:
    """Add all build-qmap arguments to *parser* (standalone or subparser)."""

    # positional
    parser.add_argument(
        "dataset",
        help="Path to the raw scattering file (.hdf, .h5, .imm, .bin, .bix, …)",
    )

    # data loading
    grp_load = parser.add_argument_group("data loading")
    grp_load.add_argument(
        "--beamline",
        default="APS_8IDI",
        choices=["APS_8IDI", "APS_9IDD"],
        help="Beamline reader.",
    )
    grp_load.add_argument(
        "--begin-idx", type=int, default=0, metavar="N",
        help="First frame index to include.",
    )
    grp_load.add_argument(
        "--num-frames", type=int, default=-1, metavar="N",
        help="Frames to average. 0=all, -1=representative subset.",
    )
    grp_load.add_argument(
        "--metadata-fname", default=None, metavar="FILE",
        help="Explicit metadata HDF5 file. Falls back to automatic discovery if omitted or invalid.",
    )

    # beam center
    grp_cen = parser.add_argument_group("beam center")
    grp_cen.add_argument(
        "--no-find-center", action="store_true",
        help="Skip goto_max + find_center; use metadata center as-is.",
    )
    grp_cen.add_argument(
        "--max-radius", type=int, default=384, metavar="N",
        help="Crop half-size (px) passed to find_center.",
    )
    grp_cen.add_argument(
        "--beamstop-diameter", type=int, default=30, metavar="N",
        help="Diameter (px) of the circular beamstop mask after find_center. 0 to disable.",
    )

    # mask
    grp_mask = parser.add_argument_group("mask")
    grp_mask.add_argument(
        "--blemish", default=None, metavar="FILE",
        help="Blemish/bad-pixel file (.tif or .h5).",
    )
    grp_mask.add_argument(
        "--blemish-key", default="/qmap/mask", metavar="KEY",
        help="HDF5 dataset path inside the blemish file.",
    )
    grp_mask.add_argument(
        "--threshold-high", type=float, default=None, metavar="VAL",
        help="Mask pixels with intensity >= VAL (raw counts).",
    )
    grp_mask.add_argument(
        "--param-constraint",
        action="append", default=[], metavar="MAPNAME:LOGIC:VBEG:VEND",
        dest="param_constraints",
        help=(
            "Mask pixels by geometry map range. Repeatable. "
            "Format: MAPNAME:LOGIC:VBEG:VEND, e.g. q:AND:0.01:0.1. "
            "LOGIC is AND or OR."
        ),
    )

    # partition
    grp_part = parser.add_argument_group("partition")
    grp_part.add_argument(
        "--mode", default="q-phi", choices=["q-phi", "x-y", "eq-ephi"],
        help="Partition axes.",
    )
    grp_part.add_argument("--dq-num", type=int, default=36, metavar="N",
                          help="Dynamic q bins.")
    grp_part.add_argument("--sq-num", type=int, default=360, metavar="N",
                          help="Static q bins.")
    grp_part.add_argument("--dp-num", type=int, default=1, metavar="N",
                          help="Dynamic phi bins.")
    grp_part.add_argument("--sp-num", type=int, default=1, metavar="N",
                          help="Static phi bins.")
    grp_part.add_argument("--phi-offset", type=float, default=0.0, metavar="DEG",
                          help="Phi axis offset in degrees.")
    grp_part.add_argument("--symmetry-fold", type=int, default=1, metavar="N",
                          help="Rotational symmetry fold.")
    grp_part.add_argument(
        "--style", default="linear", choices=["linear", "logarithmic"],
        help="Bin spacing style.",
    )
    grp_part.add_argument(
        "--use-groupindex-for-subpartition", action="store_true",
        help=(
            "Use the --param-constraint groups as independent pixel groups and "
            "compute independent sub-partitions per group on BOTH axes (for "
            "eq-ephi mode, each group also gets its own ellipse fit), then "
            "combine them into one overall dynamic/static partition. --dq-num, "
            "--sq-num, --dp-num, --sp-num are all applied per-group (each group "
            "gets its own dq_num/dp_num dynamic bins and sq_num/sp_num static "
            "bins). Requires at least one --param-constraint."
        ),
    )

    # output
    grp_out = parser.add_argument_group("output")
    grp_out.add_argument(
        "--output-qmap", default="qmap.hdf", metavar="FILE",
        help="Output qmap HDF5 path.",
    )
    grp_out.add_argument(
        "--output-mask", default="mask.tif", metavar="FILE",
        help="Output mask TIFF path. Pass empty string to skip.",
    )
    grp_out.add_argument(
        "--report", default=None, metavar="FILE",
        help=(
            "Write a one-page PDF summary to FILE. "
            "Default: same stem as --output-qmap with .pdf extension."
        ),
    )

    # logging (shared by both standalone and subcommand)
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )


def _add_blemish_args(parser: argparse.ArgumentParser) -> None:
    """Add the build-blemish arguments to *parser*."""
    parser.add_argument(
        "datasets", nargs="+",
        help="Raw scattering files of one detector (.hdf, .h5, .imm, .bin, .bix, …). "
             "Use scans that differ in sample or detector position: what recurs "
             "in all of them is taken for a bad pixel.",
    )
    parser.add_argument(
        "-o", "--output", default="blemish.tif", metavar="FILE",
        help="Output blemish TIFF (1 = good pixel, 0 = bad pixel).",
    )
    parser.add_argument(
        "--output-votes", default=None, metavar="FILE",
        help="Also write, as a TIFF, the number of scans in which each pixel "
             "was an outlier.",
    )

    grp_load = parser.add_argument_group("data loading")
    grp_load.add_argument(
        "--beamline", default="APS_8IDI",
        choices=["APS_8IDI", "APS_9IDD", "NativeFiles"],
        help="Beamline reader.",
    )
    grp_load.add_argument(
        "--begin-idx", type=int, default=0, metavar="N",
        help="First frame index to include.",
    )
    grp_load.add_argument(
        "--num-frames", type=int, default=0, metavar="N",
        help="Frames to use from each scan. 0=all, -1=representative subset.",
    )

    grp_det = parser.add_argument_group("detection")
    grp_det.add_argument(
        "--cutoff", type=float, default=5.0, metavar="SIGMA",
        help="Significance, in Gaussian sigmas, from which a pixel is an outlier.",
    )
    grp_det.add_argument(
        "--box-size", type=int, default=32, metavar="N",
        help="Side (px) of the adjacent boxes within which pixels are compared.",
    )
    grp_det.add_argument(
        "--num-rings", type=int, default=180, metavar="N",
        help="Also compare pixels within N q-rings around the beam center of "
             "the metadata, which finds more near the beam. 0 to skip.",
    )
    grp_det.add_argument(
        "--no-temporal", action="store_true",
        help="Skip the temporal test (flickering, bursting and stuck pixels), "
             "which reads the frames of each scan a second time.",
    )
    grp_det.add_argument(
        "--num-blocks", type=int, default=16, metavar="N",
        help="Blocks that the frames are cut in for the temporal test.",
    )

    grp_vote = parser.add_argument_group("voting")
    grp_vote.add_argument(
        "--min-votes", type=int, default=2, metavar="N",
        help="Scans in which a pixel must be an outlier to be a bad pixel.",
    )
    grp_vote.add_argument(
        "--min-fraction", type=float, default=0.5, metavar="F",
        help="Share of the scans that have a say on a pixel (it was an outlier, "
             "or it counted photons) in which it must be an outlier.",
    )

    grp_base = parser.add_argument_group("starting blemish")
    grp_base.add_argument(
        "--blemish", default=None, metavar="FILE",
        help="Existing blemish (.tif or .h5) to start from, on top of the "
             "detector default: its bad pixels are not searched and stay bad.",
    )
    grp_base.add_argument(
        "--blemish-key", default="/qmap/mask", metavar="KEY",
        help="HDF5 dataset path inside the blemish file.",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )


def _run_build_blemish(args) -> None:
    """Execute the blemish build. Separated from argument parsing for testability."""
    from pysimplemask.core.blemish import build_blemish, save_blemish

    result = build_blemish(
        args.datasets,
        beamline=args.beamline,
        begin_idx=args.begin_idx,
        num_frames=args.num_frames,
        cutoff=args.cutoff,
        box_size=args.box_size,
        num_rings=args.num_rings,
        temporal=not args.no_temporal,
        num_blocks=args.num_blocks,
        min_votes=args.min_votes,
        min_fraction=args.min_fraction,
        blemish=args.blemish,
        blemish_key=args.blemish_key,
    )
    blemish = result["blemish"]
    save_blemish(args.output, blemish)
    logging.info(
        "Saved blemish: %s  (%d bad pixels, %d of them new)",
        args.output, int(blemish.size - blemish.sum()), int(result["new_bad"].sum()),
    )
    if args.output_votes:
        import tifffile
        tifffile.imwrite(args.output_votes, result["bad_votes"], compression="LZW")
        logging.info("Saved votes: %s", args.output_votes)


# ---------------------------------------------------------------------------
# Unified entry point  (pysimplemask)
# ---------------------------------------------------------------------------


def main() -> None:
    """Unified pysimplemask entry point.

    Subcommands: gui (default), web, build, combine, report, blemish, mcp.
    Running ``pysimplemask`` with no subcommand launches the GUI.
    ``pysimplemask --path PATH`` is a backward-compatible shortcut for
    ``pysimplemask gui --path PATH``.
    """
    parser = argparse.ArgumentParser(
        prog="pysimplemask",
        description=(
            "pySimpleMask: mask and q-partition maps for SAXS/WAXS/XPCS data reduction."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"pySimpleMask {__version__}"
    )
    # Top-level --path for backward compatibility (pysimplemask --path PATH)
    parser.add_argument(
        "--path", "-p", default=None, metavar="PATH",
        help="GUI starting directory (its dataset is selected), or a dataset "
             "file to load (shortcut for 'gui --path PATH').",
    )

    # Its own name: the default of the gui subcommand's option would hide it.
    parser.add_argument(
        "--no-agent", dest="no_agent_top", action="store_true",
        help="GUI: take no commands from an LLM client (shortcut for 'gui --no-agent').",
    )

    subparsers = parser.add_subparsers(dest="subcommand")

    # ── gui ──────────────────────────────────────────────────────────────────
    p_gui = subparsers.add_parser(
        "gui", help="Launch the PySide6 GUI (default when no subcommand given)."
    )
    p_gui.add_argument(
        "--path", "-p", default=None, metavar="PATH",
        help="Starting directory (defaults to cwd), or a dataset file to load "
             "at launch. A file that is not a dataset stands for its folder. "
             "The first dataset among the files of a directory is selected, "
             "not loaded; a directory of more than 10 files is not searched.",
    )
    p_gui.add_argument(
        "--no-agent", action="store_true",
        help="Take no commands from an LLM client: the window does not listen "
             "for `pysimplemask mcp`. (\"agent_control\": false in "
             "~/.pysimplemask/config.json does the same for every start.)",
    )

    # ── mcp ──────────────────────────────────────────────────────────────────
    p_mcp = subparsers.add_parser(
        "mcp",
        help="MCP server (stdio) through which an LLM client drives the open GUI window.",
        description=(
            "Run by an LLM client (Claude Code, Pi), not by hand: an MCP server on stdin and "
            "stdout whose tools act on the pySimpleMask window that this user has open on "
            "this host. `pysimplemask mcp config` prints the entry that makes a client start it."
        ),
    )
    mcp_sub = p_mcp.add_subparsers(dest="mcp_command")
    p_mcp_config = mcp_sub.add_parser(
        "config", help="Print the MCP server entry for an LLM client's configuration."
    )
    p_mcp_config.add_argument(
        "--agent", choices=["claude", "pi"], default="claude",
        help="The client to print the entry for (default: claude).",
    )

    # ── web ──────────────────────────────────────────────────────────────────
    p_web = subparsers.add_parser(
        "web", help="Launch the Dash web interface."
    )
    p_web.add_argument("--host", default="127.0.0.1",
                       help="Bind address (default: 127.0.0.1).")
    p_web.add_argument("--port", type=int, default=8050,
                       help="Port number (default: 8050).")
    p_web.add_argument("--path", default=None,
                       help="Pre-populate the file-path field.")
    p_web.add_argument("--debug", action="store_true",
                       help="Enable Dash debug/hot-reload mode.")

    # ── build ─────────────────────────────────────────────────────────────────
    p_build = subparsers.add_parser(
        "build",
        help="Headless build-qmap pipeline (load → center → mask → partition → save).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_build_args(p_build)

    # ── combine ───────────────────────────────────────────────────────────────
    p_combine = subparsers.add_parser(
        "combine", help="Combine two or more qmap HDF5 files into one."
    )
    p_combine.add_argument(
        "qmap_files", nargs="+",
        help="Paths to two or more qmap HDF5 files to combine.",
    )
    p_combine.add_argument("output_file", help="Path for the combined output file.")
    p_combine.add_argument("-v", "--verbose", action="store_true",
                           help="Enable DEBUG-level logging.")

    # ── report ────────────────────────────────────────────────────────────────
    p_report = subparsers.add_parser(
        "report",
        help="Generate a PDF or PNG summary report from a qmap HDF5 file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_report.add_argument(
        "qmap_file",
        help="Path to the qmap HDF5 file (.hdf, .h5).",
    )
    p_report.add_argument(
        "-o", "--output", default=None, metavar="FILE",
        dest="output_path",
        help="Output report path (.pdf or .png). Default: same stem as qmap_file with .pdf extension.",
    )
    p_report.add_argument(
        "-d", "--dataset", default=None, metavar="FILE",
        dest="raw_data",
        help="Path to raw scattering dataset. If omitted, reads from the source_file referenced in qmap.",
    )
    p_report.add_argument(
        "--beamline", default="APS_8IDI", choices=["APS_8IDI", "APS_9IDD"],
        help="Beamline reader for raw dataset.",
    )
    p_report.add_argument(
        "--begin-idx", type=int, default=0, metavar="N",
        help="First frame index to include when loading raw scattering data.",
    )
    p_report.add_argument(
        "--num-frames", type=int, default=-1, metavar="N",
        help="Frames to average when loading raw scattering data: 0=all, >0=exact count, -1=representative subset.",
    )
    p_report.add_argument(
        "--crop-half-size", type=int, default=100, metavar="N",
        help="Half-size in pixels of the beam-center crop panel.",
    )
    p_report.add_argument(
        "--orientation", default="landscape", choices=["landscape", "portrait"],
        help="Page orientation.",
    )
    p_report.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )

    # ── blemish ───────────────────────────────────────────────────────────────
    p_blemish = subparsers.add_parser(
        "blemish",
        help="Build a blemish from the bad pixels that recur in several scans.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_blemish_args(p_blemish)

    args = parser.parse_args()

    # ── dispatch ──────────────────────────────────────────────────────────────
    if args.subcommand is None or args.subcommand == "gui":
        try:
            from pysimplemask.gui.app import main_gui
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in ("PySide6", "shiboken6", "pyqtgraph"):
                parser.error(f"the desktop app needs the gui extra ({exc.name} is missing): pip install 'pysimplemask[gui]'")
            raise
        # None without --path: the GUI then starts in the cwd, and looks for a
        # dataset only in a folder that --path names
        if args.no_agent_top or getattr(args, "no_agent", False):
            sys.exit(main_gui(args.path, agent=False))
        sys.exit(main_gui(args.path))

    elif args.subcommand == "mcp":
        if args.mcp_command == "config":
            from pysimplemask.agent import config
            print(config.explain(args.agent), file=sys.stderr)
            print(config.render(args.agent))
            return
        # stdout is the protocol's from here on: everything else goes to stderr
        logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
        try:
            from pysimplemask.agent.stdio import serve
            serve()
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in ("mcp", "anyio"):
                parser.error(f"`pysimplemask mcp` needs the mcp extra ({exc.name} is missing): pip install 'pysimplemask[mcp]'")
            raise

    elif args.subcommand == "web":
        from pysimplemask.web.server import run_web
        run_web(host=args.host, port=args.port, path=args.path, debug=args.debug)

    elif args.subcommand == "build":
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        try:
            _run_build_qmap(args)
        except RuntimeError as exc:
            logging.error("%s", exc)
            sys.exit(1)

    elif args.subcommand == "combine":
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        from pysimplemask.core.partition import combine_qmap_files as _combine
        try:
            _combine(args.qmap_files, args.output_file)
        except ValueError as exc:
            logging.error("%s", exc)
            sys.exit(1)

    elif args.subcommand == "report":
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        from pysimplemask.core.report import generate_report_from_qmap
        try:
            generate_report_from_qmap(
                args.qmap_file,
                output_path=args.output_path,
                raw_data=args.raw_data,
                crop_half_size=args.crop_half_size,
                beamline=args.beamline,
                begin_idx=args.begin_idx,
                num_frames=args.num_frames,
                orientation=args.orientation,
            )
        except Exception as exc:
            logging.error("%s", exc)
            sys.exit(1)


    elif args.subcommand == "blemish":
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        try:
            _run_build_blemish(args)
        except (RuntimeError, ValueError) as exc:
            logging.error("%s", exc)
            sys.exit(1)


# ---------------------------------------------------------------------------
# Standalone entry points (pysimplemask-* scripts — backward compat)
# ---------------------------------------------------------------------------


def report_cli(argv=None) -> None:
    """CLI entry point: generate a PDF or PNG summary report from a qmap file."""
    parser = argparse.ArgumentParser(
        prog="pysimplemask-report",
        description="Generate a PDF or PNG summary report from a pySimpleMask qmap HDF5 file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "qmap_file",
        help="Path to the qmap HDF5 file (.hdf, .h5).",
    )
    parser.add_argument(
        "-o", "--output", default=None, metavar="FILE",
        dest="output_path",
        help="Output report path (.pdf or .png). Default: same stem as qmap_file with .pdf extension.",
    )
    parser.add_argument(
        "-d", "--dataset", default=None, metavar="FILE",
        dest="raw_data",
        help="Path to raw scattering dataset. If omitted, reads from the source_file referenced in qmap.",
    )
    parser.add_argument(
        "--beamline", default="APS_8IDI", choices=["APS_8IDI", "APS_9IDD"],
        help="Beamline reader for raw dataset.",
    )
    parser.add_argument(
        "--begin-idx", type=int, default=0, metavar="N",
        help="First frame index to include when loading raw scattering data.",
    )
    parser.add_argument(
        "--num-frames", type=int, default=-1, metavar="N",
        help="Frames to average when loading raw scattering data: 0=all, >0=exact count, -1=representative subset.",
    )
    parser.add_argument(
        "--crop-half-size", type=int, default=100, metavar="N",
        help="Half-size in pixels of the beam-center crop panel.",
    )
    parser.add_argument(
        "--orientation", default="landscape", choices=["landscape", "portrait"],
        help="Page orientation.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    from pysimplemask.core.report import generate_report_from_qmap
    try:
        generate_report_from_qmap(
            args.qmap_file,
            output_path=args.output_path,
            raw_data=args.raw_data,
            crop_half_size=args.crop_half_size,
            beamline=args.beamline,
            begin_idx=args.begin_idx,
            num_frames=args.num_frames,
            orientation=args.orientation,
        )
    except Exception as exc:
        logging.error("%s", exc)
        sys.exit(1)



def combine_qmaps() -> None:
    """CLI entry point: combine two or more qmap HDF5 files into one."""
    parser = argparse.ArgumentParser(
        prog="pysimplemask-combine-qmaps",
        description="Combine two or more pySimpleMask qmap HDF5 files into a single output file.",
    )
    parser.add_argument(
        "qmap_files", nargs="+",
        help="Paths to two or more qmap HDF5 files to combine.",
    )
    parser.add_argument("output_file", help="Path for the combined output qmap HDF5 file.")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable DEBUG-level logging.")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        combine_qmap_files(args.qmap_files, args.output_file)
    except ValueError as exc:
        logging.error("%s", exc)
        sys.exit(1)


def _build_qmap_args(argv=None) -> argparse.Namespace:
    """Parse arguments for build-qmap; returns a Namespace. Testable without sys.argv."""
    parser = argparse.ArgumentParser(
        prog="pysimplemask-build-qmap",
        description=(
            "Build a q-partition map (qmap) from a raw scattering file. "
            "Replicates the GUI workflow: load → center → mask → partition → save."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_build_args(parser)
    return parser.parse_args(argv)


_ANGLE_MAPS = {"phi", "chi", "alpha"}


def _parse_param_constraints(raw):
    """Parse repeated --param-constraint strings into constraint tuples."""
    constraints = []
    for token in raw:
        parts = token.split(":")
        if len(parts) != 4:
            raise ValueError(
                f"Invalid --param-constraint {token!r}. "
                "Expected MAPNAME:LOGIC:VBEG:VEND (e.g. q:AND:0.01:0.1)"
            )
        xmap_name, logic, vbeg_s, vend_s = parts
        logic = logic.upper()
        if logic not in ("AND", "OR"):
            raise ValueError(
                f"Invalid logic {logic!r} in --param-constraint {token!r}. Use AND or OR."
            )
        try:
            vbeg, vend = float(vbeg_s), float(vend_s)
        except ValueError:
            raise ValueError(
                f"VBEG and VEND must be numbers in --param-constraint {token!r}."
            )
        unit = "deg" if xmap_name in _ANGLE_MAPS else xmap_name
        constraints.append((xmap_name, logic, unit, vbeg, vend))
    return constraints


def _run_build_qmap(args) -> None:
    """Execute the qmap-build pipeline. Separated from argument parsing for testability."""
    from pysimplemask.core import SimpleMaskModel

    m = SimpleMaskModel()

    # 1. Load
    ok = m.read_data(
        args.dataset,
        beamline=args.beamline,
        begin_idx=args.begin_idx,
        num_frames=args.num_frames,
        metadata_fname=args.metadata_fname,
    )
    if not ok:
        raise RuntimeError(f"Failed to load dataset: {args.dataset}")
    logging.info("Loaded %s  shape=%s", args.dataset, m.shape)

    # 2. Beam center
    if not args.no_find_center:
        center_vh = m.goto_max()
        logging.info("goto_max center: row=%.1f col=%.1f", center_vh[0], center_vh[1])
        refined_vh = m.find_center(
            max_radius=args.max_radius,
            beamstop_diameter=args.beamstop_diameter,
        )
        logging.info(
            "find_center result: row=%.1f col=%.1f", refined_vh[0], refined_vh[1]
        )
        m.dset.set_center_vh(refined_vh)
        m.update_parameters()

    # 3. Mask
    if args.blemish:
        m.mask_evaluate("mask_blemish", fname=args.blemish, key=args.blemish_key)
        m.mask_apply("mask_blemish")
        logging.info("Applied blemish: %s", args.blemish)

    if args.threshold_high is not None:
        m.mask_evaluate(
            "mask_threshold",
            low=0, high=args.threshold_high,
            low_enable=False, high_enable=True,
        )
        m.mask_apply("mask_threshold")
        logging.info("Applied threshold-high: %s", args.threshold_high)

    if args.param_constraints:
        constraints = _parse_param_constraints(args.param_constraints)
        m.mask_evaluate("mask_parameter", constraints=constraints)
        m.mask_apply("mask_parameter")
        logging.info("Applied param constraints: %s", args.param_constraints)

    if args.use_groupindex_for_subpartition and not m.get_parameter_group_count():
        raise RuntimeError(
            "--use-groupindex-for-subpartition requires at least one "
            "--param-constraint to define the pixel groups."
        )

    bad = int(m.mask.size - m.mask.sum())
    logging.info("Final mask: %d pixels masked (%.2f%%)", bad, bad / m.mask.size * 100)

    # 4. Partition
    if args.use_groupindex_for_subpartition:
        logging.info(
            "use-groupindex-for-subpartition enabled: %d groups from "
            "--param-constraint, axis0 %d dynamic / %d static bins per group, "
            "axis1 %d dynamic / %d static bins per group",
            m.get_parameter_group_count(), args.dq_num, args.sq_num,
            args.dp_num, args.sp_num,
        )
    m.compute_partition(
        mode=args.mode,
        dq_num=args.dq_num,
        sq_num=args.sq_num,
        dp_num=args.dp_num,
        sp_num=args.sp_num,
        phi_offset=args.phi_offset,
        symmetry_fold=args.symmetry_fold,
        style=args.style,
        use_groupindex_for_subpartition=args.use_groupindex_for_subpartition,
    )
    if m.new_partition is None:
        raise RuntimeError("Partition computation failed; see log above for details.")
    logging.info("Partition computed (mode=%s)", args.mode)

    # 5. Save
    m.save_partition(args.output_qmap)
    logging.info("Saved qmap: %s", args.output_qmap)

    if args.output_mask:
        m.save_mask(args.output_mask)
        logging.info("Saved mask: %s", args.output_mask)

    # 6. Report
    report_path = args.report
    if report_path is None:
        report_path = os.path.splitext(args.output_qmap)[0] + ".pdf"
    if report_path:
        from pysimplemask.core.report import generate_report
        report_params = {
            "beamline": args.beamline,
            "begin_idx": args.begin_idx,
            "num_frames": args.num_frames,
            "metadata_fname": args.metadata_fname,
            "find_center": not args.no_find_center,
            "max_radius": args.max_radius,
            "beamstop_diameter": args.beamstop_diameter,
            "blemish": args.blemish,
            "threshold_high": args.threshold_high,
            "param_constraints": args.param_constraints or None,
            "mode": args.mode,
            "dq_num": args.dq_num,
            "sq_num": args.sq_num,
            "dp_num": args.dp_num,
            "sp_num": args.sp_num,
            "phi_offset": args.phi_offset,
            "symmetry_fold": args.symmetry_fold,
            "style": args.style,
            "use_groupindex_for_subpartition": args.use_groupindex_for_subpartition,
        }
        generate_report(m, report_path, params=report_params)


def build_qmap() -> None:
    """CLI entry point: build a qmap from a raw scattering file."""
    args = _build_qmap_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        _run_build_qmap(args)
    except RuntimeError as exc:
        logging.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
