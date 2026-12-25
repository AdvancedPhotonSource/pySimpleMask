# pysimplemask.spec
# -*- mode: python ; coding: utf-8 -*-
# Copyright © UChicago Argonne LLC
# See LICENSE file for details

# PyInstaller spec for the pySimpleMask GUI (.exe / one-dir bundle)
#
# Usage:
#   pyinstaller pysimplemask.spec
#   PYSIMPLEMASK_TIMEPIX=1 pyinstaller pysimplemask.spec   # reads Timepix4 raw files too
#
# The spec uses a small entrypoint in packaging/ so the packaged binary
# stays stable even if the internal import path changes.

import importlib.util
import os
from pathlib import Path

# SPECPATH is the directory containing this spec file (set by PyInstaller),
# not the file path itself. This spec lives at the repo root alongside
# packaging/ and src/, so both anchors are that same directory.
spec_dir = Path(SPECPATH)
repo_root = spec_dir

# Timepix4 support needs numba and LLVM, about 200 MB, so it is packaged only
# when asked for. Without it the app says so when a Timepix4 file is opened.
with_timepix = os.environ.get('PYSIMPLEMASK_TIMEPIX', '0') not in ('', '0')
if with_timepix and importlib.util.find_spec('numba') is None:
    raise SystemExit(
        "PYSIMPLEMASK_TIMEPIX is set, but numba is not installed: "
        "pip install 'pysimplemask[timepix]'"
    )
timepix_modules = ['pysimplemask.core.reader.formats.timepix4_reader', 'numba', 'llvmlite']

a = Analysis(
    [str(spec_dir / 'packaging' / 'entrypoint.py')],
    pathex=[],
    binaries=[],
    datas=[
        # .ui file (a backup of the layout; the app does not read it)
        (str(repo_root / 'src' / 'pysimplemask' / 'gui' / 'view' / 'mask.ui'),
         'pysimplemask/gui/view'),
        # the logo, and what the theme loads: the Inter font and the SVG
        # marks of the style sheet (check, radio, chevrons)
        (str(repo_root / 'src' / 'pysimplemask' / 'resources'),
         'pysimplemask/resources'),
    ],
    hiddenimports=[
        # top-level package
        'pysimplemask',
        'pysimplemask.core',
        'pysimplemask.core.mask',
        'pysimplemask.core.model',
        'pysimplemask.core.qmap',
        'pysimplemask.core.partition',
        'pysimplemask.core.io',
        'pysimplemask.core.rasterize',
        'pysimplemask.core.find_center',
        'pysimplemask.core.outlier_removal',
        'pysimplemask.core.ellipse_util',
        'pysimplemask.core.file_handler',
        'pysimplemask.core.report',
        # readers
        'pysimplemask.core.reader',
        'pysimplemask.core.reader.base_reader',
        'pysimplemask.core.reader.io_utils',
        'pysimplemask.core.reader.metadata',
        'pysimplemask.core.reader.beamlines',
        'pysimplemask.core.reader.beamlines.aps_8idi',
        'pysimplemask.core.reader.beamlines.aps_9idd',
        'pysimplemask.core.reader.beamlines.native_files',
        'pysimplemask.core.reader.beamlines.xpcs_result',
        'pysimplemask.core.reader.formats',
        'pysimplemask.core.reader.formats.base',
        'pysimplemask.core.reader.formats.hdf',
        'pysimplemask.core.reader.formats.imm',
        'pysimplemask.core.reader.formats.rigaku',
        'pysimplemask.core.reader.formats.timepix4',
        *(timepix_modules if with_timepix else []),
        # gui
        'pysimplemask.gui',
        'pysimplemask.gui.app',
        'pysimplemask.gui.control',
        'pysimplemask.gui.control.main_window',
        'pysimplemask.gui.model',
        'pysimplemask.gui.model.roi_extract',
        'pysimplemask.gui.model.table_model',
        'pysimplemask.gui.view',
        'pysimplemask.gui.view.ui_mask',
        'pysimplemask.gui.view.widgets',
        'pysimplemask.gui.view.theme',
        'pysimplemask.gui.view.kit',
        # the style sheet draws SVG marks: Qt's svg image plugin needs QtSvg
        'PySide6.QtSvg',
        # pysimplemask.cli is left out on purpose: the entrypoint starts
        # main_gui directly, and cli.py imports the web app.
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'pytest',
        'coverage',
        'setuptools',
        'pip',
        'wheel',
        # The desktop app is the Qt GUI plus core only. A build environment
        # that also has the "web" extra installed must not ship the web app.
        'pysimplemask.web',
        'dash',
        'plotly',
        'flask',
        # Nor the MCP bridge, with the "mcp" extra installed: the packaged
        # app does not listen for agents (packaging/entrypoint.py).
        'pysimplemask.agent.stdio',
        'mcp',
        # Nor numba, unless this build is to read Timepix4 files (above).
        *([] if with_timepix else timepix_modules),
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# Platform-specific EXE settings
import sys

if sys.platform == 'win32':
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name='pySimpleMask',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=str(spec_dir / 'packaging' / 'icon.ico'),
    )
elif sys.platform == 'linux':
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name='pySimpleMask',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name='pySimpleMask',
    )
else:
    # macOS or other — one-dir EXE + COLLECT wrapped in an .app bundle.
    # Mirrors the Linux branch's onedir shape (not onefile like Windows):
    # notarization and `codesign --deep` only cover code that's laid out as
    # separate files in the bundle, not binaries hidden inside PyInstaller's
    # onefile CArchive.
    # codesign_identity stays None: the release workflow does an explicit
    # `codesign --deep --options runtime` pass afterward so it can apply the
    # hardened-runtime entitlements notarization needs.
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name='pySimpleMask',
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name='pySimpleMask',
    )
    app = BUNDLE(
        coll,
        name='pySimpleMask.app',
        icon=str(spec_dir / 'packaging' / 'macos' / 'icon.icns'),
        bundle_identifier='gov.anl.aps.pysimplemask',
        info_plist={
            'NSHighResolutionCapable': True,
        },
    )