# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The browser interface (``pysimplemask web``): a Dash app over one
:class:`~pysimplemask.core.model.SimpleMaskModel`, Qt-free.

Three columns under a top bar: the data (a folder browser, the file to load, its
metadata and the beam-center tools), the detector image, and the tools (the six mask
tabs with one Evaluate/Apply/Undo/Redo/Reset bar, the four partition modes, the
output). ``server`` holds the app and the model singleton; ``layout`` the shell;
``callbacks``, ``mask_callbacks`` and ``partition_callbacks`` the behavior; the look
is in ``assets/style.css``.
"""
