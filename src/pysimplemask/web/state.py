# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""The ticks the callbacks write to the ``VIEW``, ``META`` and ``LOADED`` stores: a new value
every time, so the callbacks that depend on them always run."""

import itertools

_counter = itertools.count(1)


def tick() -> int:
    """A value never returned before."""
    return next(_counter)
