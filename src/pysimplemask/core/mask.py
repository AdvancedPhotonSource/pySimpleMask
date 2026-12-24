# Copyright © UChicago Argonne LLC
# See LICENSE file for details
# import matplotlib.pyplot as plt  # unused: only the commented-out show_mask helpers
import logging
import os

import h5py
import hdf5plugin  # noqa: F401  # registers HDF5 compression plugins (bitshuffle/lz4)
import numpy as np
import skimage.io as skio

logger = logging.getLogger(__name__)

# Angular maps whose constraint ranges are treated as periodic (period 360°)
# by MaskParameter. The GUI uses the same predicate to decide which spin boxes
# may be set beyond the map's own min/max.
PERIODIC_ANGLE_MAPS = ("phi", "chi", "alpha")


def is_periodic_angle_map(xmap_name, unit):
    """True when a constraint on ``xmap_name`` is an angle in degrees whose
    range may cross the ±180° seam (e.g. ``[170, 190]`` or ``[-190, -170]``)."""
    return xmap_name in PERIODIC_ANGLE_MAPS and unit == "deg"


# unused (no references):
# def create_qring(qmin, qmax, pmin, pmax, qnum=1, flag_const_width=True):
#     qrings = []
#     if qmin > qmax:
#         qmin, qmax = qmax, qmin
#     qcen = (qmin + qmax) / 2.0
#     qhalf = (qmax - qmin) / 2.0
#
#     for n in range(1, qnum + 1):
#         if flag_const_width:
#             low = qcen * n - qhalf
#             high = qcen * n + qhalf
#         else:
#             low = (qcen - qhalf) * n
#             high = (qcen + qhalf) * n
#         qrings.append((low, high, pmin, pmax))
#     return qrings


class MaskBase:
    def __init__(self, shape=(512, 1024)) -> None:
        self.shape = shape
        self.zero_loc = None
        self.mtype = "base"
        self.qrings = []
        # What the last evaluate was asked for, in plain values (numbers,
        # strings, lists) that end up in the record of how a mask was made;
        # see MaskAssemble.describe_steps.
        self.info = {}

    def describe(self):
        if self.zero_loc is None:
            return "Mask is not initialized"
        bad_num = len(self.zero_loc[0])
        total_num = self.shape[0] * self.shape[1]
        ratio = bad_num / total_num * 100.0
        msg = f"{self.mtype}: bad_pixel: {bad_num}/{ratio:0.3f}%"
        return msg

    def get_mask(self):
        mask = np.ones(self.shape, dtype=bool)
        if self.zero_loc is not None:
            mask[tuple(self.zero_loc)] = 0
        return mask

    def combine_mask(self, mask):
        if self.zero_loc is not None:
            if mask is None:
                mask = self.get_mask()
            else:
                mask[tuple(self.zero_loc)] = 0
        return mask

    # unused (debug helper):
    # def show_mask(self):
    #     plt.imshow(self.get_mask(), vmin=0, vmax=1, cmap=plt.cm.jet)
    #     plt.show()


class MaskList(MaskBase):
    def __init__(self, shape=(512, 1024)) -> None:
        super().__init__(shape=shape)
        self.mtype = "list"
        self.xylist = None

    # unused (no references):
    # def append_zero_pt(self, row, col):
    #     self.zero_loc = np.append(
    #         self.zero_loc, np.array([row, col]).reshape(2, 1), axis=1
    #     )

    def evaluate(self, zero_loc=None):
        self.zero_loc = zero_loc
        self.info = {}


_MASK_HDF_EXTS = (".hdf", ".h5", ".hdf5")
_MASK_TIFF_EXTS = (".tiff", ".tif")


def read_mask_file(fname, key=None, shape=None):
    """Read the mask of a mask file: a TIFF, or the dataset ``key`` of an HDF
    file. A pixel is kept where the value is above 0, masked where it is 0 or
    less.

    A stack of one image counts as that image. With ``shape``, that of the
    image the mask is for, a mask that is its transpose is turned to it; a
    mask of any other shape is returned as it is.

    Returns ``(keep, reason)``: a 2-D boolean array, True where the pixel is
    kept; or None with the ``reason`` why there is no mask to give.
    """
    if not fname or not os.path.isfile(fname):
        return None, "no such file"
    _, ext = os.path.splitext(fname)
    if ext in _MASK_HDF_EXTS:
        if not key:
            return None, "no HDF path is selected"
        try:
            with h5py.File(fname, "r") as f:
                data = f[key][()]
        except Exception as exc:
            return None, f"cannot read {key}: {exc}"
    elif ext in _MASK_TIFF_EXTS:
        try:
            data = skio.imread(fname).astype(np.int64)
        except Exception as exc:
            return None, f"cannot read the TIFF file: {exc}"
    else:
        return None, "only TIFF and HDF files are supported"

    data = np.asarray(data)
    if data.dtype.kind not in "biuf":
        return None, f"not numbers: {data.dtype}"
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        return None, f"not an image: its shape is {data.shape}"
    if shape is not None and data.shape != tuple(shape):
        if data.shape[::-1] == tuple(shape):
            data = np.swapaxes(data, 0, 1)
    return np.logical_not(data <= 0), ""


class MaskFile(MaskBase):
    def __init__(self, shape=(512, 1024), fname=None, **kwargs) -> None:
        super().__init__(shape=shape)
        self.mtype = "file"
        self.fname = None  # path of the last successfully loaded mask file

    def evaluate(self, fname=None, key=None):
        self.fname = None
        self.info = {}
        if not os.path.isfile(fname):
            return

        keep, reason = read_mask_file(fname, key, self.shape)
        if keep is not None and keep.shape != tuple(self.shape):
            reason = f"its shape {keep.shape} is not that of the image {self.shape}"
            keep = None
        if keep is None:
            logger.error("no mask is taken from %s: %s", fname, reason)
            self.zero_loc = None
            return

        self.zero_loc = np.array(np.nonzero(np.logical_not(keep)))
        self.fname = fname
        self.info = {"file": os.path.realpath(fname)}
        if os.path.splitext(fname)[1] in _MASK_HDF_EXTS:
            self.info["key"] = key


class MaskThreshold(MaskBase):
    def __init__(self, shape=(512, 1024)) -> None:
        super().__init__(shape=shape)

    def evaluate(
        self, saxs_lin=None, low=0, high=1e8, low_enable=True, high_enable=True
    ):
        mask = np.ones_like(saxs_lin, dtype=bool)
        if low_enable:
            mask = mask * (saxs_lin >= low)
        if high_enable:
            mask = mask * (saxs_lin < high)
        mask = np.logical_not(mask)
        self.zero_loc = np.array(np.nonzero(mask))
        # None: that side was not applied
        self.info = {
            "low": float(low) if low_enable else None,
            "high": float(high) if high_enable else None,
        }


class MaskParameter(MaskBase):
    """
    use a ring on the qmap to define the mask
    """

    def __init__(self, shape=(512, 1024)) -> None:
        super().__init__(shape=shape)
        self.constraints = []
        self.group_index_map = None
        self.num_groups = 0
        self.row_masks = []

    def evaluate(self, qmap=None, constraints=None):
        constraints = constraints or []
        mask = np.ones(self.shape, dtype=bool)
        group_index_map = np.zeros(self.shape, dtype=np.uint32)
        row_masks = []
        for i, (xmap_name, logic, unit, vbeg, vend) in enumerate(constraints):
            xmap = qmap[xmap_name]
            if is_periodic_angle_map(xmap_name, unit):
                # deal with the periodicity of the angle,
                # vbeg, vend = 160, 200 or vbeg, vend = -200, -160
                # (exactly one bound may lie beyond ±180; the other must be
                # inside [-180, 180] for the wrap to apply)
                xmap = np.copy(xmap)
                if vbeg <= -180 and -180 <= vend <= 180:
                    xmap[xmap > vend] -= 360.0
                if vend > 180 and -180 <= vbeg <= 180:
                    xmap[xmap < vbeg] += 360.0
            mask_t = (xmap >= vbeg) * (xmap <= vend)
            if not mask_t.any():
                logger.warning(
                    "mask_parameter row %d (%s %s [%g, %g] %s) matches no pixels; "
                    "%s spans [%g, %g] on this detector",
                    i + 1, xmap_name, logic, vbeg, vend, unit,
                    xmap_name, np.nanmin(qmap[xmap_name]), np.nanmax(qmap[xmap_name]),
                )
            if logic == "AND":
                mask = np.logical_and(mask, mask_t)
            elif logic == "OR":
                mask = np.logical_or(mask, mask_t)
            # group-index labels each pixel with the constraint row (1-based) whose
            # own range captured it, independent of the AND/OR combination above.
            # Rows are assumed spatially non-overlapping; a compound region built
            # from several AND-ed rows simply ends up labeled by the last one.
            group_index_map[mask_t] = i + 1
            row_masks.append(mask_t)
        if constraints and not mask.any():
            logger.warning(
                "mask_parameter: the combined %d constraint row(s) leave no valid pixels",
                len(constraints),
            )
        group_index_map[~mask] = 0
        self.zero_loc = np.array(np.nonzero(~mask))
        self.group_index_map = group_index_map
        self.num_groups = len(constraints)
        self.constraints = constraints
        self.row_masks = row_masks
        self.info = {
            "constraints": [
                [str(xmap_name), str(logic), str(unit), float(vbeg), float(vend)]
                for xmap_name, logic, unit, vbeg, vend in constraints
            ]
        }

    def find_overlaps(self, mask=None):
        """Pairs of constraint rows whose own (pre AND/OR) candidate masks
        overlap, restricted to `mask` (default: this worker's own final mask).

        Returns a list of (row_i, row_j, pixel_count) tuples, 1-based, one per
        conflicting pair. Empty if every row's own captured region is disjoint
        from every other row's — the assumption group-index-based features rely
        on.
        """
        if mask is None:
            mask = self.get_mask()
        conflicts = []
        for i in range(len(self.row_masks)):
            for j in range(i + 1, len(self.row_masks)):
                count = int(np.count_nonzero(self.row_masks[i] & self.row_masks[j] & mask))
                if count:
                    conflicts.append((i + 1, j + 1, count))
        return conflicts

    def describe_constraint(self, row_index_1based):
        """Human-readable description of one constraint row, for diagnostics."""
        xmap_name, logic, unit, vbeg, vend = self.constraints[row_index_1based - 1]
        return f"row {row_index_1based} ({xmap_name} {logic} [{vbeg:g}, {vend:g}] {unit})"


class MaskArray(MaskBase):
    def __init__(self, shape=(512, 1024)) -> None:
        super().__init__(shape=shape)

    def evaluate(self, arr=None):
        self.info = {}
        if arr is not None:
            self.zero_loc = np.array(np.nonzero(arr))


class MaskDraw(MaskArray):
    """Same as MaskArray, plus an optional group-index map for pixels covered
    by tracked (numbered, inclusive) draw ROIs. See MaskParameter.group_index_map
    for the analogous concept on the Parametrization tab."""

    def __init__(self, shape=(512, 1024)) -> None:
        super().__init__(shape=shape)
        self.group_index_map = None
        self.num_groups = 0
        self.row_masks = {}

    def evaluate(self, arr=None, group_index_map=None, row_masks=None):
        super().evaluate(arr=arr)
        self.group_index_map = group_index_map
        self.num_groups = int(group_index_map.max()) if group_index_map is not None else 0
        self.row_masks = row_masks or {}

    def find_overlaps(self, mask=None):
        """Pairs of tracked draw groups whose own (pre last-write-wins) filled
        region overlaps, restricted to `mask` (default: this worker's own final
        mask). Mirrors MaskParameter.find_overlaps."""
        if mask is None:
            mask = self.get_mask()
        conflicts = []
        keys = sorted(self.row_masks)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                i, j = keys[a], keys[b]
                count = int(np.count_nonzero(self.row_masks[i] & self.row_masks[j] & mask))
                if count:
                    conflicts.append((i, j, count))
        return conflicts

    def describe_constraint(self, row_index_1based):
        """Human-readable description of one tracked draw group, for diagnostics."""
        return f"draw group {row_index_1based}"


class MaskAssemble:
    REPLACEABLE_TARGETS = ("mask_draw", "mask_parameter", "mask_beamstop")

    def __init__(self, shape=(128, 128), saxs_lin=None, qmap=None) -> None:
        self.workers = {
            "mask_blemish": MaskFile(shape),
            "mask_file": MaskFile(shape),
            "mask_threshold": MaskThreshold(shape),
            "mask_list": MaskList(shape),
            "mask_draw": MaskDraw(shape),
            "mask_outlier": MaskList(shape),
            "mask_parameter": MaskParameter(shape),
            "mask_beamstop": MaskArray(shape),
        }
        self.shape = shape
        self.saxs_lin = saxs_lin
        self.qmap = qmap

        # Human-readable account of what self.blemish is made of: the detector
        # default (if ADHelper has one for this shape) and any blemish file
        # applied through the "mask_blemish" target. Empty means self.blemish
        # is the all-ones fallback, i.e. no blemish at all.
        self.blemish_sources = []
        self.blemish = self.get_default_blemish()
        self.mask_record = [np.ones_like(self.saxs_lin, dtype=bool), self.blemish]
        self.mask_ptr = 1
        # 0: no mask; 1: apply the default mask
        self.mask_ptr_min = 0
        # Parallel to mask_record (same indices, kept in lockstep by apply()
        # and redo_undo()): the (target, worker_mask, info) contributions whose
        # AND is that mask_record entry; info is the worker's ``info`` when it
        # was applied. Targets in REPLACEABLE_TARGETS are
        # re-evaluated from live state (draw ROIs, the constraint table, the
        # current beam center), so re-applying one replaces its previous
        # contribution instead of ANDing on top of it — AND can never recover
        # a pixel an earlier, narrower apply already excluded.
        default_blemish = {"source": ", ".join(self.blemish_sources) or "none"}
        self.contribution_record = [
            (),
            (("mask_blemish", self.blemish, default_blemish),),
        ]

    def update_qmap(self, qmap_all):
        self.qmap = qmap_all

    def get_default_blemish(self):
        try:
            from ADHelper.loader import get_blemish

            blemish = get_blemish(detector_shape=self.shape)
            if blemish is not None:
                # ADHelper returns whatever dtype the blemish file was saved with
                # (e.g. uint8); this mask feeds self.mask directly, and a non-bool
                # mask silently turns boolean masking (xmap[mask]) into advanced
                # integer indexing elsewhere.
                self.blemish_sources.append("detector default")
                return blemish.astype(bool)
        except ImportError:
            pass  # ADHelper not installed — fall back
        except Exception:
            pass  # ADHelper failed — fall back
        logger.info("No default blemish found for shape %s", self.shape)
        return np.ones(self.shape, dtype=bool)

    def apply(self, target=None):
        if target is None:
            return self.get_mask()

        worker_mask = self.get_one_mask(target)
        if target == "mask_blemish":
            # A blemish file applied on top of the detector default is part of
            # the blemish itself, not just another mask step: the saved
            # /qmap/blemish, the report's blemish panel and "reset to blemish"
            # must all see default AND file.
            self.blemish = np.logical_and(self.blemish, worker_mask)
            fname = getattr(self.workers[target], "fname", None)
            source = os.path.basename(fname) if fname else "file"
            if source not in self.blemish_sources:
                self.blemish_sources.append(source)
        contributions = self._contributions_with(target, worker_mask)
        mask = self._combine(contributions)

        if not np.array_equal(self.get_mask(), mask):
            del self.mask_record[self.mask_ptr + 1 :]
            del self.contribution_record[self.mask_ptr + 1 :]
            self.mask_record.append(mask)
            self.contribution_record.append(contributions)
            self.mask_ptr += 1
        return self.get_mask()

    def _contributions_with(self, target, worker_mask):
        """The contributions of the current mask with that of ``target``
        added, or put in the place of its earlier one if ``target`` is one of
        ``REPLACEABLE_TARGETS``."""
        contributions = self.contribution_record[self.mask_ptr]
        if target in self.REPLACEABLE_TARGETS:
            contributions = tuple(c for c in contributions if c[0] != target)
        info = dict(self.workers[target].info)
        return contributions + ((target, worker_mask, info),)

    def _combine(self, contributions):
        mask = np.ones(self.shape, dtype=bool)
        for _, contribution, _ in contributions:
            mask = np.logical_and(mask, contribution)
        return mask

    def mask_if_applied(self, target):
        """The mask that ``apply(target)`` would give, without applying it:
        what an evaluated mask would do, before anything is changed."""
        return self._combine(self._contributions_with(target, self.get_one_mask(target)))

    def evaluate(self, target, info=None, **kwargs):
        """Evaluate the worker of ``target``. ``info`` (a dict of plain
        values, optional) adds to what the worker itself records of the
        evaluation: what its arguments do not tell, such as the settings that
        a list of outlier pixels was found with."""
        if target == "mask_threshold":
            self.workers[target].evaluate(self.saxs_lin, **kwargs)
        elif target == "mask_parameter":
            self.workers[target].evaluate(qmap=self.qmap, **kwargs)
        else:
            self.workers[target].evaluate(**kwargs)
        if info:
            self.workers[target].info = {**self.workers[target].info, **info}

        return self.workers[target].describe()

    def describe_steps(self):
        """How the current mask was made: one dict per contribution, in the
        order they were applied, with the ``target``, the number of
        ``masked_pixels`` of that contribution alone, and its settings."""
        steps = []
        for target, contribution, info in self.contribution_record[self.mask_ptr]:
            masked = contribution.size - np.count_nonzero(contribution)
            steps.append({"target": target, "masked_pixels": int(masked), **info})
        return steps

    def redo_undo(self, action="redo"):
        if action == "undo":
            if self.mask_ptr > self.mask_ptr_min:
                self.mask_ptr -= 1
        elif action == "redo":
            if self.mask_ptr < len(self.mask_record) - 1:
                self.mask_ptr += 1
        elif action == "reset":
            # if 1 + mask_ptr_min = 2: keep the default mask
            # if 1 + mask_ptr_min = 1: no default mask
            while len(self.mask_record) > 1 + self.mask_ptr_min:
                self.mask_record.pop()
                self.contribution_record.pop()
            self.mask_ptr = self.mask_ptr_min

    def get_one_mask(self, target):
        return self.workers[target].get_mask()

    def get_mask(self):
        # get the current combined mask
        mask = self.mask_record[self.mask_ptr]
        return mask

    # unused (debug helper):
    # def show_mask(self):
    #     plt.imshow(self.get_mask())
    #     plt.show()


# unused (debug/test helpers):
# def test_01(shape=(64, 64)):
#     a = MaskList(shape)
#     a.evaluate(np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64))
#     a.append_zero_pt(10, 20)
#     a.show_mask()
#
#
# def test_02(shape=(512, 1024)):
#     a = MaskFile(shape)
#     a.evaluate(fname="test_qmap.h5", key="/data/mask")
#     a.show_mask()
#
#
# def test_03(shape=(512, 1024)):
#     a = MaskArray(shape)
#     mask = np.random.randint(0, 2, size=shape)
#     a.evaluate(mask)
#     a.show_mask()
#
#
# def test_04(shape=(512, 1024)):
#     ma = MaskAssemble(shape)
#     ma.evaluate("blemish_file", fname="test_qmap.h5", key="/data/mask")
#     ma.evaluate("mask_list", zero_loc=np.array([[1, 2, 3], [1, 2, 3]], dtype=np.int64))
#     ma.show_mask()
#
#
# if __name__ == "__main__":
#     test_01()
