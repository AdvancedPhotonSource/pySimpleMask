# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Component ids shared between the shell of the web app and its panels.

The shell keeps the app state in ``dcc.Store`` components; the panels read it
through these ids and name their own components with their own prefix.
"""

# ── app state (dcc.Store) ──────────────────────────────────────────────────────
ACTIVE = "state-active"          # path of the file loaded into the model (str | None)
LOADED = "state-loaded"          # tick: a file was loaded (panels refill their options)
VIEW = "state-view"              # tick: the model changed, the image must be drawn again
META = "state-meta"              # tick: the metadata changed (center moved, parameters updated)
META_SHOWN = "state-meta-shown"  # {key: value} as the metadata fields were last filled
EVALUATED = "state-evaluated"    # mask tab whose candidate was evaluated and not yet applied
PIXELS = "state-pixels"          # the manual pixel list: [[x, y], ...]
STATUS = "status"                # top bar: the file shown

# ── data column: browse, load, metadata, beam center ──────────────────────────
FOLDER = "browse-folder"
FOLDER_UP = "browse-up"
FILE_FILTER = "browse-filter"
FILE_RESCAN = "browse-rescan"
FILE_TABLE = "browse-table"
FILE_HINT = "browse-hint"
FILE_PATH = "file-path"
BEAMLINE = "beamline"
BEGIN_IDX = "begin-idx"
NUM_FRAMES = "num-frames"
METADATA_FNAME = "metadata-fname"
LOAD = "load-btn"
UPLOAD = "upload-file"
LOAD_NOTE = "load-note"
META_CARD = "meta-card"
META_FIELD = "meta-field"        # pattern-matching: {"type": META_FIELD, "key": <metadata key>}
UPDATE_PARAMS = "update-params-btn"
META_NOTE = "meta-note"
FIND_CENTER = "find-center-btn"
BEAMSTOP = "beamstop-diameter"
GOTO_MAX = "goto-max-btn"
SWAP_XY = "swap-xy-btn"

# ── image panel ───────────────────────────────────────────────────────────────
CHANNEL = "image-channel"
COLORMAP = "image-colormap"
SCALE = "image-scale"
CONTRAST = "image-contrast"
SHOW_CENTER = "image-center"
PICK = "image-pick"              # what a click on the image does: none | center | pixel
FRAME = "image-frame"
FRAME_AVG = "image-frame-avg"
FRAME_TOTAL = "image-frame-total"   # "of N" beside the frame box
FRAME_BOX = "image-frame-box"    # the frames controls, shown for the rawdata channel only
IMAGE = "image-graph"
READOUT = "image-readout"

# ── mask ──────────────────────────────────────────────────────────────────────
MASK_TABS = "mask-tabs"
MASK_EVALUATE = "mask-evaluate-btn"
MASK_APPLY = "mask-apply-btn"
MASK_UNDO = "mask-undo-btn"
MASK_REDO = "mask-redo-btn"
MASK_RESET = "mask-reset-btn"
MASK_STATUS = "mask-status"
# files tab
MASKFILE_PATH = "maskfile-path"
MASKFILE_KEY = "maskfile-key"
BLEMISH_PATH = "blemish-path"
BLEMISH_KEY = "blemish-key"
# draw tab
DRAW_SHAPE = "draw-shape"
DRAW_MODE = "draw-mode"
DRAW_TABLE = "draw-table"
DRAW_CLEAR = "draw-clear-btn"
# threshold tab
THRESH_LOW_ON = "thresh-low-enable"
THRESH_LOW = "thresh-low"
THRESH_LOW_PRESET = "thresh-low-preset"
THRESH_HIGH_ON = "thresh-high-enable"
THRESH_HIGH = "thresh-high"
THRESH_HIGH_PRESET = "thresh-high-preset"
MORPH_ERODE = "morph-erode"
MORPH_DILATE = "morph-dilate"
MORPH_OPEN = "morph-open"
MORPH_CLOSE = "morph-close"
# manual tab
PIXEL_TEXT = "pixel-text"
PIXEL_ADD = "pixel-add-btn"
PIXEL_OPTIONS = "pixel-options"      # checklist: "rowcol", "onebased"
PIXEL_UPLOAD = "pixel-upload"
PIXEL_SIMILAR = "pixel-similar"      # checklist: "similar"
PIXEL_RADIUS = "pixel-radius"
PIXEL_VARIATION = "pixel-variation"
PIXEL_LIST = "pixel-list"
PIXEL_COUNT = "pixel-count"
PIXEL_CLEAR = "pixel-clear-btn"
# outlier tab
OUTLIER_TARGET = "outlier-target"
OUTLIER_METHOD = "outlier-method"
OUTLIER_CUTOFF = "outlier-cutoff"
OUTLIER_NUM = "outlier-num"
OUTLIER_NUM_LABEL = "outlier-num-label"
OUTLIER_GRAPH = "outlier-graph"
# parametrization tab
PARAM_MAP = "param-map"
PARAM_RANGE = "param-range"
PARAM_BEGIN = "param-begin"
PARAM_END = "param-end"
PARAM_LOGIC = "param-logic"
PARAM_ADD = "param-add-btn"
PARAM_TABLE = "param-table"
PARAM_SAVE = "param-save-btn"
PARAM_DOWNLOAD = "param-download"
PARAM_UPLOAD = "param-upload"
PARAM_CLEAR = "param-clear-btn"

# ── partition ─────────────────────────────────────────────────────────────────
PARTITION_TABS = "partition-tabs"
GROUPINDEX = "partition-groupindex"
COMPUTE = "partition-compute-btn"
PARTITION_STATUS = "partition-status"
QPHI_DQ, QPHI_SQ, QPHI_DP, QPHI_SP = "qphi-dq", "qphi-sq", "qphi-dp", "qphi-sp"
QPHI_STYLE, QPHI_OFFSET, QPHI_FOLD = "qphi-style", "qphi-phi-offset", "qphi-symmetry-fold"
XY_DX, XY_SX, XY_DY, XY_SY = "xy-dx", "xy-sx", "xy-dy", "xy-sy"
EQ_DQ, EQ_SQ, EQ_DP, EQ_SP = "eqephi-dq", "eqephi-sq", "eqephi-dp", "eqephi-sp"
GEN_MAP0, GEN_MAP1 = "gen-map0", "gen-map1"
GEN_DN0, GEN_SN0, GEN_DN1, GEN_SN1 = "gen-dn0", "gen-sn0", "gen-dn1", "gen-sn1"
GEN_STYLE = "gen-style"

# ── output ────────────────────────────────────────────────────────────────────
SAVE_PATH = "save-path"
SAVE_QMAP = "save-qmap-btn"
SAVE_MASK = "save-mask-btn"
SAVE_REPORT = "save-report-btn"
DOWNLOAD_QMAP = "download-qmap-btn"
DOWNLOAD_MASK = "download-mask-btn"
DOWNLOAD_REPORT = "download-report-btn"
DOWNLOAD = "download"
REPORT_ORIENTATION = "report-orientation"
REPORT_PREVIEW_BTN = "report-preview-btn"
REPORT_PREVIEW = "report-preview"
SAVE_STATUS = "save-status"
