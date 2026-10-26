# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""A few callbacks dispatched through Dash's own endpoint, as the browser does: this checks
that what they return matches the outputs they declare and serializes to JSON."""

import json

import pytest

dash = pytest.importorskip("dash")

from pysimplemask.web import ids  # noqa: E402


def _entry(app, output_id, prop=None, changed=None):
    """The callback-map entry with ``output_id`` (``prop`` tells apart its properties) among
    its outputs and, when given, the ``changed`` prop id (``id.prop``) among its inputs.
    Keys are ``id.prop[@hash]`` for one output and ``..id.prop...id.prop..`` for several."""
    app._setup_server()                     # merges the callbacks registered with @callback
    wanted = f"{output_id}.{prop}" if prop else output_id + "."
    for key, entry in app.callback_map.items():
        outputs = [part.split("@")[0] for part in (key[2:-2] if key.startswith("..") else key).split("...")]
        if not any(o == wanted or (not prop and o.startswith(wanted)) for o in outputs):
            continue
        if changed and changed not in [f"{i['id']}.{i['property']}" for i in entry["inputs"]]:
            continue
        return key, entry
    raise KeyError(output_id)


def dispatch(app, output_id, values, prop=None, changed=None):
    """POST ``/_dash-update-component`` for the callback owning ``output_id`` with the input
    and state ``values`` ({"component-id": value}); the response payload."""
    key, entry = _entry(app, output_id, prop, changed)
    specs = entry["output"] if isinstance(entry["output"], list) else [entry["output"]]
    outputs = [{"id": o.component_id, "property": o.component_property} for o in specs]

    def filled(specs):
        out = []
        for spec in specs:
            cid = spec["id"]
            value = values.get(cid if isinstance(cid, str) else json.dumps(cid, sort_keys=True))
            if isinstance(cid, dict):               # a pattern-matching input: the list of matches
                out.append([])
            else:
                out.append({"id": cid, "property": spec["property"], "value": value})
        return out

    body = {"output": key, "outputs": outputs if len(outputs) > 1 else outputs[0],
            "inputs": filled(entry["inputs"]), "state": filled(entry["state"]),
            "changedPropIds": [changed or f"{entry['inputs'][0]['id']}.{entry['inputs'][0]['property']}"]}
    response = app.server.test_client().post("/_dash-update-component", data=json.dumps(body),
                                             content_type="application/json")
    assert response.status_code == 200, response.data[:500]
    return json.loads(response.data)["response"]


def test_load_then_refill_then_draw(web_app, synthetic_file):
    app = web_app.app
    out = dispatch(app, ids.ACTIVE, {ids.LOAD: 1, ids.FILE_PATH: synthetic_file, ids.BEAMLINE: "APS_8IDI",
                                     ids.BEGIN_IDX: 0, ids.NUM_FRAMES: 0, ids.METADATA_FNAME: ""})
    assert out[ids.ACTIVE]["data"] == synthetic_file and out[ids.STATUS]["children"].startswith("scan_0001")
    out = dispatch(app, ids.CHANNEL, {ids.LOADED: 1, ids.ACTIVE: synthetic_file}, prop="options")
    assert out[ids.CHANNEL]["value"] == "scattering * mask"
    assert sum(len(props) for props in out.values()) == 18          # every declared output answered
    out = dispatch(app, ids.META_CARD, {ids.META: 1})
    assert "beam_center_x" in out[ids.META_SHOWN]["data"]
    out = dispatch(app, ids.IMAGE, {ids.VIEW: 1, ids.CHANNEL: "scattering * mask", ids.COLORMAP: "viridis",
                                    ids.SCALE: "log", ids.CONTRAST: [0, 100], ids.SHOW_CENTER: ["center"],
                                    ids.FRAME: 0, ids.FRAME_AVG: 1, ids.DRAW_TABLE: [], ids.DRAW_SHAPE: "off",
                                    ids.DRAW_MODE: "exclusive", ids.ACTIVE: synthetic_file}, prop="figure")
    assert out[ids.IMAGE]["figure"]["data"][0]["type"] == "image"
    out = dispatch(app, ids.VIEW, {ids.MASK_EVALUATE: 1, ids.MASK_TABS: "threshold", ids.THRESH_LOW_ON: ["on"],
                                   ids.THRESH_LOW: 0, ids.THRESH_HIGH_ON: ["on"], ids.THRESH_HIGH: 50000,
                                   ids.DRAW_TABLE: [], ids.PIXELS: [], ids.OUTLIER_TARGET: "rings",
                                   ids.OUTLIER_METHOD: "percentile", ids.OUTLIER_CUTOFF: 3.0, ids.OUTLIER_NUM: 8,
                                   ids.PARAM_TABLE: []}, changed=f"{ids.MASK_EVALUATE}.n_clicks")
    assert out[ids.CHANNEL]["value"] == "preview" and out[ids.EVALUATED]["data"] == "threshold"
    values = {ids.COMPUTE: 1, ids.PARTITION_TABS: "q-phi", ids.GROUPINDEX: [], ids.EVALUATED: None,
              ids.QPHI_DQ: 2, ids.QPHI_SQ: 4, ids.QPHI_DP: 2, ids.QPHI_SP: 4, ids.QPHI_STYLE: "linear",
              ids.QPHI_OFFSET: 0, ids.QPHI_FOLD: 1}
    out = dispatch(app, ids.PARTITION_STATUS, values, changed=f"{ids.COMPUTE}.n_clicks")
    assert "computed" in out[ids.PARTITION_STATUS]["children"]
    out = dispatch(app, ids.GROUPINDEX, {ids.VIEW: 2, ids.GROUPINDEX: []}, prop="options")
    assert out[ids.GROUPINDEX]["options"][0]["disabled"]


def test_every_callback_takes_its_declared_arguments(web_app):
    """A callback whose function takes fewer parameters than its inputs and states fails
    only when Dash dispatches it (a 500 in the browser), so check the signatures here."""
    import inspect

    app = web_app.app
    app._setup_server()
    bad = []
    for key, entry in app.callback_map.items():
        func = getattr(entry.get("callback"), "__wrapped__", None)
        if func is None:                                   # a clientside callback
            continue
        params = list(inspect.signature(func).parameters.values())
        if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
            continue
        expected = len(entry["inputs"]) + len(entry["state"])
        positional = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                                       inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        if len(positional) != expected:
            bad.append(f"{func.__name__}: {len(positional)} parameters for {expected} inputs and states")
    assert not bad, bad
