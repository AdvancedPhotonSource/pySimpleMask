# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""Small layout pieces shared by the panels of the web app (fields, sections, buttons,
tables). Their look is in ``assets/style.css``."""

from __future__ import annotations

from dash import dash_table, dcc, html

# the look of every DataTable of the app (cell font and numbers: assets/style.css)
TABLE_HEADER = {"fontWeight": 600, "fontSize": 11.5, "color": "#4b4a46", "backgroundColor": "#f7f6f3",
                "border": "none", "borderBottom": "1px solid #e5e4df"}
TABLE_DATA = {"border": "none", "borderBottom": "1px solid #efeeea"}
_TABLE_STYLE = dict(
    style_table={"overflowX": "auto", "maxHeight": "32vh", "overflowY": "auto"},
    style_cell={"fontSize": 12, "padding": "4px 8px", "fontFamily": "inherit", "textAlign": "right",
                "whiteSpace": "nowrap"},
    style_header=TABLE_HEADER,
    style_data=TABLE_DATA,
)


def number(id_, value=None, *, step="any", min_=None, max_=None, placeholder=None, debounce=True,
           class_name: str = "number") -> dcc.Input:
    return dcc.Input(id=id_, type="number", value=value, step=step, min=min_, max=max_, placeholder=placeholder,
                     debounce=debounce, className=class_name)


def text(id_, value=None, placeholder=None, *, debounce=True) -> dcc.Input:
    return dcc.Input(id=id_, type="text", value=value, placeholder=placeholder, debounce=debounce, className="text")


def dropdown(id_, options, value=None, *, placeholder=None, clearable=False, searchable=False,
             class_name="dropdown") -> dcc.Dropdown:
    opts = [o if isinstance(o, dict) else {"label": str(o), "value": o} for o in options]
    return dcc.Dropdown(id=id_, options=opts, value=value, placeholder=placeholder, clearable=clearable,
                        searchable=searchable, className=class_name)


def segmented(id_, options, value, *, class_name: str = "segmented", **kwargs) -> dcc.RadioItems:
    """Radio items drawn as one row of buttons (``class_name`` "segmented tiny" for a 26 px one)."""
    opts = [o if isinstance(o, dict) else {"label": str(o), "value": o} for o in options]
    return dcc.RadioItems(id=id_, options=opts, value=value, inline=True, className=class_name, **kwargs)


def toggles(id_, options, value=(), **kwargs) -> dcc.Checklist:
    opts = [o if isinstance(o, dict) else {"label": str(o), "value": o} for o in options]
    return dcc.Checklist(id=id_, options=opts, value=list(value), className="toggles", **kwargs)


def field(label: str, component, unit: str = "", title: str | None = None, *, wide: bool = False,
          half: bool = False) -> html.Div:
    """A labeled control with its unit, one row of a panel; ``wide`` gives the control the
    whole row (a path), ``half`` one cell of a ``.fields`` grid with the label beside it and
    no unit column (a short dropdown, a pair of boxes)."""
    if wide or half:
        return html.Div([html.Label(label), component], className="field half" if half else "field wide", title=title)
    return html.Div([html.Label(label), component, html.Span(unit, className="unit")], className="field", title=title)


def section(title: str | None, *children, hint: str | None = None) -> html.Div:
    head = [html.H4(title)] if title else []
    return html.Div([*head, *([html.P(hint, className="hint")] if hint else []), *children], className="section")


def button(label, id_, *, primary: bool = False, title: str | None = None, disabled: bool = False,
           class_name: str = "") -> html.Button:
    names = ["button", "primary" if primary else "", class_name]
    return html.Button(label, id=id_, n_clicks=0, className=" ".join(n for n in names if n), title=title,
                       disabled=disabled)


def link_button(label, id_, *, title: str | None = None) -> html.Button:
    return html.Button(label, id=id_, n_clicks=0, className="link-button", title=title)


def button_row(*buttons) -> html.Div:
    return html.Div(list(buttons), className="button-row")


def card(title: str, *children, id_: str | None = None, actions=None) -> html.Div:
    """A titled box of the side columns; ``actions`` go at the right of the title."""
    head = html.Div([html.Span(title), *([html.Div(actions, className="card-actions")] if actions else [])],
                    className="card-title")
    body = html.Div(list(children), className="card-body", **({"id": id_} if id_ else {}))
    return html.Div([head, body], className="card")


def note(id_, text_: str = "", *, class_name: str = "note") -> html.Div:
    return html.Div(text_, id=id_, className=class_name)


def table(id_, columns, **kwargs) -> dash_table.DataTable:
    """A results table; ``columns`` are (id, name[, format]) tuples or column dicts."""
    cols = []
    for spec in columns:
        if isinstance(spec, dict):
            cols.append(spec)
            continue
        col = {"id": spec[0], "name": spec[1]}
        if len(spec) > 2:
            col.update(type="numeric", format=spec[2])
        cols.append(col)
    return dash_table.DataTable(id=id_, columns=cols, data=[], **{**_TABLE_STYLE, **kwargs})
