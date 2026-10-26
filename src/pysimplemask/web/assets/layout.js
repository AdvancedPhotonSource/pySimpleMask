// pySimpleMask web app: drag the gutters between the three columns to resize them; double-click a
// gutter to go back to the default size. The sizes are CSS variables on the page (--col1, --col3),
// kept in localStorage for the next visit.
(function () {
    "use strict";
    var KEY = "pysimplemask-layout";
    var root = document.documentElement;
    var MIN = {"--col1": 200, "--col3": 320, "--result-h": 160};
    var IMAGE_MIN = 320;              // the image column keeps at least this width
    var CONTROLS_MIN = 120;           // the controls under a result keep at least this height
    var sizes = {};
    try { sizes = JSON.parse(window.localStorage.getItem(KEY)) || {}; } catch (e) { sizes = {}; }
    Object.keys(sizes).forEach(function (name) { root.style.setProperty(name, sizes[name] + "px"); });

    function store() {
        try { window.localStorage.setItem(KEY, JSON.stringify(sizes)); } catch (e) { /* private window */ }
    }
    var pending = null;
    function relayout() {             // plots follow their containers
        if (pending) { return; }
        pending = window.setTimeout(function () { pending = null; window.dispatchEvent(new Event("resize")); }, 60);
    }
    function width(selector) {
        var el = document.querySelector(selector);
        return el ? el.getBoundingClientRect().width : 0;
    }

    var drag = null;
    document.addEventListener("mousedown", function (event) {
        var gutter = event.target.closest ? event.target.closest("[data-gutter]") : null;
        if (!gutter || event.button !== 0) { return; }
        var target = gutter.dataset.target === "previous" ? gutter.previousElementSibling
            : document.querySelector(gutter.dataset.target);
        if (!target) { return; }
        event.preventDefault();
        var axis = gutter.dataset.axis === "y" ? "y" : "x";
        var rect = target.getBoundingClientRect();
        var max;
        if (gutter.dataset.gutter === "--col1") {
            max = window.innerWidth - width(".tools-panel") - IMAGE_MIN;
        } else if (gutter.dataset.gutter === "--col3") {
            max = window.innerWidth - width(".side-panel") - IMAGE_MIN;
        } else {
            max = target.parentElement.getBoundingClientRect().height - CONTROLS_MIN;
        }
        drag = {name: gutter.dataset.gutter, axis: axis, sign: gutter.dataset.sign === "-1" ? -1 : 1,
                start: axis === "y" ? event.clientY : event.clientX,
                size: axis === "y" ? rect.height : rect.width, max: max};
        document.body.classList.add("dragging", axis === "y" ? "dragging-y" : "dragging-x");
    });
    document.addEventListener("mousemove", function (event) {
        if (!drag) { return; }
        var position = drag.axis === "y" ? event.clientY : event.clientX;
        var value = drag.size + drag.sign * (position - drag.start);
        value = Math.round(Math.max(MIN[drag.name] || 100, Math.min(drag.max, value)));
        root.style.setProperty(drag.name, value + "px");
        sizes[drag.name] = value;
        relayout();
    });
    document.addEventListener("mouseup", function () {
        if (!drag) { return; }
        drag = null;
        document.body.classList.remove("dragging", "dragging-x", "dragging-y");
        store();
        relayout();
    });
    document.addEventListener("dblclick", function (event) {
        var gutter = event.target.closest ? event.target.closest("[data-gutter]") : null;
        if (!gutter) { return; }
        root.style.removeProperty(gutter.dataset.gutter);
        delete sizes[gutter.dataset.gutter];
        store();
        relayout();
    });
}());
