// pySimpleMask web app: a number typed into a number box with a min or a max (the frames boxes) is brought
// into that range when it is entered (Enter or leaving the box), before Dash reads it; Dash itself
// gives no value for a number out of range.
(function () {
    "use strict";
    function clamp(event) {
        var box = event.target;
        if (!box || box.tagName !== "INPUT" || box.type !== "number" || box.value === "") { return; }
        var value = parseFloat(box.value);
        if (isNaN(value)) { return; }
        var low = box.min === "" ? NaN : parseFloat(box.min);
        var high = box.max === "" ? NaN : parseFloat(box.max);
        var clamped = value;
        if (!isNaN(high) && clamped > high) { clamped = high; }
        if (!isNaN(low) && clamped < low) { clamped = low; }
        if (clamped !== value) { box.value = String(clamped); }
    }
    // capture phase on the document: runs before React's handlers on the app's root
    document.addEventListener("keydown", function (event) {
        if (event.key === "Enter") { clamp(event); }
    }, true);
    document.addEventListener("focusout", clamp, true);
}());
