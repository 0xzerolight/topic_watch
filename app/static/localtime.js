// Show stored UTC times in the reader's own time zone.
//
// The server cannot know the zone, so it renders a labelled UTC time inside
// <time data-localtime> (see the `localtime` filter) and this script replaces it.
// htmx:load fires for the page itself and again for every fragment swapped in.
(function () {
    "use strict";

    function localize(time) {
        var date = new Date(time.getAttribute("datetime"));
        if (isNaN(date)) return;
        var text = date.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
        if (time.getAttribute("data-localtime") === "title") {
            var note = time.getAttribute("data-note");
            time.title = note ? text + " \u00b7 " + note : text;
        } else {
            time.textContent = text;
        }
    }

    document.addEventListener("htmx:load", function (event) {
        var root = event.detail.elt;
        if (root.matches("time[data-localtime]")) localize(root);
        root.querySelectorAll("time[data-localtime]").forEach(localize);
    });
})();
