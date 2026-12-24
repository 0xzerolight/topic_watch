(function () {
    "use strict";

    var STORAGE_KEY = "topic-watch-browser-notifications";
    // The newest finding already announced in this browser, shared by every tab.
    var CURSOR_KEY = "topic-watch-last-finding-id";
    var FINDINGS_POLL_MS = 60000;
    // More than this many at once (a laptop waking up) become one notification.
    var FINDINGS_BURST = 3;

    function isSupported() {
        return "Notification" in window;
    }

    function isEnabled() {
        try {
            return localStorage.getItem(STORAGE_KEY) === "true";
        } catch (e) {
            return false;
        }
    }

    function setEnabled(val) {
        try {
            localStorage.setItem(STORAGE_KEY, val ? "true" : "false");
            // Switching off forgets the cursor, so switching back on later starts
            // from that moment instead of announcing everything missed in between.
            if (!val) localStorage.removeItem(CURSOR_KEY);
        } catch (e) {}
        if (val) pollFindings();
        else tabCursor = null;
    }

    function requestPermissionIfNeeded() {
        if (!isSupported()) return Promise.resolve("denied");
        if (Notification.permission === "granted") return Promise.resolve("granted");
        if (Notification.permission === "denied") return Promise.resolve("denied");
        return Notification.requestPermission();
    }

    /**
     * Show a browser notification if enabled and permitted.
     * @param {string} title
     * @param {string} body
     * @param {object} options - optional: { url: string, tag: string }
     * @returns {boolean} true if a notification was actually constructed. AUG-128:
     *   callers that need to know whether the platform can really display
     *   notifications (not just whether permission was granted) must check this.
     */
    function show(title, body, options) {
        if (!isSupported() || !isEnabled()) return false;
        if (Notification.permission !== "granted") return false;

        // AUG-219: no shared fixed tag. The Notifications API replaces any
        // same-origin notification sharing a tag, so a fixed tag collapsed
        // alerts from different topics into one visible notification. Callers
        // that want a topic-scoped tag (e.g. to replace only that topic's own
        // prior alert) pass options.tag; otherwise each notification is distinct.
        var opts = { body: body };
        if (options && options.tag) {
            opts.tag = options.tag;
        }

        // On some platforms (e.g. Android Chrome) the Notification constructor is
        // present and permission can be "granted", yet `new Notification()` throws
        // "Illegal constructor" — only ServiceWorkerRegistration.showNotification is
        // allowed (Chromium issue 481856). Guard the construction so the throw does
        // not propagate out of show() and abort callers (e.g. the afterSwap handler)
        // or leave the UI in an inconsistent "enabled but nothing shown" state.
        var n;
        try {
            n = new Notification(title, opts);
        } catch (e) {
            return false;
        }

        if (options && options.url) {
            n.onclick = function () {
                window.focus();
                window.location.href = options.url;
                n.close();
            };
        }

        // Auto-close after 10 seconds
        setTimeout(function () { n.close(); }, 10000);
        return true;
    }

    // --- New findings (scheduled checks have no page event to hook into) ---

    // The newest finding this tab has handled. Separate from the shared cursor:
    // a tab that lost the race to announce still has to refresh its own rows.
    var tabCursor = null;

    function announcedCursor() {
        try {
            var id = parseInt(localStorage.getItem(CURSOR_KEY), 10);
            return isNaN(id) ? null : id;
        } catch (e) {
            return null;
        }
    }

    function setAnnouncedCursor(id) {
        try {
            localStorage.setItem(CURSOR_KEY, String(id));
        } catch (e) {}
    }

    function refreshTopicRow(topicId) {
        var row = document.getElementById("topic-" + topicId);
        if (row && window.htmx) {
            // Without a source, htmx issues the request from <body>: every indicator on the
            // page lights up, and of several refreshes at once only two are ever sent.
            window.htmx.ajax("GET", "/topics/" + topicId + "/row", { source: row, target: row, swap: "outerHTML" });
        }
    }

    function handleFindings(asked, data) {
        var announced = announcedCursor();
        tabCursor = data.last_id;
        // A first poll only learns where "new" starts. A cursor above every check on
        // record is left over from a deleted topic or a restored backup: start again.
        if (announced === null || asked === null || data.last_id < asked) {
            if (announced === null || data.last_id < asked) setAnnouncedCursor(data.last_id);
            return;
        }

        // Claimed before showing, so another tab's poll finds nothing left to announce.
        if (data.last_id > announced) setAnnouncedCursor(data.last_id);

        var refreshed = {};
        data.findings.forEach(function (finding) {
            if (refreshed[finding.topic_id]) return;
            refreshed[finding.topic_id] = true;
            refreshTopicRow(finding.topic_id);
        });

        // A digest finding is reported by its topic's digest, not by an alert of its own.
        var fresh = data.findings.filter(function (finding) { return finding.id > announced && !finding.digest; });
        if (fresh.length > FINDINGS_BURST) {
            show("Topic Watch", fresh.length + " new findings", { url: "/", tag: "findings-" + data.last_id });
            return;
        }
        fresh.forEach(function (finding) {
            show(
                "New Info: " + finding.topic_name,
                finding.summary || "Topic Watch found new information for \"" + finding.topic_name + "\".",
                // One tag per finding: two tabs racing past the cursor still show one.
                { url: "/topics/" + finding.topic_id, tag: "finding-" + finding.id }
            );
        });
    }

    /**
     * Ask the server for findings newer than the last one announced, and announce
     * them. The single path for every browser alert, manual check or scheduled.
     */
    function pollFindings() {
        if (!isSupported() || !isEnabled() || Notification.permission !== "granted") return Promise.resolve();
        var asked = tabCursor === null ? announcedCursor() : tabCursor;
        var query = asked === null ? "limit=1" : "limit=100&after_id=" + asked;
        return fetch("/api/v1/findings?" + query)
            .then(function (response) {
                if (!response.ok) throw new Error("HTTP " + response.status);
                return response.json();
            })
            .then(function (data) { handleFindings(asked, data); })
            .catch(function () { /* server restarting or offline: the next poll asks again */ });
    }

    function startFindingsPoll() {
        pollFindings();
        setInterval(pollFindings, FINDINGS_POLL_MS);
    }

    // --- Non-blocking on-page toast (always visible, no permission needed) ---

    var TOAST_CONTAINER_ID = "tw-toast-container";

    function toastContainer() {
        var el = document.getElementById(TOAST_CONTAINER_ID);
        if (!el) {
            el = document.createElement("div");
            el.id = TOAST_CONTAINER_ID;
            el.className = "tw-toast-container";
            el.setAttribute("aria-live", "polite");
            el.setAttribute("aria-atomic", "false");
            document.body.appendChild(el);
        }
        return el;
    }

    /**
     * Show a non-blocking error toast at the corner of the page.
     * @param {string} message
     * @param {function} [onRetry] - optional callback wired to an action button
     * @param {string} [actionLabel] - button text, defaults to "Retry"
     */
    function toast(message, onRetry, actionLabel) {
        var container = toastContainer();
        var el = document.createElement("div");
        el.className = "tw-toast";
        el.setAttribute("role", "alert");

        var msg = document.createElement("span");
        msg.className = "tw-toast-message";
        msg.textContent = message;
        el.appendChild(msg);

        var timer = setTimeout(dismiss, 8000);

        function dismiss() {
            clearTimeout(timer);
            if (el.parentNode) el.parentNode.removeChild(el);
        }

        if (typeof onRetry === "function") {
            var retry = document.createElement("button");
            retry.type = "button";
            retry.className = "tw-toast-retry";
            retry.textContent = actionLabel || "Retry";
            retry.addEventListener("click", function () {
                dismiss();
                onRetry();
            });
            el.appendChild(retry);
        }

        var close = document.createElement("button");
        close.type = "button";
        close.className = "tw-toast-close";
        close.setAttribute("aria-label", "Dismiss");
        close.textContent = "×";
        close.addEventListener("click", dismiss);
        el.appendChild(close);

        container.appendChild(el);
        return el;
    }

    // --- Global HTMX error surfacing (OVH-011) ---
    // HTMX does not swap 4xx/5xx responses and network failures fire no swap at
    // all; without a listener they fail silently. One global handler covers every
    // partial action: surface a non-blocking toast with the status and a retry.

    // AUG-218: only GET/HEAD may be replayed. A POST that failed after the server
    // committed it, or whose response was lost, has an unknown outcome — re-issuing
    // it can toggle a topic back, queue a second check, or fire another external
    // send. Those failures get a Reload so the user can see the real state instead.
    function isSafeVerb(verb) {
        var v = (verb || "").toLowerCase();
        return v === "get" || v === "head";
    }

    function requestVerb(evt) {
        var cfg = evt && evt.detail ? evt.detail.requestConfig : null;
        return cfg ? cfg.verb : null;
    }

    function htmxRetry(evt) {
        var elt = evt && evt.detail ? evt.detail.elt : null;
        var path = evt && evt.detail && evt.detail.pathInfo ? evt.detail.pathInfo.requestPath : null;
        if (elt && path && isSafeVerb(requestVerb(evt)) && window.htmx && typeof window.htmx.ajax === "function") {
            try {
                window.htmx.ajax(requestVerb(evt), path, { source: elt });
                return;
            } catch (e) {
                /* fall through to reload */
            }
        }
        window.location.reload();
    }

    function surfaceHtmxError(evt, message, refused) {
        if (isSafeVerb(requestVerb(evt))) {
            toast(message + " Please try again.", function () {
                htmxRetry(evt);
            });
            return;
        }
        var outcome = refused
            ? " The change was not applied."
            : " The change may or may not have been applied — reload to check.";
        toast(message + outcome, function () {
            window.location.reload();
        }, "Reload");
    }

    function wireHtmxErrorListeners() {
        // HTMX dispatches these events on the triggering element; they bubble to
        // document, so one document-level listener covers every partial action.
        document.addEventListener("htmx:responseError", function (evt) {
            var status = evt.detail && evt.detail.xhr ? evt.detail.xhr.status : "?";
            // A 4xx is the server turning the request down before acting on it.
            surfaceHtmxError(evt, "Request failed (HTTP " + status + ").", status >= 400 && status < 500);
        });

        document.addEventListener("htmx:sendError", function (evt) {
            surfaceHtmxError(evt, "Network error — could not reach the server.");
        });
    }

    function start() {
        wireHtmxErrorListeners();
        startFindingsPoll();
    }

    // This script loads in <head> without defer, so document.body is not yet
    // available; wait for the DOM before wiring listeners.
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start);
    } else {
        start();
    }

    // Expose globally
    window.TopicWatchNotifications = {
        isSupported: isSupported,
        isEnabled: isEnabled,
        setEnabled: setEnabled,
        requestPermission: requestPermissionIfNeeded,
        show: show,
        pollFindings: pollFindings,
        toast: toast
    };
})();
