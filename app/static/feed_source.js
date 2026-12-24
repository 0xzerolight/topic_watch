/* Feed Source fieldset of the topic add and edit forms. */

/* The feed URL box belongs to the modes that fetch the user's own feeds. */
function showFeedUrlBox(shown) {
  var box = document.getElementById("manual-feeds");
  box.style.display = shown ? "block" : "none";
  box.setAttribute("aria-hidden", shown ? "false" : "true");
}

/* "Use this" beside a discovered feed: swap it in for the line it was found from. */
function useDiscoveredFeed(button) {
  var textarea = document.getElementById("feed_urls");
  var result = button.closest("[data-line]");
  var line = result.getAttribute("data-line");
  var feed = button.getAttribute("data-feed");
  textarea.value = textarea.value
    .split("\n")
    .map(function (text) { return text.trim() === line ? feed : text; })
    .join("\n");
  /* Another feed of the same site now replaces this choice. */
  result.setAttribute("data-line", feed);
}
