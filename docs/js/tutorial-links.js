// Every link to a tutorial page (tutorials/NN_*.html) opens it in a new browser tab: the site navigation, the
// tutorials overview and links from other pages. Links within the page itself (#anchors) are left alone.
(function () {
  var TUTORIAL = /\/tutorials\/\d\d_[^/]*\.html$/;

  function mark(root) {
    var here = window.location.pathname;
    root.querySelectorAll("a[href]").forEach(function (a) {
      var url;
      try {
        url = new URL(a.getAttribute("href"), window.location.href);
      } catch (e) {
        return;
      }
      if (url.origin !== window.location.origin || !TUTORIAL.test(url.pathname) || url.pathname === here) {
        return;
      }
      a.setAttribute("target", "_blank");
      var rel = (a.getAttribute("rel") || "").split(/\s+/).filter(Boolean);
      if (rel.indexOf("noopener") < 0) {
        rel.push("noopener");
      }
      a.setAttribute("rel", rel.join(" "));
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { mark(document); });
  } else {
    mark(document);
  }
})();
