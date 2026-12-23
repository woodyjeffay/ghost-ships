// Show one detection at a time. Without JavaScript the page simply lists them all.
(function () {
  var pick = document.getElementById("pick"), all = document.getElementById("all");
  var secs = document.querySelectorAll(".ghost"), marks = document.querySelectorAll(".map a");
  if (!pick || !secs.length) return;
  function show(id, scroll) {
    for (var i = 0; i < secs.length; i++) secs[i].style.display = (all.checked || secs[i].id === "g-" + id) ? "" : "none";
    for (var j = 0; j < marks.length; j++) marks[j].setAttribute("class", marks[j].getAttribute("data-id") === id ? "sel" : "");
    pick.value = id;
    if (scroll) document.getElementById("g-" + id).scrollIntoView();
  }
  pick.onchange = function () { show(pick.value, false); };
  all.onchange = function () { show(pick.value, false); };
  document.getElementById("prev").onclick = function () { pick.selectedIndex = (pick.selectedIndex + pick.options.length - 1) % pick.options.length; show(pick.value, false); };
  document.getElementById("next").onclick = function () { pick.selectedIndex = (pick.selectedIndex + 1) % pick.options.length; show(pick.value, false); };
  for (var k = 0; k < marks.length; k++) marks[k].onclick = function (e) { e.preventDefault(); show(this.getAttribute("data-id"), true); };
  var start = location.hash.indexOf("#g-") === 0 ? location.hash.slice(3) : pick.value;
  show(start, false);
})();
