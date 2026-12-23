"""Build the static site from precomputed results.

Reads data/ghosts_public.json (already stripped of identities), results/validation.json
and models.json. Writes site/index.html, site/method.html, site/style.css,
site/site.js and images. Nothing in site/ contains a vessel name, MMSI, IMO or call sign.

Usage: uv run python scripts/build_site.py
"""
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ghostships import pipeline
from ghostships.landmask import LandMask

SITE = Path("site")
(SITE / "img").mkdir(parents=True, exist_ok=True)
data = json.loads(Path("data/ghosts_public.json").read_text())
ghosts, funnel = data["ghosts"], data["funnel"]
ghosts.sort(key=lambda g: (-(g["candidates"][0]["prob"] if g["candidates"] else 0), g["time_utc"]))
val = json.loads(Path("results/validation.json").read_text())
models = json.loads(Path("models.json").read_text())
scenes = json.loads(Path("scenes.json").read_text())
land = LandMask.load()

SEA, LAND = (51, 153, 255), (255, 255, 102)  # flat web-safe blue and yellow
COLOURS = {"A": "#ff0000", "B": "#0000cc", "C": "#cc00cc", "D": "#ff6600", "E": "#000000"}
REPO = "https://github.com/woodyjeffay/ghost-ships"


def flat_map(path: Path, lat0, lat1, lon0, lon1, width: int):
    """Two-colour map image. Returns (width, height). Plain equirectangular with the
    east-west scale squeezed by cos(latitude) so shapes look right."""
    mid = np.radians((lat0 + lat1) / 2)
    height = int(round(width * (lat1 - lat0) / ((lon1 - lon0) * np.cos(mid))))
    lats = lat1 - (np.arange(height) + 0.5) / height * (lat1 - lat0)
    lons = lon0 + (np.arange(width) + 0.5) / width * (lon1 - lon0)
    LO, LA = np.meshgrid(lons, lats)
    is_land = land.is_land(LA, LO)
    img = np.where(is_land[..., None], np.array(LAND, np.uint8), np.array(SEA, np.uint8)).astype(np.uint8)
    Image.fromarray(img).convert("P", palette=Image.ADAPTIVE, colors=2).save(path, optimize=True)
    return width, height


def project(lat, lon, lat0, lat1, lon0, lon1, w, h):
    return round((lon - lon0) / (lon1 - lon0) * w, 1), round((lat1 - lat) / (lat1 - lat0) * h, 1)


def pct(x):
    if x is None or x != x:
        return "n/a"
    return f"{100 * x:.1f}%" if 0.995 <= x < 1 else f"{100 * x:.0f}%"


def prob(x):
    """Probabilities for real detections: never round to a flat 0% or 100%."""
    return "over 99%" if x > 0.99 else "under 1%" if x < 0.01 else f"{100 * x:.0f}%"


def esc(s):
    return html.escape(str(s))


# --- overview map --------------------------------------------------------------------
if ghosts:
    lats, lons = [g["lat"] for g in ghosts], [g["lon"] for g in ghosts]
    B = (min(min(lats) - 0.4, 54.3), max(max(lats) + 0.4, 57.9), min(min(lons) - 0.7, 8.8), max(max(lons) + 0.7, 13.6))
else:
    B = (54.3, 57.9, 8.8, 13.6)
MW, MH = flat_map(SITE / "img" / "map.png", *B, width=640)

# --- per-detection images ------------------------------------------------------------
chips_cache: dict = {}
for g in ghosts:
    sid = g["scene"]
    if sid not in chips_cache:
        chips_cache = {sid: np.load(pipeline.OUT / sid / "chips.npz")["chips"]}
        meta = json.loads((pipeline.OUT / sid / "meta.json").read_text())
        chips_cache["asc"] = meta["ascending"]
    chip = chips_cache[sid][g["det_id"], 0].astype(float)
    # radar geometry -> roughly north-up, east-right
    chip = np.flipud(chip) if chips_cache["asc"] else np.fliplr(chip)
    v = np.sqrt(np.clip(chip, 0, None))
    v = np.clip(v / max(np.percentile(v, 99.7), 1) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(v).resize((288, 288), Image.NEAREST).save(SITE / "img" / f"{g['id']}.png", optimize=True)
    half_lat = 0.18  # about 20 km north and south
    half_lon = half_lat / np.cos(np.radians(g["lat"]))
    g["_local"] = (g["lat"] - half_lat, g["lat"] + half_lat, g["lon"] - half_lon, g["lon"] + half_lon)
    g["_lw"], g["_lh"] = flat_map(SITE / "img" / f"{g['id']}_map.png", *g["_local"], width=288)


def local_svg(g):
    b, w, h = g["_local"], g["_lw"], g["_lh"]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="pic" role="img" aria-label="Local map with probable routes">',
             f'<image href="img/{g["id"]}_map.png" width="{w}" height="{h}"/>']
    for c in g["candidates"]:
        col = COLOURS[c["label"]]
        x, y = project(g["lat"], g["lon"], *b, w, h)
        for leg, dash in ((c["route_in"], ""), (c["route_out"], ' stroke-dasharray="5,4"')):
            pts = [project(la, lo, *b, w, h) for la, lo in leg]
            if len(pts) >= 2:
                parts.append(f'<polyline points="{" ".join(f"{px},{py}" for px, py in pts)}" fill="none" stroke="{col}" stroke-width="2"{dash}/>')
    x, y = project(g["lat"], g["lon"], *b, w, h)
    parts.append(f'<rect x="{x - 4}" y="{y - 4}" width="8" height="8" fill="#ffffff" stroke="#000000" stroke-width="2"/>')
    parts.append("</svg>")
    return "".join(parts)


def ghost_section(g, n):
    rows = []
    for c in g["candidates"]:
        length = "length not reported" if c["length_m"] is None else f"about {c['length_m']} m"
        rows.append(
            f'<tr><td><font color="{COLOURS[c["label"]]}"><b>Candidate {c["label"]}</b></font></td><td>{esc(c["type"])}</td>'
            f'<td>{length}</td><td align="right"><b>{prob(c["prob"])}</b></td>'
            f'<td>AIS silent about {c["silent_h"]} h; would need about {c["speed_kn"]} kn on average</td></tr>')
    rows.append(f'<tr><td><b>None of these</b></td><td colspan="2">a vessel never seen in this AIS data, or not a ship</td>'
                f'<td align="right"><b>{prob(g["p_none"])}</b></td><td>&nbsp;</td></tr>')
    cand_note = ("No AIS-silent vessel could physically have reached this spot." if not g["candidates"] else
                 f"{g['n_feasible']} AIS-silent vessels could physically have been here; those at 1% or more are listed.")
    if any(c["type"] == "military" for c in g["candidates"]):
        cand_note += " Military vessels may lawfully sail without AIS."
    return f'''
<div class="ghost" id="g-{g["id"]}">
<h3>Detection {n} of {len(ghosts)}: {g["time_utc"]} UTC</h3>
<p>Large radar detection <b>not matched to AIS</b>. Position {g["lat"]:.3f} N, {g["lon"]:.3f} E.
Radar length estimate about {g["length_m"]} m (give or take {g["length_err_m"]} m).
Nothing was detected at this spot on {g["other_passes"]} other dates.</p>
<table border="0" cellpadding="4"><tr valign="top">
<td><img src="img/{g["id"]}.png" width="288" height="288" class="pic" alt="Radar crop"><br><small>Radar crop, 1.9 km across, north roughly up.</small></td>
<td>{local_svg(g)}<br><small>About 40 km across. Solid line: way in. Dashed: way out. Routes are shortened and rounded.</small></td>
</tr></table>
<p>{cand_note}</p>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>Who</th><th>Type</th><th>Length</th><th>Probability</th><th>Why it fits</th></tr>
{"".join(rows)}
</table>
<p><a href="#map">Back to map</a></p>
</div>'''


markers = []
for n, g in enumerate(ghosts, 1):
    x, y = project(g["lat"], g["lon"], *B, MW, MH)
    # a generous invisible square around each marker, so it can be tapped on a phone
    markers.append(f'<a href="#g-{g["id"]}" data-id="{g["id"]}"><rect class="hit" x="{x - 18}" y="{y - 18}" width="36" height="36" fill="#ffffff" fill-opacity="0"/>'
                   f'<rect class="dot" x="{x - 7}" y="{y - 7}" width="14" height="14" fill="#ff0000" stroke="#000000" stroke-width="2"><title>Detection {n}</title></rect></a>')
options = "".join(f'<option value="{g["id"]}">{n}. {g["time_utc"]} UTC, about {g["length_m"]} m, {"no candidate" if not g["candidates"] else "best candidate " + prob(g["candidates"][0]["prob"])}</option>'
                  for n, g in enumerate(ghosts, 1))

# --- accuracy tables -----------------------------------------------------------------
ci_s = val["ci95"]["top1_difference_vs_cutoff_baseline"]
d_s = val["top1_difference_vs_cutoff_baseline"]
cut_km = val["baseline_cutoff_m"] / 1000
if ci_s[0] > 0:
    verdict = (f'The method beats both baselines, but the second one only narrowly: {pct(val["model_top1"])} against '
               f'{pct(val["basec_top1"])} top-1, a difference of {100 * d_s:.0f} points (95% interval {100 * ci_s[0]:.0f} to {100 * ci_s[1]:.0f}).')
elif ci_s[1] < 0:
    verdict = (f'<b>The method does not beat the stronger baseline.</b> It scores {pct(val["model_top1"])} top-1 against '
               f'{pct(val["basec_top1"])}.')
else:
    verdict = (f'<b>The method is not clearly better than the stronger baseline.</b> It scores {pct(val["model_top1"])} top-1 against '
               f'{pct(val["basec_top1"])}; the 95% interval for the difference ({100 * ci_s[0]:.0f} to {100 * ci_s[1]:.0f} points) includes zero.')
by_gap = "".join(f'<tr><td>{b["bin"]}</td><td align="right">{b["n"]}</td><td align="right"><b>{pct(b["model_top1"])}</b></td>'
                 f'<td align="right">{pct(b["base_top1"])}</td><td align="right">{pct(b["basec_top1"])}</td>'
                 f'<td align="right">{pct(b["model_top3"])}</td></tr>' for b in val["by_gap"])
calib = "".join(f'<tr><td>{c["range"]}</td><td align="right">{c["n"]}</td><td align="right">{pct(c["stated"])}</td><td align="right">{pct(c["correct"])}</td></tr>' for c in val["calibration"])
po, ao = val["present_only"], val["absent_only"]
ab = val["ablations"]
tot = {k: sum(f[k] for f in funnel) for k in funnel[0] if k != "scene"} if funnel else {}
n_scenes = len(funnel)
n_named = sum(1 for g in ghosts if g["candidates"] and g["candidates"][0]["prob"] >= 0.5)
funnel_rows = "".join(f"<tr><td>{label}</td><td align=\"right\">{tot.get(key, 0)}</td></tr>" for label, key in (
    ("Radar detections at sea", "detections"), ("Matched to a broadcasting vessel", "matched_to_ais"), ("Unmatched", "unmatched"),
    ("... and large (60 m or more)", "large"), ("... and not seen at the same spot on other dates", "not_seen_on_other_dates"),
    ("... and at least two other passes to check that", "enough_other_passes"),
    ("... and not within 1 km of a fixed object (bridge, wind farm, harbour)", "not_beside_fixed_object"), ("... and not a radar artefact", "not_radar_artefact"),
    ("... and clear of any broadcasting ship", "clear_of_ais_ships"), ("... and where AIS reception is good", "good_ais_coverage"),
    ("... and not a charted aid to navigation: shown here", "final")))

ATTR = '''<p><small>Contains modified Copernicus Sentinel data 2026 (Sentinel-1, via Microsoft Planetary Computer).
Contains data from the Danish Maritime Authority that is used in accordance with the conditions for the use of Danish public data
(historical AIS, aisdata.ais.dk). Land mask: &copy; ESA WorldCover project 2021 / contains modified Copernicus Sentinel data (2021)
processed by ESA WorldCover consortium, CC BY 4.0.</small></p>'''

index = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ghost ships: radar detections not matched to AIS, in and around Danish waters</title>
<link rel="stylesheet" href="style.css"></head>
<body>
<h1>Ghost ships</h1>
<p>Satellite radar sees ships whether or not they broadcast their position (AIS). This page lists large
radar detections in and around Danish waters, 3 to 11 March 2026, that were <b>not matched to AIS</b>, and estimates which
vessel each one might be: one whose AIS went quiet before the image and came back after it.</p>
<p><b>These are estimates, not findings.</b> No vessel is named. Being not matched to AIS has ordinary causes:
poor reception, equipment faults, or vessels that need not broadcast.
<a href="method.html">How it works</a> | <a href="{REPO}">Source code</a></p>
<hr>
<h2 id="map">Map</h2>
<p>{len(ghosts)} detections from {n_scenes} radar scenes. Click a red square, or choose from the list.
For {n_named} of them one candidate stands out. For the rest the likeliest answer is "none of these".</p>
<form><select id="pick" aria-label="Choose a detection">{options}</select>
<input type="button" id="prev" value="&lt; Previous"> <input type="button" id="next" value="Next &gt;"><br>
<label><input type="checkbox" id="all"> show all {len(ghosts)} at once</label></form>
<svg viewBox="0 0 {MW} {MH}" class="map" role="img" aria-label="Map of detections">
<image href="img/map.png" width="{MW}" height="{MH}"/>
{"".join(markers)}
</svg>
<p><small>Yellow: land. Blue: sea. Red squares: large radar detections not matched to AIS. White: the one shown below.</small></p>
<hr>
<h2>Detections</h2>
{"".join(ghost_section(g, n) for n, g in enumerate(ghosts, 1)) if ghosts else "<p>No detection passed every filter.</p>"}
<hr>
<h2>How many detections got this far</h2>
<table border="1" cellpadding="4" cellspacing="0">{funnel_rows}</table>
<hr>
<h2 id="accuracy">Does the naming work?</h2>
<p>Test: take ships that <i>were</i> broadcasting and were matched to a radar detection, delete their AIS around the
image time, and see whether the method names them. In a quarter of cases the ship was removed from AIS entirely, so the
right answer is "none of these". {val["n_cases"]} test cases from {len(val["test_scenes"])} radar scenes (7 to 11 March).
Nothing was tuned on those scenes.</p>
<p>Two baselines. <b>Nearest</b>: pick the nearest AIS-silent vessel that could have got there. It can never answer "none".
<b>Nearest with cut-off</b>: the same, but answer "none" if that vessel is more than {cut_km:.0f} km away
(cut-off tuned on the tuning scenes).</p>
<p>{verdict}</p>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>&nbsp;</th><th>This method</th><th>Nearest</th><th>Nearest with cut-off</th></tr>
<tr><td>Right answer ranked first (top-1)</td><td align="right"><b>{pct(val["model_top1"])}</b></td><td align="right"><b>{pct(val["base_top1"])}</b></td><td align="right"><b>{pct(val["basec_top1"])}</b></td></tr>
<tr><td>Right answer in first three (top-3)</td><td align="right">{pct(val["model_top3"])}</td><td align="right">{pct(val["base_top3"])}</td><td align="right">{pct(val["basec_top3"])}</td></tr>
<tr><td>Top-1 when the ship is among the candidates ({val["n_present"]} cases)</td><td align="right">{pct(po["model_top1"])}</td><td align="right">{pct(po["base_top1"])}</td><td align="right">{pct(po["basec_top1"])}</td></tr>
<tr><td>Says "none" when the ship is absent ({val["n_absent"]} cases)</td><td align="right">{pct(ao["model_says_none"])}</td><td align="right">{pct(ao["base_says_none"])}</td><td align="right">{pct(ao["basec_says_none"])}</td></tr>
</table>
<p><small>Figures are weighted to how often each gap length really occurs (most real gaps are short). 95% interval for this
method's top-1: {pct(val["ci95"]["model_top1"][0])} to {pct(val["ci95"]["model_top1"][1])}.</small></p>
<p>Plainly: most of this test is easy. When a ship is silent for under an hour and sails on normally, the nearest
feasible vessel is nearly always the right one. The method earns its keep on long silences and on knowing when to
answer "none".</p>
<h3>By length of AIS gap</h3>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>Gap</th><th>Cases</th><th>Top-1</th><th>Nearest top-1</th><th>Nearest with cut-off top-1</th><th>Top-3</th></tr>{by_gap}</table>
<h3>Are the probabilities honest?</h3>
<p>When the method says it is X% sure of its first answer, how often is it right?</p>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>Stated confidence</th><th>Cases</th><th>Average stated</th><th>Actually right</th></tr>{calib}</table>
<p><small>Average gap between stated and actual: {100 * val["ece"]:.1f} points.</small></p>
<h3>What each part adds</h3>
<table border="1" cellpadding="4" cellspacing="0">
<tr><th>Variant</th><th>Top-1</th><th>Top-3</th></tr>
<tr><td>Full method</td><td align="right">{pct(val["model_top1"])}</td><td align="right">{pct(val["model_top3"])}</td></tr>
<tr><td>Without the length clue</td><td align="right">{pct(ab["no_length"]["model_top1"])}</td><td align="right">{pct(ab["no_length"]["model_top3"])}</td></tr>
<tr><td>Without joint assignment</td><td align="right">{pct(ab["no_joint_assignment"]["model_top1"])}</td><td align="right">{pct(ab["no_joint_assignment"]["model_top3"])}</td></tr>
<tr><td>Without the moving-ship shift correction</td><td align="right">{pct(ab["no_azimuth_shift_correction"]["model_top1"])}</td><td align="right">{pct(ab["no_azimuth_shift_correction"]["model_top3"])}</td></tr>
</table>
<p><small>No single part matters much in this test. The shift correction matters earlier, when matching radar to AIS:
on the first scene it cut the typical along-track error for moving ships from about 100 m to about 25 m.</small></p>
<hr>
{ATTR}
<p><small>Similar work: <a href="http://www.openoceanwatch.com/">OpenOceanWatch</a> flags detections without AIS in Danish waters.
This page adds the step of estimating which vessel. More credits on the <a href="method.html">method page</a>.</small></p>
<script src="site.js"></script>
</body></html>'''

k = models["kernel"]
notes = models["notes"]
method = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ghost ships: method</title><link rel="stylesheet" href="style.css"></head>
<body>
<h1>How it works</h1>
<p><a href="index.html">Back to the map</a> | <a href="{REPO}">Source code</a></p>
<hr>
<h2>1. Find ships in the radar image</h2>
<p>Sentinel-1 is a European radar satellite. Ships are metal and show up as bright dots on a dark sea.
The program looks for pixels much brighter than the sea around them, groups them into blobs, and measures each blob.
Land is masked out, with a 300 m margin.</p>
<h2>2. Match them to AIS</h2>
<p>AIS is the radio signal ships use to report their position. For every vessel broadcasting at the time, the program
works out where it was at the exact second the radar passed, and pairs detections with vessels one-to-one.</p>
<p>One trap: a moving ship appears in the wrong place in a radar image, shifted along the satellite's path, often by
several hundred metres. The shift is predictable from the ship's speed and direction, so the program moves each AIS
position to where the radar would have drawn it before matching.</p>
<h2>3. Throw out what is not a ship</h2>
<ul>
<li>Anything detected at the same spot on other dates (wind turbines, platforms, bridges, buoys), and anything within 1 km of one.</li>
<li>Radar echoes ("ambiguities") that sit a known distance from a much brighter object.</li>
<li>Blobs next to a broadcasting ship: its wake or glare.</li>
<li>Small detections (under about {int(notes["min_len_cal"])} m). Small craft often need not broadcast.</li>
<li>Places where AIS reception is patchy. There, a missing signal means little.</li>
</ul>
<h2>4. Ask who it could be</h2>
<p>For each remaining detection, the program lists vessels whose AIS stopped before the image and resumed after it.
A vessel stays on the list only if it could have sailed from its last known position to the detection, and on to its
next known position, over water, at a speed it has shown it can do.</p>
<p>Each vessel left gets a score from three clues:</p>
<ul>
<li><b>Position.</b> Ships mostly carry on steadily. The closer the detection is to where steady sailing would
have put the vessel, the better. Longer silences make this clue weaker.</li>
<li><b>Length.</b> The radar gives a rough length (typical error {notes["length_residual_sd_m"]:.0f} m, measured on matched ships).
A 60 m blob is unlikely to be a 300 m tanker.</li>
<li><b>Size and visibility.</b> Small vessels rarely show up as large detections.</li>
</ul>
<p>"None of these" is always an option, and often the likeliest. If two detections in one image both point to the
same vessel, it can only be one of them, so the probabilities are worked out together.</p>
<h2>5. Check it</h2>
<p>The <a href="index.html#accuracy">accuracy figures</a> come from taking ships whose identity is known, deleting
their AIS around the image time, and seeing whether the method finds them. Settings were tuned on scenes from 3 to 5 March and tested on scenes from 7 to 11 March.
Silences were drawn from the real spread of AIS gaps in this data (most are under an hour).</p>
<h2>What this cannot tell you</h2>
<ul>
<li>It cannot say why a vessel was not matched to AIS.</li>
<li>It only knows vessels that appear in this AIS data at some point within about a day either side.</li>
<li>The test hides ships that were sailing normally. A vessel avoiding attention may behave differently.</li>
<li>Radar length is rough, and a detection may not be a ship at all.</li>
<li>It covers nine days and one region.</li>
</ul>
<h2>Why no names</h2>
<p>A wrong match would point at an innocent vessel. Candidates are shown only by type, rough length and probability.
Routes on the maps are shortened and rounded.</p>
<h2>Data and credit</h2>
{ATTR}
<p><small>Similar and earlier work: <a href="http://www.openoceanwatch.com/">OpenOceanWatch</a> (P. Heiselberg, DTU Space) flags
detections without AIS in Danish waters. Global Fishing Watch matched radar detections to AIS worldwide
(<a href="https://doi.org/10.1038/s41586-023-06825-8">Paolo et al. 2024</a>;
<a href="https://doi.org/10.1038/s41598-022-23688-7">Kroodsma et al. 2022</a>).
<a href="https://doi.org/10.3390/rs13010104">Rodger &amp; Guida 2021</a> corrected AIS positions for the moving-ship shift.
<a href="https://doi.org/10.3390/s21082756">Galdelli et al. 2021</a> linked detections to AIS blackouts by nearest path, the closest
earlier work to this page. <a href="https://doi.org/10.1126/sciadv.abq2109">Welch et al. 2022</a> studied AIS disabling.
Full list in the <a href="{REPO}#credits">README</a>.</small></p>
</body></html>'''

style = '''body { font-family: "Times New Roman", Times, serif; font-size: 18px; background: #ffffcc; color: #000000;
  max-width: 760px; margin: 8px auto; padding: 0 8px; }
h1 { color: #cc0000; }
h2 { color: #000099; }
h3 { color: #006600; }
a { color: #0000ee; text-decoration: underline; }
a:visited { color: #551a8b; }
hr { border: 0; border-top: 2px solid #000000; }
table { border-collapse: collapse; background: #ffffff; }
table[border="1"] td, table[border="1"] th { border: 1px solid #000000; }
table[border="0"] { background: transparent; }
th { background: #00ffff; }
select, input { font-family: "Times New Roman", Times, serif; font-size: 16px; }
select { max-width: 100%; }
.map { width: 100%; max-width: 640px; height: auto; border: 2px solid #000000; display: block; }
.pic { border: 2px solid #000000; max-width: 100%; height: auto; display: block; }
.ghost { border-top: 2px solid #000000; }
.sel .dot { fill: #ffffff; stroke-width: 4; }
@media (max-width: 640px) {
  body { font-size: 17px; }
  table[border="0"], table[border="0"] tbody, table[border="0"] tr, table[border="0"] td { display: block; }
  table[border="1"] { font-size: 15px; }
}
'''

js = '''// Show one detection at a time. Without JavaScript the page simply lists them all.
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
'''

(SITE / "index.html").write_text(index)
(SITE / "method.html").write_text(method)
(SITE / "style.css").write_text(style)
(SITE / "site.js").write_text(js)
# public data file, for anyone who wants the numbers (already identity-free)
pub = [{k: v for k, v in g.items() if not k.startswith("_") and k != "det_id"} for g in ghosts]
(SITE / "data.json").write_text(json.dumps({"detections": pub, "validation": val, "funnel_total": tot}, indent=1))
print("site built:", len(ghosts), "detections,", sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) // 1024, "KB")
