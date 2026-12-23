# ghost-ships

Satellite radar sees ships whether or not they broadcast their position (AIS).
This project finds large radar detections in Danish waters that are **not
matched to AIS**, then estimates which vessel each one might be: a vessel whose
AIS stopped before the image and resumed after it. Every answer is a
probability, and "none of these" is always one of the options.

Site: https://ghost-ships.vercel.app

Flagging radar detections without AIS is not new (see [Credits](#credits)).
The part added here is the second step: ranking the vessels that could be the
detection, and testing that ranking on held-out data.

## Results in brief

Data: 29 Sentinel-1 scenes (2 to 16 March 2026) and 11 days of Danish AIS (2 to 12 March).
The 18 scenes of 3 to 11 March are matched to AIS; the other 11 only help spot fixed objects.

**Naming test.** Ships that were broadcasting and matched to a radar detection
had their AIS deleted around the image time. Could the method name them? 573
test cases from 10 scenes (7 to 11 March). Settings were tuned only on 8
earlier scenes (3 to 5 March). In a quarter of cases the ship was removed from
AIS altogether, so the right answer was "none of these".

| | This method | Nearest feasible ship | Nearest, with "none" cut-off |
|---|---|---|---|
| Top-1 | **97.2%** (95% interval 95.7 to 98.4) | 69.6% | 94.0% |
| Top-3 | 99.8% | 70.9% | 98.8% |
| Top-1, ship among the candidates (425 cases) | 98.1% | 97.4% | 94.2% |
| Says "none" when the ship is absent (148 cases) | 95.6% | 0% | 95.3% |
| Top-1, gaps of 3 to 24 h | 83% | 64% | 56% |

Figures are weighted to how often each gap length occurs in real AIS (63% of
gaps are under 30 minutes). The calibration error is 1.5 points: when the
method says 90%, it is right about 92% of the time.

Read this honestly:

- The simple baseline in the brief (nearest feasible ship) cannot answer
  "none", which is why it scores 70%. Give it a distance cut-off, tuned on the
  tuning scenes, and it reaches 94%. The method beats that by 3.3 points (95%
  interval 1.4 to 5.0). That is the fair comparison.
- Most of the test is easy. For a ship that is silent for under an hour and
  sails on normally, the nearest feasible vessel is nearly always right.
  The method earns its keep on long silences and on knowing when to say "none".
- Taking away any single part (length, joint assignment, shift correction in
  the candidate stage) costs one point or less.
- The test hides ships that were behaving normally. A vessel avoiding
  attention may not. The test cannot measure that.

**Real detections.** Of 12,638 radar detections in the 18 scenes with AIS,
1,726 matched a broadcasting vessel. Of the 2,887 large unmatched ones, 13
survive every filter (not a fixed object, not an artefact, not beside a
broadcasting ship, AIS reception good). For 2 of the 13 one candidate stands
out at over 99%. For the other 11 the likeliest answer is "none of these":
no AIS-silent vessel in the data fits.

Full figures: [`results/validation.json`](results/validation.json) and the site.

## No names

A wrong match would point at an innocent vessel. The site and this repository
show candidates only as "Candidate A: tanker, about 280 m, over 99%". No name,
MMSI, IMO number, call sign or AIS track is published. Routes on the site are
model routes, cut to within 12 km of the detection, kept 2 km clear of the
vessel's real AIS positions, and rounded. Identities are written to
`private/identities.json`, which is gitignored.

Anyone can rerun this code on the same public data. That is unavoidable, and
it is why the wording stays at "not matched to AIS". There are ordinary reasons
for it: poor reception, equipment faults, and vessels (military, small craft)
that need not broadcast.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/), about 15 GB of free disk
and a few hours of downloading. No accounts or keys.

```bash
uv sync
uv run pytest                                   # 34 tests, synthetic inputs only

# one-off: land mask (ESA WorldCover) and sea-routing grid
uv run python -m ghostships.landmask
uv run python -m ghostships.routing

# AIS: one ~650 MB zip per day, streamed and thinned to ~60 MB
uv run python -m ghostships.ais_ingest 2026-03-02 2026-03-03 2026-03-04 2026-03-05 2026-03-06 \
    2026-03-07 2026-03-08 2026-03-09 2026-03-10 2026-03-11 2026-03-12

# radar: read each scene remotely at 20 m, detect, keep small crops only
uv run python scripts/detect_scenes.py          # the scenes in scenes.json

uv run python scripts/match_scenes.py           # match to AIS, flag fixed objects
uv run python scripts/fit_models.py --fresh --coverage   # tuning scenes only -> models.json
uv run python scripts/validate.py --fresh       # test scenes only -> results/validation.json
uv run python scripts/find_ghosts.py            # real unmatched detections
uv run python scripts/build_site.py             # -> site/
```

Raw and intermediate data go under `data/` and are never committed.

## How it works

1. **Detect** (`detect.py`, `radar.py`). Sentinel-1 IW GRD, VV channel, read at
   20 m. A pixel is a candidate if it is much brighter than the sea around it
   (CFAR: ring background, 15x peak ratio). Land is masked with a 300 m margin.
2. **Place AIS at the image instant** (`ais.py`, `match.py`, `scene.py`). Each
   image row has its own acquisition time. AIS tracks are cleaned (duplicate
   IDs, impossible jumps) and interpolated to that time, then moved from the GPS
   antenna to the hull centre.
3. **Correct the moving-ship shift** (`geo.py`). A ship moving toward or away
   from the radar is drawn displaced along the satellite track by
   `slant range x radial speed / platform speed`, often 300 to 600 m. The AIS
   position is moved to where the radar would draw it before matching. On the
   first scene this took matches from 80 to 144 and the along-track error for
   moving ships from about 100 m to about 25 m.
4. **Match** one-to-one (Hungarian assignment with a size-dependent gate), then
   estimate and remove the scene's constant offset (about 53 m in range) and
   match again.
5. **Remove what is not a ship** (`persistence.py`, `coverage.py`). Anything
   seen at the same spot in other passes, or within 1 km of such an object;
   azimuth ambiguities; blobs beside a broadcasting ship; detections under
   about 60 m; places where AIS reception is poor (measured per grid cell as the
   share of vessel time spent inside gaps).
6. **List who it could be** (`gapmodel.py`, `routing.py`). Vessels with a fix
   before and after the image, more than 10 minutes and up to 24 hours apart. A
   vessel stays only if it could sail last fix -> detection -> next fix over
   water at a speed it has itself shown.
7. **Score** (`identify.py`). Position: distance from the detection to where
   steady sailing along the sea route would have put the vessel, under a
   heavy-tailed spread that grows with speed and with gap length. Length: radar
   length against AIS length, with the error measured on matched ships
   (sd 27 m). Size: small vessels rarely make large detections. "None of
   these" has its own density.
8. **Assign jointly** (`assign.py`). Within a scene a vessel can be at most
   one detection. Probabilities are marginals over all consistent assignments.
9. **Validate** (`validate.py`). Hide-and-seek as above, against two baselines.

## Decisions and assumptions

- **Tune and test are split by date.** Tune: scenes of 3 to 5 March and AIS of
  2 to 5 March. Test: scenes of 7 to 11 March. The scene's position offset is
  re-estimated without the hidden ships. The baseline cut-off is tuned on the
  tuning scenes too.
- **Hidden ships are hidden six at a time** in a scene, so that joint
  assignment has something to do, with gaps drawn from the real distribution
  of AIS gaps of moving vessels 50 m and longer.
- **Gap lengths are sampled evenly over four bins**, then reweighted to their
  real shares (63% / 17% / 12% / 8%), so long gaps are measurable.
- **Position model.** Fitted on AIS only, by cutting a stretch out of real
  tracks: spread = `0.028 x speed x bridge time x (gap hours)^0.98`, Student-t
  tails with about 0.9 degrees of freedom. The floor (28 m) and the "none"
  density are fitted on tuning-scene hide-and-seek. Accuracy is flat for a
  floor anywhere from 5 to 35 m.
- **Radar length** = `2.0 + 0.82 x` (log-weighted second moment of the blob).
  It saturates for big ships. Mean absolute error 20 m on 734 matched ships.
- **"Large" means 60 m or more** by radar. Smaller vessels often need not
  carry AIS.
- **Fixed objects** need two other passes to judge. A detection with fewer is
  dropped, not shown.
- **Shared MMSIs** (several transmitters on one ID) are detected by repeated
  impossible jumps and excluded as candidates.
- **AIS is Danish shore-station data.** A vessel far from Danish stations
  looks silent. The coverage filter is the only guard against that.
- Only 9 days and one region. The 13 detections are a small sample.

## Data and licences

| Data | Source | Terms |
|---|---|---|
| Sentinel-1 IW GRD | ESA / Copernicus, read from [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-1-grd) (anonymous) | Free and open. *Contains modified Copernicus Sentinel data 2026.* |
| AIS | Danish Maritime Authority historical files, `aisdata.ais.dk` | Free Danish public-sector data. *Contains data from the Danish Maritime Authority that is used in accordance with the conditions for the use of Danish public data.* |
| Land mask | [ESA WorldCover 2021](https://doi.org/10.5281/zenodo.7254221) v200 | CC BY 4.0. *© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.* |

The Danish AIS files carry no named licence. The attribution line above is the
standard wording for Danish public data; the terms page it once linked to no
longer resolves. No AIS records are redistributed here.

## Credits

- **OpenOceanWatch** (Peder Heiselberg, DTU Space), http://www.openoceanwatch.com/.
  Flags Sentinel-1 detections without AIS in Danish waters. This project was
  prompted by it and adds candidate ranking. None of its data is used.
- Paolo et al. 2024, "Satellite mapping reveals extensive industrial activity
  at sea", *Nature*, [doi:10.1038/s41586-023-06825-8](https://doi.org/10.1038/s41586-023-06825-8).
  Global SAR-to-AIS matching.
- Kroodsma et al. 2022, "Revealing the global longline fleet with satellite
  radar", *Sci. Rep.* 12:21004. Probabilistic SAR-to-AIS matching.
- Rodger & Guida 2021, *Remote Sens.* 13(1):104,
  [doi:10.3390/rs13010104](https://doi.org/10.3390/rs13010104). Correcting AIS
  positions for the azimuth shift before matching.
- Galdelli et al. 2021, *Sensors* 21(8):2756,
  [doi:10.3390/s21082756](https://doi.org/10.3390/s21082756). The closest
  earlier work found: links unmatched detections to AIS blackouts of 30 minutes
  to 2 hours by nearest path. No probabilities, no "none", no joint assignment,
  no held-out test.
- Welch et al. 2022, "Hot spots of unseen fishing vessels", *Sci. Adv.*,
  [doi:10.1126/sciadv.abq2109](https://doi.org/10.1126/sciadv.abq2109). AIS
  disabling events.
- xView3-SAR ([arXiv:2206.00897](https://arxiv.org/abs/2206.00897)) and JRC
  SUMO (https://github.com/ec-europa/sumo) for detector design.

## Layout

```
ghostships/   library: geometry, AIS, detection, matching, routing, gap model, assignment, validation
scripts/      pipeline steps, in the order above
tests/        geometry, time interpolation, matching, scoring (synthetic inputs)
scenes.json   which scenes are tuning, test, or used only to spot fixed objects
models.json   everything fitted on the tuning data
results/      held-out validation figures
site/         the static site (built by scripts/build_site.py)
```
