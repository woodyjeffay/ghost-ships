"""Download and run ship detection for every scene in scenes.json (or the roles given).

Usage: uv run python scripts/detect_scenes.py [tune] [test] [persist]
"""
import json
import sys
import time
from pathlib import Path

from ghostships import pipeline, scene
from ghostships.landmask import LandMask

roles = sys.argv[1:] or ["tune", "test", "persist"]
cfg = json.loads(Path("scenes.json").read_text())
wanted = [s for r in roles for s in cfg[r]]
items = scene.search((5.0, 52.5, 18.0, 60.0), "2026-03-01T00:00:00Z", "2026-03-18T00:00:00Z")
by_id = {scene.short_id(i["id"]): i for i in items}
land = LandMask.load()
for sid in wanted:
    if sid not in by_id:
        print("NOT FOUND", sid, flush=True)
        continue
    t = time.time()
    for attempt in range(3):
        try:
            out = pipeline.detect_scene(by_id[sid], land=land)
            break
        except Exception as e:  # network hiccups: retry
            print("retry", sid, repr(e)[:200], flush=True)
            time.sleep(10)
    else:
        print("FAILED", sid, flush=True)
        continue
    print(sid, "ok", round(time.time() - t), "s", flush=True)
