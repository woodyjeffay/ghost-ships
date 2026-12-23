"""Fixed choices shared by the scripts. Nothing here is fitted."""

TUNE_DAYS = ["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05"]
ALL_DAYS = [f"2026-03-{d:02d}" for d in range(2, 13)]

# A "large detection": calibrated radar length of at least this many metres.
MIN_LEN_CAL = 60.0
# Unmatched detections this close to a broadcasting ship (hull, wake or sidelobes) are ignored.
MIN_DIST_TO_AIS_M = 700.0
# AIS coverage needed before a detection may be called "not matched to AIS".
MIN_COVERAGE = 0.9
MIN_COVERAGE_HOURS = 10.0
# A real unmatched detection needs this many other-date passes over the same spot, all empty.
MIN_OTHER_PASSES = 2
# ... and at least this far from anything that is seen at the same spot across dates
MIN_DIST_TO_FIXED_M = 1000.0

SEED_TUNE = 20260303
SEED_TEST = 20260311
GROUP_SIZE = 6  # ships hidden at the same time in one validation round
ABSENT_FRAC = 0.25  # share of validation cases where the true ship is removed from AIS entirely
