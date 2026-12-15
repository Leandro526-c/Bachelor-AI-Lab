"""Frozen settings of the comb test. Fixed BEFORE any observed count was read
(lab notebook, 2026-12-15). Changing them after unblinding must be logged as a new test."""
import numpy as np

SPECTRA = ["atlas_gg", "atlas_ee", "atlas_mm", "cms_ee", "cms_mm", "atlas_4l"]

# Comb scale m0 (GeV). Global scan: all m0 for which the four peaks fit in the common mass range.
M0_GLOBAL = np.round(np.arange(70.0, 150.0 + 1e-9, 0.5), 3)
# Targeted window around the published claim (380/700/1000/1322 GeV <-> m0 = 98-100 GeV).
M0_TARGET = (95.0, 105.0)

N_TOYS = 1000            # background-only pseudo-experiments for the p-values
SEED_TOYS = 20261215

# Random 4-peak patterns used to ask "is the Bessel arrangement special?"
N_PATTERNS = 300
SEED_PATTERNS = 7
PATTERN_SPAN = 13.3236919 / 3.8317060   # same span as the comb (first to last peak)
PATTERN_MIN_GAP = 1.15                   # neighbouring peaks at least 15 % apart in mass
M0_PATTERNS = np.round(np.arange(70.0, 150.0 + 1e-9, 1.0), 3)


def random_patterns(n=N_PATTERNS, seed=SEED_PATTERNS):
    rng = np.random.default_rng(seed)
    out = []
    lo, hi = np.log(PATTERN_MIN_GAP), np.log(PATTERN_SPAN / PATTERN_MIN_GAP)
    while len(out) < n:
        r2, r3 = np.sort(np.exp(rng.uniform(lo, hi, 2)))
        if r3 / r2 >= PATTERN_MIN_GAP:
            out.append((1.0, r2, r3, PATTERN_SPAN))
    return np.array(out)
