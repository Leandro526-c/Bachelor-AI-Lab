# Comb test of the Kaluza-Klein graviton claim

**Question.** Le Yaouanc and Richard (arXiv:2610.05889, 2610.31458) interpret several local
excesses at the LHC as a Randall-Sundrum tower of KK gravitons at about 380, 700, 1000 and
1320 GeV, i.e. 100 GeV times the zeros of the Bessel function J1 (3.83, 7.02, 10.17, 13.32),
with widths of about 0.06 x^3 GeV. They quote local significances per channel but no global
significance with a stated method. We ask: in public high-mass spectra, does the full comb
(four peaks at the predicted ratios and widths) improve the fit more than chance allows, and
more than four peaks placed at arbitrary ratios?

**Data** (public HEPData records, downloaded 2026-12-15, archives in `real_data/hepdata/`):

| key | spectrum | background used | reference |
| --- | --- | --- | --- |
| atlas_gg | ATLAS diphoton, 139/fb, 250-2400 GeV | fitted function (dijet-like, 4 parameters) | arXiv:2102.13405, ins1849059 |
| atlas_ee | ATLAS dielectron, 139/fb, 257-2914 GeV | fitted ATLAS dilepton function (5 parameters) | arXiv:1903.06248, ins1725190 |
| atlas_mm | ATLAS dimuon, 139/fb, 257-2914 GeV | same | arXiv:1903.06248, ins1725190 |
| cms_ee | CMS dielectron, 140/fb, 260-2930 GeV | CMS prediction x exp(quadratic in ln m) | arXiv:2103.02708, ins1849964 |
| cms_mm | CMS dimuon, 140/fb, 266-2908 GeV | same | arXiv:2103.02708, ins1849964 |
| atlas_4l | ATLAS ZZ->4l, 139/fb, 5 categories summed, 245-2195 GeV | ATLAS prediction x exp(quadratic in ln m) | arXiv:2009.14791, ins1820316 |

**Statistic.** For each spectrum and comb scale m0: q(m0) = 2 ΔNLL between background only
and background + four Voigt peaks (Breit-Wigner width from the formula, detector resolution
from the papers) with free non-negative yields. Combined Q(m0) = sum over spectra.
T_global = max over m0 in [70, 150] GeV; T_target = max over m0 in [95, 105] GeV.

**Blinding.** Every choice is fixed in `config.py` and `spectra.py` and validated on synthetic
spectra (`run_validation.py`, `validate_patterns.py`) before any observed count is read.
Only `unblind.py` reads the observed counts.

**Files.** `spectra.py` (loading, resolutions), `comb.py` (model, fits), `toys.py` (synthetic
backgrounds), `config.py` (frozen settings), `run_validation.py`, `validate_patterns.py`,
`unblind.py` (not run before the professor is informed).
