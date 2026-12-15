"""Synthetic ("truth") backgrounds for the blind validation, built WITHOUT the observed counts
(except one number per spectrum: the total number of events in the fit range).

- CMS ee, CMS mumu, ATLAS 4l: the experiments' own background predictions (simulation).
- ATLAS ee, ATLAS mumu: the CMS prediction of the same channel, moved onto the ATLAS binning
  (log-interpolation of the density, normalised to the ATLAS total), then replaced by the best
  ATLAS-form background function fitted to it (so that the toys follow the fitted family, as
  the real data are assumed to do; how well the function describes the real data is checked
  at unblinding with the background-only fit quality).
- ATLAS diphoton: the dijet-like function with typical parameters (b = 8, a0 = -2.5, a1 = 0),
  normalised to the ATLAS total.
"""
import numpy as np

import comb
import spectra


def truth_background(name):
    s = spectra.load(name)
    if s.bkg_pred is not None:
        return s.bkg_pred.astype(float)
    total = spectra.total_observed(name)
    if name in ("atlas_ee", "atlas_mm"):
        ref = spectra.load("cms_ee" if name == "atlas_ee" else "cms_mm")
        dens = ref.bkg_pred / ref.widths
        logd = np.interp(np.log(s.centres), np.log(ref.centres), np.log(np.clip(dens, 1e-12, None)))
        b = np.exp(logd) * s.widths
        b = b * total / b.sum()
        md = comb.Model(s)
        md.init_func_params(total, b)
        _, th = md.fit(b)
        return md.bkg(th)
    else:
        x = s.centres / comb.SQRT_S
        b = (1 - x ** (1 / 3)) ** 8 * x ** (-2.5) * s.widths
    return b * total / b.sum()
