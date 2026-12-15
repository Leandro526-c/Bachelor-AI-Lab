"""Diagnostic of the low-Q (Q < 1.5 GeV) same-vertex pairs outside the blind region: how their rate depends on m_A,
m_B, on the angular distance between the two dimuons and on the triggers. Blind-safe (uses real_q_guarded)."""
import json
from pathlib import Path

import numpy as np

import jpsi_upsilon_background as BG
import jpsi_upsilon_mixing as M
from jpsi_upsilon_selection import TRIGGERS

z = np.load("results_mixing/pairs.npz")
X, cols = z["X"], list(z["cols"])
w = M.windows(Path("results_mixing"))
c = lambda n: X[:, cols.index(n)]
same = (c("dz_AB") < 0.3) & (c("pass_chosen") > 0)
blind = same & M.in_any(c("m_A"), [w["jpsi_peak"]]) & M.in_any(c("m_B"), [w["ups1"], w["ups23"]])
allowed = same & ~blind
q = np.full(len(X), np.nan)
q[allowed] = BG.real_q_guarded(X, cols, allowed, w)
lo = allowed & (q < 1.5)
PA = np.stack([c("pxA"), c("pyA"), c("pzA")], 1)
PB = np.stack([c("pxB"), c("pyB"), c("pzB")], 1)
ptA, ptB = np.hypot(PA[:, 0], PA[:, 1]), np.hypot(PB[:, 0], PB[:, 1])
dphi = np.abs(np.angle(np.exp(1j * (np.arctan2(PA[:, 1], PA[:, 0]) - np.arctan2(PB[:, 1], PB[:, 0])))))
dR = np.hypot(np.arcsinh(PA[:, 2] / ptA) - np.arcsinh(PB[:, 2] / ptB), dphi)
rep = {"allowed_events": int(allowed.sum()), "low_Q_events": int(lo.sum()),
       "low_Q_frac_dR_lt_0.5": float(np.mean(dR[lo] < 0.5)), "all_frac_dR_lt_0.5": float(np.mean(dR[allowed] < 0.5)),
       "low_Q_median_ptB": float(np.median(ptB[lo])), "all_median_ptB": float(np.median(ptB[allowed]))}
jp = M.in_any(c("m_A"), [w["jpsi_peak"]])
rows = []
for lo_b, hi_b in [(8.0, 8.7), (8.7, 9.1), (9.1, 9.3), (9.6, 9.85), (10.5, 10.95), (10.95, 11.5)]:
    s = allowed & jp & (c("m_B") > lo_b) & (c("m_B") < hi_b)
    rows.append({"m_B": [lo_b, hi_b], "events": int(s.sum()), "low_Q": int((s & lo).sum()),
                 "frac": float((s & lo).sum() / max(s.sum(), 1))})
rep["jpsi_peak_low_Q_fraction_vs_m_B"] = rows
ups = M.in_any(c("m_B"), [w["ups1"]])
rows = []
for lo_a, hi_a in [(2.6, 2.9), (2.9, 3.0), (3.18, 3.3), (3.3, 3.42), (3.42, 3.6)]:
    s = allowed & ups & (c("m_A") > lo_a) & (c("m_A") < hi_a)
    rows.append({"m_A": [lo_a, hi_a], "events": int(s.sum()), "low_Q": int((s & lo).sum()),
                 "frac": float((s & lo).sum() / max(s.sum(), 1))})
rep["ups1_low_Q_fraction_vs_m_A"] = rows
trig = c("trig").astype(np.int64)
rep["trigger_share_low_Q_vs_all"] = {t.replace("HLT_", ""): [float(np.mean((trig[lo] >> b) & 1)), float(np.mean((trig[allowed] >> b) & 1))]
                                     for b, t in enumerate(TRIGGERS) if np.mean((trig[lo] >> b) & 1) > 0.05}
rep["stream_low_Q"] = np.bincount(c("stream")[lo].astype(int), minlength=3).tolist()
rep["stream_all"] = np.bincount(c("stream")[allowed].astype(int), minlength=3).tolist()
Path("results_background").mkdir(exist_ok=True)
Path("results_background/collimated_diagnostic.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
