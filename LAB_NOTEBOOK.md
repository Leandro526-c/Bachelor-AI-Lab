# Lab notebook: CERN internship, Bump Hunt

This notebook records **everything that was tested and decided** in this project, including attempts that were not kept. For each item it says **what it is**, **why** it was done, **who** came up with it and **which other options** were rejected. Its purpose is to let anyone with access to the repository follow the reasoning, not just the result.

## The project in brief

In a particle accelerator, we count how many collisions produce particles of a given mass, which gives a histogram (a "mass spectrum") that falls smoothly: this is the **background**. A new particle would show up as a small **bump** on top of this background. The goal of this project is to build a detector, based on artificial intelligence, that finds these bumps better than the classical statistical method, and that says how significant each bump is.

The spectra used are simulated with **Bump_Generation**, a generator published by Theresa Reisch, so the right answer is known for each of them and the detectors can be graded.

## Glossary

- **Histo**: one simulated mass spectrum (a histogram with 30 to 99 columns, the "bins").
- **Background**: the part of the spectrum without a new particle, which falls smoothly.
- **Significance Z**: how unlikely a bump would be if it were only a random fluctuation. Z = 5 is the threshold for a discovery in particle physics.
- **true_z**: the significance computed with the true background known. It is the best possible answer, the one the detectors try to approach.
- **Likelihood scan**: the classical statistical method to compute Z, bin by bin.
- **Judge**: a detector. J1, J2 and J3 are neural networks; S_poly and S_gp are classical methods.
- **Meta-judge**: a small model that combines the opinions of all the judges.
- **Oracle**: the scan done with the true background, which is never known in reality. It serves as a ceiling.
- **AUC**: a score between 0.5 (random) and 1 (perfect) that measures how well a judge separates histos with a bump from histos without one.
- **Stocks**: the sets of simulated histos. Training: to learn. Selection: to choose the best networks. Test: for the final exam, used only once.

## Rules

- **One entry per test**, experiment, analysis **or decision**. **Newest on top.**
- Date and time in **Zurich time** (Europe/Zurich).
- Each entry starts with a **summary** in plain English, written for someone who did not take part in the project and wants to quickly follow what was done. It then explains **why** it was done.
- **Every choice is justified**: the reason, and where it came from. Possible origins:
  - *Leandro's request*;
  - *professor's suggestion* (or another person's: say who);
  - *Claude's proposal* (the AI assistant helping with the code), accepted by Leandro or not;
  - *imposed by the data or the hardware* (a measurement, a memory limit, etc.).
- **Rejected alternatives** are recorded too, with the reason.
- The hardware is described only once, in the "Hardware" section below. Entries mention it only when it explains a choice (a memory limit, for example).
- An abandoned test or a negative result is recorded like the others: that is often where we learn the most.
- Third-party repositories (e.g. `theresa-reisch/Bump_Generation`) are **read-only**: we clone and read them, we never modify them.
- Entries up to 2026-12-03 18:15 were written in French and translated into English on 2026-12-03. Their commands keep the old French script and option names, as they were run; the entry of 21:20 gives the English equivalents.

## Entry template

```markdown
### YYYY-MM-DD HH:MM — Short title
- **Status:** kept | abandoned | rejected | in progress | exploration
- **Summary:** what this entry is, in two or three sentences that someone outside the project can understand.
- **Why:** what led to it, and what we want to learn or obtain.
- **Origin:** Leandro's request | professor's suggestion | Claude's proposal | imposed by… (+ context).
- **Method and parameters:** what was done, with the settings; for each important setting, why this value.
- **Rejected alternatives:** what else could have been done, and why it wasn't.
- **Data:** files, number of histograms, simulations.
- **Results:** numbers (accuracy, Z, run time…) with their uncertainty.
- **Conclusions:** what we take from it; if abandoned, why.
- **Next steps:** what it leads to.
```

## Hardware

The run times in this notebook were measured on two machines:

- **the project's compute PC**, for the real training runs: 14th-generation Intel i7 processor (20 cores), 32 GB of RAM, NVIDIA RTX 4090 graphics card (24 GB of memory), Windows, Python 3.14, PyTorch 2.15 with CUDA;
- **a small server without a graphics card** (4 cores), used only to write and check the code.

---

## Entries

### 2026-12-15 20:20 — J/psi + Upsilon, near-threshold background corrected for its mass dependence: about 5 events below Q = 1.5 GeV, known to about ±40 %
- **Status:** done (correction kept in the background model; the J/psi Upsilon pair mass is still blind)
- **Summary:** the collimated four-muon systems that make the background just above threshold do not occur at the same rate everywhere in the mass plane. We measured how their fraction changes with the mass of each dimuon, using only regions outside the blind window, described it with a smooth curve, and corrected the background shapes with it. The two tests where the answer is known move in the right direction (0 seen for 3.1 predicted instead of 4.1; 4 seen for 1.8 predicted instead of 1.4) but do not close completely, and the remaining difference is kept as an uncertainty. In the real search window the predicted background below Q = 1.5 GeV is 4.7 ± 1.0 (stat.) ± 1.6 (syst.) events. About three quarters of it come from combinations with a fake J/psi: they are only 8 % of the events, but about 8 % of them are collimated, against 0.2–0.4 % for combinations with a real J/psi.
- **Why:** next step proposed in the entry of 19:59; approved by Leandro (20:09).
- **Origin:** Claude's proposal (19:59), Leandro's go (20:09).
- **Method and parameters:** `four_muons/jpsi_upsilon_background.py` (extended). "Collimated" = Q < 1.5 GeV. All fractions are measured on same-vertex events of the chosen selection outside the blind window (A in the J/psi peak and B in an Upsilon peak).
  - Real-J/psi kinds (Jc): fraction p(m_B) = logistic in m_B, fitted on events with A in the J/psi peak and B in 8.0–11.5 GeV outside the Upsilon windows (2,751 events, 33 collimated). The P × V events that give the Jc shape are reweighted by p(target) / p(m_B) when collimated and by (1 − p(target)) / (1 − p(m_B)) otherwise.
  - Fake-J/psi kinds (cU, cc): fraction p(m_A, m_B) = 2-D logistic, fitted on events with A in the m_A sidebands (2.65–2.90, 3.30–3.55 GeV) and B anywhere in 8.0–11.5 GeV (867 events, 71 collimated; this region is entirely outside the blind window). The fraction of collimated pairs in each sideband shape is scaled by p(where the shape is used) / p(where it is measured), separately for the subtractions (cc in P × V and S × U) and for the prediction in P × U.
  - Both fits are repeated in each of the 500 bootstrap replicas. In the closure tests the fits leave out the events of the pseudo-target window.
  - Systematic uncertainties on the prediction below 1.5 GeV: (1) correction on versus off; (2) real J/psi + Upsilon pairs given the collimated fraction of the Jc kind instead of the event-mixing value; (3) the remaining non-closure beyond its expected spread (Poisson plus prediction stat.), as a relative uncertainty: closure_mB (J/psi peak × continuum B) applied to the Jc + JU part, closure_mA (continuum A × Upsilon) applied to the cU + cc part. Added in quadrature.
  - An intermediate version (only the m_B correction, closure_mB residual applied to the whole prediction) gave 4.6 ± 1.0 ± 1.8; splitting the prediction by kind showed that most of the near-threshold background comes from the fake-J/psi kinds, which this version neither corrected nor covered with the right closure test, so the 2-D model was added.
- **Rejected alternatives:** a ΔR cut against collimated systems (it would also remove a tetraquark decaying just above threshold, entry 19:59); fitting the fractions inside each narrow pseudo-target window (too few events: 33 and 71 collimated events in total); a dependence richer than linear in the logit (the slopes themselves are only about 2σ).
- **Data:** as in the entry of 19:59 (chosen selection, same vertex; search window 498 events, count only).
- **Results (`four_muons/results_background/background_components.json`, figure `background_components.png`):**
  - Real-J/psi kinds: p(m_B) = 1.71 % at 8.0 GeV, 1.21 % at 9.45 GeV, 0.73 % at 11.5 GeV (logit slope −0.245 per GeV); binned 1.45–1.68 % below the Upsilon(1S), 0.56–1.07 % above.
  - Fake-J/psi kinds: logit slopes −0.20 per GeV in m_B and +0.70 per GeV in m_A; p = 7.0 % at (2.75, 9.45) GeV, 8.7 % at (3.09, 9.45), 10.9 % at (3.45, 9.45). Binned (all m_B): 7.2 %, 6.0 %, 12.6 %, 8.4 % in the four m_A sidebands; with B in an Upsilon peak, 12 of 49 events (24 %) at m_A = 3.30–3.42 GeV against 4–8 % elsewhere. These 12 events are distinct (12 different runs, no duplicates), with Q spread between 0.3 and 1.5 GeV; read as a fluctuation on top of the rising trend, not explained.
  - closure_mB (J/psi peak × m_B 10.65–10.95 GeV): Q < 1.5 GeV 0 seen, 3.14 ± 1.08 predicted (before: 4.14; probability of 0 or fewer ≈ 4 %); chi2/ndf 24.0/13 over the whole Q range.
  - closure_mA (m_A 3.30–3.42 GeV × Upsilon(1S)): 4 seen, 1.78 ± 0.52 predicted (before: 1.39; probability of 4 or more ≈ 11 %); chi2/ndf 2.0/3.
  - Search window J/psi × Upsilon(1S), prediction only, Q < 1.5 GeV: 4.72 ± 0.98 (stat.) ± 1.61 (syst.) events (total ±1.9, about ±40 %); by kind JU 0.62, Jc 0.72, cU 1.12, cc 2.26. Variants: no correction 4.84, only the m_B correction 4.60, JU like Jc 4.44. Systematics: 0.12 (correction on/off), 0.28 (JU), 0.45 (closure_mB residual), 1.52 (closure_mA residual). Event mixing alone: 2.10.
- **Conclusions:** the corrections are kept. They hardly move the prediction in the search window, because the sidebands lie on both sides of it and the trends average out, but they improve both closure tests and make the uncertainty honest. The near-threshold background is now 4.7 ± 1.9 events, dominated by the uncertainty on the fake-J/psi combinations. With this background, a state decaying to J/psi + Upsilon(1S) just above threshold would need roughly 10 or more reconstructed events in the search window to stand out.
- **Next steps (proposal to Leandro, not started):** write the frozen method in this notebook before any unblinding: selection, windows, background model with its uncertainties, test statistic (likelihood scan in Q with signal shapes for the predicted states, local and global significance), and the expected sensitivity on toy experiments. Unblinding only with Leandro's explicit go.

### 2026-12-15 19:59 — J/psi + Upsilon, background built by components: better than event mixing, but the background just above threshold is known only to about a factor of two so far
- **Status:** done (method kept as the basis of the background model; refinement needed near threshold; the J/psi Upsilon pair mass is still blind)
- **Summary:** following the failure of pure event mixing (entry 19:50), the background in the search window is now built from its four kinds of combinations (real J/psi + real Upsilon, real J/psi + fake Upsilon, fake J/psi + real Upsilon, fake + fake). Their numbers come from the 2-D mass fit and their shapes from the matching signal-free regions. Tested on two pseudo-search windows where the answer can be looked at, it describes the data much better than mixing, but the few events just above threshold are not well predicted (0 seen for 4.1 predicted in one test, 4 seen for 1.4 in the other). The collimated four-muon systems responsible for this become rarer as the Upsilon-side mass increases, which the method does not yet take into account. In the real search window the predicted background below Q = 1.5 GeV is about 5 events (mixing alone: 2).
- **Why:** step 4 of the plan; method proposed at 19:50 and approved by Leandro (19:54).
- **Origin:** Claude's proposal (19:50), Leandro's go (19:54).
- **Method and parameters:** new script `four_muons/jpsi_upsilon_background.py`.
  - Target window P × U (same vertex); kinds JU (real J/psi × real Upsilon, non-resonant), Jc (J/psi × continuum), cU (continuum × Upsilon), cc (continuum × continuum). Numbers of each kind in P × U, P × V, S × U, S × V from the 2-D fit of the chosen selection with the m_B window 8.7–11.2 GeV (entry 19:15), integrated over each rectangle. Windows: P = J/psi peak ± 90 MeV, S = 2.65–2.90 and 3.30–3.55 GeV, U = Upsilon(1S) ± 2σ (9.30–9.60 GeV), V = 8.7–9.1 and 10.65–11.2 GeV.
  - Shapes: cc from the real Q in S × V; Jc from P × V after subtracting its small cc part; cU from S × U after subtracting cc; JU from event mixing inside P × U (independent pairs, validated on pile-up at 19:50). Histograms include an overflow bin (Q ≥ 10 GeV) so that the kinds are mixed with their true weights. Statistical uncertainty: 500 bootstrap replicas of the sideband events.
  - Closure tests (full method on pseudo-target windows outside the blind region, real Q compared with the absolute prediction): closure_mB = J/psi peak × m_B 10.65–10.95 GeV (sidebands 8.7–9.1 and 10.95–11.2 GeV); closure_mA = m_A 3.30–3.42 GeV × Upsilon(1S) (sidebands 2.65–2.90 and 3.42–3.55 GeV). The code refuses to compute the real Q of any same-vertex event with A in the J/psi peak and B in an Upsilon peak.
  - Diagnostic of the low-Q pairs (`four_muons/diag_collimated.py`): all same-vertex events outside the blind region (4,337), of which 148 have Q < 1.5 GeV.
- **Rejected alternatives:** a parametric fit of the signal window (cannot be validated blind); cutting the collimated topology away with a ΔR cut (a tetraquark decaying just above threshold gives exactly this topology, so the cut would remove the signal too).
- **Data:** chosen selection, same vertex; signal window 498 events (count only); P × V 1,028, S × U 113, S × V 229.
- **Results (`four_muons/results_background/`, figure `background_components.png`):**
  - Composition of the search window from the fit: JU 146, Jc 311, cU 14, cc 27; total 498.3 for 498 events counted.
  - closure_mB: 329 events seen, 317.5 predicted; chi2/ndf = 24.9/13 (p = 0.02); mixing alone 62.7/11 (p = 3 × 10⁻⁹). Q < 1.5 GeV: 0 seen, 4.1 ± 1.2 predicted (mixing 0.7).
  - closure_mA: 19 seen, 22.0 predicted; chi2/ndf = 2.3/3 (p = 0.51); mixing alone 8.2/2 (p = 0.02). Q < 1.5 GeV: 4 seen, 1.4 ± 0.4 predicted (mixing 0.2).
  - Signal window (prediction only): Q < 1.5 GeV 4.8 ± 1.1 (stat.) events; mixing alone 2.1.
  - Low-Q pairs: 91 % have ΔR < 0.5 between the two dimuons (all pairs: 6 %), Upsilon-side dimuon pT median 17 GeV (all: 6 GeV); enriched in the high-pT dimuon triggers Dimuon13_Upsilon (31 % vs 8 %) and Dimuon8_Upsilon_Barrel (21 % vs 9 %). With A in the J/psi peak their fraction falls with m_B: 1.5–1.8 % for m_B = 8.0–9.3 GeV, 0.6–1.0 % for 9.6–11.5 GeV. This explains the over-prediction in closure_mB, whose sidebands are dominated by 8.7–9.1 GeV. Interpretation (not proven): high-pT jets containing four muons, for example from heavy-flavour decays.
- **Conclusions:** the component method is kept as the basis of the background model; it is clearly better than mixing over the whole Q range. Near threshold (Q < 1.5 GeV), where the predicted bc b̄c̄ states lie, the background is about 5 events and its uncertainty is dominated by the mass dependence of the collimated component, about a factor of two at present. A search there will only be sensitive to a signal of order ten events or more.
- **Next steps (proposal to Leandro, not started):** describe the fraction of low-Q (collimated) pairs as a smooth function of m_A and m_B, fitted on all regions outside the blind window, and use it to correct the component shapes; repeat the closure tests; quote the remaining difference as a systematic uncertainty. Then write the frozen method.

### 2026-12-15 19:50 — J/psi + Upsilon, event-mixing background: it works for pairs from two different collisions, but fails for pairs from the same collision at low Q, where the predicted tetraquark lies
- **Status:** done (validation result kept; mixing alone is rejected as the background model near threshold; the J/psi Upsilon pair mass is still blind)
- **Summary:** to predict the background in the J/psi + Upsilon mass spectrum, we combined the J/psi of one event with the Upsilon of another event (event mixing). We tested it only where no tetraquark can appear. For pairs coming from two different collisions (pile-up) the prediction matches the data perfectly. For fake pairs from the same collision it does not: the data contain more four-muon systems with the two dimuons flying close together (small Q), up to about ten times more than predicted below 1 GeV for fake-J/psi + Upsilon. The predicted bc b̄c̄ states sit precisely there, a few hundred MeV above threshold, so mixing alone would create a fake signal. The background model must take these same-collision correlations into account.
- **Why:** step 4 of the plan (entry 13:45, approved 13:58; go for this step from Leandro at 19:45).
- **Origin:** plan of 13:45; design of the validation by Claude.
- **Method and parameters:** new script `four_muons/jpsi_upsilon_mixing.py`.
  - Same candidates as the control (164 files, duplicates removed), chosen selection of 19:15 (four global muons, |dxy| < 0.02 cm); pair four-vectors stored.
  - Variable Q = m(4μ) − m(μμ)_A − m(μμ)_B (energy above the two dimuon masses; search variable M = Q + PDG masses). For the predicted states (12.81–12.86 GeV, arXiv:2608.14154) Q ≈ 0.25–0.3 GeV in J/psi + Upsilon(1S).
  - Mixing: within one region, events shuffled, pair A of event i combined with pair B of event i + s for 100 distinct non-zero shifts s (each A and each B used 100 times, never with its own partner).
  - Validation regions, all signal-free (the real Q is computed only there; the code refuses the signal region): *pile-up* (0.5 < dz_AB < 5 cm, A in the J/psi peak ± 90 MeV, B in an Upsilon peak ± 2σ): the two pairs come from different collisions, so no particle can have decayed into both; *m_B sidebands* (same vertex, A in the J/psi peak, B in 8.7–9.1 or 10.65–11.2 GeV): B is not an Upsilon; *m_A sidebands* (same vertex, A in 2.65–2.90 or 3.30–3.55 GeV, B in an Upsilon peak): A is not a J/psi.
  - Comparison on 0 < Q < 10 GeV: binned chi2 (bins merged to ≥ 10 expected) and two-sample Kolmogorov-Smirnov test. Also run without the new selection (more events) as a cross-check.
- **Rejected alternatives:** mixing restricted to Q > 2–3 GeV, where it roughly works (would exclude the region where the predicted states lie); a parametric background function fitted in the signal region (cannot be validated without unblinding, and a smooth function cannot follow a threshold shape that we do not know).
- **Data:** chosen selection: pile-up region 894 pairs (308 with Q < 10 GeV), m_B sidebands 1,028 (460), m_A sidebands 300 (167); signal regions (only mixed): J/psi × Upsilon(1S) 498 pairs, J/psi × Upsilon(2S,3S) 791.
- **Results (`four_muons/results_mixing/`, figure `mixing_validation.png`):**
  - Pile-up: chi2/ndf = 27.0/27 (p = 0.46), KS p = 0.36; without the new selection 57.8/72 (p = 0.89), KS p = 0.84. The mixing code reproduces independent pairs.
  - m_B sidebands (real J/psi + fake Upsilon): chi2/ndf = 72.0/40 (p = 0.001), KS p < 0.001; among pairs with Q < 10 GeV, 10 % have Q < 3 GeV (mixing 6 %) and 0.9 % Q < 1 GeV (0.3 %). Without the new selection: 469/147.
  - m_A sidebands (fake J/psi + real Upsilon): chi2/ndf = 81.2/14, KS p < 0.001; 25 % below 3 GeV (mixing 10 %), 9 % below 1 GeV (0.7 %). Without the new selection: 841/77.
  - The low-Q excess (Q < 1.5 GeV, 27 pairs in the m_A sidebands, 8 in the m_B sidebands) is made of collimated four-muon systems: angular distance between the two dimuons ΔR ≈ 0.23–0.25 (other pairs ≈ 2.4), Upsilon-side dimuon pT ≈ 17–19 GeV (others ≈ 5–6 GeV). Origin not identified yet; candidates: both dimuons produced in the same hard scattering or jet, or trigger conditions that favour close muons. At high Q the sidebands also fall below the mixed prediction (ratio ≈ 0.6–0.8 at 7–10 GeV).
- **Conclusions:** event mixing is validated for independent pairs only. In the signal region the background contains the same kinds of same-collision combinations as the sidebands (J/psi × continuum ≈ 3,650 and continuum × Upsilon(1S) ≈ 80 in the full 2-D window, from the 19:15 fit), so mixing alone would underestimate the background near threshold and could produce a fake signal exactly where the predicted states are expected. Mixing remains appropriate for the part made of independent J/psi + Upsilon pairs.
- **Next steps (proposal to Leandro, not started):** a data-driven background built from components: for each type of combination in the signal window (J/psi × Upsilon, J/psi × continuum, continuum × Upsilon, continuum × continuum) the yield comes from the 2-D mass fit and the Q shape from the matching signal-free region (real Q of the m_B sidebands, of the m_A sidebands, of the corner region; mixing for the independent J/psi × Upsilon part), with a closure test before freezing. Also look at the collimated events (triggers, muon pairing) to understand their origin.

### 2026-12-15 19:15 — J/psi + Upsilon, blind-safe selection study: requiring global muons with |dxy| < 0.02 cm removes about 85 % of the fake pairs and keeps about 94 % of a prompt J/psi + Upsilon signal
- **Status:** done (selection chosen for the frozen method; the J/psi Upsilon pair mass is still blind)
- **Summary:** almost all our J/psi + Upsilon candidates are a real J/psi with a fake or unrelated dimuon. Comparing the muons of these fake Upsilon candidates with the muons of real Upsilon and J/psi mesons shows two clear differences: about a third of the fake muons are seen only in the inner tracker (not "global" muons), and they come from points displaced from the collision (large transverse impact parameter dxy). Requiring the four muons to be global muons with |dxy| < 0.02 cm keeps about 94 % of a prompt J/psi + Upsilon signal and about 15 % of the background in the search window. On the blind-safe control, the J/psi + Upsilon(1S) term goes from 269 ± 63 (Z = 4.5) to 160 ± 28 (Z = 6.2).
- **Why:** the 17:25 entry showed that adding the DoubleMuon and Charmonium streams mostly added J/psi + unrelated dimuon combinations; the selection had to be tightened before freezing the search method.
- **Origin:** proposed by Claude at 17:25, approved by Leandro (18:32). Choice of method and of the final cut by Claude, reasoning below.
- **Method and parameters:** new script `four_muons/jpsi_upsilon_selection.py` (never computes a 4-muon mass; it does not even store the azimuthal angles that would allow it).
  - *Extraction* on the 164 skim files (events in several streams kept once, MuOnia first): for every event with ≥ 4 baseline muons (soft ID, pT > 2 GeV, |eta| < 2.4, |dxy| < 0.3 cm, |dz| < 20 cm), the properties of each muon (pT, eta, loose/medium ID, global/tracker flags, dxy, dz, PF isolation) for three objects: the J/psi + Upsilon candidate (same choice as `jpsi_upsilon_control.py`), the best J/psi-window pair alone and the best Upsilon-window pair alone, plus the 30 trigger bits.
  - *Why not judge each cut on the J/psi + Upsilon(1S) yield itself:* with about 230 real pairs, choosing the best of many cuts on that yield would partly select statistical fluctuations (the caveat of the 17:25 entry). Each cut is judged instead with large samples: efficiency on real J/psi muons from a 1-D fit of the 0.84 M inclusive J/psi, efficiency on real Upsilon(1S) muons from a 1-D fit of the 58,000 inclusive Upsilon(1S), background kept = candidates in the narrow window J/psi peak (± 90 MeV) × Upsilon(1S) peak (± 2σ = ± 163 MeV), same vertex (2,888 events before cuts). For per-muon cuts the signal efficiency factorises: eps_sig = eps_J/psi × eps_Upsilon. Figure of merit for a resonance search F = eps_sig / sqrt(background kept). The 2-D fit of the control is then rerun once per retained selection, as a check.
  - *Prompt J/psi:* about a third of inclusive J/psi come from b-hadron decays and have displaced muons; a tetraquark decaying to J/psi + Upsilon gives a prompt J/psi, so removing them is not a signal loss. The dxy efficiency for prompt J/psi muons is taken from Upsilon(1S) muons (never from b decays) in bins of pT × |eta| (pT 3–4, 4–5, 5–7, 7–10, > 10 GeV; |eta| < 0.9, 0.9–1.6, 1.6–2.4), averaged over the J/psi-peak muons.
  - *1-D fit models:* fit ranges kept inside the trigger mass windows (2.90–3.35 GeV and 8.7–11.2 GeV): the inclusive spectra have steps near 2.9, 8.5 and 11.4 GeV where the J/psi and Upsilon trigger windows start or end. J/psi = Crystal Ball (radiative tail) + Gaussian. The two-Gaussian J/psi shape of the control was rejected for this purpose: chi2 = 1980 / 82 bins on 0.84 M J/psi and pass + fail yields 2.6 % away from the total; the Crystal Ball model gives chi2 ≈ 580 / 80 and closes to 0.3–0.7 %. Upsilon(1S,2S,3S) = two Gaussians as in the control (closure 0.1–0.7 %, 3 % for the isolation cut).
- **Rejected alternatives:** isolation (real J/psi muons: only 59 % pass relative isolation < 1, because the partner muon is inside the cone; its efficiency for a compact J/psi + Upsilon final state would be model dependent); pT > 2.5 or 3 GeV (no effect: all skimmed muons already have pT > 3 GeV); pT > 3.5 GeV (F = 0.99); tighter within-pair |dz_1 − dz_2| < 0.1 or 0.05 cm (loses 16–31 % of real J/psi, F < 1); tighter dz_AB between the two pairs (the background falls like the same-vertex efficiency: 0.92 vs 0.91 at 0.1 cm, no gain); trigger requirements (no group stands out: the narrow-window candidates and all candidates have the same trigger mix within a few per cent, e.g. dimuon + muon triggers 76 % vs 69 %); |dxy| < 0.015 cm (F = 2.39) and < 0.01 cm (F = 2.59) with global muons: higher F on paper, but at these values the efficiency for real prompt muons is on the steep part of the resolution (pair efficiency 0.965 and 0.908) and rests entirely on the Upsilon-muon proxy; at 0.02 cm it is 0.977, close to the plateau. The 8 % loss in F was accepted for robustness; on the real-data check 0.02 and 0.015 give the same Z (6.2) and 0.01 gives less (5.7).
- **Data:** 54,543 candidates (15,751 duplicates removed), 1,153,408 J/psi-window pairs, 980,692 Upsilon-window pairs; MuOnia, DoubleMuon, Charmonium 2016 G+H.
- **Results (`four_muons/results_selection/`):**
  - Where the fake pairs come from (figure `fake_pair_sources.png`): muons of fake Upsilon candidates are global muons in 65 % of cases (real Upsilon 99 %, real J/psi 97 %) and pass the medium ID in 65 % (real 97 % and 96 %); their dxy distribution extends to 0.1 cm like that of J/psi muons (b decays), while real Upsilon muons stay below about 0.015 cm; they are also softer (peak at 3–4 GeV).
  - Single cuts (eps_sig / background kept / F): global 0.972 / 0.376 / 1.58; medium ID 0.875 / 0.402 / 1.38; |dxy| < 0.02 cm 0.973 / 0.459 / 1.44; |dxy| < 0.01 cm 0.825 / 0.240 / 1.68.
  - Best combinations: global + |dxy| < 0.01 cm 0.795 / 0.095 / 2.59; global + 0.015 0.909 / 0.145 / 2.39; **global + 0.02 0.938 / 0.183 / 2.19** (eps J/psi prompt 0.954, inclusive 0.659; eps Upsilon(1S) 0.983); adding the medium ID always lowers F (e.g. 2.11 with global + medium + 0.02).
  - 2-D fit check (same-vertex region; pile-up sideband; same-collision after pile-up subtraction): baseline 269 ± 63 (Z = 4.5); 483 ± 50; 231 ± 63. Global only 211 ± 42 (Z = 5.3). **Global + |dxy| < 0.02 cm: 160 ± 28 (Z = 6.2); 339 ± 30 (Z = 15.1); 133 ± 28.** J/psi × continuum 24,501 → 3,653 and continuum × continuum 15,169 → 1,612. Figure `selection_before_after.png`: with pair A in the J/psi peak, the Upsilon(1S) peak in m_B becomes directly visible.
  - The real J/psi + Upsilon(1S) yield falls more (269 → 160, about 0.60) than the prompt efficiency predicts (0.94) and close to the inclusive J/psi efficiency (0.66 × 0.98): the real pairs contain non-prompt J/psi in about the same proportion as inclusive J/psi, as expected if J/psi and Upsilon come mostly from two independent parton scatterings. For a tetraquark search these non-prompt pairs are background, so removing them helps.
  - m_B window 8.7–11.2 GeV instead of 8.0–11.5 (inside the Upsilon trigger windows): global + 0.02 gives 177 ± 31 (Z = 6.4), same-collision 148 ± 31; baseline 313 ± 66 (Z = 5.0). The yields move by about 10 %, inside the statistical error: the continuum model is a systematic to quote.
- **Conclusions:** selection retained for the frozen method: the four muons of the candidate (built from baseline muons as before) must be global muons with |dxy| < 0.02 cm. Expected sensitivity to a prompt J/psi + Upsilon resonance about 2.2 times better than with the baseline selection (equivalent to about 4.8 times more data). The narrower m_B fit window 8.7–11.2 GeV is preferred for the frozen method. Possible side result: same-collision J/psi + Upsilon(1S) production at about 4.7 sigma (133 ± 28, statistical only, no efficiency correction or systematic study); the selection was not tuned on this yield, but it is not a measurement yet.
- **Next steps:** event-mixing background for the pair-mass spectrum, validated on the pile-up sideband (339 real pairs from different collisions); write the frozen method (selection above, windows, background model, test statistic, look-elsewhere treatment) in this notebook before unblinding; improve the Upsilon(2S,3S) model (Upsilon(3S) still fitted at 0).

### 2026-12-15 17:25 — J/psi + Upsilon control on the three 2016 streams: real same-collision pairs rise from 128 to 230, but the background triples, so the precision does not improve
- **Status:** done (result kept; the J/psi Upsilon pair mass is still blind)
- **Summary:** with the DoubleMuon and Charmonium streams added to MuOnia, the number of real J/psi + Upsilon(1S) pairs produced in the same collision goes from about 130 to about 230. The number of J/psi + random dimuon combinations grows faster (×3), so the relative uncertainty stays at about 27 % and the significance of the J/psi + Upsilon(1S) term goes from 4.9 to 4.5. The added streams mostly bring background; the selection must be tightened before the method is frozen.
- **Why:** follow-up of the 14:35 entry: count the real pairs in the combined sample.
- **Origin:** plan approved by Leandro (13:58); run by Claude on the compute PC through a remote session.
- **Method and parameters:** skims complete (MuOnia 38/38, DoubleMuon 57/57, Charmonium 69/69; the last DoubleMuon file needed a retry with 2 workers because of HTTP 429). `jpsi_upsilon_control.py --skims skims skims_doublemuon skims_charmonium --out results_control_3streams --cores 8`, unchanged method (commit 8c5c1cd); an event present in several streams is kept once (MuOnia first, then DoubleMuon, then Charmonium).
- **Data:** 164 files; 54,543 candidate events kept, 15,751 duplicates removed; 40,309 with dz_AB < 0.3 cm (15,196 in the narrow search windows, against 4,685 with MuOnia only); 8,930 in the pile-up sideband.
- **Results (values ± statistical errors, `four_muons/results_control_3streams/`, commit 0a0cfa1):**
  - Pile-up sideband: J/psi × Upsilon(1S) = 483 ± 50 (Z = 13.0); Upsilon(1S) width 72 ± 6 MeV, shift −13 ± 6 MeV.
  - Same vertex, shapes free: 392 ± 123 (Z = 4.8); Upsilon shape fixed from the sideband: 269 ± 63 (Z = 4.5); Upsilon(2S) 70 ± 61, Upsilon(3S) 0 ± 61.
  - Pile-up expected inside dz_AB < 0.3 cm: 38 ± 4 (σ(dz_AB) = 5.0 cm). Same-collision J/psi + Upsilon(1S): **230 ± 63** (MuOnia only: 128 ± 34).
  - J/psi × continuum in the same-vertex region: 24,500 ± 220 (MuOnia only: 5,980 ± 115). The J/psi sidebands are small: almost every candidate contains a real J/psi, and the background is a real J/psi with an unrelated dimuon.
- **Conclusions:** adding streams without changing the selection does not improve the measurement. Before freezing the search method, the selection should be tuned to remove J/psi + unrelated dimuon combinations (muon quality, impact parameter of the Upsilon-side muons, trigger requirements per stream), judged only on the J/psi + Upsilon(1S) yield and its error in this blind-safe control. Caveat: tuning the selection on the same events biases the significance of the J/psi + Upsilon(1S) yield itself, so a later measurement of associated production would need the choices fixed first or checked on a separate part of the data.
- **Next steps:** proposal to Leandro: blind-safe selection study (expected cost about one hour of computing), then freeze the method for the pair-mass search.

### 2026-12-15 14:35 — J/psi + Upsilon: skims of the DoubleMuon and Charmonium 2016 streams started on the compute PC
- **Status:** in progress (expected end about 17:00)
- **Summary:** the MuOnia stream alone gives about 130 real J/psi + Upsilon(1S) pairs. To add events, the two other 2016 open-data streams that can contain four muons (DoubleMuon and Charmonium, runs G and H) are being reduced to events with at least four muons, with the same script as for MuOnia.
- **Why:** the control of 14:10 showed that the tetraquark search is limited by the number of real pairs; the plan of 13:45 foresaw these two streams.
- **Origin:** plan approved by Leandro (13:58); run by Claude through a remote session on the compute PC (the cloud workspace cannot reach opendata.cern.ch).
- **Method and parameters:** `four_muons/skim_4mu.py` unchanged, `--records 30522 30555 --out skims_doublemuon` then `--records 30519 30552 --out skims_charmonium`, 4 parallel workers, each run twice in a row (the second pass only retries failed files). Records checked from the titles returned by the portal: DoubleMuon Run2016G (29 files, 42.2 GB) and Run2016H (28 files, 46.0 GB); Charmonium Run2016G (29 files, 43.4 GB) and Run2016H (40 files, 50.3 GB); 126 files, about 182 GB in total.
- **First results:** test files: DoubleMuon 130,495 of 2,315,223 events kept (5.6 %), Charmonium 33,238 of 1,608,195 (2.1 %); MuOnia kept about 3 %. Reading over HTTP fails for these files (CoalescedReadError), so each file is downloaded, skimmed and deleted (210–406 s per file). The portal limits the request rate (HTTP 429 Too Many Requests): one test and one file of the first batch failed with it and are retried by the second pass; if failures remain, rerun with `--workers 2`.
- **Next steps:** when the skims are done, rerun `jpsi_upsilon_control.py --skims skims skims_doublemuon skims_charmonium` (events present in several streams are kept once, commit 8c5c1cd) to count the real pairs in the combined sample.

### 2026-12-15 14:10 — J/psi + Upsilon, blind-safe control: about 130 true same-collision J/psi + Upsilon(1S) pairs in the MuOnia sample, and as many pairs again from two different collisions (pile-up)
- **Status:** done (control kept; the J/psi Upsilon pair mass is still blind)
- **Summary:** before looking for a tetraquark in the J/psi + Upsilon mass spectrum, we measured how many of our J/psi + Upsilon candidates are real pairs. Only the two dimuon masses were used, never the four-muon mass. Result: about 130 ± 34 real J/psi + Upsilon(1S) pairs produced in the same collision, among about 4,700 candidates in the narrow mass windows (about 3 %); the rest is mostly a J/psi with a random dimuon. A further finding: many real J/psi + Upsilon pairs come from two different proton-proton collisions in the same bunch crossing (pile-up), 299 ± 29 in the region 0.5–5 cm apart along the beam alone.
- **Why:** step 1 of the two-month plan (entry 13:45, Leandro chose the J/psi + Upsilon track at 13:58). The number of real pairs fixes the sensitivity of any resonance search and must be known before choosing the method.
- **Origin:** planned control (first proposed on 14 Dec as option B); design choices by Claude.
- **Method and parameters:** new script `four_muons/jpsi_upsilon_control.py` on the existing 4-muon skims (MuOnia 2016 G+H, 38 files). Same muon selection as `quarkonium_pairs.py`. Pair A: opposite-charge dimuon with 2.6 < m < 3.6 GeV (J/psi peak and sidebands); pair B: another opposite-charge dimuon from two other muons, 8.0 < m < 11.5 GeV; each pair from one vertex (|dz_i − dz_j| < 0.3 cm). One combination per event: A closest to the J/psi mass, then B with the largest pT sum (a choice that does not depend on m_B, so the Upsilon peaks are not sculpted). New variable dz_AB = distance along the beam between the two pairs. Two-dimensional extended unbinned fit of (m_A, m_B): J/psi and each Upsilon(nS) as two Gaussians (30 % with twice the width, fixed; Upsilon widths proportional to mass, common shift), continua exp(c1 x + c2 x²); 8 yields for the products (J/psi or continuum) × (Upsilon 1S, 2S, 3S or continuum). Regions: same vertex dz_AB < 0.3 cm (the cut of the earlier count); pile-up sideband 0.5 < dz_AB < 5 cm. The pile-up dz_AB distribution is fitted with a half-Gaussian on 0.5–20 cm and extrapolated to < 0.3 cm.
- **Rejected alternatives:** choosing pair B closest to the Upsilon mass (would create a fake peak); a one-dimensional count in the Upsilon window (cannot separate J/psi + random dimuon from J/psi + Upsilon); exponential continua (first version: the Upsilon(1S) width ran to its limit because the m_B continuum rises then falls; replaced by exp of a quadratic). A first fit with unscaled parameters did not move from its starting values; parameters are now rescaled to order 1.
- **Data:** 17,425 candidates in the wide windows; 13,340 with dz_AB < 0.3 cm (4,685 in the narrow windows of the search, 2.95–3.25 × 8.9–10.6 GeV); 2,568 in the pile-up sideband.
- **Results:**
  - Pile-up sideband: J/psi × Upsilon(1S) = 299 ± 29 (Z = 14.3 against no such term), Upsilon(1S) width 65 ± 6 MeV, shift −17 ± 6 MeV.
  - Same vertex, all shapes free: J/psi × Upsilon(1S) = 218 ± 76 (Z = 5.3); with the Upsilon shape fixed to the sideband fit: 152 ± 34 (Z = 4.9, statistical only).
  - Pile-up width σ(dz_AB) = 5.1 cm; expected pile-up pairs inside dz_AB < 0.3 cm: 24 ± 2. Same-collision J/psi + Upsilon(1S): **128 ± 34**.
  - Upsilon(2S) and (3S) yields are compatible with zero within large errors (e.g. 0 ± 31); a bump near 10.1 GeV in the sideband is not well described. The Upsilon(2S,3S) part of the model needs work.
  - J/psi mass 3.0924 GeV, about 4.5 MeV below the PDG value (muon momentum scale in NanoAOD), width 27.5 MeV.
- **Conclusions:** (1) The tetraquark search will rest on about 130 real J/psi + Upsilon(1S) pairs (plus some Upsilon(2S,3S)) under a background about 30 times larger; with a broad predicted state, a discovery is out of reach with this sample, so adding the DoubleMuon and Charmonium streams matters. (2) Pile-up pairs are real, independent J/psi + Upsilon pairs with no correlated signal: they give a signal-free control sample to validate the background model (pairing a J/psi and an Upsilon from different events) on data, without unblinding. (3) No CMS or ATLAS measurement of J/psi + Upsilon associated production was found (D0 2016, LHCb 2023 only; a 2025 DPS review lists only D0); a first look at central rapidity with open data may be possible. To verify before any claim.
- **Next steps:** check conference notes for J/psi + Upsilon results; file lists and skims for DoubleMuon and Charmonium 2016 G+H on the compute PC, with removal of events present in several streams; improve the Upsilon(2S,3S) model.

### 2026-12-15 13:45 — Exploration: which predicted, never-observed particles can still be searched for with public data (proposal, no code)
- **Status:** exploration (proposal; waiting for Leandro's choice)
- **Summary:** after the negative comb test, Leandro asked whether another predicted but never-observed particle could be searched for in the two months before he presents his results. We reviewed the status of the main candidates and of the public data in December 2026. Two tracks are feasible: the J/psi + Upsilon spectrum (bc b̄c̄ tetraquarks) with CMS 2016 open data, optionally LHCb, and the doubly heavy tetraquark T_bc in B⁻D⁺ with LHCb Run 2 data. In both cases the realistic outcome is a first spectrum and an upper limit, not a discovery.
- **Why:** Leandro's request (13:40): find a predicted particle never observed, with about two months available.
- **Origin:** Leandro's request; review and ranking by Claude.
- **Method:** literature and data-portal check (web), building on `research/hadron_map.md` (14 Dec). Criteria: predicted and not observed as of December 2026; reachable final state; public data large enough not to be a strictly weaker repeat of a published search; feasible in about eight weeks.
- **Findings:**
  - Found in 2026 by the collaborations, so no longer open: Xi_cc+ (LHCb, arXiv:2603.28456), Omega_cc+ (LHCb, June 2026), B_c*+ (ATLAS, May 2026).
  - Public data: CMS 2016 (about half the year; half of 2017 in preparation), ATLAS 2015–2016 complete (36 fb⁻¹, 65 TB PHYSLITE), LHCb Run 1 and Run 2 through the LHCb Ntupling Service (released March 2026, requests reviewed by the LHCb open-data team, turnaround not published).
  - J/psi + Upsilon: LHCb measured associated production (76 J/psi Upsilon(1S) pairs in 4.18 fb⁻¹, arXiv:2305.15580) and shows the pair mass but performs no resonance search; no published resonance search was found (conference notes still to check). The prediction of Atangana Likéné, …, Golling (arXiv:2608.14154) places bc b̄c̄ states at least 300 MeV above threshold, i.e. broad.
  - T_bc → B⁻D⁺: a 2026 prospects study (arXiv:2601.11986) needs at least about 19 fb⁻¹ for 5 sigma in its favourable case; LHCb Run 2 is about 6 fb⁻¹.
- **Rejected:** fully bottom tetraquark in Upsilon Upsilon (CMS and LHCb already searched with more data than the open sample); Xi_bc, Omega_bc, Xi_bb (complex decays, LHCb already searched); X_b (searched by CMS, ATLAS, Belle, Belle II); true muonium (needs a dedicated experiment); glueballs (best data not public); dark photons and axions (public data give limits only, the experiments have larger dedicated samples).
- **Conclusions:** recommended track: J/psi + Upsilon, because part of the data is already skimmed and still blind, no resonance search has been published, and the prediction comes from the professor's group. Expected outcome: a first spectrum and limit; a hint is possible but unlikely.
- **Next steps:** Leandro's choice (decision card, 15 Dec). Plan in the exploration document: blind-safe count of Upsilon in events with a J/psi; add the DoubleMuon and Charmonium 2016 streams; event-mixing background; method frozen before unblinding; optional LHCb request.

### 2026-12-15 12:35 — Exoplanets, USP track step 1 (results): the short-period search finds 13 of 19 confirmed planets under half a day (previous search: 3), 4.4 % of control stars raise an alert, and the vetting rules reject 43 of these 44 alerts
- **Status:** kept; the PC run (stocks, judges, hunt) was started at 11:29 with `run_usp.ps1`
- **Summary:** on the known TESS objects with periods under half a day, the new search (`usp_search.py`) finds 13 of the 19 confirmed planets at the usual threshold (SDE ≥ 9, SNR ≥ 7; 16 of 19 at SDE ≥ 7), against 3 for our previous search, which can only see them at two to four times their true period. It also finds 43 of 54 TESS candidates and 16 of 30 known false positives. On 1,000 ordinary stars it raises an alert on 44 (4.4 %; previous search with P ≥ 0.5 d: 1.8 %); almost all are eclipsing binaries or pulsating stars. With the vetting rules (no jury yet), 43 of the 44 control alerts and 23 of the 25 false-positive detections are rejected, while 14 of the 20 planet detections are kept as candidates and 3 as weak candidates.
- **Why:** before hunting, check on known objects that the search finds real short-period planets, and measure the price in false alarms (same logic as level 1).
- **Origin:** step 1 of the USP plan (entry of 10:45), Claude's design.
- **Method and parameters:** `usp_validation.py` runs the USP search (2 signals per star) and the main search (`transit_search.py`, 3 signals) on every light curve; `usp_recovery.py` counts a TOI as found if a signal above threshold has its period within 0.5 %, or an alias (USP search: x2, x1/2; main search: x2, x3, x4). Up to two sectors per star (latest and earliest); a TOI counts once if found in either. Vetting-rule test (`/tmp` script logged in `results_usp_validation/vetting_rules_test.csv`): `vet_candidates.checks` + `verdict` on every detection, without the other-sector search.
- **Changes to the vetting made during this step (all in `vet_candidates.py`):** (1) variability check with the transits masked: the 5 strongest Lomb-Scargle periods; if the candidate period is 0.5-6 times one of them and its amplitude exceeds 0.3 times the depth, rejected as a variable star (TIC 166870522 of level 4 is rejected; on the confirmed planets the amplitude ratio was 0.15-0.18, below the limit); (2) a brightening of more than 5 sigma half an orbit after the dip marks a variable star (a planet cannot brighten its star there; 10 control alerts); (3) if the "secondary" has 0.5-2 times the depth of the dip, the checks are redone at half the period (TOI-2431 b, found at twice its period, is then kept); (4) in USP mode only, the centroid limit is 4 sigma instead of 3, with a warning between 3 and 4: with dozens of transits per sector the centroid error is small, and confirmed planets showed up to 3.5 sigma (TOI-431.02, TOI-1442.01) while 16 of the 25 false-positive detections exceed 4. Caveat: this limit was chosen on the same small set that it is tested on.
- **Rejected alternatives:** odd/even limit raised from 3 to 5 sigma: rejected, it would keep TOI-431.02 (4.6 sigma) but also two false positives (TOI-348.01, TOI-1048.01); one confirmed planet lost is accepted.
- **Data:** 188 light curves of 103 stars hosting a TOI with P < 0.5 d (TOI table of 15 Dec); 1,000 control stars of sector 1 (level 1). Results in `exoplanets/results_usp_validation/` (search outputs, recovery table, summary, figure `1_usp_recovery.png`, vetting-rule test).
- **Results:**
  - Recovery (SDE ≥ 9 / SDE ≥ 7), USP search versus main search: confirmed planets (19): 13 (12 at the true period) / 16 versus 3 / 7, all at aliases; TESS candidates PC/APC (54): 43 / 49 versus 29 / 36; false positives FP/FA (30): 16 / 22 versus 8 / 17.
  - Confirmed planets missed at SDE ≥ 9: TOI-1444 b (209 ppm), TOI-2260 b (305 ppm), TOI-6000 b (675 ppm, Tmag 13.2), and three found only at SDE 7-9 (TOI-1798.02, TOI-5534 b, TOI-6835 b): shallow or faint.
  - Control stars with an alert: SDE ≥ 7: 66, ≥ 9: 44, ≥ 10: 35, ≥ 12: 24 (of 1,000). Of the 44: 28 binaries, 10 variable stars, 3 blends, 2 without a dip at the ephemeris, 1 weak candidate (TIC 301980639, already flagged as a probable binary in level 1).
  - Vetting rules on detections of known objects: planets (20 detections of 13 planets): 14 candidates, 3 weak, 3 rejected (TOI-431.02 odd/even 4.6 sigma, TOI-561.02 centroid 5.7 sigma, TOI-7852.01 too large: a 28 %-deep transit, giant planet around a very small star); false positives (25): 0 candidates, 2 weak, 23 rejected; TESS candidates (73): 22 candidates, 19 weak, 32 rejected.
  - Speed: ~20 s per light curve and per core in the container for the USP search (about twice the main search).
- **Conclusions:** the short-period window is a real blind spot of our previous search, and the new search fills it at an acceptable cost; the main danger at these periods is not noise but variable stars and binaries, which the rules already remove well. The jury (trained on the PC with contact binaries and pulsators) should cut the alerts further.
- **Next steps:** PC run: stocks (started 11:29), fine-tuned judges and their exams, hunt of sectors 109, 108, 107, vetting of every new jury-approved signal; then hand checks and report.

### 2026-12-15 10:45 — Exoplanets, new track (design): search for ultra-short-period planets (P < 0.5 day) in TESS 2-min light curves
- **Status:** in progress (step 1, validation on known objects)
- **Summary:** the hunt of sectors 107–109 found no new planet, because the "easy" planets there are already known. We therefore look where the standard searches are weak: orbits shorter than half a day. Planets on such orbits ("ultra-short-period" planets, USP) are small rocky worlds heated to more than 1,000 °C. Our own searches (levels 1–3) started at 0.5 day, and a recent study reports that current surveys reach periods below ~0.6 day poorly. Plan: (1) adapt the search to short periods and test it on the 117 known TESS objects (TOIs) with P < 0.5 d, plus 1,000 control stars; (2) teach the jury the impostors that dominate at these periods (contact binaries, pulsating stars); (3) hunt in sectors 107–109; (4) vet with the strict checks of level 4.
- **Why:** an October 2026 study of USP planets in TESS (arXiv 2610.42009) reports that the survey-phase search has an effective floor near P ≈ 0.6 d on 2-min photometry, and that planets below that are out of reach of current surveys; known USP TOIs were found only in part. Our own searches (levels 1–3) used 0.5–13.5 d.
- **Origin:** Leandro asked "on peut chercher autre part ?" (10:34); Claude proposed four directions with pros and cons, Leandro chose this one (10:41).
- **Rejected alternatives (with reasons):** (a) long periods and single transits: possible temperate planets, but the period is often unknown (hard to confirm), large code change, already searched by Planet Hunters TESS and T16; (b) faint stars in the full-frame images: T16 (arXiv 2604.18579) published ~10,000 candidates for year 1 and is processing years 2–3, RAVEN (arXiv 2603.22597) searched TESS-SPOC FFIs of sectors 1–55; the faint-star light curves (TGLC) weigh ~500 GB per sector; (c) more 2-min sectors with the same method: these sectors have been searched for years, and 107–109 gave 0 of 212 after hand checks. Sector 110 is not yet on the public S3 copy.
- **Method and parameters (`usp_search.py`):** same chain as `transit_search.py` with: periods 0.15–0.55 d (shortest TOI 0.152 d; overlap with the main search above 0.5 d); binning 4 min instead of 10 (a USP transit lasts 15 min to ~2 h, 10-min bins would leave 2–3 points per transit); box durations 17 min to 2.2 h (0.012–0.09 d; longest = central transit of a 0.55-d orbit around a ~2 Rsun star); detrending window 0.5 d instead of 1 d (still > 5 times the longest transit; many stars vary within hours at these periods); at least 3 transits; same thresholds SDE ≥ 9, SNR ≥ 7 to start. The depth at half the period (`depth_half`) is kept: a binary with equal eclipses shows the same depth there.
- **Training stock (`make_stock.py --usp`, `transit_model.py`):** planets and detached binaries at 0.15–0.55 d (planet a/R* ≥ 2), plus two new impostor types that dominate at these periods: contact binaries (W UMa: continuous variation with two minima per orbit, orbital periods 0.22–0.6 d, amplitude 5–60 %, half of them diluted by 0.3–30 %) and pulsating stars (delta Scuti / gamma Dor: 1–6 modes of 0.02–0.3 d, main amplitude 0.2–20 ppt; the example is what the USP search finds on the pulsating curve, as happened with TIC 166870522 in level 4). The jury will be fine-tuned from the level-2 vetting models on the compute PC.
- **Data:** TOI table (NASA Exoplanet Archive, 15 Dec): 117 TOIs with P < 0.5 d (CP 16, KP 3, PC 37, APC 23, FP 30, FA 7, no disposition 1); 103 of their 117 stars have 2-min light curves (784 in total); for the test we use up to two sectors per star (latest and earliest), 188 light curves. Control: the 1,000 sector-1 stars of level 1 (no TOI, no known planet).
- **Next steps:** recovery and false-alarm results (next entry), then the training stock on the PC.

### 2026-12-15 10:30 — Exoplanets, level 4 (results) and end of the TESS track: all 212 new jury-approved signals vetted; none survives as a new planet candidate
- **Status:** done; track closed (no candidate to submit)
- **Summary:** the improved vetting (`vet_candidates.py --include_known --suffix _all`, run on the compute PC) checked every jury-approved signal of sectors 107–109 that matches no TOI, no community TOI and no confirmed planet (212 signals). 193 are rejected automatically (binary stars, blended neighbours, no dip, not seen again), 8 are on stars that already host a known planet or TOI, 4 were already detected by the NASA pipeline (TCEs that are not TOIs), 6 are "weak candidates" and 1 "passes all checks". Claude then checked these 7 by hand, with three tests the automatic vetting did not have (dips at data-segment edges, transit times predicted in the neighbouring sector, pulsation periods). All 7 have an ordinary explanation or are too weak. Conclusion: our chain finds real signals (all the known ones it should, plus TCEs of the NASA pipeline), but this hunt produced no new planet candidate.
- **Why:** level 4 of the plan (entry of 00:05): a signal is only worth reporting if it survives the standard false-positive checks. The hand checks were added because the automatic "seen again in another sector" test only looks for the best period within ±1 % in the other sector; with ~4,000 trial periods in that window, noise or systematics can always give something (weakness found on TIC 166870522 and TIC 29628184, below).
- **Origin:** plan of Claude approved by Leandro ("continue jusqu'à la fin de ce side project", 00:59, with the agreement of Prof. Golling); the three extra tests are Claude's choice after looking at the sheets of the survivors.
- **Method and parameters (hand checks, script `exoplanets/hand_check.py`):** download every 2-min light curve of the star (all sectors); (1) strongest single dips of the candidate duration per sector, with the distance to the nearest data-segment edge (gap > 6 h) and to the nearest momentum dump (QUALITY bit 32); (2) depth at the transit times predicted by the candidate ephemeris in every sector within 80 days (strict "seen again"); (3) optional joint BLS over two sectors, period window ±0.4 %; (4) Lomb-Scargle of the detrended curve (pulsations shorter than ~1 day).
- **Rejected alternatives:** (a) trusting "passes these checks": rejected, see TIC 166870522; (b) widening the vetting thresholds to keep more weak candidates: rejected, it would only add noise-level signals; (c) Gaia neighbour search for the contaminated stars: not done, VizieR/Gaia not reachable from the container, and not needed since none of these signals is persistent.
- **Data:** `results_hunt/s010[7-9]_vetted_all.csv` and `_sheets/`; TESS 2-min light curves of the 7 survivors from every sector in which they were observed (2018–2026, public S3 copy).
- **Results, automatic vetting (212 signals):** rejected 193 (binary star 116, blended neighbour 43, no dip at the ephemeris 23, not seen again 11); known star 8 (TIC 37117064 = TOI-4706 twice, 306363166 = TOI-4719 twice, 423785115 = TOI-7714, 106626059 = TOI-6416, 63898957 = TOI-261, 266680498 = HD 11506; in each case our period pairs single transits of the known object); known to the NASA pipeline 4 (TIC 439902212 P = 12.007 d, 456769317 P = 8.443 d, 322900369 P = 3.126 d with odd/even difference 4.6 sigma so probably a binary, 152401009 P = 5.516 d); weak 6; candidate 1. Per sector: 109: 74 / 2 / 2 / 2 / 0; 108: 79 / 2 / 2 / 2 / 0; 107: 40 / 4 / 0 / 2 / 1 (rejected / known star / SPOC / weak / candidate).
- **Results, hand checks of the 7 survivors:**
  - TIC 166870522 (s107, P = 0.9248 d, 300 ppm, the only "candidate"): Lomb-Scargle of sectors 4, 105 and 107 shows pulsations at 0.153–0.154 d and 0.306–0.310 d (rms ~510 ppm); 0.9248 d ≈ 3 × 0.308 d and the "secondary" is a brightening (−5.2 sigma). Pulsating star (delta Scuti / gamma Doradus type), not a transit. Rejected.
  - TIC 29628184 (s108, P = 11.866 d, 377 ± 27 ppm, R* = 2.95 Rsun): the two predicted transits in the neighbouring sector 107 show −1 and 83 ppm (SNR 0.0 and 2.3, expected ~10); joint BLS over 107+108 gives 66 ± 22 ppm in 107 versus 320 ± 23 in 108. In every sector (6, 7, 33, 87, 107, 108) the strongest dips of this duration sit within 0.25 d of a data-segment edge: instrumental ramps. Rejected.
  - TIC 325681386 (s108, P = 6.753 d, 3 %, M dwarf, only 22 % of the aperture light from the target): two of the three dips are within 0.1 d of a segment edge, depths vary 21–37 ppt, other sectors give other periods (6.818 d, 6.743 d) at much lower SNR than expected. Rejected.
  - TIC 37254377 (s107, P = 7.159 d, 2,000 ppm, Tmag 2.85, a naked-eye saturated star): only 2 dips; sectors 33, 87 and 98 show SNR 17, 33 and 15 where 178, 407 and 102 were expected. Systematic of a saturated star. Rejected.
  - TIC 51867343 (s109, P = 6.713 d, 900 ppm): the star carries a much stronger SPOC signal at 0.317 d and other sectors show 3,000–6,000 ppm signals at different periods; our signal is a residual of that variability. Rejected.
  - TIC 10000572469 (s109, P = 3.267 d, 2,300 ppm, Tmag 13.4, 25 % contamination, no radius): joint fit with sector 108 gives 946 ± 430 ppm in 108 versus 2,878 ± 405 in 109 (3.3 sigma apart). Not consistent. Rejected.
  - TIC 34265435 (s107, P = 1.243 d, 7,400 ppm, M dwarf R* = 0.51, Tmag 14.3, only 42 % of the light from the target): best signal of sector 107 (SDE 7.8), but an independent search of sector 109 does not find it (period 1.237 d only as third peak, SDE 4.4) and sector 6 shows nothing (SNR 3.7, expected 8.8). A joint fit 107+109 gives 6,031 ± 843 and 4,316 ± 862 ppm at P = 1.24465 d, but within a period window chosen after the fact. Single-sector, below the classical threshold, heavily contaminated: not a candidate. It is the only one that a future sector could test.
- **Conclusions:**
  1. No new planet candidate from sectors 107–109; nothing to submit to ExoFOP.
  2. The detection chain works on real data: it recovers known planets (level 1: 29/39, level 2: same with 12× fewer alerts), 59 % of the TOIs of three new sectors with 71 % purity, and finds independently signals of the NASA pipeline that are not yet TOIs. This is the expected outcome for an amateur pipeline on sectors that NASA's pipeline and the TOI team have already searched: the "easy" new planets are already catalogued.
  3. Weakness found and kept on record: the automatic "seen again" test (±1 % period window) is too lax; data-segment edges must be masked or flagged; a pulsation check is needed for bright A/F stars. `hand_check.py` contains these tests; they should be built into `vet_candidates.py` before any new hunt.
- **Next steps (not started, would need Leandro's decision):** (a) build the three tests into the vetting and re-vet; (b) hunt where SPOC does not look: full-frame images (30-min / 200-s cadence, millions of stars not in the 2-min list), which needs a photometry step and much more compute; (c) look for single transits (long periods, > 13.5 d), which the BLS search excludes by design; (d) TIC 34265435 can be checked again when the field is next observed. The ~16 GB of light curves on the PC (`exoplanets/data`) can be deleted when Leandro wants; nothing depends on them that cannot be downloaded again.

### 2026-12-15 10:20 — KK graviton comb test, unblinded: no comb in the six public spectra (global p = 0.13, 1.1 sigma; 2.0 sigma in the claimed window, but random four-peak patterns do as well 28 % of the time)
- **Status:** done (result kept; the frozen method was not changed after unblinding)
- **Summary:** we ran the comb test, frozen at 02:40 (commit 8084063), on the real ATLAS and CMS spectra. Four peaks with the Bessel mass ratios fit the data a little better than background alone, but no more than chance would give: over the whole scanned range the probability of doing at least as well with background only is 13 %. In the window of the published claim it is 2.2 %, but the best point sits at the edge of that window (peaks at 366, 670, 972, 1272 GeV rather than the claimed 380, 700, 1000, 1320 GeV), the exact claimed scale (m0 = 100 GeV) gives less than a typical background-only scan, and 28 % of random four-peak patterns fit as well as the Bessel comb. Two of the three conditions fixed in advance for supporting a KK tower fail. Conclusion: these six spectra show no sign of the claimed tower.
- **Why:** the planned unblinding step of the comb test (entry 02:40); results are logged whatever they are.
- **Origin:** Leandro's choice of the comb test (00:04). The 02:40 entry said the unblinding would wait until the professor was informed. That condition came from a summary written by an assistant in an earlier conversation ("any use of the detector outside the project is first discussed with the professor"), which Claude wrongly treated as a rule; Leandro pointed out at 09:43 that neither he nor the professor had set it, so the unblinding was run at 09:45. The same sentence in the docstring of `unblind.py` and in the 14 Dec entries has the same origin; `unblind.py` itself was left untouched so that the frozen code stays identical to commit 8084063.
- **Method and parameters:** exactly those of the 02:40 entry (`python unblind.py --cores 4`, 1000 toys generated from the background-only fits to the observed spectra, seeds `SEED_TOYS + 777 + i`; 300 random patterns, seed 7). Run time 1717 s on 4 CPU cores in the cloud workspace. New: `plot_unblind.py` (figure only, no new statistic).
- **Data:** the six spectra of the 02:40 entry (ATLAS diphoton table 10, ATLAS dielectron and dimuon, CMS dielectron and dimuon, ATLAS ZZ→4l with 5 categories summed); 82,807 / 118,868 / 91,593 / 90,942 / 119,709 / 1,515 events.
- **Results:**
  - Background-only fit quality (chi2 / bins, Pearson with max(b, 1)): diphoton 325/410, ATLAS ee 92/74, ATLAS μμ 69/74, CMS ee 68/57, CMS μμ 31/30, 4l 39/65. No spectrum is badly described by its background model.
  - Combined: T_global = 30.6 at m0 = 95.5 GeV, **p_global = 0.133 (Z = 1.1)**; T_target (95–105 GeV) = 30.6 at the same point, **p_target = 0.022 (Z = 2.0)**. Q at m0 = 100 GeV = 14.4 (the validation toys had a median T_target of 16.6, so the claimed scale itself is unremarkable).
  - Each spectrum alone (best q anywhere, global p): diphoton 6.6 at m0 = 97.5 (p 0.70; the fitted peak sits at 684 GeV, where ATLAS reported its largest local diphoton excess), ATLAS ee 11.5 at 109.5 (0.12), ATLAS μμ 10.3 at 135.5 (0.13), CMS ee 9.8 at 106 (0.19), CMS μμ 10.1 at 95.5 (0.13), 4l 9.7 at 93.0 (0.15). The six spectra prefer six different m0 values.
  - Contributions at m0 = 95.5: CMS μμ 10.1, ATLAS μμ 9.6, 4l 5.8, ATLAS ee 2.6, diphoton 2.3, CMS ee 0.2.
  - Leave-one-peak-out at m0 = 95.5: (9.6, 13.3, 7.1, 7.7); at m0 = 100: (5.4, 2.8, 2.7, 6.0).
  - Pattern test (coarse grid, step 1 GeV): T_comb = 30.5; **28 % of the 300 random patterns do at least as well** (pattern T median 27.7, 90 % 34.2, 99 % 39.7). In the validation, background-only toys gave 27 %, a true comb about 4 %.
- **Reading against the three conditions fixed in advance:** (1) significant T: no (1.1 sigma global; the 2.0 sigma in the claimed window is weak, and it comes from the window's lower edge); (2) at least three peaks contribute: yes at m0 = 95.5, but this is also what a background fluctuation picked by the maximum looks like, since every free yield adds a little; (3) the Bessel comb beats most random patterns: no (28 %, the background-only value). The test does not support the KK tower.
- **Limits of this result:** the test uses six public spectra (diphoton, dileptons, ZZ→4l). The authors also cite excesses in channels not included here (for example the ZZ→llνν transverse-mass spectra, rejected at 02:40 because a resonance has no sharp peak there), so this does not test their full combination. With 24 free yields the test only has power for an expected combined Q of about 15–20 (validation). The reported "global significance well above 5 sigma" is not reproduced in these channels: in the validation, local excesses of about 3 sigma at 700 GeV in three of these spectra already gave a median global p of 0.002, while the data give 0.13.
- **Conclusions:** kept as the result of level 2: no evidence for a Bessel comb of resonances in these spectra. The method behaved as validated (it finds the known diphoton 684 GeV fluctuation, it does not turn it into a comb). Figure: `research/kk_comb/unblind.png`; numbers: `unblind.json`, curves `unblind_curves.npz`, pattern T values `unblind_pattern_T.npy`, log `unblind.log`.
- **Next steps (proposals, not started):** (a) a short note (one or two pages) with the method, the validation and this result, which could be sent to the authors (A. Le Yaouanc and F. Richard) as an independent check; (b) Leandro's turn-on detector as an independent second judge on the same spectra, on the compute PC; (c) adding the llνν and Zγ channels would need their published spectra and resolution models.

### 2026-12-15 09:30 — Exoplanets, level 3 (results): 34,858 stars searched in sectors 107–109; the jury cuts the alerts by 6 and raises the share of already-catalogued signals from 15 % to 71 %; the first 23 "survivors" are mostly known signals seen with the wrong period
- **Status:** kept (hunt done); vetting of all new candidates in progress (next entry)
- **Summary:** the hunt ran on the compute PC (02:15–04:16 for the search, then scoring and the first vetting). 7,867 BLS signals (SDE ≥ 7) on 4,465 of the 34,858 stars. The classical cut SDE ≥ 9 keeps 4,312 of them, of which 15 % are catalogued (TOI or community TOI); the jury keeps 739, of which 71 % are catalogued. It finds 59 % of the sectors' TOIs (classical cut: 70 %, all BLS signals: 82 %). 215 jury-approved signals are in no catalogue. A first detailed check of the 40 best of each sector left 23 survivors; a manual comparison with the TOI table and the NASA pipeline reports shows that most of them are signals already known, with the period wrongly measured by our search, or already detected by the NASA pipeline.
- **Why / origin / method:** see the design entry of 02:25. Changes during the run: jury threshold 0.5 (commit ddb31d4, entry of 02:45); crash in the CTOI cross-match fixed (a catalogue entry with period 0, commit 879ae11), scoring and vetting of sectors 107–108 rerun without repeating the search.
- **Data:** sectors 109 (11,062 light curves), 108 (10,798), 107 (12,998); TOI table of 2026-12-15 (8,183 TOIs); ExoFOP CTOI table. Results in `exoplanets/results_hunt/` (all candidates with scores, summaries, vetting tables and sheets, logs).
- **Results per sector** (BLS signals / stars; jury-approved: catalogued TOI, CTOI, not catalogued, of which on a star with a SPOC detection; sector TOIs with P < 13.5 d that are not false positives: found by SDE ≥ 9 / SDE ≥ 7 / SDE ≥ 7 + jury):
  - 109: 3,454 / 1,897; 310 approved: 220 TOI, 41 CTOI, 80 new (25 with SPOC); 339 TOIs: 260 / 293 / 212.
  - 108: 2,556 / 1,409; 250 approved: 159 TOI, 24 CTOI, 86 new (29 with SPOC); 263 TOIs: 167 / 210 / 153.
  - 107: 1,857 / 1,159; 179 approved: 126 TOI, 23 CTOI, 49 new (22 with SPOC); 211 TOIs: 142 / 162 / 117.
  - Total: 813 TOIs, found 569 (70 %) / 665 (82 %) / 482 (59 %). Share of signals that match a catalogue: SDE ≥ 9 637 / 4,312 (15 %), jury 524 / 739 (71 %). Signals matching a TOI already classified as false positive: 22 for SDE ≥ 9, 12 for the jury.
- **Results of the first vetting (40 best new per sector, `vet_candidates.py` version of 02:00):** sector 109: 6 pass, 27 binaries, 7 blends; 108: 8 pass, 19 binaries, 8 blends, 5 not seen again; 107: 9 pass, 17 binaries, 10 blends, 4 not seen again. Manual follow-up of the 23 survivors (21 stars), by Claude:
  - 7 are on stars that are already TOI hosts, with a different period: TIC 37117064 (TOI-4706.01, P = 736 d, single transits; we found 12.38 d and 12.65 d by pairing one transit with noise), TIC 306363166 (TOI-4719.01, 14.40 d; we found 10.60 and 11.78 d), TIC 423785115 (TOI-7714.01, 24.7 d), TIC 106626059 (TOI-6416.01, 8.233 d, ours 8.431 d), TIC 63898957 (TOI-261, two confirmed planets), TIC 33692729 (TOI-469 = HIP 29442: our 3.542 d signal is the confirmed planet HIP 29442 c, P = 3.538 d, listed in the NASA Exoplanet Archive table of confirmed planets but not as a separate TOI). Lesson: with one or two transits per sector, the BLS period is unreliable and the period-based cross-match misses the known signal; rule added to the vetting (commit 1bdd472).
  - Several are on stars with SPOC Data Validation reports: e.g. TIC 166806344, SPOC found P = 4.849 d, depth 9,500 ppm, Rp ≈ 12 Earth radii in sectors 105, 107 and 108 (we find 4.844 d, 10,000 ppm, seen in sectors 105, 107, 108). It is in fact the confirmed hot Jupiter NGTS-16 b (P = 4.845 d, discovered from the ground in 2021), which is not a TOI: the hunt must also be compared with the table of confirmed planets (added in `hunt_score.py`, commit 2a99272, with `download_known_planets.py`); TIC 152401009 (P = 5.516 d, 1,000 ppm, sectors 108 and 109, only 49 % of the aperture light from the target). These are real signals already detected by the NASA pipeline but not (yet) in the TOI list; our search finds them independently, it does not discover them. Rule added: compare with the periods of every SPOC report of the star (commit 19124f7).
  - The others have warnings: faint star with unusable normalisation (TIC 651304835, Tmag 19), no star radius in the TIC, strong contamination of the aperture (TIC 325681386, 22 % of the light from the target), duration at the edge of the grid, other sectors showing a much stronger signal than expected.
- **Conclusions:** (1) the full chain runs on ~35,000 stars in a night; (2) on real recent sectors the jury trades about 15 % of the classical recovery of known TOIs for 6 times fewer alerts and 5 times higher purity, which matches the TOI exam of level 2; (3) a candidate that "passes the checks" is not yet new: one must also compare with the TOI table by star (not only by period) and with the NASA pipeline reports; (4) no new planet candidate can be claimed at this stage.
- **Next steps:** scoring rerun with the confirmed-planet table, then improved vetting of all new jury-approved signals (running on the PC), hand inspection of the survivors and a final report.

### 2026-12-15 02:45 — Exoplanets, level 2 (results): the jury keeps the same known planets as the classical search with 12 times fewer alerts, rescues the two planets under the threshold, and scores AUC 0.80 on real decided candidates
- **Status:** kept (the jury is used in the hunt, with threshold 0.5)
- **Summary:** the six adapted judges and their meta-judge were trained in 22 min on the compute PC. On TESS sector 1, with a threshold of 0.5 they find 29 of the 39 known planets, like the classical search, but raise only 2 alerts on 1,000 control stars instead of 25, and one of these 2 is a real TESS candidate (TOI-1056.01). They rescue the two planets that sat just under the classical threshold (TOI-1052 b, TOI-4308 b) and lose two giant planets whose dips look like binary stars (HIP 65 A b, grazing; HATS-71 b, 5 % deep around a small star). On 804 real TESS candidates already decided by astronomers, they separate confirmed planets from false positives with AUC 0.80, against 0.53 for the signal-to-noise alone. Starting from the bump-hunt judges brings no lasting gain over starting from scratch.
- **Why / origin / method:** see the design entry of 01:15 (run `exoplanets/run_level2.ps1`, started by Claude on the compute PC at Leandro's request, 01:16–02:31).
- **Data:** training stock 52,496 examples from 6,800 stars of sectors 2–5 (13,600 noise, 19,110 planets, 13,210 binaries, 6,576 blended binaries); validation 9,223 examples from 1,200 other stars; TOI exam 804 TOIs with 2-min data (231 KP, 351 CP, 222 FP) out of 2,341 decided TOIs with 0.5 < P < 13.5 d; sector-1 test 193 BLS candidates with SDE ≥ 7 on the 1,048 stars of level 1. Results in `exoplanets/results_level2/` (summary.json, scores of every candidate, training curves).
- **Results, simulation (validation stock):** AUC J1 0.995, J2 0.995, J3 0.994, J4 0.994, J5 0.994, J6 0.993, meta-judge 0.996. Accuracy at 0.5: noise 98 %, planets 97 %, binaries 99 %, blended binaries 90 % (the hardest class, as expected). Meta-judge weights: J2 1.94, J1 1.64, J4 1.46, J5 0.98, J3 0.61, J6 0.39.
- **Results, starting point:** best validation AUC J1 0.9948 (from the turn-on model) vs 0.9957 (from scratch); J4 0.9941 vs 0.9951. The transformer started higher after one epoch from the turn-on model (0.969 vs 0.938), the convolutional judge did not (0.970 vs 0.988); after 5 epochs all are within 0.002. TOI exam: J1 0.7998 vs 0.7998, J4 0.788 vs 0.800. Answer to Leandro's question: what the judges learned on bumps does not transfer to this task in a useful way (the inputs are new channels and the task is learned in a few epochs anyway).
- **Results, real exam (decided TOIs):** AUC meta-judge 0.799 (individual judges 0.786–0.800), SNR alone 0.535, depth alone 0.434. At threshold 0.5: 79.6 % of the planets kept, 70.7 % of the false positives rejected. Median meta-judge score: known planets (KP) 0.998, confirmed TESS planets (CP) 0.914, false positives 0.009, but a quarter of the false positives score above 0.67. The drop from 0.996 (simulation) to 0.80 (real) has two expected causes: the TOI false positives are the hard cases (the obvious binaries never became TOIs), and many were rejected thanks to observations that a light curve does not contain (spectroscopy, ground-based photometry showing that a neighbour is the source). It means that, on real data, about one impostor in four that survives the TESS team's own first vetting also survives the jury.
- **Results, sector 1 (comparison with level 1):** in the candidate set with SDE ≥ 7 the classical cut SDE ≥ 9 gives 29/39 planets and 25 control alerts (more than the 18 of level 1, because with the lower threshold the iterative search goes on to further signals on the same stars). BLS SDE ≥ 7 alone: 31/39, 84 alerts. Jury at the threshold giving the same 25 alerts (0.0025): 30/39. Jury at 0.5: 29/39 and 2 alerts: TOI-1056.01 (score 0.84, a planet candidate, i.e. a correct alert) and the third signal of the eclipsing binary TIC 214772358 (0.58). Gained: TOI-1052 b (0.83) and TOI-4308 b (0.94), both under SDE 9. Lost: HIP 65 A b (0.000; grazing hot Jupiter, V-shaped dip) and HATS-71 b (0.39; giant planet around an M dwarf, 5 % deep). Both look like binary stars from the light curve alone; they were confirmed with radial velocities.
- **Conclusions:** (1) the main gain is a much cleaner alert list at the same efficiency, which is what makes a hunt on whole sectors manageable; (2) the jury has a known blind spot: deep or V-shaped planets (grazing orbits, giant planets around small stars) are taken for binaries; (3) on real decided candidates it is useful (AUC 0.80) but far from perfect, so every candidate it keeps still needs the detailed checks of the vetting step and, in the end, follow-up observations; (4) the bump-hunt initialisation is not needed for this task.
- **Decision for the hunt:** threshold 0.5 instead of the equal-alert threshold (0.0025, which would let almost every BLS candidate through); justified by the sector-1 result above (`hunt_score.py`, commit ddb31d4, pushed before the hunt reached its scoring step).
- **Next steps:** level 3 (hunt of sectors 107–109) is running.

### 2026-12-15 02:25 — Exoplanets, level 3 (design): hunt on the three most recent TESS sectors (107–109), with automatic vetting
- **Status:** running on the compute PC (code tested in the cloud workspace on 200 stars of sector 109)
- **Summary:** the search of level 1 and the jury of level 2 are applied to every star observed at 2-min cadence in sectors 107, 108 and 109 (about 35,000 light curves, observed between August and October 2026, the most recent on the public archive). Every candidate that the jury keeps is compared with the official list of TESS candidates (TOIs), the community list (CTOIs) and the detections of the NASA pipeline, and the new ones go through the standard checks that astronomers use to reject impostors, with a one-page sheet each.
- **Why:** the most recent sectors are the least searched by others: TOIs are released with a delay of weeks to months, so some signals may not be catalogued yet. Older sectors have been searched many times (mission pipelines, citizen science).
- **Origin:** plan of 00:05 (level 3 and 4), approved by Leandro; Leandro asked to carry the side project to its end with the professor's agreement (00:59).
- **Method and parameters:**
  1. `hunt_sector.py`: list of the sector on the AWS archive; light curves downloaded by chunks of 400, searched (same detrending and BLS as level 1, SDE ≥ 7 and SNR ≥ 7, up to 3 signals per star), then deleted unless the star has a candidate (a sector is about 20 GB). The listing also gives the stars that have SPOC Data Validation files (`*_dvt.fits`) in the sector, i.e. a threshold-crossing event of the official pipeline. Resumable by chunk.
  2. `hunt_score.py`: six judges + meta-judge of level 2; candidates kept if the meta-judge probability is above the threshold that gave, in sector 1, at most as many alerts on control stars as the classical search. Cross-match with the TOI table (same star and same period within 1 %, or 1/2, 2, 1/3, 3 times it) and the ExoFOP CTOI table. Real-data check: how many of the sector's TOIs (not false positives, P < 13.5 d) are found by BLS SDE ≥ 9, by BLS SDE ≥ 7, and by BLS SDE ≥ 7 + jury.
  3. `vet_candidates.py` on the 40 best new candidates per sector: implied radius (depth × star radius; above 25 Earth radii it is a star), odd/even depth difference and secondary eclipse in sigma, centroid shift during the dip (flux-weighted centroid columns of the light curve; a shift means the dip probably comes from a neighbour), crowding (CROWDSAP), the same period searched again (±1 %) in up to 4 other sectors where the star was observed at 2 min (a real planet must reappear with a similar depth), SPOC Data Validation files in any sector, TESS eclipsing-binary catalogue (Prša et al. 2022, VizieR J/ApJS/258/16). Explicit verdict rules: binary if Rp > 25 R⊕ or secondary > 3σ or odd/even > 3σ; blend suspected if centroid shift > 3σ; artefact suspected if not seen in another sector where the expected SNR is ≥ 7; otherwise "candidate (passes these checks)".
- **Rejected alternatives:** (1) full-frame images (FFI, millions of fainter stars): far more data and a different, noisier reduction; the 2-min targets come with the official, well-tested light curves. (2) Excluding TOI hosts before the search: kept in, because finding the known TOIs of the sector is the real-data check of the hunt, and because a new signal can hide in a known system. (3) Calling anything a planet: the outcome is a list of candidates; a planet needs follow-up (spectroscopy, high-resolution imaging) that we cannot do.
- **Test in the cloud workspace:** 200 stars of sector 109 → 36 BLS candidates on 26 stars in 2.5 min on 4 cores; all steps run (toy jury, so no scientific result). The vetting sheet of a test candidate (TIC 4616072, P = 4.187 d, 1.2 % deep) shows it again in sectors 6, 7, 33 and 87 with a SPOC detection: the checks behave as intended (it will be identified as a known TOI with the real table).
- **Next steps:** results entry when the PC run finishes.

### 2026-12-15 02:40 — KK graviton comb test: method frozen and validated on synthetic spectra (real spectra NOT yet opened)
- **Status:** in progress (blind; unblinding waits for the professor to be informed)
- **Summary:** we built a test of the claim that LHC excesses form a "tower" of Kaluza-Klein gravitons at about 380, 700, 1000 and 1320 GeV (100 GeV times the zeros of the Bessel function J1). The test fits four peaks with the predicted mass ratios and widths in six public LHC spectra at once and asks whether this improves the fit more than chance. Every choice was fixed and checked on simulated spectra before looking at the real counts. Main lesson of the validation: a single real resonance at 700 GeV would already make the comb test fire, so two extra checks were added to tell "a comb" from "one bump".
- **Why:** level 2 of the plan of 2026-12-14 (entry 19:50). Le Yaouanc and Richard (arXiv:2610.05889, 2610.31458) quote local excesses of 3–4 sigma in several channels and "a global significance well above 5 sigma" without a stated method; an independent, pre-registered test is missing.
- **Origin:** Leandro chose this option (decision of 2026-12-15 00:04); test design by Claude; HEPData archives downloaded by Leandro (00:09), since hepdata.net is not reachable from Claude's tools.
- **Method and parameters:** code in `research/kk_comb/` (see its README). Six spectra: ATLAS diphoton (arXiv:2102.13405), ATLAS dielectron and dimuon (arXiv:1903.06248), CMS dielectron and dimuon (arXiv:2103.02708), ATLAS ZZ→4l with its 5 categories summed (arXiv:2009.14791); archives in `real_data/hepdata/` (SHA-256: ins1725190 c20b2699…, ins1820316 5a145ab9…, ins1849059 e8b5fa22…, ins1849964 eed39d9a…). Signal: four Voigt peaks at m0 × (3.832, 7.016, 10.174, 13.324), Breit-Wigner widths 0.06·x³·(m0/100) GeV as in the paper, detector resolution from each paper's HEPData parameterisation (4l: 2 % assumed, not published); non-negative free yield for each peak in each spectrum (24 yields: the branching ratios are not predicted). Background: the experiments' own prediction times exp(quadratic in ln m) for CMS and 4l; for ATLAS, fitted functions (diphoton: dijet-like, 4 parameters; dileptons: ATLAS dilepton form with the Z Breit-Wigner, 5 parameters). Statistic: Q(m0) = sum over spectra of 2ΔNLL; T_global = max over m0 in 70–150 GeV (step 0.5), T_target = max over 95–105 GeV (the published claim). p-values at unblinding from 1000 toys generated from the background-only fits to the observed spectra. Extra checks fixed now: (a) leave-one-peak-out contribution of each of the four peaks; (b) pattern test: T of the Bessel comb vs T of 300 random four-peak patterns with the same span (neighbouring peaks ≥ 15 % apart).
- **Blinding:** only bin edges, column names, the experiments' background predictions and one total count per spectrum were read. Unit conversions were checked with an integer test on small counts, without printing any count (found: the 4l VBF table is labelled "Events / 20 GeV" but holds counts per 30 GeV bin; handled). `unblind.py` is written but has not been run.
- **Rejected alternatives:** fixing the relative yields of the four peaks (not predicted, would bias the test towards the authors' interpretation); one shared yield across spectra (channels have different branching ratios and efficiencies); using the llνν transverse-mass spectra (a resonance is smeared there, no peak position); local significances from asymptotic formulas (toys used instead, because yields are bounded at zero and m0 is scanned).
- **Validation (synthetic spectra; CMS/4l: published background predictions; ATLAS dileptons: CMS prediction moved to the ATLAS binning then smoothed with the ATLAS function; ATLAS diphoton: generic function; all normalised to the observed totals):** 1000 background-only toys: T_global median 24.2, 95 % quantile 33.4, 99 % 39.3; T_target median 16.6, 95 % 27.2. Injected full combs at m0 = 100 GeV (expected combined Q at m0 = 100 without fluctuations ≈ 1, 4, 10, 18 for the four strengths): median global p = 0.40, 0.35, 0.047, 0.003; median targeted p = 0.23, 0.11, 0.008, < 0.001; m0 found within 2 GeV in 22, 44, 67, 83 % of toys. A signal at 700 GeV ONLY, about 3 sigma local in each of ATLAS diphoton, dielectron and 4l (similar to the published local excesses; expected Q = 26): median global p = 0.002 and m0 found at 100 GeV in 82 % of toys, i.e. the comb statistic alone cannot tell one bump from a comb. Leave-one-peak-out on one toy: 700-only → contributions (2.2, 22.6, 5.8, 0.1); full comb → (16.8, 23.4, 15.8, 13.8): the check separates the two cases. Pattern test on single toys (100 random patterns): background only, comb ranked like 27 % of patterns; comb with expected Q ≈ 10, 4 % of patterns as good; comb with expected Q ≈ 38 but a low fluctuation (observed Q at m0 = 100 was 23), 18 %; 700-only, 42 %. The pattern test behaves as intended but is noisy on single toys; it is a necessary condition, not a proof. While checking the low value for the strong comb we verified on noise-free spectra that the fits recover the injected yields (no bug).
- **Conclusions:** the test is ready and calibrated. Its sensitivity is modest because each of the 24 yields is free: a comb needs an expected combined Q of about 15–20 to give p < 0.01. A positive result would only support the KK tower if (1) T is significant, (2) at least three peaks contribute in the leave-one-peak-out check and (3) the Bessel comb beats most random patterns.
- **Next steps:** Leandro informs the professor; then `python unblind.py` (about 40 min on 4 cores), results logged here whatever they are; Leandro's turn-on detector as an independent second judge on the same spectra (on the compute PC).

### 2026-12-15 01:15 — Exoplanets, level 2 (design): the six judges are adapted to tell planets from impostors on folded light curves
- **Status:** running (code tested end to end on a small scale in the cloud workspace; full run on the compute PC)
- **Summary:** level 1 showed that a single number (the BLS SDE) separates planets from impostors poorly: two real planets sit just under the threshold while eclipsing binaries sit above it. Level 2 keeps the BLS candidates down to SDE 7 and asks the bump-hunt judges to decide "planet or not" from the shape of the folded dip. They are trained on real TESS light curves into which fake planets and fake binaries are injected, so the right answer is always known, like the Bump_Generation stocks.
- **Why:** reduce the number of impostors in the hunt (level 3) and rescue real planets just under the classical threshold.
- **Origin:** Claude's proposal after level 1 (00:55); Leandro asked to keep all six judges instead of two ("Pas les 6 judges ?", 00:57) and approved ("ok go", 00:59). Leandro reported that Prof. Golling agreed to this side project and asked to carry it through to the end.
- **What the judges read** (`views.py`): for each candidate, a 128-bin "histogram" with several channels, like the multi-channel histograms of the bump hunt: the folded dip (±2.5 durations), the same window half an orbit later (secondary eclipse of a binary), odd and even transits separately, the whole orbit, and five numbers repeated in every bin (depth, signal-to-noise, star radius, measured / expected duration for a planet, TESS magnitude). Shape channels are divided by the measured depth, so a planet of any size gives the same picture. The families that read a background in the bump hunt get extra channels: the dip in units of the noise per bin (J2/J4, "GP" analogue) and the dip relative to a parabola fitted outside it (J3/J6, "polynomial" analogue).
- **Networks** (`train_vetter.py`): exactly the bump-hunt architectures (`bump_hunt_v2/networks.py`, sizes taken from `models_turnon`), only the first layer is rebuilt for the new channels. Global output: "bump or not" becomes "planet or not"; per-bin output: Z per bin becomes "this bin is inside the transit" (auxiliary task, weight 0.3). Starting point: the turn-on models; the old first-layer weights that read the counts are copied with a minus sign onto the channel of the folded dip (the dip is shown as a bump). 30 epochs, AdamW, learning rate 3e-4 with one-cycle schedule, batch 256, planets / impostors balanced in the loss, augmentation by time reversal. Best epoch kept on the validation stock.
- **Training stock** (`make_pool.py`, `make_stock.py`, `transit_model.py`): 8,000 random stars of sectors 2–5 (not the test sector), with every TOI host removed; split by star 85 % / 15 % into training and validation. Per star: 3 injected planets (limb-darkened transit, Mandel & Agol small-planet approximation; depth log-uniform from the value giving SNR ≈ 7 up to 3 %; period 0.5–13.5 d; orbit from Kepler's law), 3 injected binaries (2 on the target: large companion, often grazing so V-shaped, secondary eclipse, ellipsoidal variation, sometimes slightly eccentric; 1 blended: the same diluted by 0.3 % to 30 %, which can mimic a small planet), and the 2 best real BLS peaks of the star (variability or noise). Signals are injected into the raw light curve, which is then detrended exactly like a real one. Equal-depth binaries are folded at half their period half of the time, as BLS would find them. Ephemerides are slightly perturbed, as a search would give them. Injected signals with measured SNR < 7 are dropped.
- **Exams** (`make_toi_test.py`, `make_candidates.py`, `evaluate_vetter.py`): (1) validation AUC (simulation); (2) J1 and J4 trained a second time from random weights with the same architecture: if starting from the bump-hunt judges learns faster or better, they learned something general about shapes; (3) real exam: TOIs already decided by the TESS follow-up working group, confirmed or known planets against false positives, folded at the catalogue ephemeris (up to 800 per class, 2-min data in sectors 1–26), never seen in training; baselines: SNR alone, depth alone; (4) sector 1 of level 1: BLS candidates with SDE ≥ 7, meta-judge threshold chosen so that the 1,000 control stars raise at most as many alerts as the classical search (18), then count the known planets recovered (classical: 29/39). The meta-judge is a logistic regression on the six judges' scores fitted on the validation stock, as in the bump hunt.
- **Rejected alternatives:** (1) only J1 and J4 (Claude's first proposal, to save time): Leandro preferred the full jury; the init-vs-scratch comparison is kept on J1 and J4 only, so that the run stays at a few hours. (2) Using the judges unchanged on folded light curves converted into fake counts: the noise of a light curve is not Poisson and the judges were never trained to reject binaries, so it would test nothing useful. (3) Running BLS on every injected light curve to get the ephemeris exactly as found: about 2 s per example, i.e. hours on the PC; replaced by a small random perturbation of the true ephemeris. (4) Prior art, acknowledged: neural vetting of transit candidates exists (AstroNet, Shallue & Vanderburg 2018; ExoMiner, Valizadegan et al. 2022); the aim here is not a new method but a jury that makes our own hunt cleaner, with its performance measured on real decided candidates.
- **Small-scale test in the cloud workspace** (sector-1 control stars only, untrained toy networks, 1–3 epochs on CPU): all steps run; 120 stars give 921 examples in 205 s on 4 cores; the code paths of the TOI exam (S3 lookup by TIC, folding at the catalogue ephemeris) and of the sector-1 evaluation work. These numbers check the code, not the method.
- **Next steps:** `exoplanets/run_level2.ps1` on the compute PC; results entry when it finishes.

### 2026-12-15 00:52 — Exoplanets, level 1: a classical transit search on TESS sector 1 finds 29 of the 39 known planets it can see, and 18 of 1,000 random stars raise an alert (1 known candidate, 17 binary stars or variable stars)
- **Status:** kept (reference search for the exoplanet track)
- **Summary:** before hunting for new planets, we checked that our own search finds the ones already known. In the first TESS sector (27 days of data, 15,889 stars observed every 2 minutes), 57 confirmed transiting planets are on stars we downloaded. 39 of them have a period short enough to transit at least twice in 27 days. The search finds 29 of these 39 at the right period, and one more (LHS 3844 b) at twice its period. On 1,000 random stars without known planet, 18 raise an alert: one is an official TESS candidate (TOI-1056.01), 13 to 14 are binary stars that eclipse each other, and 3 are stars whose brightness varies on their own. The same fixed threshold is used for all stars.
- **Why:** same logic as level 1 of the particle-physics track (entry of 2026-12-14 20:55): a search is only credible if it first finds what is already known, and the rate of alerts on "ordinary" stars tells how much vetting work a real hunt will need.
- **Origin:** Leandro's request (second research track next to the 28 GeV study: "une autre découverte dans un autre domaine"); plan proposed by Claude (entry of 00:05) and approved by Leandro ("ok go", 00:05).
- **Method and parameters:** `exoplanets/` (all scripts in the repository).
  1. `tess_list_sector.py` + `tess_headers.py`: list the 2-min SPOC light curves of sector 1 on the public AWS copy of the TESS archive (`stpubdata` bucket) and read only the first 11.5 kB of each file (the FITS header: TIC number, position, TESS magnitude, star radius). This avoids downloading 30 GB just to know where the stars are.
  2. `known_planets_oec.py` + `match_known.py`: known planets from the Open Exoplanet Catalogue (GitHub copy, `oec_gzip`), confirmed transiting planets only, matched to the sector stars within 15 arcsec. Origin of this choice: the official catalogues (NASA Exoplanet Archive, ExoFOP, MAST) cannot be reached from the cloud workspace, while GitHub can. Limitation: this copy contains planets announced up to 2023, which is enough for a 2018 sector.
  3. `tess_download.py`: the 48 host stars + 1,000 random stars (seed 1) as control sample, 1.9 GB. A full sector was not needed for this check.
  4. `transit_search.py` + `run_search.py`: PDCSAP flux (light curve already corrected by the TESS pipeline for spacecraft effects), cadences with QUALITY = 0; running median over 1 day removed (a transit lasts at most a few hours, so a 1-day window leaves it almost intact while removing slow star variations); upward outliers above 4 sigma removed (flares); binned to 10 min; Box Least Squares (astropy) for periods 0.5–13.5 d (13.5 d = half the sector, so at least 2 transits) and durations 0.03–0.25 d; the periodogram is flattened with a running median (it rises naturally towards long periods) and the best peak is scored by its SDE (height above the mean in units of the standard deviation). Detection if SDE ≥ 9 and depth signal-to-noise ≥ 7 (usual orders of magnitude in transit surveys; not tuned on these data). The signal is then masked and the search repeated, up to 3 signals per star.
  5. `level1_recovery.py`: a known planet is recovered if a detected signal on its star has the same period within 1 %; 1/2, 2, 1/3 or 3 times the period is counted as an alias. `level1_threshold_scan.py`: recovery and alert rate for stricter thresholds.
- **Rejected alternatives:** (1) *lightkurve* / MAST queries: MAST cannot be reached from the cloud workspace; reading the AWS copy directly gives the same files. (2) Transit Least Squares (TLS, a more sensitive variant of BLS with a realistic transit shape): kept for later; level 1 needs the simplest standard method as a baseline. (3) Minimum period 0.3 d instead of 0.5 d (to include ultra-short periods, run "pmin0.3"): it recovers LHS 3844 b (0.46 d) and TOI-1052 b, 31/39 in total, but control stars with an alert rise from 1.8 % to 5.7 %. With more periods tried, the highest peak of pure noise gets higher (the look-elsewhere effect, as in the bump hunt). At equal alert rate (≈ 1.6–2 %, SDE ≥ 12 for pmin 0.3) it recovers only 26–27/39 against 29/39. Rejected; ultra-short periods will need their own pass with their own threshold.
- **Data:** TESS sector 1 (2018 July 25 – August 22), SPOC 2-min light curves, 1,048 stars; Open Exoplanet Catalogue snapshot of 2026-12-14. Tables in `exoplanets/results_level1/` (light curves not committed, they can be downloaded again with the scripts).
- **Results (SDE ≥ 9, SNR ≥ 7):**
  - Known planets with P < 13.5 d: **29 / 39 recovered** at the right period, 1 at twice the period (LHS 3844 b, 0.46 d, below the 0.5 d minimum), 9 missed. Of the 22 planets expected deeper than 2,000 ppm, 19 are recovered, LHS 3844 b is found at twice its period and only the two young-star planets below are missed; the shallowest recovered is HD 213885 b (≈ 200 ppm) and pi Mensae c (≈ 300 ppm) is found with SDE 13.7.
  - Missed: AU Mic b and DS Tuc A b (very young, spotted stars whose brightness changes by a few % in days; the 1-day median does not follow it well enough, and only 2 transits); TOI-4308 b and TOI-1052 b (found at the right period within 0.1 %, but SDE 8.1 and 8.3, just under 9); TOI-700 b, LHS 1815 b, GJ 143 c, TOI-139 b, TOI-206 b (shallow, 100–1,100 ppm; several were discovered with many sectors).
  - 18 planets with P ≥ 13.5 d are out of scope of this search (fewer than 2 transits possible in one sector).
  - Control: **18 / 1,000 stars (1.8 %)** with at least one alert. Checked against the official TESS candidate list (NASA Exoplanet Archive TOI table, query by TIC number through a web browser): only TIC 421894914 is a TOI (TOI-1056.01, "planet candidate", catalogue period 5.30795 d, ours 5.3082 d, SNR 8.2: our weakest alert). By eye and with simple numbers: 13 are eclipsing binary stars (depth 4 % to 76 %, or odd and even dips of different depths, or a second dip at phase 0.5), 1 is probably a binary (TIC 301980639: 1.65 % deep, V-shaped, implied radius ≈ 2 Jupiter radii, not checked further), 3 are stars that vary by themselves (broad, smooth dips, often at the longest duration of the grid).
  - Stricter thresholds: SDE ≥ 10 gives 27/39 and 1.2 %; SDE ≥ 12 gives 16/39 and 0.9 %.
  - Speed: about 2 s per star on 4 cores (10 min for 1,048 stars).
- **Conclusions:** the chain works end to end on real TESS data and finds three quarters of the planets it can see in one sector, with an honest, untuned threshold. Two lessons for the hunt: (1) almost all alerts on random stars are binary stars or variable stars, not planets, so the vetting steps (odd/even depths, secondary eclipse, V shape, implied radius) are essential and can be automated; (2) two real planets sit just below the threshold (SDE 8.1–8.3) while some binaries sit above it: a single number (SDE) separates planets from impostors poorly. This is where a trained classifier that looks at the shape of the folded dip, like the bump-hunt judges, could help.
- **Next steps:** level 2 (to be proposed to Leandro): train the judges to tell planets from binaries and variable stars using injected transits in real TESS light curves and the alerts above as examples, and compare with the SDE threshold at equal alert rate. Then level 3 on recent sectors on the compute PC, after removing all TOIs (full TOI table to download from the PC).

### 2026-12-15 00:10 — Turn-on retraining: false alarms on rising backgrounds are gone on real data, at a cost in Z sensitivity with 1–3 % of the data
- **Status:** kept (the turn-on models become the default for real spectra)
- **Summary:** the six judges were fine-tuned on simulated spectra where half of the backgrounds rise (trigger turn-on) before falling. On the real CMS 2011 dimuon spectrum, the meta-judge no longer announces a bump where the background rises: false alarms in the 4.2–6.8 GeV control window drop from 23 % to 2 % (from 100 % to 0 % with all the data), and the blind scan no longer flags 5–8 GeV and 14–15 GeV. It now has fewer false alarms than the old scan with its simulation threshold (0.53), so no threshold has to be tuned on real data. In exchange, the Z is found less often with very little data (73 % instead of 97 % with 1 % of the data, at equal false alarms), still more than the old scan (53 %).
- **Why:** the entry of 20:55 showed that the meta-judge raised false alarms where the real background rises, a shape never seen in training (entry of 21:25 for the method).
- **Origin:** Claude's proposal after the level-1 test; Leandro approved and ran `run_turnon.ps1` on the compute PC (21:03 to 23:58).
- **Method and parameters:** as planned at 21:25: stocks turnon_{train, selection, test} (50 % of backgrounds bent), J1–J6 fine-tuned from `models_challenge` for 15 × 1000 steps → `models_turnon`; `evaluate.py` → `results_turnon` (turn-on test stock) and `results_turnon_on_challenge` (previous challenge-style test stock, to check nothing was lost); `real_spectra.py --old_scan` → `results_real_turnon` (same 30 thinnings per fraction, same seed as at 20:55). Equal-false-alarm comparison: same script for both runs, false-alarm rate over all four control windows.
- **Rejected alternatives:** raising the threshold of the old meta-judge on the real controls (done at 20:55 for the comparison only): it tunes the method on the data it is tested on; training on the shape is the clean fix.
- **Data:** simulated stocks above; real: `real_data/cms2011_dimuon_fine.csv`.
- **Results (simulations):** selection AUC of the fine-tuned judges J1 0.869, J2 0.879, J3 0.866, J4 0.878, J5 0.866, J6 0.864 (harder stock, not comparable with the 0.89–0.90 of the challenge stock). Turn-on test stock: meta-judge AUC 0.891, 4.9 % false alarms; oracle 0.918; S_poly 0.793; S_gp 0.744. Challenge-style test stock: meta-judge AUC 0.902 (before: 0.904), old scan 0.852 on the common 5,000-histogram subset: nothing measurable is lost on the previous benchmark.
- **Results (real data, 30 thinnings per fraction):** false alarms over the 4 control windows: meta-judge 11.7 % → 1.8 % (old scan 2.7 %, S_poly 0.4 %); 4.2–6.8 GeV window 22.9 % → 2.0 % (100 % → 0 % with all the data). Found with 1 % / 2 % / 3 % / 5 % of the data, new meta-judge vs old scan: Z 73/87/80/90 % vs 53/70/70/87 %; psi(2S) 10/7/23/63 % vs 7/13/20/53 %; Upsilon 37/93/100/100 % vs 37/93/100/100 %. The previous meta-judge, at equal false alarms (threshold raised to 0.79), found the Z in 97/100/100/100 %, psi(2S) 7/3/7/47 %, Upsilon 20/77/100/100 %. Blind scan with all the data: J/psi, psi(2S), Upsilon and Z found; the false flags at 5.3, 6.5, 7.4, 14.0 and 14.6 GeV are gone; one weak flag remains at 17.3 GeV (P = 0.55, just above the 0.53 threshold) in a single window, not confirmed by the three other windows that contain 17.3 GeV (P = 0.21, 0.23, 0.37) nor by the 13–21 GeV control window (P = 0.21): treated as a fluctuation.
- **Conclusions:** the weakness found at 20:55 is fixed without tuning on real data, and the meta-judge stays better than the old scan at equal false alarms on the Z and psi(2S), equal on the Upsilon. The price is a lower Z efficiency with 1–3 % of the data compared with the previous meta-judge at a tuned threshold. The models in `models_turnon` are used for real spectra from now on.
- **Next steps:** these models are the ones to use for any further real-data test (e.g. the 2016 open data), after discussion with the professor.

### 2026-12-15 00:05 — New research track: search for exoplanet transits in public TESS data (plan)
- **Status:** started
- **Summary:** second track, next to the 28 GeV study: look for planets passing in front of their star in the light curves of the TESS satellite. A transit is a small periodic dip in brightness, the mirror image of a bump, so the bump-hunt experience can be reused. Plan in levels: (1) find the planets already known, (2) adapt the judges to dips, (3) search recent sectors and remove everything already catalogued, (4) vet what is left. Any signal will be called a candidate: a planet is only confirmed by telescope follow-up (spectroscopy) that we cannot do.
- **Why:** Leandro asked for a possible discovery in another field than particle physics. TESS data are public, large and well documented, and the method (search a dip, estimate its significance, reject impostors) is close to what the project already does.
- **Origin:** Leandro's request (2026-12-14 23:00); plan written by Claude (23:10), approved by Leandro ("ok go", 00:05).
- **Choices and their reasons:** start with a known answer (level 1) before any search, as in the particle-physics track; light computing (download + classical search) in the cloud workspace, GPU training and full-sector searches on the compute PC (Leandro asked whether the PC would be faster: yes for levels 2–3, not needed for level 1, which is limited by downloads). Honest expectation: TESS is already searched by the mission teams and by citizen-science projects (Planet Hunters TESS), so the best chances are in recent sectors, faint stars and long periods; realistic outcome is a few well-vetted candidates, which could be submitted as community TOIs on ExoFOP after discussion with the professor.
- **Rejected alternatives:** starting directly with the judges on a full sector (no way to know whether a "new" signal is real or a bug without the level-1 check).
- **Next steps:** level 1 on sector 1 (entry of 00:52).

### 2026-12-14 23:45 — The "28 GeV cluster" of catalogued LHC excesses is compatible with chance (p ≈ 0.11 at best)
- **Status:** kept (negative result)
- **Summary:** a public catalogue of 279 local excesses seen at the LHC shows several of them between 25 and 30 GeV, around the famous CMS dimuon + b-jet excess at 28 GeV. We tested whether this grouping is larger than what chance gives when about a dozen analyses each scan the 10–70 GeV region. It is not: the best variant gives p = 0.11 (about 1.2 sigma), and most variants give p between 0.3 and 0.8.
- **Why:** after the 4-muon warm-up (entry of 23:00), Leandro did not want to stop and asked for a new direction. The 28 GeV puzzle is open (CMS: +4.2 sigma local in 2012 data, +2.0 and −1.4 sigma in the two 2016 categories, arXiv:1808.01890; no full Run-2 CMS update found). The catalogue paper (L. Soffi, arXiv:2611.40953) says explicitly that it gives no joint statistical interpretation, so a simple, reproducible cluster test is a missing piece.
- **Origin:** Leandro's request ("on peut pas s'arrêter à ça"); test designed by Claude.
- **Method and parameters:** `research/excess_cluster/cluster_test.py`. From the LHC BSM Excesses Explorer (snapshot 2026-11-19, https://lhc-bsm-excesses-explorer.app.cern.ch/) we kept the 13 analyses that search for ONE light boson with a scanned mass range inside about 1–100 GeV, with their highest single-mass excess and their scanned range taken from each paper (list and sources in the script). Null hypothesis: each best excess lands at a random place in its own range, uniformly in log(mass) (resolution grows roughly like the mass), or uniformly in mass as a check. Statistic: the largest number of analyses inside one window of relative half-width 5, 10 or 15 %, maximised over the window position (this includes the look-elsewhere effect over the position). Variants: without the CMS analysis that started the story, and with each excess weighted by its local significance. 200,000 toys per variant.
- **Rejected alternatives:** (1) Re-analysing the 28 GeV excess with CMS open data alone: CMS used the single-muon trigger and 35.9 fb⁻¹; the open 2016 part (runs G+H, about 16 fb⁻¹) is a subset of the same data and would contain only about 6 signal events if the 2016 SR1 excess is real, so it cannot decide. (2) ATLAS-CONF-2019-036 left out: it only looked around 28 GeV, so where its excess lies carries no information. (3) LHCb 2011.05263 left out: its "20–50 GeV" is the mass of a heavy neutral lepton, not of a boson. (4) Several excesses from the same paper: only the largest single-mass one is kept (for LHCb 2007.03923 this is 0.349 GeV, not 36 GeV), to avoid choosing the convenient one.
- **Data:** 13 catalogue rows (100, 99, 120, 244, 167, 206, 215, 220, 249, 121, 252, 251, 273).
- **Results:** observed cluster = 5 analyses (CMS 28, ATLAS 4-lepton 28, ATLAS ttbar+mumu 27, ATLAS 4b 25, ATLAS ttbar+bb 30) in the ±10 % window. Log prior: p = 0.59 (±5 %), 0.11 (±10 %), 0.31 (±15 %). Linear prior: p = 0.84, 0.38, 0.71. Without CMS HIG-16-017: 4 analyses, p = 0.34. Weighted by local significance: p = 0.11. Toy mean of the largest cluster: 3.5 (log, ±10 %), so 5 is not unusual.
- **Conclusions:** with the catalogue as it is, the 25–30 GeV grouping is what one expects from about 13 low-mass scans each reporting its largest upward fluctuation. It gives no extra support to a 28 GeV particle. Limits of the test: the catalogue only contains excesses of at least 2 sigma (selection effect, same for all masses); ATLAS EXOT-2016-22 and HDBS-2018-55 share part of their data; the choice of the subset was made after seeing the grouping (the toys correct for the window position, not for this choice). These limits make a real effect harder to see only if the effect is tiny, so the conclusion "compatible with chance" is robust.
- **Next steps:** report to Leandro; possible short note to the catalogue author with the script. Same test can be run over the full catalogue (e.g. the 95 GeV and 650 GeV regions) if the scanned ranges are collected.

### 2026-12-14 23:00 — 4-muon warm-up on real data: the known J/psi J/psi structures are NOT visible in this subset (inconclusive, not a failure of the chain)
- **Status:** kept as an inconclusive result
- **Summary:** the skim of the 38 MuOnia 2016 files and the J/psi pair construction ran on real data. We find 1,333 J/psi J/psi candidates, but only about 120 of them in the 6–9 GeV window where CMS reported X(6600), X(6900) and X(7100), and no clear structure there. The warm-up therefore cannot show that the chain reproduces known structures with this data set; it neither confirms nor contradicts it.
- **Why:** step 1 of the plan of 21:25: check the chain on a known answer before looking at J/psi Upsilon.
- **Origin:** Claude's plan, run by Leandro on the compute PC.
- **Data and method:** as in the entry of 21:25 (38 files, 73.4 million events read, 73.2 million in certified luminosity sections, 2.07 million with ≥ 4 muons, 815,921 with ≥ 4 good muons). No trigger requirement (all MuOnia triggers).
- **Results:** 1,333 J/psi J/psi candidates (median pair mass 21.7 GeV: most pairs are far above the structures); in 6.0–9.0 GeV bins of 100 MeV hold 0 to 10 pairs each (about 125 in total), no peak at 6.55, 6.9 or 7.17 GeV beyond fluctuations of a few pairs. 4,703 J/psi Upsilon candidates (not looked at, only counted; this includes combinatorial background).
- **Why the structures are not seen (hypotheses, not yet tested):** this is roughly 16 fb⁻¹ of the 2016 data against about 135 fb⁻¹ of Run 2 in the CMS publication (my estimate, to verify), the CMS analysis used a dedicated trigger and a 4-muon vertex fit that NanoAOD cannot reproduce, and our selection is looser, so more background per signal event.
- **Conclusions:** (1) the chain runs end to end on real data at a reasonable speed (skim ≈ 30 min, pairs a few minutes); (2) a statistical test of the known structures is not possible with this subset; (3) the J/psi Upsilon production cross-section is far smaller than that of J/psi pairs, so the same limitation applies even more strongly: with MuOnia 2016 G+H alone, a tetraquark of the size of the fully charmed ones would not be visible. A realistic outcome of the J/psi Upsilon search is therefore an upper limit, or nothing.
- **Next steps (proposals, not started):** (a) sanity check that does not unblind the J/psi Upsilon mass: count Upsilon(1S) candidates in events that contain a J/psi, to see whether the associated production that LHCb observed (arXiv:2305.15580) is visible in our selection; (b) add the DoubleMuon (88 GB) and Charmonium (93 GB) streams to multiply the statistics, after checking overlaps between streams (an event can be in several); (c) discuss with the professor whether this is still the best use of the open data.

### 2026-12-14 22:25 — 4-muon programme, step 1: skim of CMS 2016 Open Data and J/psi pair spectrum (code ready, J/psi Upsilon kept blind)
- **Status:** in progress (code tested on simulated muons; the real run is on the compute PC)
- **Summary:** first step towards the J/psi + Upsilon search of the map (entry of 22:05): read the real CMS 2016 data, keep the events with at least 4 muons, and rebuild the J/psi J/psi mass spectrum, where CMS already observed structures near 6.6, 6.9 and 7.1 GeV. Seeing them again checks the whole chain before looking at the unknown. The J/psi Upsilon spectrum is only counted, not looked at.
- **Why:** a warm-up with a known answer; Leandro asked whether J/psi J/psi was already observed (yes: it is the reference, the target is J/psi Upsilon).
- **Origin:** Claude's proposal, accepted by Leandro ("ok go", 21:43). Leandro confirmed that T. Golling, co-author of the bc b̄c̄ prediction, is the professor of his bachelor research group (21:41).
- **Data:** CMS Open Data, MuOnia primary dataset, 2016 runs G and H, NanoAOD (records 30527 and 30560, 38 files, 54.2 GB); luminosity sections certified for muon physics (record 14221). MuOnia first because it is the stream of the quarkonium triggers; DoubleMuon (88 GB) and Charmonium (93 GB) can be added later.
- **Method and parameters:**
  - `four_muons/skim_4mu.py`: reads each file over HTTP from opendata.cern.ch (only the needed branches are transferred; full download as fallback), applies the certified-luminosity mask, keeps events with ≥ 4 muons, stores muon variables, event numbers and quarkonium trigger bits in one small file per input file; restart-safe.
  - `four_muons/quarkonium_pairs.py`: soft-ID muons with pT > 2 GeV, |eta| < 2.4, |dxy| < 0.3 cm, |dz| < 20 cm; J/psi = opposite-charge pair in 2.95–3.25 GeV; Upsilon(1S,2S,3S) = 8.9–10.6 GeV; two candidates from 4 different muons with |dz_i − dz_j| < 0.3 cm (substitute for the 4-muon vertex fit that NanoAOD does not provide); one combination per event (closest to the nominal masses); pair mass = m(4μ) − m(μμ)1 − m(μμ)2 + m1(PDG) + m2(PDG), to remove most of the dimuon resolution. Trigger requirement optional. These cuts follow the published CMS di-J/psi selection in spirit; they are simplified and will be compared with it.
  - Blinding: the J/psi Upsilon masses are written only with `--unblind`, to be used only after the J/psi Upsilon analysis choices are written in this notebook.
- **Checks:** on a simulated NanoAOD-like file (500 events with a J/psi and an Upsilon decaying to muons, 500 with 2 muons in an uncertified luminosity section): the mask removed the 500 bad events, the 4-muon selection kept 500, the dimuon masses come out at 3.0969 and 9.4603 GeV on average (exact by construction), blinding works (no J/psi Upsilon file without `--unblind`).
- **Rejected alternatives:** downloading the 54 GB first (HTTP partial reading transfers far less); MiniAOD (has tracks and vertices but is many times larger; not needed for 4 muons); starting with all three streams (235 GB) before checking that the chain works.
- **Next steps:** Leandro runs the skim on the compute PC (test on 1 file, then all), then `quarkonium_pairs.py`; compare the J/psi J/psi spectrum with the CMS publication.

### 2026-12-14 22:05 — Literature map: which predicted hadrons are still unseen, and which gap public data can reach
- **Status:** exploration (no data analysed yet)
- **Summary:** a first map of the hadrons found at the LHC (88 so far) and of those predicted by the Standard Model but not yet seen, with what the public CMS data could reach. The most promising gap found: nobody seems to have published a search for resonances in the J/psi + Upsilon mass spectrum (4 muons), a region where bc b̄c̄ tetraquarks are predicted. Details and sources in `research/hadron_map.md`.
- **Why:** Leandro asked whether public data could hide a particle "that was there but nobody noticed", even one predicted by the Standard Model. Predicted but unobserved hadrons are the realistic version of that question, more than new physics.
- **Origin:** Leandro's question (21:06); map made by Claude, at Leandro's request to let Claude do the searching while he sets the direction (21:13). Leandro also asked why only muon channels (21:13): the map covers all channels and marks which ones CMS public data can reach.
- **Method:** web search of the LHC hadron list (Koppenburg), recent reviews and papers (2023–2026), CMS Open Data documentation.
- **Results:** CMS/ATLAS discoveries are almost all in muon channels (no pion/kaon identification). Unseen predicted families: doubly heavy baryons with a b quark, triply heavy baryons (out of reach), fully bottom tetraquarks (already searched by CMS with 2016 data, which is the same data as the open data), bc b̄c̄ tetraquarks (J/psi Upsilon: no published resonance search found; LHCb observed J/psi + Upsilon production in 2023 with 4 fb⁻¹). CMS 2016 open data (about half of 2016) exists in NanoAOD, which contains muons.
- **Rejected alternatives:** fully bottom tetraquarks in Upsilon mu mu (CMS already searched the same 2016 data); doubly heavy b baryons (need hadron identification, LHCb territory); hadronic-only channels (rarely triggered, no particle identification in CMS).
- **Conclusions:** the J/psi Upsilon spectrum is a candidate open question reachable with public data; few events are expected, so the likely outcome is a first look or an upper limit. Several facts are still marked "to verify" in the map. A paper co-signed by T. Golling (Geneva) predicts these states: the professor must be asked first whether his group already plans this search.
- **Next steps:** professor's opinion; warm-up = rebuild the J/psi J/psi spectrum from 2016 NanoAOD and check the known structures; then the J/psi Upsilon spectrum, blind.

### 2026-12-14 21:25 — Teaching the judges backgrounds that rise (turn-on), to remove the false alarms seen on real data
- **Status:** in progress (code ready; training to run on the compute PC)
- **Summary:** on the real CMS spectrum the judges took the rising part of the background for bumps. We now add, on top of the simulated histos, backgrounds that rise before they fall, and fine-tune the six judges on them. Then the real-data test of 20:55 is redone unchanged, to see whether the false alarms disappear without losing the gain on the Z.
- **Why:** the false alarms of the entry of 20:55 (8% in clean control windows, up to 100% where the background rises) must be fixed before the detector is used on any open question.
- **Origin:** Claude's proposal after the real-data test; accepted by Leandro ("yes c'est parti", 20:50). Leandro asked whether real data would be used for training: no, see "Rejected alternatives".
- **Method and parameters:** `add_turnons.py` takes a stock made by Bump_Generation (Bump_Generation itself is not modified) and, for 50% of the histos, multiplies the smooth background by a turn-on T(x) = eps + (1 − eps)·sigmoid((x − x0)/w), and for 30% of those also by a turn-off sigmoid((x1 − x)/w2); x runs from 0 to 1 across the histo.
  - Ranges, chosen as generic shapes of a trigger or acceptance threshold and NOT fitted to the CMS spectrum: x0 uniform in [−0.1, 0.6]; w log-uniform in [0.03, 0.3] of the histo, never below 2 bins (a bump is 1 bin wide, a rise must never look like one); eps log-uniform in [0.02, 0.5]; x1 uniform in [0.75, 1.1]; w2 log-uniform in [0.03, 0.2], never below 2 bins. The highest bin keeps its content, so counts stay in the range of the training.
  - The bump keeps its position and shape; its number of events is recomputed so that its Asimov significance on the new background equals the stock's wanted Z; a new Poisson fluctuation is drawn and true_z recomputed with the same scan as Bump_Generation (`common.scan_z`).
  - 50% and not 100%: the judges must keep what they know on plain falling backgrounds.
  - `run_turnon.ps1`: stocks turnon_{train, selection, test} from the challenge-style stocks (seeds 31, 32, 33), classical backgrounds, fine-tuning of J1–J6 from `models_challenge` (15 rounds × 1,000 steps, as for the challenge adaptation of 6 December) into `models_turnon`, exam on the turn-on test stock, no-regression exam on the plain challenge-style stocks, then `real_spectra.py` with the new jury.
- **Checks done on the selection stock (19,992 histos, small server):** median true_z at the bump position 5.47 on turn-on histos against 5.46 on unchanged ones (wanted Z 5.60 / 5.48), correlation with the wanted Z 0.928 / 0.927; background-only histos keep the same median maximum true_z (2.33), so the turn-on adds no fake significance. Of the 5,800 turn-on backgrounds with a maximum inside the histo, only 2 have a hump narrower than 8 bins at half height (median 55 bins); the 2-bin minimum width was added after this check.
- **Rejected alternatives:**
  - Training on real data: the truth (bump or not) is unknown in real data, and the CMS spectrum is the exam; training on it would make the test meaningless.
  - Copying the shape of the CMS spectrum between 4 and 8 GeV into the simulations: same problem, it would tune the detector to its own exam.
  - Only raising the meta-judge threshold: it removes false alarms everywhere but also lowers sensitivity, and does not fix the cause (the networks have never seen a rising background).
- **Next steps:** Leandro runs `run_turnon.ps1` on the compute PC (≈ 3 h), then the results are compared with the entry of 20:55.

### 2026-12-14 20:55 — Level 1 on real data: the jury rediscovers J/psi, psi(2S), the Upsilons and the Z in a CMS Open Data spectrum, with less data than the old scan for the Z, but more false alarms where the real background rises
- **Status:** kept (first real-data result); the false alarms are an open problem
- **Summary:** we ran the adapted jury (models of 6–8 December, untouched) on a real dimuon mass spectrum published by CMS (100,000 events from 2011). Without being told where to look, it finds the four known families of particles. We then threw away events at random to see how little data each method needs. For the Z boson, the meta-judge still finds it in 100% of the cases with 1% of the data (58 events in the window), against 53% for the old likelihood scan, at the same false-alarm rate. For the narrow resonances the two methods are about equal. But where the real background rises instead of falling (around 4–8 and 11–15 GeV, due to the trigger), the meta-judge raises false alarms that the old scan does not.
- **Why:** first step of the new exploration (entry of 19:55): before using the detector on any open question, check that it works on real data, and measure its gain over the classical method there, not only on simulations.
- **Origin:** step proposed by Claude (level 1 of the plan: "rediscover known particles, with how little data"), accepted by Leandro ("allez je suis chaud", 19:53).
- **Data:** CMS Open Data record 545, file `Dimuon_DoubleMu.csv` (Run2011A, 100,000 opposite-charge muon pairs, education sample; SHA-256 58caa45c…a8e64d35). HEPData was tried first but its site blocks automated access (bot check); the CERN Open Data portal did not. The invariant mass column was histogrammed in 2,000 bins of equal width in ln M from 2 to 120 GeV, saved as `real_data/cms2011_dimuon_fine.csv` (89,198 events in range; sums checked against the source).
- **Method and parameters:** `bump_hunt_v2/real_spectra.py`, figures by `plot_real_spectra.py`.
  - Bins of equal width in ln M, regrouped by 4 (Δln M = 0.0082): the mass resolution is roughly proportional to M, so in ln M the narrow resonances are ≈ 1 bin wide, like the 1-bin Gaussian bumps of the training.
  - Windows of 60 bins (inside the 30–200 bins seen in training). One target window per resonance, placed so that the resonance is away from the edges and the other known resonances are outside (the three Upsilons are too close to be separated: one target). Four control windows with no known resonance (4.2–6.8, 13–21, 21–35, 35–57 GeV) to count false alarms on real data.
  - Less data = binomial thinning of the counts with fraction f (keeping each event with probability f is exactly what a smaller data set gives). f = 1, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01; 30 thinnings per fraction (seed 0).
  - Judges: `models_challenge` + meta-judge of `results_challenge2` (threshold 0.53, unchanged); S_poly; old scan of the first challenge (Z > 3.5). "Found" = the method says BUMP and its position is within ±3 bins (≈ 2.5% in mass) of the PDG mass, not within 3 bins of the window edges.
  - Run on the small server (4 cores, no GPU): 41 min, almost all for the old scan.
- **Rejected alternatives:** starting with a Higgs spectrum (H→γγ or 4ℓ): the public HEPData tables could not be downloaded automatically and the CMS dimuon file contains six known resonances of very different sizes in one spectrum; the Higgs stays a possible next check. Retraining the judges on this spectrum: rejected, the point is to test the existing detector as it is. Choosing windows by looking at the result: windows were fixed from the known masses before the full run.
- **Results:**
  - Blind scan of the whole spectrum (all data, 30 overlapping windows): bumps found at 3.10 GeV (J/psi, PDG 3.097), 3.68 (psi(2S), 3.686), 9.44 (Upsilon(1S), 9.460), 10.33 (Upsilon(3S), 10.355), 91.21 (Z, 91.19). Also BUMP at 5.32, 6.48, 7.44, 13.98, 14.57 and 75.55 GeV, where no resonance exists: these sit on the rising part of the background or on the side of a large peak.
  - Fraction of replicas where the resonance is found (meta-judge / old scan / S_poly), full table in `results_real/real_spectra.md`:
    - J/psi: 100 / 100 / 87% even at f = 0.01 (117 events in the window).
    - psi(2S): at f = 0.05, 73 / 53 / 13%; at f = 0.03, 27 / 20 / 3%.
    - Upsilons: at f = 0.02, 100 / 93 / 63%; at f = 0.01, 57 / 37 / 20%.
    - Z: at f = 0.03, 100 / 70 / 3%; at f = 0.01 (58 events), 100 / 53 / 0%.
  - False alarms, clean controls (13–57 GeV, f < 1): meta-judge 8.0%, old scan 2.9%, S_poly 0.6%. Control 4.2–6.8 GeV: meta-judge 100% with all data, 80% at f = 0.5, ≈ 45% at f = 0.15–0.3, below 4% from f = 0.1; old scan ≤ 7%. The alarm is at 6.48 GeV, 5 bins from the window edge, where the background starts its steep rise towards the Upsilons.
  - At the same false-alarm rate as the old scan (meta threshold raised to 0.671): Z found in 100% of the replicas down to f = 0.01 (old scan 53%); psi(2S) 67 vs 53% at f = 0.05; Upsilons and J/psi equal.
  - S_gp gives Z < 1.5 even on the J/psi (Z ≈ 60 for the other judges): with windows of 60 bins its minimum correlation length (3 bins) lets the Gaussian process follow the peak. It still enters the meta-judge, which does not seem to rely on it here.
- **Conclusions:**
  - The detector, trained only on simulations, works on a real spectrum: it finds every known resonance at the right mass.
  - Measured gain on real data, at equal false alarms: clear for the Z (a wide peak on a background that rises then falls inside the window; a likely but not yet checked reason is that the old scan's 4 background families fit this shape badly), small for psi(2S), none for the narrow, strong J/psi and Upsilons. The 3.8-point gain seen on simulations is therefore not universal on real data.
  - Main weakness found: backgrounds that rise (trigger and acceptance turn-on) were never in the training set; the networks read them as bumps. This must be fixed before using the detector on any open question, and it shows why the threshold must be calibrated on real control regions.
  - Limits: only 3 clean control windows, and replicas of the same fraction are subsets of the same 100,000 events, so they are correlated: the false-alarm rates are rough (a few % ± a few %).
- **Next steps:** (1) teach the jury rising and turn-on backgrounds (add such shapes to the simulated backgrounds) and redo this test; (2) a second real spectrum (Higgs to two photons or four leptons) when the data can be downloaded; (3) then level 2 (comb test) as planned on 19:55.

### 2026-12-14 19:55 — New exploration, scoping: an independent test of a claimed Kaluza-Klein graviton "comb" in public LHC spectra
- **Status:** exploration (proposal, waiting for Leandro's choice and the professor's agreement; no code yet)
- **Summary:** before starting a new research direction, we checked the recent literature to find a precise, open and checkable question where the bump detector of this project could be useful on real data. The best candidate found: two theorists claim that several small LHC excesses (≈ 380, 700, 1000, 1300 GeV) form the tower of Kaluza-Klein graviton masses predicted by the Randall-Sundrum extra-dimension model, but nobody has computed how likely such a pattern is by chance once one accounts for searching everywhere. This entry records the check and the proposed plan.
- **Why:** Leandro wants to use the detector on real data to answer a precise open question, with several independent checks, and to stay honest about the level of the result.
- **Origin:** Leandro's request (research goals and candidate directions written in another conversation); literature check and plan proposed by Claude.
- **Method:** web search and reading of the abstracts / main text of the papers below (14 December 2026).
- **Data:** none yet.
- **Results (literature):**
  - Le Yaouanc & Richard, arXiv:2610.05889 (Oct. 2026) and arXiv:2610.31458 (Nov. 2026): claim graviton candidates near 380, 700, 1000 and 1322 GeV, with masses "proportional to the zeros of J1". Check: the zeros of J1 are 3.832, 7.016, 10.174, 13.324, so a 380 GeV first mode predicts 696, 1009 and 1321 GeV (ratios 1 : 1.831 : 2.655 : 3.477), which matches the claimed values. They quote local significances per channel (e.g. 3.5σ in ATLAS diphoton at ≈ 700 GeV) and say the combined evidence is "well above 5σ", but give **no method and no global significance for the tower pattern**.
  - de Giorgi, Marcoli & Silvetti, arXiv:2607.12012 (Jul. 2026): combine the whole tower, but only to set **exclusion limits** (ATLAS/CMS dilepton and ATLAS diphoton), with a benchmark tower of nearly equal spacing m_n ≈ n·m_1; no p-value for an excess, and no discussion of the claims above.
  - BumpNet, arXiv:2509.16282 (Sep. 2025): the network family our detector descends from; applied to one published ATLAS example, plans to scan many final states, no comb or tower search.
  - No independent test of the claimed tower was found (quick search, to be completed).
- **Proposed plan (not started):** (0) professor's agreement, since using the detector outside the internship task must be discussed with him first; full reading of the two claim papers; list of the spectra really available as numbers (HEPData). (1) Define a "comb" test: one free parameter (the first mass), the other masses fixed by the J1 ratios, evidence summed over modes and channels, global p-value by pseudo-experiments. Validate on simulations with and without an injected comb. (2) Adapt the judges to each real spectrum's shape, as was done for the first challenge. (3) Write down every analysis choice in this notebook **before** looking at the result (blind analysis), then run both a classical fit and the meta-judge on the real spectra. (4) Cross-checks: two independent methods, channel by channel, other background functions. (5) Short note; contact the authors before sharing.
- **Rejected alternatives:**
  - LHC Olympics 2020 benchmark: useful to rank the detector, but many methods already exist there and it answers no open physics question; kept as a possible secondary check.
  - Directions A (what gravity can tell about hidden dimensions) and B (isospectral flat tori): interesting but they do not use the detector; better handled separately.
  - Blind scan of hundreds of public spectra for any bump: the look-elsewhere effect would make any single excess almost meaningless, and the result would be hard to check; a test of one precise, public hypothesis is better defined.
- **Conclusions:** the question "is the claimed J1-ratio tower statistically supported once the search over all positions is accounted for?" appears open and checkable. The most likely outcome is a null or weak result, which would still be a useful quantitative check of a public claim. The result will be an approximate reinterpretation (public spectra, simplified systematic uncertainties), not an official ATLAS/CMS analysis, and must be presented as such.
- **Next steps:** Leandro's decision and the professor's agreement.

### 2026-12-08 08:10 — Populations on challenge-style histos and richer meta-judge: no significant gain
- **Status:** kept as a negative result (final numbers = this entry)
- **Summary:** the populations of J4, J3 and J2 on first-challenge-like histos (16 networks, 12 to 14 rounds) improved each judge by only 0.001 to 0.0035 of selection AUC, and the richer meta-judges (extra features, gradient-boosted trees) were not better than the simple one, so the simple logistic meta-judge was kept. Final figures are practically identical to those of 6 December (entry of 11:10): the earlier fine-tuning had already captured nearly all the gain.
- **Origin:** Leandro asked whether it could be better (continue training, other ideas); plan proposed by Claude (tracks 1 and 2), chosen by Leandro.
- **Method and parameters:**
  - `run_challenge_pop.ps1`: population of 16 networks started from each adapted network (`--init models_challenge/J?_best.pt`), 12 rounds × 1,000 steps, J4 then J3 then J2. 12 rounds instead of 40 because each round takes 30–40 min on these longer histos and the deadline is Wednesday.
  - Meta-judge candidates, chosen by 5-fold cross-validation on the selection set only (the test set plays no part): simple (original), rich (adds each judge's Z at the jury's consensus position and the spread of peak positions), boosted (gradient-boosted trees on the rich features).
  - Incidents: a Windows restart on 6 December at ≈ 19:08 stopped J4 after round 1; `--resume` then failed once on a CUDA random-generator state (fixed, commit 5b33ab5); after a manual restart J3 was counted to 14 rounds instead of 12 (the script counted the rounds already written in the log); `run_challenge_pop.ps1` was made restart-safe (commit ad43351).
- **Results:**
  - Selection AUC (before → after): J2 0.8978 → 0.8997 (12 rounds, 2 h), J3 0.8932 → 0.8967 (14 rounds, 8 h 14), J4 0.9004 → 0.9013 (12 rounds, 6 h 25).
  - Meta-judge, cross-validated AUC on the selection set: simple 0.9020, rich 0.9020, boosted 0.9011, so the simple one was kept.
  - Challenge-style test set (20,003 histos): meta-judge AUC **0.904**, 85.6% accuracy, 5.4% false alarms (6 December: 0.903, 85.5%, 4.1%); best single judges J2/J4 0.902; oracle 0.921.
  - On 5,000 histos: old scan AUC 0.852, 81.8% accuracy, 9.7% false alarms; meta-judge 0.904, 85.4%, 5.7%.
  - 100 real histos: meta-judge 93% (J1 93, J2 92, J3 93, J4 92, J5 89, J6 93; S_poly 76, S_gp 81; old scan 92%). On 6 December it was 94%: one histo of difference, within the noise.
  - Black box (10 histos), unchanged: bumps in 003 (P 1.00), 004 (0.99) and 006 (0.73); the other seven between 0.06 and 0.36.
- **Conclusions:**
  - These extra steps bring nothing measurable: the differences (≤ 0.003 AUC, one histo out of 100) are below the noise. The adapted judges were already close to the theoretical limit on these histos (AUC 0.902 against 0.921).
  - Which version to quote? The most recent run is the more complete one (populations, meta-judge chosen by cross-validation); since both are equal within noise, the 94% of 6 December must not be preferred just because it is higher. Presentation: "93–94% on the 100 histos (old scan 92%), AUC 0.904 against 0.852 on 5,000 histos of the same kind".
  - The remaining gap to the limit (0.017) would need better information, not more training: the networks make the same errors as the oracle on the faintest bumps (Z < 2), which are nearly invisible in a single histo.
- **Next steps:** presentation on Wednesday 9 December. Nothing more to train.

### 2026-12-06 11:10 — Old scan vs adapted meta-judge on 5,000 first-challenge-like histos: the meta-judge is clearly better
- **Status:** kept
- **Summary:** on its own kind of data (simulated histos shaped like the first challenge's), the old likelihood scan reaches AUC 0.852 and 81.8% accuracy; the adapted meta-judge reaches **0.903 and 85.6%**, with false alarms more than halved (4.0% against 9.7%). With 5,000 histos, the difference is far beyond chance, unlike the 94% vs 92% on the 100 real histos.
- **Why:** the comparison on the 100 real histos (entry of 10:55) could not separate the two methods (±2.4 points). The old scan had so far only been compared on Bump_Generation's default histos, which are not the kind it was built for (entry of 07:35).
- **Origin:** Leandro asked whether the meta-judge is really better; test proposed by Claude.
- **Method:** `old_scan.py stocks/challenge_test.npz --n 5000 --cores 12`, then `evaluate.py` on the challenge-style stocks with `models_challenge/`; same random subset of 5,000 test histos for every method; each judge keeps the threshold chosen on the selection set, the old scan keeps its original rule (Z > 3.5).
- **Results (5,000 histos):**

| Method | AUC | Accuracy | Bumps found | False alarms |
| --- | --- | --- | --- | --- |
| Old scan (Z > 3.5) | 0.852 | 81.8% | 73.3% | 9.7% |
| S_poly / S_gp | 0.836 / 0.768 | 79.1% / 74.0% | 64.3% / 58.9% | 6.1% / 10.9% |
| Networks J1–J6 | 0.893–0.902 | 84.3–85.3% | 74.9–76.9% | 4.5–7.0% |
| **Meta-judge** | **0.903** | **85.6%** | 75.2% | **4.0%** |
| Oracle | 0.922 | 87.0% | 78.4% | 4.5% |

- **Conclusions:**
  - On the old scan's own ground, the meta-judge gains 3.8 points of accuracy; the statistical uncertainty of each accuracy on 5,000 histos is ≈ 0.5 point, so the gain is significant.
  - The meta-judge closes ≈ 70% of the gap between the old scan and the theoretical limit (AUC 0.852 → 0.903, limit 0.922).
  - Main practical gain: false alarms go from 9.7% to 4.0% while finding slightly more bumps.
  - The old scan is the best of the classical methods here, above our own S_poly and S_gp.

### 2026-12-06 10:55 — Adapted judges: 94% on the 100 histos of the first challenge (old scan 92%)
- **Status:** kept
- **Summary:** after fine-tuning on first-challenge-like simulations (entry of 08:30), every network recovers: on the 100 real labelled histos the meta-judge goes from 52% to **94%**, and five of the six networks reach 92–93%, at the level of the old likelihood scan (92%) that had been tuned specifically for these data. Nothing was tuned on the 100 histos.
- **Origin:** run of `run_challenge.ps1` by Leandro (≈ 3 h, ended ≈ 10:50).
- **Results:**
  - 100 real histos (accuracy): J1 93%, J2 93%, J3 92%, J4 92%, J5 89%, J6 93%, S_poly 76%, S_gp 81%, **meta-judge 94%**; old scan 92%; before adaptation: meta-judge 52%, networks 51–67%.
  - Challenge-style simulated test set (20,003 histos): meta-judge AUC 0.903, 85.5% accuracy, 4.1% false alarms; networks 0.894–0.902; S_poly 0.830, S_gp 0.764; oracle 0.921. The gap to the theoretical limit is smaller than on Bump_Generation's default histos (0.018 against 0.032), because these histos have far fewer events and less room for background-modelling errors.
  - Meta-judge weights: J4 2.17, J3 1.20, J6 1.01, J2 0.87; J1 −0.31, S_poly −0.48 (correlated judges, read with care).
  - Black box (10 histos): flagged as bumps 003 (P = 1.00), 004 (0.99), 006 (0.72); the other seven between 0.06 and 0.34.
- **Conclusions:**
  - The 07:45 failure was a pure domain shift: the same architectures, adapted for 15 rounds to the right kind of histos, work on real-looking data.
  - 94% vs 92% is within the statistical uncertainty of 100 histos (±2.4 points for one standard deviation), so the honest statement is "at least as good as the old scan tuned for these data", not "better".
  - Fine-tuning from a model trained on a large, varied generator is quick (≈ 30 min per family) compared with training from scratch (≈ 7 h).
  - The black-box verdict now comes from adapted models, but it rests on the assumption that the black box resembles the 100 labelled histos.
- **Next steps:** presentation (Wednesday 9 December).

### 2026-12-06 08:30 — Adapting the six judges to first-challenge-like histos (planned)
- **Status:** in progress (code ready and tested on tiny networks; run by Leandro with `run_challenge.ps1`)
- **Summary:** to see whether the networks' failure on the 100 histos of the first challenge (entry of 07:45) is only a matter of training data, three new stocks are generated with the official generator, set so that their histos look like the first challenge's (more bins, far fewer events). Each of the six judges starts from its best network and is fine-tuned on them, then the meta-judge is retrained and the 100 real histos are tested again.
- **Why:** the 07:45 diagnosis was a domain shift. If the networks recover on these histos after adaptation, the failure came from the data they had seen, not from the method.
- **Origin:** Leandro's question ("couldn't we generate similar histos with 197 bins with the code?"); plan proposed by Claude; Leandro chose to adapt all six judges rather than only J2 and J3.
- **Method and parameters:**
  - Generator settings, chosen from the 100 real histos (30–197 bins; first bin 201–4,354 events; last bin 11–51): `--nbins 30 200 --y_min 8 60 --y_max 150 5000`. `--rescale_minimum 0`: by default Bump_Generation bends every background down to 1 event at its minimum, which would override `--y_min` (seen in a test: median last bin 1.0 instead of ~35). `--pad 200` for the longer histos. Signal and Z range unchanged (Gaussian, 1 bin wide, Z from 1 to 10). Bump_Generation is not modified: only the settings file written next to each stock changes.
  - Stocks: train 500,000 histos from 50,000 backgrounds (seed 21), selection 20,000 (seed 22), test 20,000 (seed 23). Smaller than the main stocks because fine-tuning needs less data than learning from scratch, and to finish within the day.
  - Fine-tuning: one network per family, `--init models/J?_best.pt --finetune`, 15 rounds × 1,000 steps, output to `models_challenge/` (the original models are kept). J3 and J6 keep `--fresh_noise --n_selection 2000`. New option `--finetune`: forgets the saved model's selection score (measured on other data), so the first new round is saved.
  - Transformers: the 128-entry position table is kept; bins beyond 128 reuse the last position, and the bin's fraction of the histo still gives its place (change of 07:45).
  - Evaluation: `evaluate.py` on the new selection/test stocks (`results_challenge/`), then `compare_real.py` with the adapted models. The 100 real histos are used only in this last step; nothing is tuned on them.
- **Rejected alternatives:** retraining from scratch (≈ 7 h per family, too long before Wednesday); adapting only J2 and J3 (proposed as the lighter option; Leandro preferred all six); tuning the generator settings on the 100 real histos' results (would make the final score optimistic).
- **Risks:** the first challenge's background shapes and bump widths may differ from Bump_Generation's 11 families and 1-bin Gaussian; the adapted judges may then stay below the old scan's 92%.
- **Test before the run (tiny networks, 1,540 histos per stock):** whole chain ran without errors; generated histos have 30–199 bins, first bin 430–4,800 events and last bin 10–57 (5th–95th percentiles), close to the real ones.
- **Expected duration:** ≈ 30 min of generation, ≈ 3 h of fine-tuning, ≈ 5 min of evaluation.

### 2026-12-06 07:45 — Bonus: the networks fail on the 100 histos of the first challenge (out of distribution)
- **Status:** kept as a negative result
- **Summary:** on the 100 labelled histos of the first challenge, the networks and the meta-judge are about at chance level (meta-judge 52%), while the classical scans keep 80–84% and the old tuned likelihood scan had 92%. The meta-judge calls almost every histo a bump, including the 10 black-box histos (P(bump) between 0.97 and 1.00), so its black-box verdict must not be trusted.
- **Origin:** planned bonus step (`compare_real.py`); the professor had said these histos are now secondary.
- **Fix needed first:** the run crashed (CUDA index error): the transformers' position table has 128 entries, but these histos have up to 197 bins and the script padded them to 256. Positions beyond the table now reuse the last learned one, and the script pads to the longest histo (commit 827e169). No change for histos of 128 bins or fewer, so the test-set results are unchanged.
- **Results (accuracy on the 100 histos, 50 with a bump):** J1 67%, J2 58%, J3 53%, J4 54%, J5 51%, J6 51%, S_poly 84%, S_gp 80%, meta-judge 52%; old likelihood scan 92% (first challenge).
- **Conclusions:** a domain-shift failure. The networks learned on Bump_Generation histos (30–99 bins, backgrounds up to 10⁶ events per bin), whereas these histos have up to 197 bins and at most 200–4,400 events per bin. Out of their training range they over-react and see bumps everywhere. The classical scans, which learn nothing, transfer better. The networks' advantage holds only on the kind of data they were trained on, which is the reason the comparison is made on Bump_Generation.
- **Rejected for now:** retraining or fine-tuning on simulated histos resembling the first challenge; possible before Wednesday but a sizeable extra step, left to Leandro's decision.

### 2026-12-06 07:35 — Final exam on the test set: meta-judge AUC 0.893, old scan 0.592
- **Status:** kept (main result of the project)
- **Summary:** the six networks, the two classical scans and the meta-judge were evaluated once on the 49,933 test histos, never used before. The meta-judge (logistic regression on the judges' outputs) reaches **AUC 0.893 and 84.1% accuracy**, above every single judge (best 0.885) and far above the scan of the first challenge (0.592 on a common subset of 5,000 histos). The theoretical limit (oracle, true background) is 0.925.
- **Origin:** planned final step; commands run by Leandro: `old_scan.py stocks/test.npz --n 5000 --cores 12`, then `evaluate.py` (one best network per family).
- **Results (full test set):**

| Judge | AUC | Accuracy | Bumps found | False alarms | Z error at peak (mean ± spread) |
| --- | --- | --- | --- | --- | --- |
| J1 conv, raw | 0.856 | 80.1% | 68.9% | 8.8% | −0.43 ± 1.49 |
| J2 conv, GP | 0.885 | 83.3% | 73.5% | 7.0% | −0.25 ± 0.95 |
| J3 conv, learned background | 0.884 | 83.6% | 73.0% | 6.0% | −0.38 ± 1.12 |
| J4 transformer, GP | 0.884 | 83.2% | 73.2% | 6.9% | −0.26 ± 0.98 |
| J5 transformer, raw | 0.845 | 79.2% | 68.4% | 10.3% | −0.54 ± 1.56 |
| J6 transformer, learned background | 0.859 | 81.3% | 69.4% | 7.0% | −0.70 ± 1.47 |
| S_poly | 0.661 | 64.0% | 72.8% | 44.6% | −2.95 ± 3.97 |
| S_gp | 0.586 | 58.9% | 25.7% | 8.3% | −4.64 ± 5.52 |
| Average of the judges | 0.881 | 82.8% | 71.9% | 6.4% | |
| **Meta-judge** | **0.893** | **84.1%** | **74.8%** | 6.8% | |
| Oracle (true background) | 0.925 | 87.3% | 78.6% | 4.0% | 0 |

  - Common subset of 5,000 histos with the old scan of the first challenge (Z > 3.5): old scan AUC 0.592, 69.7% accuracy, 21.5% false alarms; meta-judge 0.895, 84.5%, 6.7%.
  - Meta-judge weights (standardized features): J3 Zmax 2.45, J2 Zmax 1.15, J4 Zmax 0.34, S_gp Zmax −0.19, J1 Zmax 0.15; all others below 0.1 in absolute value.
  - By background family, the meta-judge stays between 0.883 and 0.912; the classical scans range from 0.53 to 0.85.
  - The best networks place the peak in the right position in 96–97% of the found bumps.
- **Conclusions:**
  - The meta-judge closes 20% of the remaining gap between the best single judge and the theoretical limit (0.885 → 0.893, limit 0.925). It beats the simple average of the judges (0.881): learning the weights matters.
  - It relies mostly on J3 (learned background + likelihood scan) and J2 (GP pulls): the two judges that reach the same level by different routes. J4 brings little extra because it is J2's twin and makes similar mistakes. The weights must be read with care: the judges are strongly correlated, so weights can shift between similar judges.
  - On the test set J2, J3 and J4 are tied (0.884–0.885); the selection score had put J3 0.010 lower, which was within its noise.
  - The networks underestimate Z at the peak a little (mean −0.25 to −0.70 sigma): they are slightly cautious.
- **Next steps:** optional `compare_real.py` on the 100 histos of the first challenge; presentation on Wednesday 9 December.

### 2026-12-06 06:50 — Transformer populations finished: J4 0.887, J5 0.849, J6 0.853
- **Status:** kept
- **Summary:** the three transformer twins finished their populations (16 networks × 40 rounds × 1,000 steps each). With the GP background as input, the transformer (J4) ties its convolutional twin J2. Without it, on raw counts (J5) or when it learns the background itself (J6), it stays clearly below its convolutional twin.
- **Origin:** planned step (entry of 2026-12-04 16:30), chained by `run_transformers.ps1`.
- **Results (best selection AUC):**

| Inputs | Convolutional twin | Transformer twin | Transformer check (1 network) |
| --- | --- | --- | --- |
| GP background | J2 0.888 | J4 **0.887** | 0.8725 |
| Raw counts | J1 0.859 | J5 0.849 | 0.830 |
| Learned background (polynomial pulls) | J3 0.877 | J6 0.853 | 0.845 |

  - Curves (best so far, rounds 5 / 10 / 20 / 30 / 40): J4 0.867 / 0.874 / 0.883 / 0.886 / 0.887; J5 0.824 / 0.833 / 0.844 / 0.846 / 0.849; J6 0.812 / 0.816 / 0.840 / 0.849 / 0.853.
  - Durations: J4 619 min (ended Sat 07:48), J5 612 min (ended Sat 18:14), J6 661 min (ended Sun 05:46).
  - Each population again collapsed to a single lineage.
- **Conclusions:**
  - Attention is as good as convolutions when the background shape is given (J4 vs J2: −0.001, well within the ±0.007 noise of the 4,000-histo score).
  - When the network has to infer the smooth background shape itself, convolutions win by 0.010 (J1 vs J5) and 0.024 (J3 vs J6). Likely reason: convolutions are built to see local shapes (a bump on a smooth curve); the transformer must learn this from data.
  - J6 was still rising at the end (+0.004 over the last 10 rounds); it might gain with more rounds, but not enough to catch up with J3 within the deadline.
- **Next steps:** `old_scan.py` (comparison with the first challenge's scan), then `evaluate.py`: meta-judge and final exam on the 50,000 test histos with the six judges + S_poly and S_gp.

### 2026-12-04 21:30 — J4 check (transformer twin of J2): 0.8725
- **Status:** kept
- **Summary:** the single-network check of J4 (transformer, same GP inputs and Z target as J2) reached a best selection AUC of **0.8725**, against 0.879 for the check of its convolutional twin J2. A near tie; the J4 population started at 21:28.
- **Origin:** planned step (entry of 16:30).
- **Method and parameters:** `train.py --family J4 --population 1 --rounds 20 --steps 1000`; the draw gave 192 × 4 (1.85 M parameters, below the 2.4 M maximum). 14.1 min in total (≈ 42 s per round).
- **Results:**
  - Best selection AUC by round: 0.782, 0.801, 0.805, 0.811, 0.826, 0.849, 0.856, 0.859, 0.862, 0.862, 0.865, 0.866, 0.866, 0.865, 0.869, 0.870, 0.870, 0.871, 0.871, **0.8725**.
  - Mean error on Z at the bump: 0.73.
  - Comparison of checks: J2 0.879 > **J4 0.8725** > J1 0.850 > J3 0.847.
- **Conclusions:** the gap with J2 (−0.007) is about the statistical noise of an AUC computed on 4,000 histos (≈ ±0.007), so neither architecture wins at this stage. The curve was still rising at round 20 and the loss and AUC did not plateau together: the network lacked training rounds rather than parameters, so 1.85 M is enough.
- **Next steps:** J4 population (16 × 40 × 1000), expected end ≈ 5:00 on Saturday; then J5 and J6 run automatically (`run_transformers.ps1`).

### 2026-12-04 21:25 — J3 population finished: 0.877; J4 check started
- **Status:** kept
- **Summary:** the J3 population (learned background + likelihood scan) finished at 21:14 with a best selection AUC of **0.877**, far above its single-network check (0.847). J3 is now clearly ahead of J1 and close to J2. The transformer chain started right after.
- **Origin:** planned step (entries of 22:10 on 3 December and 11:15 today).
- **Results:**
  - Best selection AUC by round: 0.807 (round 1) → 0.857 (10) → 0.860 (13, restart point after the Windows restart) → 0.867 (20) → 0.873 (30) → 0.876 (35) → **0.877** (40). Median at the end 0.875.
  - Mean error on Z at the bump: 2.21 → 0.62, the most accurate of the three convolutional judges (J1 0.96, J2 0.53 is close).
  - Restarting from the best network after the restart (`--init`, 11:15) did not set it back: the curve continued rising from 0.860 without a visible dip.
  - Duration: 10 h 04 for rounds 15–40 (≈ 22.5 min per round), plus the 13 rounds before the restart.
  - Ranking of the populations (selection AUC): J2 0.888 > J3 0.877 > J1 0.859.
- **Conclusions:** J3 gained the most from the population (+0.030 over its check, versus +0.009 for J1 and J2). It was still rising at the end (+0.002 over the last 5 rounds). Learning the background and leaving the significance to the statistical formula works well, and gives the most physically interpretable judge.
- **J4 check (first measurement):** 192 × 4 transformer, ≈ 42 s per round of 1,000 steps (≈ 42 ms per step, a bit faster than J1). Round 1: 0.782. Expected end of the J4 population ≈ 5:00 on Saturday.

### 2026-12-04 19:05 — Old scan fails again for lack of memory while J3 trains; postponed to the end
- **Status:** postponed
- **Summary:** the rerun of the old scan (with the fix of 09:50) stopped at once: Windows refused it 24 MB of memory. It will be run at the very end, when no training is running.
- **Why:** the old scan is only needed for the final comparison and takes ≈ 15 min; trying again during the training runs could also endanger them.
- **Origin:** problem reported by Leandro; diagnosis and decision proposed by Claude.
- **Observations:** a few minutes later, 22 GB of RAM and 21.3 GB of virtual memory were free, and the J3 training process used 10.1 GB of private memory, more than expected since its training stock is on the graphics card. The failure was therefore a short peak, not a permanent shortage. Most likely explanation, not verified: on Windows, memory reserved on the graphics card also counts towards the system's committed memory, and J3's total rises briefly during some steps (evaluation, saving the population).
- **Effect:** none on the training runs (J1–J3 never had memory errors; J4–J6 load the data the same way).
- **Next steps:** `python old_scan.py stocks/test.npz --n 5000 --cores 12` after the J6 population, just before `evaluate.py`.

### 2026-12-04 16:30 — Three transformers, one twin per convolutional network; jury kept simple
- **Status:** in progress (code ready and tested on tiny networks; to run after J3)
- **Summary:** instead of a single transformer, there will be three, each the "twin" of a convolutional network: same inputs and same target, only the architecture differs. J4 is the twin of J2 (GP inputs, predicts Z), J5 of J1 (raw counts, predicts Z), J6 of J3 (learns the background, then likelihood scan). The jury stays one network per family: the best survivor of each population.
- **Why:**
  - Each pair compares convolutions and attention on exactly the same task, which answers cleanly which architecture suits bump hunting better.
  - The meta-judge gains when its judges make different mistakes; the transformers bring a second way of reading the histos for each kind of input. The expected gain for the meta-judge is modest (a few thousandths of AUC), the pairwise comparison is the main interest.
  - Time allows it: the populations ran faster than planned, and the graphics card is free from Friday evening to Monday.
- **Origin:** Leandro asked why the jury would have one transformer for three convolutional networks, and why there would be no time for more before Wednesday. Claude had been too cautious; after counting the remaining GPU hours, Claude proposed the three twins and Leandro agreed.
- **Method and parameters:** `networks.FAMILIES` now gives each family an input, an output and an architecture; J4-J6 use the `Transformer` class (2 to 4 layers, 0.43 to 1.85 M parameters, see the 16:20 entry). Each family gets a check (1 network, 20 rounds × 1,000 steps), then a population (16 × 40 × 1,000), J6 with the same settings as J3 (`--fresh_noise --n_selection 2000`). `run_transformers.ps1` chains all six runs after J3 (it replaces `run_j4.ps1`).
- **Expected timeline (speed of the transformers still unknown):** J4 overnight Friday → Saturday, J5 Saturday, J6 Saturday evening → Sunday (slowest, because each score needs a likelihood scan, like J3), final evaluation Sunday evening or Monday. If the J4 check shows the transformers are much slower than the convolutional networks, J6 can be dropped.
- **Rejected alternatives:**
  - **Two-level jury** (Leandro's idea): a judge per family combining several survivors, then the meta-judge combining the family verdicts. A learned family judge would have to be fitted on the same 20,000 selection histos as the meta-judge, which would make its verdicts look better than they are; the selection set would have to be split in two. The safe version, averaging the Z of the 4 best survivors of each family, was also set aside: the survivors all descend from the same ancestor (09:50 entry), so the expected gain (+0.001 to +0.005 AUC) is about the size of the test uncertainty (±0.004), while it would multiply the evaluation time of J3 and J6 by 4. Leandro chose to keep the jury simple.
  - A single transformer (J4 only): would not allow the pairwise comparison.
- **Checks:** with tiny networks: J5 and J6 train as populations, J3 still trains as before, and `judges.py` loads and evaluates J3, J5 and J6 together (J6's learned background is handled like J3's).

### 2026-12-04 16:20 — A fourth judge: J4, a transformer
- **Status:** in progress (code ready and tested on tiny networks; check and population to run after J3)
- **Summary:** a fourth neural network is added to the jury. It sees the same data as J2 (counts + deviations from the GP background) and learns the same thing (the Z of each bin), but it reads the histo differently: with "attention", every bin can compare itself directly with every other bin, instead of seeing further and further through convolutions.
- **Why:** the meta-judge gains most when its judges make mistakes on *different* histos. J1, J2 and J3 are all convolutional networks, so they share some blind spots. A transformer is the most different well-established architecture for sequences. The design entry (3 December, 12:30) had set it aside for lack of time; the populations then ran faster than planned (J2 in 3 h 40 instead of ≈ 8 h), which frees the graphics card for the weekend.
- **Origin:** Leandro's question ("how do we train J4?"); Claude explained that J4 did not exist yet and proposed adding it; Leandro chose to add it before Wednesday.
- **Method and parameters:**
  - Same multi-scale convolutional input as the other networks (each bin first sees its neighbours, kernels 3/5/9/15), then 2 to 4 transformer layers (8 attention heads, feed-forward 4 × width, pre-normalization, GELU), then the same two outputs (Z per bin and a global "bump or not" score).
  - Position given twice: the bin index (learned) and its fraction of the histo (histos have 30 to 99 bins). Padding bins are hidden from the attention.
  - **2 to 4 layers, widths 128/160/192: 0.43 to 1.85 M parameters.** A transformer layer has about 3 times more parameters than a convolution block of the same width (≈ 12 × width² against ≈ 4 × width²), so 8 to 16 layers would have exceeded the 2.4 M maximum kept for the other families (entry of 16:45, 3 December).
  - **GP inputs (like J2), not raw counts (like J1):** J2 was the strongest judge (0.888), so the GP inputs clearly help; giving J4 the same inputs isolates the effect of the architecture.
  - Same training as the others: J4 check (1 network, 20 rounds × 1,000 steps), then a population of 16 networks × 40 rounds × 1,000 steps. `run_j4.ps1` started both automatically after the J3 population (replaced at 16:30 by `run_transformers.ps1`).
- **Rejected alternatives:**
  - A transformer on raw counts (would mostly repeat J1 with another architecture, and J1 was weaker than J2).
  - A larger transformer (6+ layers): above the 2.4 M parameter maximum.
- **Checks:** with tiny networks on the small server: J4 trains alone and as a population (selection AUC rising from 0.56 to 0.73 in 90 steps), is saved, reloaded by `judges.py` and evaluated like the others. Its speed on the real graphics card is still unknown; the check will measure it.

### 2026-12-04 11:15 — J3 population interrupted by a Windows Update restart; resuming added
- **Status:** kept
- **Summary:** at 10:48 Windows restarted the PC by itself to install an update, in the middle of the J3 population (round 14 of 40). The best J3 network so far was saved (selection AUC 0.860 at round 13), but the rest of the population was lost, because `train.py` could not resume a population. It can now: the whole population is saved after every round. J3 is restarted from its best network instead of from scratch.
- **Why:** starting J3 over would cost 13 rounds × ≈ 21 min ≈ 4 h 30 of computation already done.
- **Origin:** imposed by the restart; diagnosis and fix proposed by Claude.
- **Diagnosis:** the Windows System log (event 1074 at 10:48:09) shows the restart was launched by `MoUsoCoreWorker.exe`, the Windows Update service, for a "planned service pack". It was not a crash caused by the load (that would be event 41, "Kernel-Power"). Fix on the PC: pause Windows updates until the end of the training runs.
- **Method:**
  - `train.py` now writes `<family>_pop<P>_state.pt` after each round: every network's weights, EMA, optimizer, learning rate and score, plus the state of the random generators. It is written to a temporary file first, so a crash during the save keeps the previous version. `--resume` continues from it.
  - For the lost J3 population (no state file existed yet), `--init models/J3_best.pt` starts 16 copies of the best network, the first with its own learning rate, the others with learning rates spread between ½ and 2 times it. The log continues at round 15.
  - Command: `train.py --family J3 --population 16 --rounds 26 --steps 1000 --fresh_noise --n_selection 2000 --init models/J3_best.pt`, i.e. 13 + 26 = 39 rounds in total instead of 40, to finish tonight.
- **Rejected alternatives:**
  - Restarting J3 from scratch (≈ 4 h 30 lost).
  - Restarting from the best network without varying the learning rates (the 16 copies would all evolve the same way at first, and PBT would have nothing to choose from).
- **Effect on the result:** small. By round 10, all 16 networks of the J3 population already descended from this same network (see the 09:50 entry), so restarting from it loses little diversity. The optimizer state (AdamW moments) is not in `J3_best.pt` and starts again from zero, which can cause a small dip in the first round.
- **Checks:** with tiny networks, an interrupted then resumed J1 population continues where it stopped (rounds 3–4 after 1–2, same log file), and `--init` continues a J3 population from its saved best model.

### 2026-12-04 09:50 — Night results: J1 and J2 populations finished, J3 population running
- **Status:** kept (J1, J2); in progress (J3)
- **Summary:** the overnight chain worked. The populations of 16 networks improved on the single-network checks: J1 reaches a selection AUC of 0.859 (check: 0.850) and J2 0.888 (check: 0.879). The J3 population is halfway and already at 0.858, above its check (0.847). The old scan of the first challenge crashed because of a bug in how it read the test file; it is fixed and will be rerun.
- **Why:** these populations are the main training of the project (see the entries of 14:40 and 22:10 on 3 December).
- **Origin:** planned steps, run by `run_night.ps1` (Leandro's request).
- **Data:** training 1,996,760 histos; each network scored on 4,000 selection histos (J1, J2) or 2,000 (J3).
- **Results:**

| Population | Best selection AUC (check) | Median at the end | Winning network | Duration |
| --- | --- | --- | --- | --- |
| J1 | **0.859** (0.850) | 0.857 | 160 channels × 16 blocks | 7 h 47 (ended 02:04) |
| J2 | **0.888** (0.879) | 0.887 | 160 channels × 8 blocks | 3 h 40 (ended 05:49) |
| J3 | 0.858 at round 11 of 40 (0.847) | 0.856 | 160 × 16 | ≈ 21 min per round, end expected ≈ 20:00 on Friday |

  - Learning curves of the best network: J1 0.825 (round 1) → 0.847 (10) → 0.853 (20) → 0.857 (30) → 0.859 (40); J2 0.861 → 0.876 → 0.883 → 0.886 → 0.888. Both are still rising slowly at the end (≈ +0.001 every 5 rounds).
  - Mean error on Z at the bump: J1 0.96, J2 0.53 (J2 also predicts the significance itself much more accurately).
  - The population lowered the learning rates by itself, as expected from PBT: from ≈ 1.5e-3 at the start to ≈ 1e-4 (J1) and ≈ 6e-5 (J2) at the end.
  - **Diversity was lost quickly:** by round 15, all 16 networks of each population descended from the same starting network (one "lineage"). So `evaluate.py --jury lineages` will add nothing: there is only one lineage per family.
  - J2 was twice as fast as expected (3 h 40 instead of ≈ 8 h) because the population chose a shallower network (8 blocks), which is quicker per step. A smaller network winning also confirms that size was not the limit (entry of 16:45 on 3 December).
  - **Old scan failure:** `old_scan.py` stopped with a memory error. Cause: reading `d["counts"][i]` from an `.npz` file decompresses the whole array again for every histo (5,000 times for each of 4 arrays). Fixed by reading each array once. The test with 8 histos works; the 5,000-histo run is to be redone.
- **Conclusions:** the population gains about +0.01 AUC over a single network trained for half as long. J2 stays the strongest judge, and the GP information keeps paying off. The selection AUCs are slightly optimistic (the best of 16 networks was picked on these same histos); the honest numbers will come from the test set.
- **Next steps:** rerun `old_scan.py`; at the end of J3, `evaluate.py` (meta-judge and final test), then `compare_real.py`.

### 2026-12-03 22:10 — Overnight chain after J1, and J3 population settings
- **Status:** kept
- **Summary:** a script (`run_night.ps1`) waits for the J1 population to finish, then runs the next steps one after the other without anyone at the computer: renaming the old files, the old scan of the first challenge, the J2 population, then the J3 population. For J3, each network is scored on 2,000 selection histos instead of 4,000, so that its population takes about 13 hours instead of 16.
- **Why:** the J1 population ends around 2 AM. Without a chain, the PC would sit idle until morning. The J3 check (entry of 18:15) showed that a J3 population with the planned settings would take about 16 hours, because scoring J3 runs a likelihood scan.
- **Origin:** Leandro's request (start the overnight runs after J1, while he sleeps); script and J3 setting proposed by Claude.
- **Method and parameters:**
  - The script checks every minute for the J1 population's summary file, which `train.py` writes last. It then runs `migrate_to_english.py --apply`, `old_scan.py` on 5,000 test histos (processor only, ~10 min), the J2 population (16 networks × 40 rounds × 1,000 steps, ~8 h), and the J3 population (same, with `--fresh_noise --n_selection 2000`, ~13 h). Each step's output goes to `logs/`.
  - **`--n_selection 2000` for J3:** at ≈ 93 s per round in the J3 check, about 43 s were scoring on 4,000 histos. Halving it gives ≈ 72 s per round, i.e. 16 × 40 × 72 s ≈ 13 h. The uncertainty on each network's AUC goes from about ±0.007 to about ±0.01; that is enough to tell good networks from bad ones, which is all the population needs. The final scores are computed later on the 50,000 test histos.
- **Rejected alternatives:**
  - Keeping 4,000 selection histos for J3 (~16 h: the PC would be busy until Saturday morning).
  - Fewer steps or fewer networks for J3: it was still improving at the end of its check, so it needs the steps more than the other families; fewer networks would make the population search poorer.
  - Running J2 and J3 at the same time on the graphics card: each would go about half as fast, with no time saved.
- **Expected timeline:** J1 ends ≈ 2:15; J2 ≈ 10:30 on Friday (its check was slightly slower per step than J1's); J3 ≈ 23:30 on Friday.

### 2026-12-03 21:25 — Stocks published as a GitHub Release (stocks-v1)
- **Status:** kept
- **Summary:** the three simulated histogram sets (training, selection, test) are published as downloadable files on the repository's "Releases" page, so that other people can use exactly the same data without generating it again.
- **Why:** someone asked Leandro for the 2 M histos so they wouldn't have to generate them. Sharing the exact files also makes the results reproducible.
- **Origin:** Leandro's request; Claude proposed a Release rather than committing the files.
- **Method:** release `stocks-v1` ("Bump_Generation stocks (3 December 2026)"), created with the GitHub CLI from the compute PC. Files: `entrainement.npz` (2,105,342,818 bytes), `selection.npz` (25,595,239 bytes), `test.npz` (64,349,308 bytes) and the three `*_infos.yaml` (settings and seeds). Upload sizes checked byte for byte against the local files. The release is private, like the repository; access is given by adding collaborators.
- **Rejected alternatives:** committing the files to git (GitHub refuses files over 100 MB, and the training file is 2.1 GB); Git LFS (the free quota is far too small); a cloud drive link (separate from the code, so easier to lose track of which version was used).
- **Note:** if the stocks are ever regenerated, a new release (e.g. `stocks-v2`) will be published instead of replacing this one, so results stay traceable.

### 2026-12-03 21:20 — Repository switched to English, names included
- **Status:** kept
- **Summary:** the whole repository is translated from French into English: this notebook (renamed from `CAHIER_DE_LABO.md` to `LAB_NOTEBOOK.md`), the README, and the code itself, including the names of the scripts, their options and the files they write.
- **Why:** the repository is going to be opened to other people, starting with someone who asked for the simulated histograms, and it must be readable by people who don't speak French. Translating only the text would have left commands like `entrainer.py --famille J1`, which an English reader can't guess.
- **Origin:** Leandro's request ("the repository must be in English"); Claude asked whether to rename the scripts and options too, and Leandro chose to translate everything, names included.
- **Method:**
  - Past entries are translated faithfully, without changing their content, numbers or dates. Their commands keep the French names they were run with.
  - Name mapping:

| Before | After |
| --- | --- |
| `generer_stocks.py --nom --fonds --coeurs --sans --seulement --sortie` | `generate_stocks.py --name --backgrounds --cores --without --only --out` |
| `ajouter_fonds.py --coeurs --sans_gp --lot` | `add_backgrounds.py --cores --no_gp --batch` |
| `entrainer.py --famille --entrainement --tours --pas --lot --largeurs --profondeurs --refluctuer --stock_cpu --sortie` | `train.py --family --train --rounds --steps --batch --widths --depths --fresh_noise --stock_on_cpu --out` |
| `evaluer.py --modeles --jury meilleurs/lignees --sortie` | `evaluate.py --models --jury best/lineages --out` |
| `ancien_scan.py --coeurs` | `old_scan.py --cores` |
| `comparer_vrais.py --modeles --resultats` | `compare_real.py --models --results` |
| `commun.py`, `modeles.py`, `juges.py` | `common.py`, `networks.py`, `judges.py` |
| `stocks/entrainement.npz`, `*_infos.yaml` | `stocks/train.npz`, `*_info.yaml` |
| `modeles/J1_meilleur.pt`, `J1_lignee1.pt`, `*_journal.csv`, `*_resume.json` | `models/J1_best.pt`, `J1_lineage1.pt`, `*_log.csv`, `*_summary.json` |
| `resultats/tableau.md`, `resultats.json` | `results/table.md`, `results.json` |

  - The computations are unchanged. Checked by running the old French `evaluer.py` and the new `evaluate.py` on the same 800 selection and test histos with the same models: identical AUC, accuracy and Z errors for every judge and for the meta-judge. Short training runs of J1 (population of 4), J2 and J3 (`--fresh_noise`), `old_scan.py` and the stock assembly of `generate_stocks.py` were also checked.
  - `migrate_to_english.py` renames files made before the translation (stocks, models of the checks and of the J1 population running tonight). It rewrites the model files with English key names and reloads each one to check that the weights are intact. The stocks published in release `stocks-v1` keep their French file names; their two French internal keys (`famille`, `familles`) are read directly by `common.load_stock`, so the 2 GB file doesn't have to be rewritten.
- **Rejected alternatives:**
  - Translating only the text and keeping the French names (Leandro's choice; the commands would have stayed unreadable for others).
  - Keeping a French and an English copy side by side (two versions to keep in sync, which would drift apart).
  - Republishing the stocks with English names (2.1 GB to upload again for a simple rename).

### 2026-12-03 18:15 — Check of a single J3 (learned background + scan) on the real stock
- **Status:** kept
- **Summary:** we train a single J3 network for about 30 minutes. Unlike J1 and J2, J3 does not predict the significance directly: it guesses the shape of the background, and the significance is then computed with the classical statistical formula (likelihood scan).
- **Why:** same reason as for J1 and J2: check that it learns before giving it a whole population, and measure how long it takes, which is different because each evaluation runs a likelihood scan.
- **Origin:** a step planned in the design (Claude's proposal).
- **Method and parameters:** `entrainer.py --famille J3 --population 1 --tours 20 --pas 1000 --refluctuer`, 192 × 16 network (2.42 M parameters), lr 5e-4, wd 1e-4, batches of 512. `--refluctuer` draws new Poisson noise for each batch: this is possible for J3 because its target (the true background) does not depend on the noise, unlike `true_z`.
- **Results:**
  - **Selection AUC 0.847** at the last round (32.4 min). Curve: 0.781 (round 1) → 0.825 (5) → 0.831 (10) → 0.844 (15) → 0.847 (20).
  - Mean deviation from the true Z at the peak: 2.55 → 1.17.
  - The loss (deviation from the true background in units of σ²) goes from 102 in the first round to ≈ 0.35, then stays noisy, which is expected since each batch has new noise.
  - Duration: ≈ 93 s per round of 1,000 steps, versus ≈ 50 s for J1. The difference comes mostly from the evaluation, which runs a double-precision likelihood scan on 4,000 histos each round.
- **Conclusions:**
  - J3 reaches the level of J1 (0.847 versus 0.850) and is still improving at the end (+0.003 over the last 5 rounds): it will also benefit from longer training.
  - Ranking of the checks: J2 (0.879) > J1 (0.850) ≈ J3 (0.847). All three families learn, and they look at the data in different ways, which is what the meta-judge needs.
  - **Run-time problem:** a J3 population with the planned settings (16 networks × 40 rounds × 1,000 steps) would take ≈ 16 h, not 7 h. Its settings will have to be adjusted (fewer evaluations, or fewer selection histos per evaluation).
- **Next steps:** J1 population tonight; J3 population settings to be revised before launching it.

### 2026-12-03 16:55 — Checks of a single J1 and a single J2 on the real stock (2 M histos)
- **Status:** kept
- **Summary:** before launching the populations, we train a single J1 network (counts only) and a single J2 network (counts + opinion of the Gaussian process) for about 17 minutes each, to check that they learn well and see which one goes further.
- **Why:** a population takes ≈ 7 h. If a network doesn't learn, or if the GP information hinders J2 instead of helping it (S_gp was weak in the small run), it's better to see it in 17 minutes.
- **Origin:** a step planned in the design (Claude's proposal); the J2 check was added at Leandro's request (entry of 16:25).
- **Method and parameters:** `entrainer.py --population 1 --tours 20 --pas 1000`, one 192 × 16 network (2.41 M parameters), lr 5e-4, wd 1e-4, batches of 512, i.e. 20,000 steps (≈ 10 M histos seen, 5 passes over the stock). Scored on 4,000 selection histos after each round.
- **Data:** training 1,996,760 histos; selection 20,000 (4,000 used for scoring).
- **Results:**
  - **J1: selection AUC 0.850** at the best round (16.7 min). Curve: 0.822 (round 1) → 0.839 (5) → 0.846 (10) → 0.848 (15) → 0.850 (19–20). Training loss 3.23 → 1.39, still decreasing. Mean deviation from the true Z at the peak: 1.43 → 1.01.
  - **J2: selection AUC 0.879** at the best round (17.1 min). J2's round-by-round log was erased by a second J2 launch that was stopped right after (empty CSV file at 16:50:56); the model and summary of the first launch are intact.
  - Speed: ≈ 50 s per round of 1,000 steps, i.e. ≈ 50 ms per step, as in the small run.
- **Conclusions:**
  - With 100 times more data and 20 times more steps than in the small run, J1 goes from 0.827 to 0.850.
  - Its loss and AUC are still slowly improving together at the end (≈ +0.001 per round): the network is not too small, it mainly needs more steps, which the populations (40,000 steps) will give it.
  - **The GP's opinion clearly helps: J2 gains +0.03 AUC over J1**, even though the GP alone (S_gp) is weak. So the network knows how to correct the GP and use it.
  - Copying the stock to the graphics card did not change the measured speed: either it had not yet been pulled (`git pull`) when J1 was launched, or the graphics card was already the limiting factor. To be confirmed on the next measurement.
- **Next steps:** J3 check (in progress), then J1 population overnight.

### 2026-12-03 16:50 — The old scan from the first challenge added as a point of comparison
- **Status:** in progress (code ready, to be run at the end with the real models)
- **Summary:** the classical method that scored 92% on the 100 histos of the first challenge is applied as is to the Bump_Generation data, and compared with the new judges on exactly the same histos.
- **Why:** it was the best method of the first challenge. To know whether the new system really is progress, it has to be compared with it on the same data, and not only with the S_poly scan, which is a simplified version of it.
- **Origin:** Leandro's question ("at the end, can we compare with this same method, as one among others?"); script written by Claude.
- **Method:** `ancien_scan.py` reuses the functions of `scan_vraisemblance.py` without modification (4 background families fitted by Poisson likelihood, Gaussian of 0.5 to 4 bins, 3 guard bins at each edge, Z = √Δdeviance) and keeps its original decision rule, Z > 3.5. It runs on 5,000 randomly drawn test histos, because it is slow (≈ 1.6 s per histo per core). `evaluer.py` then compares all the judges on this same subset, each with its threshold chosen on the selection set, and writes `resultats/comparaison_ancien_scan.md`.
- **Rejected alternatives:** adding it as a judge of the meta-judge. It gives only one Z per histo and not a Z(m) curve, and it is too slow to run on the 20,000 selection histos.
- **Limitation to keep in mind:** its 4 background families were chosen by looking at the 100 real histos, and it doesn't look for bumps in the first 3 and last 3 bins, whereas Bump_Generation can put them anywhere. The comparison therefore also measures how tailored this method was to the old challenge.
- **Results:** checked on 40 histos on the small server (0 failures, 1.6 s per histo); numbers meaningless at this size.

### 2026-12-03 16:45 — Bigger networks (5 to 10 M parameters): rejected
- **Status:** rejected
- **Summary:** we asked whether networks 2 to 4 times bigger would do better. We keep 2.4 M parameters at most.
- **Why:** a bigger network can learn finer things, so it was a natural lead to get closer to the oracle.
- **Origin:** Leandro's question; Claude's arguments; Leandro's decision to keep 2.4 M.
- **Reasons for rejecting it:**
  1. The limit comes from the data, not from the network: the oracle (true background known) tops out at an AUC of 0.935, because some bumps are drowned in noise. A histo is at most 128 numbers, and spotting a local pattern on a smooth background is well within reach of a 2.4 M network.
  2. Training time grows roughly with size: ≈ 14 h per population at 5 M, ≈ 28 h at 10 M, which doesn't fit before Wednesday for three families.
  3. A bigger network learns more slowly and memorizes more easily: for the same number of steps, it can end up worse.
- **Alternative proposed and not kept:** a check of J1 at 4.8 M parameters (272 channels × 16 blocks, ≈ 40 min), to compare its curve with the 2.4 M one. Leandro preferred not to do it.

### 2026-12-03 16:40 — Network sizes in the population: 0.55 to 2.41 M parameters
- **Status:** kept
- **Summary:** we set the range of sizes of the networks drawn at random in the population: from 0.55 to 2.41 million parameters. The very small networks are removed, the biggest are kept.
- **Why:** the code drew widths of 64, 96, 128 or 192 channels, i.e. 0.14 to 2.41 M parameters. The smallest (0.14 to 0.3 M) have little chance to compete: they would mostly have been eliminated in the first round of the population, which wastes one slot out of 16.
- **Origin:** Leandro's question about the number of parameters. Claude first wrongly believed a 2 M limit had been decided and reduced the maximum to 2.03 M; Leandro clarified that no limit had been set and that the networks are at 2.4 M. The 2.41 M maximum (192 channels × 16 blocks) was therefore restored.
- **Method:** default widths 128, 160 and 192 channels, depths 8, 12 and 16 blocks. Measured parameter counts: from 0.55 M (128×8) to 2.41 M (192×16). The single network of the checks uses the largest size, 192×16, as in the small run.
- **Next steps:** the single J1 check will tell whether 2.41 M is enough. If the training loss and the selection AUC plateau together, the network is too small and we'll try bigger; if the AUC plateaus while the loss keeps decreasing, it is memorizing and bigger wouldn't help.

### 2026-12-03 16:25 — Single J2 check added before its population
- **Status:** kept
- **Summary:** before running the 16 J2 networks for a whole day, we first train a single J2 for about 20 minutes to check that it learns well.
- **Why:** the plan included this check for J1 and J3 only, on the assumption that J2 was close enough to J1 (same network, same `true_z` target) to be covered by its check. But J2 also receives the deviations from the GP background, and the S_gp judge was weak in the small run (AUC 0.585). If these inputs hinder the network instead of helping it, better to see it in 20 minutes than after 7 hours.
- **Origin:** Leandro's question ("and J2, we don't test it?"); Claude acknowledged that skipping it was a shortcut and added it to the README.
- **Method:** `entrainer.py --famille J2 --population 1 --tours 20 --pas 1000`, same settings as the J1 check, so the two learning curves can be compared directly.
- **What we'll look at:** whether J2's selection AUC rises at least as fast as J1's. If it stays clearly below, the GP inputs need to be revisited before the population.

### 2026-12-03 16:00 — Rule: explain and justify every entry
- **Status:** kept
- **Summary:** each entry in this notebook now starts with a plain summary, then says why it was done, where the idea came from and what was rejected.
- **Why:** the first entries gave the methods and numbers, but not the reasons. Reading them back, it looked as if everything had been right the first time, without understanding where each idea came from.
- **Origin:** Leandro's request (rule for the whole project).
- **Method:** added the "Summary", "Why", "Origin" and "Rejected alternatives" fields to the entry template; rewrote the 3 December entries; added the missing decisions; grouped the hardware description into a single section.

### 2026-12-03 15:25 — Generation of the real training stock (2 M histos)
- **Status:** in progress (compression of the final file and the selection and test stocks are running)
- **Summary:** we use Bump_Generation to produce the 2 million simulated spectra the networks will learn from.
- **Why:** the small run (entry of 14:30) showed that the J1 network was still improving when it was stopped. To go further, it needs many more different examples; otherwise it ends up memorizing the histos instead of learning to recognize a bump.
- **Origin:** size proposed by Claude from the measured speeds; Leandro asked whether we could go beyond 2 M (see the entry of 14:40).
- **Method and parameters:** `generer_stocks.py --histos 2000000 --fonds 200000 --seed 1 --coeurs 20`.
  - 200,000 background shapes, each repeated 10 times with different Poisson noise and a different bump: as much background variety as possible within the available memory.
  - 20 processes in parallel, one per core.
- **Results:**
  - 199,676 backgrounds kept out of 200,000. Bump_Generation dropped 324, all exponential ("exponential too big: skipping"): the drawn parameters caused a numerical overflow. That is 1.8% fewer exponentials, with no expected effect on training.
  - 1,996,760 histos generated in 38 min 21 s (≈ 870 histos/s), 0 failed histos.
  - A few scipy warnings ("overflow encountered in scalar multiply") during the `true_z` computation: on extreme histos, the minimizer tries an oversized point and then recovers. No histo was dropped because of this.
- **Next steps:** selection (20,000) and test (50,000) stocks, then `ajouter_fonds.py` on all three.

### 2026-12-03 15:00 — Generating the histos on the graphics card: rejected
- **Status:** rejected
- **Summary:** we asked whether the simulated spectra should be produced on the graphics card rather than on the processor, and decided not to.
- **Why:** during generation, the graphics card sits idle; using it too might have been faster.
- **Origin:** Leandro's question; Claude's analysis.
- **Reasons for rejecting it:**
  1. The generation is Theresa's code (numpy, processor), which we don't modify. Moving it to the graphics card would mean replacing her `true_z` computation with ours. Our version reproduces it well (entry of 13:20), but the networks' target would no longer come from the official generator, and we could no longer say we use the same data as the publication.
  2. The gain would be small: generation and backgrounds take ≈ 1 h 20 once, whereas training takes more than 20 h and already runs on the graphics card.
  3. Generating during training would put two copies of the stock in memory, which exceeds the 32 GB of RAM.
- **Consequence:** this question led to a close look at the training loop, which led to the next entry.

### 2026-12-03 14:58 — Training stock copied to the graphics card
- **Status:** in progress (the speed gain remains to be measured)
- **Summary:** instead of keeping the training histos in RAM and sending them to the graphics card in small batches, we copy them once into the card's memory at the start of training.
- **Why:** rereading `entrainer.py`, we saw that at each step the processor fetched 512 histos from RAM, sent them to the graphics card, then waited for the computation to finish (`loss.item()`) before preparing the next batch. The graphics card was therefore idle part of the time, and training took longer than necessary.
- **Origin:** noticed by Claude while answering Leandro's question about parallel computation.
- **Method:**
  - Only the columns useful to the network family are copied: J1 `counts, mask, label, true_z`; J2 also `gp_bkg`; J3 `bkg, poly_bkg` (and `mu, sig` with `--refluctuer`). That is ≈ 2 to 5 GB, which fits in the card's 24 GB.
  - Batches are drawn directly on the card (`torch.randint`).
  - The loss is summed on the card and read once per round, instead of once per step.
  - If the card runs out of memory, the code automatically falls back to the old method. `--stock_cpu` forces it.
- **Rejected alternatives:** a `DataLoader` with several worker processes. It is more complicated on Windows, and it would have kept the stock in RAM, where space is already tight.
- **Results:** checked on a few steps, without a graphics card: J1 and J3 give the same results as before. Speed to be measured during the J1 check (reference: ≈ 10 s for 200 steps before the change).

### 2026-12-03 14:40 — Stock sizes: 2 M training histos, 50,000 test histos
- **Status:** kept
- **Summary:** we set how many simulated spectra to produce: 2 million for the networks to learn from, 20,000 to choose the best networks, 50,000 for the final exam.
- **Why:** generation turned out to be much faster than expected (≈ 830 histos/s, versus an estimate of ≈ 50 per core made on the small server). We could therefore aim higher than the million planned at first, and had to decide how far to go.
- **Origin:** Leandro's request ("how many can we make to get the best results?", then "only 2 M?"); Claude's calculation; limit imposed by the RAM (32 GB).
- **Reasoning:**
  - **Memory:** the stock is loaded entirely into RAM, at about 8 GB per million histos at peak. This is an estimate from the array sizes, not a measurement. With 32 GB, 2 M is the reasonable maximum; 5 M would have required 64 GB.
  - **Examples seen:** a population is 40,000 steps × 512 histos ≈ 20 M examples per network, i.e. about 10 passes over 2 M. Beyond 2 M, the gain would be small.
  - **Test at 50,000:** the uncertainty on the AUC goes from about ±0.01 (2,000 histos) to about ±0.004.
- **Rejected alternatives:** 5 M histos (not enough RAM); 10 M (impossible in RAM, and most histos would never be seen).
- **Resulting training budget:** one check per family (20 rounds × 1,000 steps), then populations of 16 networks × 40 rounds × 1,000 steps, ≈ 7 h each (extrapolated from the small run).

### 2026-12-03 14:30 — Full small-scale run (step 0)
- **Status:** kept (pipeline validation; numbers not final yet)
- **Summary:** we run the whole pipeline (generation, classical backgrounds, training one network, evaluation) in a reduced version, to check that everything works before launching the big computations.
- **Why:** before launching nights of computation, we had to be sure that everything works on the compute PC and measure the real run times. The estimates so far came from the small server.
- **Origin:** Claude's proposal (step 0 of the README), run by Leandro.
- **Method and parameters:**
  - `generer_stocks.py` with seeds 1, 2 and 3: a different seed per stock, so that selection and test share no background with training.
  - 50% of histos with a bump: Bump_Generation puts one in 100% by default, which would prevent learning to say "no bump".
  - Target Z between 1 and 10: Bump_Generation's original setting.
  - `ajouter_fonds.py`: polynomial and GP background.
  - `entrainer.py --famille J1 --tours 5 --pas 200`: a single 192×16 network, the largest planned size, to measure the worst-case run time. lr 5e-4 and wd 1e-4 are standard values for AdamW. Batches of 512 histos.
  - `evaluer.py`: logistic meta-judge on J1, S_poly and S_gp, fitted on the selection set.
- **Data:** training 20,010 histos, selection 1,992, test 1,999.
- **Results (test):**

| Judge | AUC | Accuracy | Bumps found | False alarms | Z deviation at peak |
| --- | --- | --- | --- | --- | --- |
| J1 (network) | 0.817 | 76.5% | 62.1% | 9.0% | −0.69 ± 2.19 |
| S_poly (classical scan) | 0.671 | 64.4% | 72.4% | 43.6% | −2.93 ± 3.65 |
| S_gp (GP scan) | 0.585 | 58.7% | 34.8% | 17.0% | −4.57 ± 4.29 |
| meta-judge | 0.837 | 77.1% | 65.9% | 11.6% | — |
| average of the judges | 0.803 | 72.9% | 59.1% | 13.2% | — |
| oracle (true background) | 0.935 | 87.3% | 84.2% | 9.6% | 0 |

  - Speeds: generation ≈ 830 histos/s; GP 20,000 histos in 24 s; J1 training ≈ 10 s per round of 200 steps (≈ 50 ms per step); J1 takes 0.02 ms per histo to answer.
  - J1 learning curve (selection AUC per round): 0.759 → 0.797 → 0.816 → 0.824 → 0.827, loss 6.8 → 2.1: **not converged yet**.
  - Correct peak position: J1 95%, S_poly 59%, S_gp 75%, oracle 97%.
  - Meta-judge: dominant weight on J1:Zmax (1.88), then S_poly:Zmax (0.46) and S_gp:Zmax (0.36).
- **Conclusions:** the pipeline works end to end. With only 1,000 steps and 20,000 histos, the network already clearly beats the classical scans (AUC 0.82 versus 0.67), and the meta-judge gains another 0.02 by combining the judges. There is still 0.10 AUC to the oracle: that is the margin to go after with more data and longer training. S_gp is weaker here (0.585) than in the small server run (0.67): to be watched on bigger stocks. The 1,999 test histos give an uncertainty of about ±0.01 on the AUC.
- **Next steps:** bigger stocks (entry of 14:40).

### 2026-12-03 14:00 — Early elimination of bad networks: rejected
- **Status:** rejected
- **Summary:** we asked whether networks that start badly should be stopped early, to avoid wasting computation time. We kept the current method.
- **Why:** in a population, a network that started with bad settings (learning rate too high, etc.) uses computation time for nothing.
- **Origin:** Leandro's question; Claude proposed an `--elimination` option ("successive halving": cut the worse half at regular intervals). Leandro preferred to keep the current behaviour.
- **Reason:** the evolutionary population (PBT) already solves the problem. At each round, the worst quarter is replaced by a slightly modified copy of a network from the best quarter. A bad start therefore doesn't survive more than one round, and the time isn't really wasted.

### 2026-12-03 13:50 — First tiny training runs (code check)
- **Status:** exploration (stopped at Leandro's request: the real training runs happen on the compute PC)
- **Summary:** training runs of a few minutes, with tiny networks, just to check that the code works. These are **not** scientific results.
- **Why:** before handing the code to Leandro, we had to check that J1, J2, J3, the evolutionary population, the evaluation and the meta-judge run end to end without errors.
- **Origin:** check done by Claude while writing the code, on the small server. Leandro asked not to go further: "don't waste resources training the AIs, I'll do that myself".
- **Method and parameters:** networks of 64 channels × 8 blocks (0.14 M parameters), the smallest size that keeps the same architecture. Batches of 128, lr 5e-4, EMA 0.999. J1 and J2: 4 rounds × 200 steps. J3: only 3 steps (code test). Population: 4 networks × 3 rounds × 15 steps, to check copies, perturbations and lineages.
- **Data:** Bump_Generation training stock of 30,030 histos (3,000 backgrounds, seed 1), selection 1,507 (seed 2), test 1,507 (seed 3), 50% with a bump, target Z between 1 and 10.
- **Results:** AUC (bump or not, score = predicted max Z) on 800 selection histos after 800 steps: **J1 0.80**, **J2 0.77**, versus ≈ 0.92 for the oracle (scan with the true background). The evolutionary population works (the worst quarter correctly copies the best, lr and weight decay are perturbed). On 300 test histos: meta-judge AUC 0.81. Quick comparison with the 100 histos of the first challenge and the black box: the script runs, but the scores are meaningless with such barely trained models.
- **Conclusions:** the pipeline is complete. Even tiny and trained for 2 minutes, J1 already beats the classical scans (≈ 0.67).
- **Next steps:** real stocks and populations on the compute PC (see `bump_hunt_v2/README.md`).

### 2026-12-03 13:30 — Abandoning the tuning to the first challenge's data
- **Status:** abandoned
- **Summary:** at first, we wanted to tune the simulations so that they resemble the 100 spectra of the first challenge. We gave this up: the reference is now Bump_Generation as is.
- **Why:** the initial goal was for the networks to work well on these 100 histos (same ranges, 3 background families taken from this data, realism test with a classifier). But if this data contains errors, tuning to it no longer makes sense.
- **Origin of the change:** professor's suggestion, relayed by Leandro: Bump_Generation is the new publication and corrects the errors of the first challenge. The 100 histos become secondary.
- **Consequences:** the reference data is Bump_Generation's, with its original settings, except 50% of histos with a bump (see the entry of 14:30 for the reason). The reference becomes `true_z`, the scan computed with the true background. The 100 histos are only used for a quick comparison (`comparer_vrais.py`).

### 2026-12-03 13:25 — "Classical" backgrounds on the Bump_Generation data
- **Status:** kept (as reference judges S_poly and S_gp, and as inputs to J2 and J3)
- **Summary:** we measure how well the classical method finds bumps when it has to guess the shape of the background itself (with a polynomial or a Gaussian process), instead of knowing it.
- **Why:** in real life, the background is unknown: it has to be estimated from the counts. Before training networks, we had to know what the classical method achieves, and therefore how much there is left to gain.
- **Origin:** Claude's proposal. The GP comes from a lead the professor gave Leandro ("a Gauss method": Gaussian processes are used to estimate backgrounds in resonance searches at the LHC).
- **Method and parameters:**
  - Log-polynomial Poisson regression (vectorized IRLS) of degree 5, 8, 10, 12 and 15: the simplest method, to be tested first.
  - Legendre polynomial of degree 4, 6 or 8, plus the terms log(1 + ε − u) and log(u + 1/L), with ε ∈ {0.25; 1; 4; 16; 10⁶} bins, keeping the best ε per histo. These two terms were added because the polynomial alone missed the backgrounds that drop to 0 at the end of the spectrum. They mimic the shape of the "dijet" function used by ATLAS and CMS.
  - Gaussian process (scikit-learn, RBF kernel, degree-3 trend, noise = 1/n). The correlation length is at least 0.05 × the range: below that, the GP is flexible enough to "swallow" a one-bin bump.
  - Then, a Z scan at each bin with this background, and score = max Z.
- **Data:** 400 to 1,100 histos from the training stock (drawn at random, because the histos are sorted by background family), 200 for the GP.
- **Results (AUC):** polynomial alone: 0.62 (degree 5) → 0.57 (degree 15). The higher the degree, the fewer bad pulls (|pull| > 3 in 13.6% → 3% of the bins without a bump), but the polynomial swallows the bumps. Polynomial + edges, degree 6: **0.66** (2.4% of bins with |pull| > 3). GP: **0.67** (1.1%), about 25 ms per histo. Oracle: 0.91 to 0.94. By background shape, the worst are linear, ln_negative and one_over_x (20 to 25% bad pulls with a degree-8 polynomial), which drop to 0 at the end of the spectrum.
- **Conclusions:** with up to 10⁶ events per bin, a relative error of 0.1% on the background is enough to create a fake bump. The classical backgrounds top out around 0.67 while the oracle is at ≈ 0.93: that is the margin the networks have to close. Polynomial alone abandoned; polynomial + edges (degree 6) and GP (length ≥ 0.05) kept.

### 2026-12-03 13:20 — Vectorized likelihood scan versus Bump_Generation's true_z
- **Status:** kept
- **Summary:** we rewrite Bump_Generation's computation of the significance Z (the measure of "how unlikely a bump is") so that it handles thousands of histos at once, and check that it gives the same values.
- **Why:** Bump_Generation's `true_z` computation (workspace.py) is a Python loop of fits, far too slow to be called thousands of times during training. Yet J3 and the classical scans need this computation with their own background.
- **Origin:** Claude's proposal.
- **Method and parameters:** exactly the same definition as Bump_Generation (one-bin Gaussian centred on each bin, normalized to 1, μ̂ by Poisson likelihood with the background fixed, q0 = 2[NLL(0) − NLL(μ̂)], Z = sign(μ̂)·√q0), so that the judges' Z values are comparable to `true_z`. Solved with Newton's method (30 iterations), for all bins of all histos at the same time, with the physical bound background + μ·signal > 0.
- **Data:** 1,000 histos, with the true background.
- **Results:** deviation from `true_z`: mean 0.005, 99th percentile 0.11. Maximum deviation 1.8, only for deficits (Z < 0) in nearly empty bins: Bump_Generation's fitter lets background + μ·signal become negative (clipped at 10⁻¹²), which gives a larger |Z| than the physical bound. No effect on bumps. Speed: 30 s for 1,000 histos without a graphics card, much faster with one.
- **Conclusions:** the vectorized scan reproduces `true_z` for bumps.

### 2026-12-03 13:15 — Generating the stocks with Bump_Generation (without modifying it)
- **Status:** kept
- **Summary:** a script that uses Theresa's generator, without modifying it, to produce three separate sets of simulated spectra: one to learn, one to choose, one for the final exam.
- **Why:** three independent sets are needed. Training is for learning. Selection is for choosing the best networks and fitting the meta-judge. Test is for the final exam, only once, so that the reported number is not biased by our own choices.
- **Origin:** Claude's proposal; Leandro's constraint: modify nothing in Theresa's repository.
- **Method and parameters:** `generer_stocks.py` writes a copy of `config.yaml` into our folder (different seeds at both stages for each set, `percent_with_signal` = 0.5, the rest unchanged), then runs `sample_functions.py` and `generate.py` from the cloned repository. Theresa's repository is never modified (`git status` empty afterwards). Histos are zero-padded to 128 bins, with a mask, so they can be grouped into fixed-size batches (Bump_Generation produces between 30 and 99 bins).
- **Rejected alternatives:** writing our own generator (risk of drifting away from the publication); modifying Theresa's repository (forbidden).
- **Results:** ≈ 50 histos/s per core on the small server. GP background: ≈ 25 ms per histo per core, but **30 times slower** at first, because each process started several computation threads that got in each other's way. Fixed by forcing 1 thread per process.

### 2026-12-03 12:30 — System design: a jury of AIs (approximate time)
- **Status:** kept
- **Summary:** the overall plan: several neural networks and two classical methods examine each spectrum, and a "meta-judge" combines their opinions to decide whether there is a bump.
- **Why:** the goal is to do clearly better than the classical likelihood scan at finding a bump and measuring its significance, on the Bump_Generation data, by Wednesday 9 December. A single network has its blind spots; judges of different kinds make mistakes on different histos, and combining them corrects part of these errors.
- **Origin of each element:**
  - **Several AIs trained differently, keep the best and start again**: a lead given to Leandro. It was translated into *Population Based Training* (PBT): 16 networks per family, with different sizes, learning rates and regularizations. At each round, the worst copy the best with small variations.
  - **More and bigger networks than in the first challenge**: Leandro's request. Maximum size kept ≈ 2.4 M parameters (192 channels × 16 blocks). Beyond that, on histos of at most 128 bins, the risk of memorizing grows faster than the gain.
  - **Gaussian process**: the professor's lead ("a Gauss method"). The GP is used twice: as a classical judge (S_gp) and as an input to the J2 network.
  - **Keep several AIs as judges, with different methods**: Leandro's idea. Judges that make different mistakes correct each other; that is the principle of ensembles.
  - **A meta-judge that combines the judges**: Claude's proposal, in answer to Leandro's question "is the meta-judge also an AI?". It is a logistic regression with about twenty weights, deliberately small: it is fitted on the selection set (20,000 histos), and a big model would memorize it. Its weights can be read directly ("how much we trust each judge").
- **The judges kept and why:**
  - **J1** (counts → Z per bin): the approach of BumpNet, the paper Bump_Generation comes from. It is the "network" reference.
  - **J2** (counts + deviations from the GP background → Z): the network is given the GP's opinion, which it can correct.
  - **J3** (learns the background, then likelihood scan): the final Z is computed with the real statistical formula, so it is easier for a physicist to interpret.
  - **S_poly, S_gp** (classical scans, no learning): serve as a point of comparison and as additional judges.
- **Architecture choice:** 1D convolutional network, because a mass spectrum is a sequence of bins along a single axis, and a bump is a local pattern that convolutions detect well wherever it is. The convolutions are "dilated" (increasingly large gaps) so that each bin also sees the shape of the background across the whole histo. They are complemented by several filter sizes at the input (3, 5, 9, 15 bins).
- **Rejected alternatives (for lack of time before Wednesday):** a transformer (J4); generating the histos on the graphics card; tuning to the first challenge's data (see 13:30).
- **Evaluation data:** strict separation between training / selection / test (see 13:15). The reference is `true_z`, the scan with the **true** background: by the Neyman–Pearson lemma, it is the best possible test when the background is known, hence a theoretical limit.
