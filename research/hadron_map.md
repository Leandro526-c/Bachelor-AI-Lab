# Map: hadrons seen and not yet seen, and what public data could add

Written 2026-12-14 (Zurich). Purpose: find places where a "particle that was there but nobody noticed" is
realistic, i.e. Standard Model hadrons (bound states of quarks) predicted but not yet observed, in channels that
the public data can reach. Every entry below was checked against the sources linked; anything not checked is
marked **to verify**.

## 1. What the LHC has found so far

- 88 new hadrons by 4 December 2026, 78 of them by LHCb ([Koppenburg's list](http://www.koppenburg.ch/particles.html)).
- LHCb has a dedicated detector to tell pions, kaons and protons apart; CMS and ATLAS do not. That is why
  CMS and ATLAS discoveries are almost all in channels with **muons** (J/psi, Upsilon, B_c → J/psi pi):

| hadron | experiment, year | channel used (from the discovery papers) |
| --- | --- | --- |
| chi_b(3P) | ATLAS 2011 | Upsilon + photon |
| Xi_b(5945)0 | CMS 2012 | Xi_b- pi+, with Xi_b- → J/psi Xi- |
| chi_c1(4140) | CMS 2013 | J/psi phi (from B decays) |
| B_c(2S)+ | ATLAS 2014, CMS 2019 | B_c+ pi+ pi-, with B_c+ → J/psi pi+ |
| chi_b1(3P), chi_b2(3P) separated | CMS 2018 | Upsilon(3S) + photon |
| Xi_b(6100)- | CMS 2021 | Xi_b- pi+ pi- |
| T_cc̄cc̄(6600) | CMS 2023 | J/psi J/psi (4 muons) |
| T_cc̄cc̄(7100) | CMS 2026 | J/psi J/psi (4 muons) |
| B_c*+ | ATLAS 2026 | B_c+ + soft photon |

(Channels are from memory of the papers and the list's notes: **to verify** against each paper before quoting.)

Recent LHCb discoveries of predicted states: Xi_cc+ (April 2026) and Omega_cc+ (September 2026), both doubly
charmed baryons predicted for decades. B_c*+ (ATLAS, May 2026) was one of the last ground states missing.

## 2. Predicted, not yet observed (Standard Model)

| family | status | public-data reach |
| --- | --- | --- |
| Doubly heavy baryons with a b quark (Xi_bc, Omega_bc, Xi_bb) | not observed; LHCb searches so far negative (**to verify** latest) | very hard: complex decays, needs hadron identification → LHCb territory |
| Triply heavy baryons (Omega_ccc, Omega_bbb) | not observed | out of reach (tiny production) |
| Fully bottom tetraquark bb̄bb̄ (near Upsilon-Upsilon threshold, 18–19 GeV) | no evidence; CMS and LHCb searched Upsilon(1S) mu mu / Upsilon Upsilon, no signal ([Ortega et al. 2026](https://arxiv.org/pdf/2603.05311)) | 4 muons: reachable, but CMS already searched with 2016 data, so open data would repeat it |
| bc b̄c̄ tetraquarks (mass region of J/psi + Upsilon, ≈ 12.6 GeV and above) | nothing observed ([Atangana Likéné, …, Golling 2026, PRD 114, 034025](https://arxiv.org/pdf/2608.14154)) | 4 muons: reachable (see section 3) |
| More fully charmed states (X(7200)/X(7300) region, J/psi psi(2S)) | X(7200) "enhanced evidence" in a combined LHCb-ATLAS-CMS analysis ([arXiv:2604.18061](https://arxiv.org/html/2604.18061)); ATLAS structures in J/psi psi(2S) | 4 muons: reachable, but the experiments have far more data |

## 3. The most promising gap for this project: the J/psi + Upsilon mass spectrum

- LHCb **observed** associated J/psi + Upsilon(1S) production at 13 TeV with 4 fb⁻¹ (7.9 sigma; Upsilon(2S): 4.9 sigma)
  and measured cross-sections ([arXiv:2305.15580](https://arxiv.org/abs/2305.15580)); the abstract says nothing
  about a resonance search in the J/psi Upsilon mass spectrum.
- The fully-heavy tetraquark study co-signed by T. Golling (Geneva) lists J/psi Upsilon thresholds for bc b̄c̄
  states but cites **no experimental J/psi Upsilon resonance search**.
- No such search was found in a first literature check (**to verify** carefully: CMS/ATLAS notes, conference talks).
- Why it fits: final state = 4 muons, which CMS 2016 Open Data NanoAOD contains (muons only, no tracks needed);
  the bump hunter can scan the J/psi Upsilon spectrum; a classical fit gives the significance.
- Honest expectations: few events (LHCb saw a few hundred J/psi-Upsilon(1S) pairs in 4 fb⁻¹, **to verify**;
  CMS 2016 open data is about half of 2016, i.e. roughly 15–20 fb⁻¹, **to verify**), so the most likely outcome
  is "no significant structure" and a first look / upper limit. Still a result nobody has published, if the check holds.

## 4. Public data available

- CMS Open Data: 2016 13 TeV proton data, about half of the 2016 sample, released April 2024, NanoAOD and MiniAOD,
  more than 70 TB of collision data ([CERN Open Science](https://openscience.web.cern.ch/node/441)); NanoAOD
  exists for 2016 and later, e.g. DoubleMuon Run2016H ([guide](https://opendata.cern.ch/docs/cms-getting-started-nanoaod)).
- Earlier: 2010–2012 and 2015 releases; the 100,000-event 2011 dimuon sample used on 14 December (record 545).
- Access: downloads must run on the compute PC (the cloud session's network does not reach opendata.cern.ch).

## 5. Proposed order

1. Ask the professor (and, if relevant, the Geneva authors) whether a J/psi Upsilon search is already planned
   in their group: we must not duplicate or pre-empt it.
2. Warm-up on real 4-muon data: rebuild the J/psi J/psi spectrum from 2016 NanoAOD and check that the known
   structures (X(6600), X(6900)) appear at the right place, with the expected size for this smaller data set.
3. Then the J/psi Upsilon spectrum, analysis choices written in the lab notebook before looking (blind).
