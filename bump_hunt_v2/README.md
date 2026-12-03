# Bump Hunt v2: a jury of AIs on Bump_Generation data

Goal: detect a bump in a mass spectrum **and** predict its significance Z bin by bin, on data from the
official generator [Bump_Generation](https://github.com/theresa-reisch/Bump_Generation)
(the "new publication" that corrects the first challenge). The reference is `true_z`, the likelihood
scan computed with the **true** background: it is the theoretical limit (Neyman–Pearson).

Theresa's repository is **never modified**: we clone it next to this one and our scripts call it.

## The system

| Judge | What it sees | What it learns |
| --- | --- | --- |
| **J1 "BumpNet"** | the counts | `true_z` in each bin |
| **J2 "network + GP"** | counts + pulls of a Gaussian-process background | `true_z` in each bin |
| **J3 "learned background"** | counts + pulls of a polynomial background | the smooth **background**, then likelihood scan → Z |
| **S_poly**, **S_gp** | the counts | nothing: classical scans (polynomial + edge terms, or GP background) |
| **meta-judge** | max Z, position and width of each judge's peak + agreement between judges | logistic regression (~20 weights) |

Each network family can be trained as an **evolutionary population** (Population Based Training):
16 networks with varied architectures; the worst copy the best at each round.

## Installation (Windows, once, in PowerShell)

```powershell
# 1. Install Git, then CLOSE and reopen PowerShell
winget install --id Git.Git -e

# 2. A working folder, with both repositories side by side
cd ~
mkdir CERN
cd CERN
git clone https://github.com/Leandro526-c/Bachelor-AI-Lab.git        # this repository (a GitHub sign-in window may open)
git clone https://github.com/theresa-reisch/Bump_Generation.git      # Theresa's, read-only

# 3. The libraries, in the Python where PyTorch + CUDA already works
cd Bachelor-AI-Lab\bump_hunt_v2
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
pip install -r requirements.txt
```

If the check line doesn't print `True`, install PyTorch with CUDA using the exact command from
https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA). On the following days: `cd ~\CERN\Bachelor-AI-Lab`,
then `git pull` to get the updates.

Run everything **in a terminal**, not in Jupyter (Windows multiprocessing doesn't work well with notebooks).

## Getting the stocks without generating them

The stocks used in the lab notebook are published as the GitHub Release
[`stocks-v1`](https://github.com/Leandro526-c/Bachelor-AI-Lab/releases/tag/stocks-v1):
`entrainement.npz` (training, 2.1 GB), `selection.npz`, `test.npz` and their `*_infos.yaml` (settings and seeds).
Put them in `bump_hunt_v2/stocks/` and skip step 1 below.

## Running, in order

```bash
# 0. Full small-scale run (≈ 10 min): checks that everything works before launching the overnight runs
python generer_stocks.py --bumpgen ../../Bump_Generation --nom entrainement --histos 20000 --fonds 2000 --seed 1 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom selection    --histos 2000  --fonds 2000 --seed 2 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom test         --histos 2000  --fonds 2000 --seed 3 --coeurs 20
python ajouter_fonds.py stocks/entrainement.npz --coeurs 20
python ajouter_fonds.py stocks/selection.npz --coeurs 20
python ajouter_fonds.py stocks/test.npz --coeurs 20
python entrainer.py --famille J1 --tours 5 --pas 200
python evaluer.py

# 1. The real stocks (≈ 1 h 30; size limited by RAM, see the lab notebook) — A DIFFERENT SEED PER STOCK
python generer_stocks.py --bumpgen ../../Bump_Generation --nom entrainement --histos 2000000 --fonds 200000 --seed 1 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom selection    --histos 20000   --fonds 20000  --seed 2 --coeurs 20
python generer_stocks.py --bumpgen ../../Bump_Generation --nom test         --histos 50000   --fonds 50000  --seed 3 --coeurs 20
python ajouter_fonds.py stocks/entrainement.npz --coeurs 20
python ajouter_fonds.py stocks/selection.npz --coeurs 20
python ajouter_fonds.py stocks/test.npz --coeurs 20

# 2. One model per family (check, ≈ 20 min each): look in the CSV log for when the AUC plateaus
python entrainer.py --famille J1 --population 1 --tours 20 --pas 1000
python entrainer.py --famille J2 --population 1 --tours 20 --pas 1000
python entrainer.py --famille J3 --population 1 --tours 20 --pas 1000 --refluctuer

# 3. The populations (≈ 7 h each for J1 and J2; J3 settings to be revised, see the lab notebook)
python entrainer.py --famille J1 --population 16 --tours 40 --pas 1000
python entrainer.py --famille J2 --population 16 --tours 40 --pas 1000
python entrainer.py --famille J3 --population 16 --tours 40 --pas 1000 --refluctuer

# 4. Meta-judge + exam on the simulated test set (only once, at the end)
python ancien_scan.py stocks/test.npz --n 5000 --coeurs 20   # the old scan from the first challenge, for comparison (≈ 10 min)
python evaluer.py --jury lignees

# 5. Bonus: quick comparison with the 100 histos of the first challenge and the black box
python comparer_vrais.py --training path/training.csv --black_box path/black_box.csv
```

Outputs: `modeles/` (networks + CSV logs of each round), `resultats/tableau.md` and
`resultats/resultats.json` (all the numbers), `figures/` (the images for the presentation).

## Orders of magnitude

Measured on the project's compute PC during the small-scale run of 3 December 2026 (specifications: "Hardware" section of `CAHIER_DE_LABO.md`).

| Step | Measurement | Consequence |
| --- | --- | --- |
| `generer_stocks.py` | ≈ 830 histos/s | 2 M histos in ≈ 40 min |
| `entrainer.py` (192×16 network, batch 512) | ≈ 50 ms per step | 40,000 steps × 16 networks ≈ 7 h per family |
| RAM | ≈ 8 GB per million histos at peak (estimate) | 32 GB → 2 M histos at most |
| Vectorized likelihood scan | reproduces `true_z` (mean deviation 0.005) | ≈ 1,000× faster than Bump_Generation's loop |

## What we learned while building it (details in `../CAHIER_DE_LABO.md`)

- Bump_Generation backgrounds go up to 10⁶ events per bin: the slightest relative error in modelling
  the background becomes a fake bump. The classical scans (polynomial + edges, GP) top out around
  AUC 0.67, whereas the oracle (true background) is at ≈ 0.93. That is where the networks have room.
- For deficits (Z < 0) in nearly empty bins, Bump_Generation's `true_z` can exceed the physical
  bound (its fit lets background + signal become negative, clipped at 10⁻¹²). No effect on bumps (Z > 0).
