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
| **J4, J5, J6 "transformers"** | same as J2, J1 and J3 respectively | same as J2, J1 and J3, with attention (every bin compares itself with every other bin) instead of convolutions |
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

## Files made before the English translation (3 December 2026)

The scripts, options and output files were renamed from French to English on 3 December 2026
(e.g. `entrainer.py --famille J1` became `train.py --family J1`; mapping in `../LAB_NOTEBOOK.md`).
If you already have stocks or models from before, run this once, from `bump_hunt_v2/`, when no training is running:

```bash
python migrate_to_english.py            # shows what it would rename
python migrate_to_english.py --apply    # renames (stocks/entrainement.npz -> train.npz, modeles/ -> models/, J1_meilleur.pt -> J1_best.pt…)
```

## Getting the stocks without generating them

The stocks used in the lab notebook are published as the GitHub Release
[`stocks-v1`](https://github.com/Leandro526-c/Bachelor-AI-Lab/releases/tag/stocks-v1):
`entrainement.npz` (training, 2.1 GB), `selection.npz`, `test.npz` and their `*_infos.yaml` (settings and seeds).
They were made before the repository was translated to English, so they keep their French names: put them in
`bump_hunt_v2/stocks/`, run `python migrate_to_english.py --apply` (it renames `entrainement.npz` to `train.npz`),
and skip step 1 below.

## Running, in order

```bash
# 0. Full small-scale run (≈ 10 min): checks that everything works before launching the overnight runs
python generate_stocks.py --bumpgen ../../Bump_Generation --name train     --histos 20000 --backgrounds 2000 --seed 1 --cores 20
python generate_stocks.py --bumpgen ../../Bump_Generation --name selection --histos 2000  --backgrounds 2000 --seed 2 --cores 20
python generate_stocks.py --bumpgen ../../Bump_Generation --name test      --histos 2000  --backgrounds 2000 --seed 3 --cores 20
python add_backgrounds.py stocks/train.npz --cores 20
python add_backgrounds.py stocks/selection.npz --cores 20
python add_backgrounds.py stocks/test.npz --cores 20
python train.py --family J1 --rounds 5 --steps 200
python evaluate.py

# 1. The real stocks (≈ 1 h 30; size limited by RAM, see the lab notebook) — A DIFFERENT SEED PER STOCK
python generate_stocks.py --bumpgen ../../Bump_Generation --name train     --histos 2000000 --backgrounds 200000 --seed 1 --cores 20
python generate_stocks.py --bumpgen ../../Bump_Generation --name selection --histos 20000   --backgrounds 20000  --seed 2 --cores 20
python generate_stocks.py --bumpgen ../../Bump_Generation --name test      --histos 50000   --backgrounds 50000  --seed 3 --cores 20
python add_backgrounds.py stocks/train.npz --cores 20
python add_backgrounds.py stocks/selection.npz --cores 20
python add_backgrounds.py stocks/test.npz --cores 20

# 2. One model per family (check, ≈ 20 min each): look in the CSV log for when the AUC plateaus
python train.py --family J1 --population 1 --rounds 20 --steps 1000
python train.py --family J2 --population 1 --rounds 20 --steps 1000
python train.py --family J3 --population 1 --rounds 20 --steps 1000 --fresh_noise

# 3. The populations (≈ 7 h each for J1 and J2, ≈ 13 h for J3, whose score is computed on 2,000 selection histos instead of 4,000)
#    run_night.ps1 chains the steps after J1 by itself: powershell -ExecutionPolicy Bypass -File run_night.ps1
python train.py --family J1 --population 16 --rounds 40 --steps 1000
python train.py --family J2 --population 16 --rounds 40 --steps 1000
python train.py --family J3 --population 16 --rounds 40 --steps 1000 --fresh_noise --n_selection 2000
# Transformers (run_transformers.ps1 chains all six commands after J3): check, then population, for each
python train.py --family J4 --population 1  --rounds 20 --steps 1000
python train.py --family J4 --population 16 --rounds 40 --steps 1000
python train.py --family J5 --population 1  --rounds 20 --steps 1000
python train.py --family J5 --population 16 --rounds 40 --steps 1000
python train.py --family J6 --population 1  --rounds 20 --steps 1000 --fresh_noise --n_selection 2000
python train.py --family J6 --population 16 --rounds 40 --steps 1000 --fresh_noise --n_selection 2000
# If a population stops (crash, Windows restart), the same command with --resume continues after the last finished round.
# --init models/J3_best.pt starts a new population from a saved model (used once, see LAB_NOTEBOOK.md, 4 December).

# 4. Meta-judge + exam on the simulated test set (only once, at the end)
python old_scan.py stocks/test.npz --n 5000 --cores 20   # the old scan from the first challenge, for comparison (≈ 10 min)
python evaluate.py --jury lineages

# 5. Bonus: quick comparison with the 100 histos of the first challenge and the black box
python compare_real.py --training path/training.csv --black_box path/black_box.csv
```

Outputs: `models/` (networks + CSV logs of each round), `results/table.md` and
`results/results.json` (all the numbers), `figures/` (the images for the presentation).

## Orders of magnitude

Measured on the project's compute PC during the small-scale run of 3 December 2026 (specifications: "Hardware" section of `LAB_NOTEBOOK.md`).

| Step | Measurement | Consequence |
| --- | --- | --- |
| `generate_stocks.py` | ≈ 830 histos/s | 2 M histos in ≈ 40 min |
| `train.py` (192×16 network, batch 512) | ≈ 50 ms per step | 40,000 steps × 16 networks ≈ 7 h per family |
| RAM | ≈ 8 GB per million histos at peak (estimate) | 32 GB → 2 M histos at most |
| Vectorized likelihood scan | reproduces `true_z` (mean deviation 0.005) | ≈ 1,000× faster than Bump_Generation's loop |

## What we learned while building it (details in `../LAB_NOTEBOOK.md`)

- Bump_Generation backgrounds go up to 10⁶ events per bin: the slightest relative error in modelling
  the background becomes a fake bump. The classical scans (polynomial + edges, GP) top out around
  AUC 0.67, whereas the oracle (true background) is at ≈ 0.93. That is where the networks have room.
- For deficits (Z < 0) in nearly empty bins, Bump_Generation's `true_z` can exceed the physical
  bound (its fit lets background + signal become negative, clipped at 10⁻¹²). No effect on bumps (Z > 0).
