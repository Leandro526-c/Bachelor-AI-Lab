# Multi-sector ("stacked") search with the multiverse meta-judge (plan chosen by Leandro on 16 Dec).
# 1. star list: SPOC 2-min stars with >= MinSectors sectors, random order (stack_targets.csv is committed for
#    MinSectors = 8: 37,401 stars from sectors 1-109; it is rebuilt from the public S3 listing only if missing);
# 2. search on all sectors of each star (stack_search.py), stopped after Hours hours (restartable: stars already
#    done are skipped next time); light curves are streamed and deleted, nothing large stays on disk;
# 3. jury: meta-judge on the stacked view + multiverse score (sum of per-sector log-odds), catalogue matching,
#    automatic verdicts -> results_stack\candidates.csv.
# At the end only results_stack\signals.csv, candidates.csv, stars_done.csv are committed (views stay local,
# they are git-ignored). If run_more_sectors.ps1 is still running, use fewer threads (e.g. -Threads 6).
param([int]$Threads = 10, [int]$MinSectors = 8, [double]$Hours = 12)
Set-Location $PSScriptRoot
$start = Get-Date
Write-Host "stack search started $start, threads $Threads, min sectors $MinSectors, budget $Hours h"
if (-not (Test-Path stack_targets.csv)) { python stack_search.py --make_targets --min_sectors $MinSectors }
python stack_search.py --targets stack_targets.csv --out results_stack --threads $Threads --hours $Hours
python stack_search.py --score --out results_stack --models models_vet --level2 results_level2 --toi data/toi.csv --ctoi data/ctoi.csv --known_planets data/known_planets.csv
Write-Host "finished $(Get-Date) (started $start)"
