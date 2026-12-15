# Exoplanets, level 2: teaching the six judges to tell planets from impostors (Windows PowerShell).
# See LAB_NOTEBOOK.md, 15 December 2026.
#
#   1. official TOI table (to keep TOI hosts OUT of the training pool, and for the real exam);
#   2. pool of 8,000 random real stars from sectors 2-5 (not the test sector 1), downloaded (~16 GB);
#   3. training / validation stocks: injected planets and binaries + real BLS peaks, folded into views;
#   4. real exams: decided TOIs (confirmed planets vs false positives) and the sector-1 candidates (SDE >= 7);
#   5. the six judges start from the turn-on models (models_turnon) and are trained on the stock,
#      plus J1 and J4 trained from scratch (same architecture) to see whether the bump-hunt training helps;
#   6. meta-judge and exams -> results_level2\
#
# Start it from the exoplanets folder, after "git pull", in a PowerShell window that stays open:
#   powershell -ExecutionPolicy Bypass -File run_level2.ps1
# Expected duration: ~40 min of downloads and stocks, ~1-2 h of training, ~10 min of exams.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs, data, stocks | Out-Null
$cores = [Math]::Max(1, [Environment]::ProcessorCount - 2)

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') FAILED: $name (see logs\$name.log). Stopping here."
        exit 1
    }
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

# 1-2. TOI table, star pool
if (-not (Test-Path data\toi.csv)) { Step "l2_toi" @("download_toi.py", "data\toi.csv") }
if (-not (Test-Path data\pool_train.txt)) {
    Step "l2_pool" @("make_pool.py", "--sectors", "2", "3", "4", "5", "--n", "8000", "--toi", "data\toi.csv",
                     "--folder", "data\pool", "--out", "data\pool")
}

# 3. Stocks (different seeds)
if (-not (Test-Path stocks\vet_train.npz)) { Step "l2_stock_train" @("make_stock.py", "--files", "data\pool_train.txt", "--out", "stocks\vet_train.npz", "--seed", "1", "--cores", "$cores") }
if (-not (Test-Path stocks\vet_val.npz))   { Step "l2_stock_val"   @("make_stock.py", "--files", "data\pool_val.txt",   "--out", "stocks\vet_val.npz",   "--seed", "2", "--cores", "$cores") }

# 4. Real exams
if (-not (Test-Path stocks\toi_test.npz)) { Step "l2_toi_test" @("make_toi_test.py", "--toi", "data\toi.csv", "--folder", "data\toi_lc", "--out", "stocks\toi_test.npz", "--cores", "$cores") }
if (-not (Test-Path stocks\sector1_candidates.npz)) {
    Step "l2_sector1_download" @("get_level1_stars.py", "data\sector1", "data\sector1_files.txt")
    Step "l2_sector1_candidates" @("make_candidates.py", "--files", "data\sector1_files.txt", "--out", "stocks\sector1_candidates.npz", "--sde_min", "7", "--cores", "$cores")
}

# 5. Training: the six judges from the turn-on models, then J1 and J4 from scratch
$data = @("--train", "stocks\vet_train.npz", "--val", "stocks\vet_val.npz", "--out", "models_vet", "--epochs", "30")
foreach ($f in "J1", "J2", "J3", "J4", "J5", "J6") {
    if (-not (Test-Path "models_vet\${f}_init.pt")) {
        Step "l2_train_${f}_init" (@("train_vetter.py", "--family", $f, "--init", "..\bump_hunt_v2\models_turnon\${f}_best.pt") + $data)
    }
}
foreach ($f in "J1", "J4") {
    if (-not (Test-Path "models_vet\${f}_scratch.pt")) {
        Step "l2_train_${f}_scratch" (@("train_vetter.py", "--family", $f, "--init", "..\bump_hunt_v2\models_turnon\${f}_best.pt", "--scratch") + $data)
    }
}

# 6. Meta-judge and exams
Step "l2_evaluate" @("evaluate_vetter.py", "--models", "models_vet", "--val", "stocks\vet_val.npz", "--toi_test", "stocks\toi_test.npz",
                     "--sector1", "stocks\sector1_candidates.npz", "--level1", "results_level1", "--out", "results_level2")
Write-Host "$(Get-Date -Format 'HH:mm') level 2 finished: see results_level2\summary.json"
