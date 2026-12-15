# Exoplanets, ultra-short-period track (P < 0.5 day): jury, exams and hunt on sectors 109-107 (Windows PowerShell).
# See LAB_NOTEBOOK.md, 15 December 2026.
#
#   1. training stocks with --usp: injected planets and binaries at 0.15-0.55 d, contact binaries, pulsating
#      stars, real search peaks (3,000 training stars and 600 validation stars of the level-2 pool);
#   2. real exams: decided TOIs with P < 0.55 d (confirmed planets vs false positives / false alarms) and the
#      USP search on the 1,048 sector-1 stars of level 1;
#   3. the six judges of level 2 (models_vet) fine-tuned on the USP stock -> models_usp, then meta-judge and
#      exams -> results_usp;
#   4. hunt: USP search on every 2-min star of sectors 109, 108, 107 (streamed, SDE >= 7) -> data\hunt_usp,
#      jury + catalogue cross-match -> results_usp_hunt, vetting of every new jury-approved signal (--usp).
#
# Start it from the exoplanets folder, after "git pull":
#   powershell -ExecutionPolicy Bypass -File run_usp.ps1
# Expected duration: ~1 h of stocks and exams, ~10 min of training, ~1 h 15 per sector of hunt, ~1 h of vetting.
# Every step is skipped if its output already exists, so the script can simply be restarted after an interruption.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs, data, stocks | Out-Null
$cores = [Math]::Max(1, [Environment]::ProcessorCount - 2)
$sectors = @(109, 108, 107)

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') FAILED: $name (see logs\$name.log). Stopping here."
        exit 1
    }
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

foreach ($f in "data\toi.csv", "data\pool_train.txt", "data\pool_val.txt", "data\sector1_files.txt", "models_vet\J1_init.pt") {
    if (-not (Test-Path $f)) { Write-Host "missing $f (made by run_level2.ps1). Stopping."; exit 1 }
}

# 1. Stocks
if (-not (Test-Path data\usp_pool_train.txt)) {
    Get-Content data\pool_train.txt -TotalCount 3000 | Set-Content data\usp_pool_train.txt
    Get-Content data\pool_val.txt -TotalCount 600 | Set-Content data\usp_pool_val.txt
}
if (-not (Test-Path stocks\usp_train.npz)) { Step "usp_stock_train" @("make_stock.py", "--usp", "--files", "data\usp_pool_train.txt", "--out", "stocks\usp_train.npz", "--seed", "11", "--cores", "$cores") }
if (-not (Test-Path stocks\usp_val.npz))   { Step "usp_stock_val"   @("make_stock.py", "--usp", "--files", "data\usp_pool_val.txt",   "--out", "stocks\usp_val.npz",   "--seed", "12", "--cores", "$cores") }

# 2. Real exams
if (-not (Test-Path stocks\usp_toi_test.npz)) { Step "usp_toi_test" @("make_toi_test.py", "--usp", "--toi", "data\toi.csv", "--folder", "data\toi_lc", "--out", "stocks\usp_toi_test.npz", "--cores", "$cores") }
if (-not (Test-Path stocks\usp_sector1_candidates.npz)) {
    Step "usp_sector1_candidates" @("make_candidates.py", "--usp", "--files", "data\sector1_files.txt", "--out", "stocks\usp_sector1_candidates.npz", "--sde_min", "7", "--cores", "$cores")
}

# 3. Fine-tune the six judges, then meta-judge and exams
$data = @("--train", "stocks\usp_train.npz", "--val", "stocks\usp_val.npz", "--out", "models_usp", "--epochs", "15")
foreach ($f in "J1", "J2", "J3", "J4", "J5", "J6") {
    if (-not (Test-Path "models_usp\${f}_init.pt")) {
        Step "usp_train_$f" (@("train_vetter.py", "--family", $f, "--init", "models_vet\${f}_init.pt") + $data)
    }
}
if (-not (Test-Path results_usp\summary.json)) {
    Step "usp_evaluate" @("evaluate_vetter.py", "--usp", "--models", "models_usp", "--val", "stocks\usp_val.npz",
                          "--toi_test", "stocks\usp_toi_test.npz", "--sector1", "stocks\usp_sector1_candidates.npz",
                          "--level1", "results_level1", "--out", "results_usp")
}

# 4. Hunt, scoring, vetting
foreach ($s in $sectors) {
    Step "usp_hunt_s$s" @("hunt_sector.py", "--usp", "--sector", "$s", "--folder", "data\hunt_usp", "--cores", "$cores")
    Step "usp_score_s$s" @("hunt_score.py", "--sector", "$s", "--folder", "data\hunt_usp", "--toi", "data\toi.csv",
                           "--models", "models_usp", "--level2", "results_usp", "--out", "results_usp_hunt", "--ref_period", "0", "0.55")
    Step "usp_vet_s$s" @("vet_candidates.py", "--usp", "--sector", "$s", "--folder", "data\hunt_usp", "--results", "results_usp_hunt",
                         "--top", "1000", "--suffix", "_all")
}
Write-Host "$(Get-Date -Format 'HH:mm') USP track finished: see results_usp\ and results_usp_hunt\"
