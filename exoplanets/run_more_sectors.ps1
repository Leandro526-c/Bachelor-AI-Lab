# Exoplanets: hunt on more TESS sectors with the existing chain (Windows PowerShell).
# See LAB_NOTEBOOK.md, 15 December 2026 (USP track results, 22:25).
#
# For each sector, two tracks, both with the judges already trained (nothing is retrained):
#   normal track (P 0.5-13.5 d): hunt_sector.py -> data\hunt, hunt_score.py with models_vet / results_level2
#                                -> results_hunt, vet_candidates.py on every new jury-approved signal;
#   USP track (P < 0.55 d):      hunt_sector.py --usp -> data\hunt_usp, hunt_score.py with models_usp / results_usp
#                                -> results_usp_hunt, vet_candidates.py --usp on every new jury-approved signal.
# The vetting includes check 10 (dip only every k-th orbit), added after the hunt of sectors 107-109.
#
# Start it from the exoplanets folder, after "git pull":
#   powershell -ExecutionPolicy Bypass -File run_more_sectors.ps1                  (sectors 106, 105, 104, both tracks)
#   powershell -ExecutionPolicy Bypass -File run_more_sectors.ps1 -Sectors 103,102 -Tracks normal
# Expected duration per sector (measured on 15 Dec): normal track ~30 min of hunt + ~40 min of vetting,
# USP track ~2 h of hunt (longer when the public archive is slow) + ~25 min of vetting.
# Every step is skipped if its output already exists, so the script can simply be restarted after an interruption.

param(
    [int[]]$Sectors = @(106, 105, 104),
    [ValidateSet("both", "normal", "usp")][string]$Tracks = "both"
)

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs, data, results_hunt, results_usp_hunt | Out-Null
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

foreach ($f in "data\toi.csv", "models_vet\J1_init.pt", "results_level2\meta_judge.npz", "models_usp\J1_init.pt", "results_usp\meta_judge.npz") {
    if (-not (Test-Path $f)) { Write-Host "missing $f (made by run_level2.ps1 / run_usp.ps1). Stopping."; exit 1 }
}

foreach ($s in $Sectors) {
    $tag = "s{0:D4}" -f $s
    if ($Tracks -ne "usp") {
        if (-not (Test-Path "data\hunt\$tag\candidates.npz")) {
            Step "more_hunt_$tag" @("hunt_sector.py", "--sector", "$s", "--folder", "data\hunt", "--cores", "$cores")
        }
        if (-not (Test-Path "results_hunt\${tag}_summary.json")) {
            Step "more_score_$tag" @("hunt_score.py", "--sector", "$s", "--folder", "data\hunt", "--toi", "data\toi.csv",
                                     "--models", "models_vet", "--level2", "results_level2", "--out", "results_hunt")
        }
        if (-not (Test-Path "results_hunt\${tag}_vetted_all.csv")) {
            Step "more_vet_$tag" @("vet_candidates.py", "--sector", "$s", "--folder", "data\hunt", "--results", "results_hunt",
                                   "--top", "1000", "--suffix", "_all")
        }
    }
    if ($Tracks -ne "normal") {
        if (-not (Test-Path "data\hunt_usp\$tag\candidates.npz")) {
            Step "more_usp_hunt_$tag" @("hunt_sector.py", "--usp", "--sector", "$s", "--folder", "data\hunt_usp", "--cores", "$cores")
        }
        if (-not (Test-Path "results_usp_hunt\${tag}_summary.json")) {
            Step "more_usp_score_$tag" @("hunt_score.py", "--sector", "$s", "--folder", "data\hunt_usp", "--toi", "data\toi.csv",
                                         "--models", "models_usp", "--level2", "results_usp", "--out", "results_usp_hunt",
                                         "--ref_period", "0", "0.55")
        }
        if (-not (Test-Path "results_usp_hunt\${tag}_vetted_all.csv")) {
            Step "more_usp_vet_$tag" @("vet_candidates.py", "--usp", "--sector", "$s", "--folder", "data\hunt_usp",
                                       "--results", "results_usp_hunt", "--top", "1000", "--suffix", "_all")
        }
    }
    Write-Host "$(Get-Date -Format 'HH:mm') sector $s finished"
}
Write-Host "$(Get-Date -Format 'HH:mm') all sectors finished: see results_hunt\ and results_usp_hunt\"
