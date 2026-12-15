# Exoplanets, level 3: the hunt on the three most recent TESS sectors (Windows PowerShell).
# See LAB_NOTEBOOK.md, 15 December 2026.
#
#   1. hunt_sector.py: every 2-min star of the sector, streamed from the public AWS archive (download a chunk,
#      search, delete what has no candidate): BLS with SDE >= 7, views for every candidate (CPU only);
#   2. waits for level 2 (results_level2\summary.json), then hunt_score.py: jury + meta-judge, comparison with
#      the TOI table, the community TOIs and the SPOC detections; recovery of the sector's known TOIs;
#   3. vet_candidates.py: detailed checks and a vetting sheet for the 40 best NEW candidates of each sector.
# The hunt (step 1) can run while level 2 trains on the GPU: it only uses the processor.
#
# Start it from the exoplanets folder, after "git pull":
#   powershell -ExecutionPolicy Bypass -File run_level3.ps1
# Expected duration: ~1 h per sector (downloads ~20 GB per sector, deleted as it goes), ~15 min of vetting per sector.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs, data | Out-Null
$cores = [Math]::Max(1, [Environment]::ProcessorCount - 4)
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

foreach ($s in $sectors) {
    Step "l3_hunt_s$s" @("hunt_sector.py", "--sector", "$s", "--folder", "data\hunt", "--cores", "$cores")
}
while (-not (Test-Path results_level2\summary.json)) {
    Write-Host "$(Get-Date -Format 'HH:mm') waiting for level 2 (results_level2\summary.json)..."
    Start-Sleep -Seconds 300
}
foreach ($s in $sectors) {
    Step "l3_score_s$s" @("hunt_score.py", "--sector", "$s", "--folder", "data\hunt", "--toi", "data\toi.csv",
                          "--models", "models_vet", "--level2", "results_level2", "--out", "results_hunt")
    Step "l3_vet_s$s" @("vet_candidates.py", "--sector", "$s", "--folder", "data\hunt", "--results", "results_hunt", "--top", "40")
}
Write-Host "$(Get-Date -Format 'HH:mm') level 3 finished: see results_hunt\"
