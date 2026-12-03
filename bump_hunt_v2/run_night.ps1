# Overnight chain (Windows PowerShell), started while the J1 population is still running:
#   1. waits until the J1 population has finished (it writes its summary file at the very end);
#   2. renames the files made before the English translation (migrate_to_english.py);
#   3. old scan of the first challenge on 5,000 test histos (CPU only, ~10 min);
#   4. J2 population (~8 h), then J3 population (~13 h, fewer selection histos per score, see LAB_NOTEBOOK.md).
# Each step writes its output to logs\. If one step fails, the next ones still run.
#
# Start it from bump_hunt_v2, in a PowerShell window that stays open:
#   powershell -ExecutionPolicy Bypass -File run_night.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

Write-Host "$(Get-Date -Format 'HH:mm') waiting for the J1 population to finish..."
while (-not (Test-Path "modeles\J1_pop16_resume.json") -and -not (Test-Path "models\J1_pop16_summary.json")) {
    Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 30   # let J1 finish writing its last files

Step "migrate"  @("migrate_to_english.py", "--apply")
Step "old_scan" @("old_scan.py", "stocks/test.npz", "--n", "5000", "--cores", "20")
Step "J2_pop16" @("train.py", "--family", "J2", "--population", "16", "--rounds", "40", "--steps", "1000")
Step "J3_pop16" @("train.py", "--family", "J3", "--population", "16", "--rounds", "40", "--steps", "1000", "--fresh_noise", "--n_selection", "2000")

Write-Host "$(Get-Date -Format 'HH:mm') all done. Next: python evaluate.py --jury lineages"
