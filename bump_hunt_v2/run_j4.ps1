# J4 (transformer) chain (Windows PowerShell), started while the J3 population is still running:
#   1. waits until the J3 population has finished (it writes its summary file at the very end);
#   2. single J4 network as a check (20 rounds x 1,000 steps, ~20-40 min);
#   3. J4 population (16 networks x 40 rounds x 1,000 steps).
# If the population stops (e.g. a Windows restart), continue it with:
#   python train.py --family J4 --population 16 --rounds 40 --steps 1000 --resume
#
# Start it from bump_hunt_v2, in a PowerShell window that stays open (don't click inside it):
#   powershell -ExecutionPolicy Bypass -File run_j4.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

Write-Host "$(Get-Date -Format 'HH:mm') waiting for the J3 population to finish..."
while (-not (Test-Path "models\J3_pop16_summary.json")) {
    Start-Sleep -Seconds 60
}
Start-Sleep -Seconds 30

Step "J4_pop1"  @("train.py", "--family", "J4", "--population", "1", "--rounds", "20", "--steps", "1000")
Step "J4_pop16" @("train.py", "--family", "J4", "--population", "16", "--rounds", "40", "--steps", "1000")

Write-Host "$(Get-Date -Format 'HH:mm') all done. Next: python evaluate.py"
