# Transformer chain (Windows PowerShell), started while the J3 population is still running:
#   1. waits until the J3 population has finished (it writes its summary file at the very end);
#   2. for J4, J5 and J6 in turn: a single network as a check (20 rounds x 1,000 steps),
#      then the population (16 networks x 40 rounds x 1,000 steps).
#      J6 learns the background like J3, so it gets the same settings: --fresh_noise --n_selection 2000.
# If a population stops (e.g. a Windows restart), continue it by hand with the same command plus --resume,
# e.g.  python train.py --family J5 --population 16 --rounds 40 --steps 1000 --resume
#
# Start it from bump_hunt_v2, in a PowerShell window that stays open (don't click inside it):
#   powershell -ExecutionPolicy Bypass -File run_transformers.ps1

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

$check = @("--population", "1", "--rounds", "20", "--steps", "1000")
$pop = @("--population", "16", "--rounds", "40", "--steps", "1000")
$j6 = @("--fresh_noise", "--n_selection", "2000")

Step "J4_pop1"  (@("train.py", "--family", "J4") + $check)
Step "J4_pop16" (@("train.py", "--family", "J4") + $pop)
Step "J5_pop1"  (@("train.py", "--family", "J5") + $check)
Step "J5_pop16" (@("train.py", "--family", "J5") + $pop)
Step "J6_pop1"  (@("train.py", "--family", "J6") + $check + $j6)
Step "J6_pop16" (@("train.py", "--family", "J6") + $pop + $j6)

Write-Host "$(Get-Date -Format 'HH:mm') all done. Next: python evaluate.py"
