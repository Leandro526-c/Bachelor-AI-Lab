# Populations on the first-challenge-like stocks (Windows PowerShell), Sunday night 6 -> Monday 7 December.
# The adapted judges of run_challenge.ps1 are single networks fine-tuned for 15 rounds. Here, J4, J3 and J2
# (the judges the challenge meta-judge relies on most, in that order) each get a population of 16 networks
# started from their adapted network (models_challenge\J?_best.pt), with varied learning rates.
# A network replaces models_challenge\J?_best.pt only if it beats it on the challenge selection set.
#
# 12 rounds instead of 40: these histos are longer (up to 200 bins), so a round is slower, and everything
# must be finished on Monday around noon. If time runs short, J2 (last) can be stopped with Ctrl+C:
# its best network so far is already saved.
# If a population stops (e.g. a restart), continue it with the same command plus --resume (without --init).
#
# Start it from bump_hunt_v2, in a PowerShell window that stays open (don't click inside it):
#   powershell -ExecutionPolicy Bypass -File run_challenge_pop.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') FAILED: $name (see logs\$name.log). Going on with the next one."
    }
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

$data = @("--train", "stocks\challenge_train.npz", "--selection", "stocks\challenge_selection.npz",
          "--population", "16", "--rounds", "12", "--steps", "1000", "--out", "models_challenge")
$bkg = @("--fresh_noise", "--n_selection", "2000")

Step "challenge_J4_pop16" (@("train.py", "--family", "J4", "--init", "models_challenge\J4_best.pt") + $data)
Step "challenge_J3_pop16" (@("train.py", "--family", "J3", "--init", "models_challenge\J3_best.pt") + $data + $bkg)
Step "challenge_J2_pop16" (@("train.py", "--family", "J2", "--init", "models_challenge\J2_best.pt") + $data)

Write-Host "$(Get-Date -Format 'HH:mm') all done. Next (after git pull): the evaluation commands sent by Claude."
