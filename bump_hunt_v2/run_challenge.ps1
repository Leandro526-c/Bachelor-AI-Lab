# Adapting the six judges to histos shaped like the first challenge's (Windows PowerShell).
# The 100 labelled histos of the first challenge have 30 to 197 bins and only ~200-4,400 events in the
# first bin (~10-50 in the last), whereas the networks learned on Bump_Generation's defaults (30-99 bins,
# up to 10^6 events). Out of that range they failed (meta-judge 52%, see LAB_NOTEBOOK.md, 6 December).
#
#   1. three new stocks from the official generator, with first-challenge-like settings
#      (Bump_Generation itself is not modified: only the settings file written next to the stock changes);
#   2. each judge J1-J6 starts from its best network (models\J?_best.pt) and is fine-tuned on them
#      (one network, 15 rounds x 1,000 steps); results go to models_challenge\, the original models stay untouched;
#   3. meta-judge + exam on the challenge-style test stock (results_challenge\), then the 100 real histos.
# The 100 real histos are used ONLY in the last step: nothing is tuned on them.
#
# Start it from bump_hunt_v2, in a PowerShell window that stays open (don't click inside it):
#   powershell -ExecutionPolicy Bypass -File run_challenge.ps1
# Expected duration: ~30 min for the stocks, then ~3 h of fine-tuning, then ~5 min.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null

$bumpgen = "..\..\Bump_Generation"
$realdir = "C:\Users\Leandro\Documents\CERN Golling"

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') FAILED: $name (see logs\$name.log). Stopping here."
        exit 1
    }
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

# 1. Stocks shaped like the first challenge (a different seed for each stock)
$shape = @("--nbins", "30", "200", "--y_min", "8", "60", "--y_max", "150", "5000",
           "--rescale_minimum", "0", "--pad", "200", "--cores", "20")
Step "challenge_gen_train"     (@("generate_stocks.py", "--bumpgen", $bumpgen, "--name", "challenge_train",     "--histos", "500000", "--backgrounds", "50000", "--seed", "21") + $shape)
Step "challenge_gen_selection" (@("generate_stocks.py", "--bumpgen", $bumpgen, "--name", "challenge_selection", "--histos", "20000",  "--backgrounds", "20000", "--seed", "22") + $shape)
Step "challenge_gen_test"      (@("generate_stocks.py", "--bumpgen", $bumpgen, "--name", "challenge_test",      "--histos", "20000",  "--backgrounds", "20000", "--seed", "23") + $shape)
foreach ($s in "train", "selection", "test") {
    Step "challenge_backgrounds_$s" @("add_backgrounds.py", "stocks\challenge_$s.npz", "--cores", "20")
}

# 2. Fine-tuning, starting from the best network of each family
$data = @("--train", "stocks\challenge_train.npz", "--selection", "stocks\challenge_selection.npz",
          "--population", "1", "--rounds", "15", "--steps", "1000", "--out", "models_challenge", "--finetune")
$bkg = @("--fresh_noise", "--n_selection", "2000")
Step "challenge_J1" (@("train.py", "--family", "J1", "--init", "models\J1_best.pt") + $data)
Step "challenge_J2" (@("train.py", "--family", "J2", "--init", "models\J2_best.pt") + $data)
Step "challenge_J3" (@("train.py", "--family", "J3", "--init", "models\J3_best.pt") + $data + $bkg)
Step "challenge_J4" (@("train.py", "--family", "J4", "--init", "models\J4_best.pt") + $data)
Step "challenge_J5" (@("train.py", "--family", "J5", "--init", "models\J5_best.pt") + $data)
Step "challenge_J6" (@("train.py", "--family", "J6", "--init", "models\J6_best.pt") + $data + $bkg)

# 3. Meta-judge and exam on the challenge-style test stock, then the 100 real histos and the black box
Step "challenge_evaluate" @("evaluate.py", "--selection", "stocks\challenge_selection.npz", "--test", "stocks\challenge_test.npz",
                            "--models", "models_challenge", "--out", "results_challenge", "--figures", "figures_challenge")
Step "challenge_compare_real" @("compare_real.py", "--training", "$realdir\training.csv", "--black_box", "$realdir\black_box.csv",
                                "--models", "models_challenge", "--results", "results_challenge")

Write-Host "$(Get-Date -Format 'HH:mm') all done. Results: results_challenge\table.md and logs\challenge_compare_real.log"
