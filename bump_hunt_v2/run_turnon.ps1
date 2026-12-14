# Teaching the six judges backgrounds that RISE before they fall (trigger / acceptance turn-on), then
# redoing the real-data test on the CMS dimuon spectrum (Windows PowerShell). See LAB_NOTEBOOK.md, 14 December.
#
#   1. turn-on stocks: add_turnons.py bends the background of half of the histos of the challenge-style stocks
#      (Bump_Generation's output; Bump_Generation itself is not modified), recomputes mu and true_z;
#   2. classical backgrounds (poly, GP) for the new stocks;
#   3. each judge starts from its adapted network (models_challenge\J?_best.pt) and is fine-tuned on the new
#      stocks (one network, 15 rounds x 1,000 steps, as for the challenge adaptation) -> models_turnon\;
#   4. meta-judge + exam on the turn-on test stock (results_turnon\), and a no-regression check of the new
#      judges on the plain challenge-style stocks (results_turnon_on_challenge\);
#   5. the real CMS spectrum again, with the new jury and the old scan (results_real_turnon\).
# The real spectrum is used ONLY in the last step: nothing is tuned on it.
#
# Start it from bump_hunt_v2, after "git pull", in a PowerShell window that stays open (don't click inside it):
#   powershell -ExecutionPolicy Bypass -File run_turnon.ps1
# Expected duration: ~20 min for the stocks, ~2 h 20 of fine-tuning, ~15 min for the exams and the real spectrum.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null

function Step($name, $arguments) {
    Write-Host "$(Get-Date -Format 'HH:mm') start: $name"
    python -u @arguments 2>&1 | Tee-Object -FilePath "logs\$name.log"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') FAILED: $name (see logs\$name.log). Stopping here."
        exit 1
    }
    Write-Host "$(Get-Date -Format 'HH:mm') end: $name"
}

# 1-2. Turn-on stocks (a different seed for each stock) and their classical backgrounds
Step "turnon_gen_train"     @("add_turnons.py", "stocks\challenge_train.npz",     "stocks\turnon_train.npz",     "--fraction", "0.5", "--seed", "31")
Step "turnon_gen_selection" @("add_turnons.py", "stocks\challenge_selection.npz", "stocks\turnon_selection.npz", "--fraction", "0.5", "--seed", "32")
Step "turnon_gen_test"      @("add_turnons.py", "stocks\challenge_test.npz",      "stocks\turnon_test.npz",      "--fraction", "0.5", "--seed", "33")
foreach ($s in "train", "selection", "test") {
    Step "turnon_backgrounds_$s" @("add_backgrounds.py", "stocks\turnon_$s.npz", "--cores", "20")
}

# 3. Fine-tuning, starting from the adapted network of each family
$data = @("--train", "stocks\turnon_train.npz", "--selection", "stocks\turnon_selection.npz",
          "--population", "1", "--rounds", "15", "--steps", "1000", "--out", "models_turnon", "--finetune")
$bkg = @("--fresh_noise", "--n_selection", "2000")
Step "turnon_J1" (@("train.py", "--family", "J1", "--init", "models_challenge\J1_best.pt") + $data)
Step "turnon_J2" (@("train.py", "--family", "J2", "--init", "models_challenge\J2_best.pt") + $data)
Step "turnon_J3" (@("train.py", "--family", "J3", "--init", "models_challenge\J3_best.pt") + $data + $bkg)
Step "turnon_J4" (@("train.py", "--family", "J4", "--init", "models_challenge\J4_best.pt") + $data)
Step "turnon_J5" (@("train.py", "--family", "J5", "--init", "models_challenge\J5_best.pt") + $data)
Step "turnon_J6" (@("train.py", "--family", "J6", "--init", "models_challenge\J6_best.pt") + $data + $bkg)

# 4. Exams: turn-on test stock, then the plain challenge-style stocks (does the new jury lose anything there?)
Step "turnon_evaluate" @("evaluate.py", "--selection", "stocks\turnon_selection.npz", "--test", "stocks\turnon_test.npz",
                         "--models", "models_turnon", "--out", "results_turnon", "--figures", "figures_turnon")
Step "turnon_evaluate_on_challenge" @("evaluate.py", "--selection", "stocks\challenge_selection.npz", "--test", "stocks\challenge_test.npz",
                                      "--models", "models_turnon", "--out", "results_turnon_on_challenge", "--figures", "figures_turnon_on_challenge")

# 5. The real CMS spectrum again
Step "turnon_real_spectra" @("real_spectra.py", "--spectrum", "..\real_data\cms2011_dimuon_fine.csv", "--models", "models_turnon",
                             "--results", "results_turnon", "--out", "results_real_turnon", "--old_scan", "--cores", "12")
Step "turnon_real_figures" @("plot_real_spectra.py", "--results", "results_real_turnon", "--spectrum", "..\real_data\cms2011_dimuon_fine.csv")

Write-Host "$(Get-Date -Format 'HH:mm') all done. Results: results_turnon\table.md, results_turnon_on_challenge\table.md, results_real_turnon\real_spectra.md"
