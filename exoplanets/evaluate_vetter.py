"""Level 2 exams for the vetting judges.

1. Simulation (validation stock): AUC of each judge and of the meta-judge (logistic regression on the six
   judges' scores, fitted on the validation stock, as in the bump hunt).
2. "Does the bump-hunt training help?": learning curves of J1 and J4 started from the turn-on models vs from scratch.
3. Real exam 1, decided TOIs: confirmed/known planets vs false positives, folded at the catalogue ephemeris.
   Baselines: signal-to-noise alone, depth alone.
4. Real exam 2, TESS sector 1 (the level-1 test): BLS candidates with SDE >= 7 instead of 9, sorted by the
   meta-judge. Threshold chosen so that the control stars raise AT MOST as many alerts as the classical
   search (SDE >= 9: 18 of 1,000), then: how many of the 39 known planets are recovered (classical: 29)?
Usage: python evaluate_vetter.py --models models_vet --val stocks/vet_val.npz --toi_test stocks/toi_test.npz \
           --sector1 stocks/sector1_candidates.npz --level1 results_level1 --out results_level2
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_vetter import build, predict, auc, DEVICE     # noqa: E402

FAMS = ["J1", "J2", "J3", "J4", "J5", "J6"]


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from train_vetter import build_vetter
    model, _, chans = build_vetter(ck["family"], ck["init"], scratch=True) if os.path.exists(ck["init"]) else (None, None, None)
    if model is None:                                   # init file moved: rebuild from the saved settings
        import torch.nn as nn
        model = build(ck["settings"]); chans = ck["channels"]; q = ck["settings"]["width"] // 4
        model.stem = nn.ModuleList([nn.Conv1d(len(chans), q, k, padding=k // 2) for k in (3, 5, 9, 15)])
    model.load_state_dict(ck["state"])
    return model.to(DEVICE), ck["channels"], ck


def scores(models, x):
    return {name: predict(m, torch.tensor(x[:, ch].astype(np.float32))) for name, (m, ch, _) in models.items()}


def fit_meta(S, y, l2=1e-2, iters=50):
    """Logistic regression (Newton) on standardised judge scores. Returns (mean, std, w)."""
    mu, sd = S.mean(0), S.std(0) + 1e-6
    Z = np.c_[np.ones(len(S)), (S - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return mu, sd, w


def meta_prob(S, meta):
    mu, sd, w = meta
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(S)), (S - mu) / sd] @ w)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models_vet")
    ap.add_argument("--val", required=True)
    ap.add_argument("--toi_test", default=None)
    ap.add_argument("--sector1", default=None)
    ap.add_argument("--level1", default="results_level1")
    ap.add_argument("--out", default="results_level2")
    ap.add_argument("--usp", action="store_true", help="ultra-short-period judges: sector-1 known planets with P < 0.55 d")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summary = {}

    models = {os.path.basename(p)[:-3]: load_model(p) for p in sorted(glob.glob(os.path.join(a.models, "J*.pt")))}
    jury = [f"{f}_init" for f in FAMS if f"{f}_init" in models]
    print("models:", list(models), "| jury:", jury)

    # 1. simulation
    dv = np.load(a.val)
    yv = dv["label"].astype(int)
    sv = scores(models, dv["x"])
    meta = fit_meta(np.c_[[sv[j] for j in jury]].T, yv)
    pv = meta_prob(np.c_[[sv[j] for j in jury]].T, meta)
    summary["validation_auc"] = {k: auc(v, yv) for k, v in sv.items()} | {"meta": auc(pv, yv)}
    summary["meta_weights"] = dict(zip(["bias"] + jury, np.round(meta[2], 3).tolist()))
    kinds = dv["kind"]
    summary["validation_accuracy_at_0.5"] = {n: float(np.mean((pv[kinds == k] > 0.5) == (k == 1)))
                                             for n, k in [("noise", 0), ("planet", 1), ("binary", 2), ("blended_binary", 3),
                                                          ("contact", 4), ("pulsator", 5)] if np.any(kinds == k)}
    np.savez(os.path.join(a.out, "meta_judge.npz"), mu=meta[0], sd=meta[1], w=meta[2], jury=np.array(jury))

    # 2. learning curves, init vs scratch
    fig, ax = plt.subplots(figsize=(6, 4))
    curves = {}
    for f in FAMS:
        for v, ls in (("init", "-"), ("scratch", "--")):
            p = os.path.join(a.models, f"{f}_{v}_log.csv")
            if os.path.exists(p) and os.path.exists(os.path.join(a.models, f"{f}_scratch_log.csv")):
                L = pd.read_csv(p)
                ax.plot(L.epoch, L.val_auc, ls, label=f"{f} {v}")
                curves[f"{f}_{v}"] = dict(best=float(L.val_auc.max()), epoch1=float(L.val_auc.iloc[0]),
                                          epoch5=float(L.val_auc.iloc[min(4, len(L) - 1)]))
    if curves:
        ax.set_xlabel("epoch"); ax.set_ylabel("validation AUC"); ax.legend(frameon=False)
        ax.set_title("Starting from the bump-hunt judges vs from scratch")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "1_init_vs_scratch.png"), dpi=150)
    plt.close(fig)
    summary["init_vs_scratch"] = curves

    # 3. decided TOIs
    if a.toi_test and os.path.exists(a.toi_test):
        dt = np.load(a.toi_test, allow_pickle=True)
        yt = dt["label"].astype(int)
        st = scores(models, dt["x"])
        pt = meta_prob(np.c_[[st[j] for j in jury]].T, meta)
        res = {k: auc(v, yt) for k, v in st.items()} | {"meta": auc(pt, yt), "baseline_snr": auc(dt["snr"], yt),
                                                       "baseline_shallow_depth": auc(-dt["depth"], yt)}
        summary["toi_exam"] = {"n_planets": int(yt.sum()), "n_false_positives": int((1 - yt).sum()), "auc": res,
                               "planets_kept_at_0.5": float(np.mean(pt[yt == 1] > 0.5)),
                               "false_positives_rejected_at_0.5": float(np.mean(pt[yt == 0] <= 0.5))}
        fig, ax = plt.subplots(figsize=(5, 5))
        for name, s in [("meta-judge", pt), ("SNR alone", dt["snr"]), ("depth alone", -dt["depth"])]:
            o = np.argsort(-s); tp = np.cumsum(yt[o]) / yt.sum(); fp = np.cumsum(1 - yt[o]) / (1 - yt).sum()
            ax.plot(fp, tp, label=f"{name} (AUC {auc(s, yt):.3f})")
        ax.plot([0, 1], [0, 1], ":", c="0.6")
        ax.set_xlabel("false positives kept (fraction)"); ax.set_ylabel("confirmed planets kept (fraction)")
        ax.set_title("Real exam: decided TESS candidates"); ax.legend(frameon=False, fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "2_toi_exam_roc.png"), dpi=150); plt.close(fig)
        pd.DataFrame(dict(toi=dt["toi"], tic=dt["tic"], disp=dt["disp"], meta=pt, snr=dt["snr"], depth=dt["depth"])
                     ).to_csv(os.path.join(a.out, "toi_exam_scores.csv"), index=False)

    # 4. sector 1, equal alert rate
    if a.sector1 and os.path.exists(a.sector1):
        d1 = np.load(a.sector1, allow_pickle=True)
        s1 = scores(models, d1["x"])
        p1 = meta_prob(np.c_[[s1[j] for j in jury]].T, meta)
        sel = pd.read_csv(os.path.join(a.level1, "selection_sector1.csv"))
        known = pd.read_csv(os.path.join(a.level1, "known_planets_sector1.csv"))
        known = known[known.period < (0.55 if a.usp else 13.5)]
        ctrl = set(sel[sel.group == "control"].tic)
        c = pd.DataFrame(dict(tic=d1["tic"], period=d1["period"], sde=d1["sde"], snr=d1["snr_bls"], meta=p1))

        def evaluate(flag):
            f = c[flag]
            n_ctrl = f[f.tic.isin(ctrl)].tic.nunique()
            rec = sum(any(abs(p / k.period - 1) < 0.01 for p in f[f.tic == k.tic].period) for _, k in known.iterrows())
            return int(rec), int(n_ctrl)

        base = evaluate((c.sde >= 9) & (c.snr >= 7))
        bls7 = evaluate((c.sde >= 7) & (c.snr >= 7))
        cand7 = (c.sde >= 7) & (c.snr >= 7)
        best_thr = None
        for thr in np.unique(np.r_[c.meta[cand7], 1.0]):
            r, n = evaluate(cand7 & (c.meta >= thr))
            if n <= base[1]:
                best_thr = thr; break
        eq = evaluate(cand7 & (c.meta >= best_thr))
        half = evaluate(cand7 & (c.meta >= 0.5))
        summary["sector1"] = dict(n_known=len(known), n_control=len(ctrl),
                                  classical_sde9=dict(recovered=base[0], control_alerts=base[1]),
                                  bls_sde7_alone=dict(recovered=bls7[0], control_alerts=bls7[1]),
                                  judges_equal_alerts=dict(threshold=float(best_thr), recovered=eq[0], control_alerts=eq[1]),
                                  judges_threshold_0p5=dict(recovered=half[0], control_alerts=half[1]))
        c.to_csv(os.path.join(a.out, "sector1_candidate_scores.csv"), index=False)

    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
