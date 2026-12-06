"""
Step 4: the meta-judge and the exam on simulations.

  1. Each judge computes its Z(m) curve on the SELECTION set and on the TEST set.
  2. The meta-judge (logistic regression, ~20 weights) learns on the SELECTION set how to combine:
     max Z, position and width of each judge's peak + agreement between judges.
     It is always compared with the naive version: the average of the max Z.
  3. Thresholds are chosen on the SELECTION set; all final numbers come from the TEST set, seen only once.

Meta-judge candidates (--meta auto, the default, picks the best by 5-fold cross-validation ON THE SELECTION SET,
so the test set plays no part in the choice):
  simple   : logistic regression on max Z, position, width of each judge + agreement (the original meta-judge)
  rich     : same + each judge's Z at the jury's consensus position + spread of the peak positions
  boosted  : gradient-boosted trees on the rich features (can learn "if J3 is sure, trust it; otherwise...")
The simple meta-judge is always reported too, for comparison.

Outputs: results/table.md, results/results.json, results/test_predictions.npz, figures/*.png

    python evaluate.py                       # best model of each family
    python evaluate.py --jury lineages       # + the 3 best lineages of each population
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import auc, best_threshold, load_stock, z_max
from judges import compute_judges, features, load_models


def roc(score, label, n=200):
    thresholds = np.quantile(score, np.linspace(0, 1, n))
    lab = label.astype(bool)
    return np.array([((score > t) & ~lab).sum() / max((~lab).sum(), 1) for t in thresholds]), \
        np.array([((score > t) & lab).sum() / max(lab.sum(), 1) for t in thresholds])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", default="stocks/selection.npz")
    p.add_argument("--test", default="stocks/test.npz")
    p.add_argument("--models", default="models")
    p.add_argument("--jury", choices=["best", "lineages"], default="best")
    p.add_argument("--n_max", type=int, default=None, help="limit the number of histos (quick tests)")
    p.add_argument("--out", default="results")
    p.add_argument("--figures", default="figures")
    p.add_argument("--meta", choices=["auto", "simple", "rich", "boosted"], default="auto")
    args = p.parse_args()

    sel = load_stock(args.selection, args.n_max)
    test = load_stock(args.test, args.n_max)
    models = load_models(args.models)
    if args.jury == "lineages":
        models.update(load_models(args.models, "*_lineage*.pt"))
    print(f"AI judges: {list(models)} | selection {len(sel['label'])} | test {len(test['label'])}")

    z_sel, _, _ = compute_judges(sel, models)
    z_test, times, bkg_j3 = compute_judges(test, models)
    names = list(z_test)

    # ---------------- single judges ----------------
    lab_s, lab_t = sel["label"], test["label"]
    m_s, m_t = sel["mask"], test["mask"]
    res = {}
    sb = test["sig_bin"]
    ok = lab_t == 1
    for n in names + ["oracle"]:
        zt = test["true_z"] if n == "oracle" else z_test[n]
        zs_ = sel["true_z"] if n == "oracle" else z_sel[n]
        s_sel, s_test = z_max(zs_, m_s), z_max(zt, m_t)
        thr, _ = best_threshold(s_sel, lab_s)
        am = np.where(m_t, zt, -np.inf).argmax(1)
        detected = s_test > thr
        res[n] = dict(
            auc=auc(s_test, lab_t),
            accuracy=float((detected == lab_t.astype(bool)).mean()),
            threshold=thr,
            false_alarms=float(detected[~ok].mean()),
            bumps_found=float(detected[ok].mean()),
            right_position=float((np.abs(am[ok] - sb[ok]) <= 1)[detected[ok]].mean()) if detected[ok].any() else float("nan"),
            peak_z_err_mean=float((zt[ok, sb[ok]] - test["true_z"][ok, sb[ok]]).mean()),
            peak_z_err_spread=float((zt[ok, sb[ok]] - test["true_z"][ok, sb[ok]]).std()),
            ms_per_histo=times.get(n, float("nan")),
        )

    # ---------------- meta-judge ----------------
    logistic = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    candidates = {
        "simple": (False, logistic),
        "rich": (True, logistic),
        "boosted": (True, lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                                 l2_regularization=1.0, early_stopping=True,
                                                                 random_state=0)),
    }
    X = {rich: (features(z_sel, m_s, names, rich), features(z_test, m_t, names, rich)) for rich in (False, True)}
    cv_auc = {}
    for k, (rich, make) in candidates.items():
        if args.meta in ("auto", k) or k == "simple":
            cv_auc[k] = float(cross_val_score(make(), X[rich][0], lab_s, cv=5, scoring="roc_auc").mean())
    chosen = max(cv_auc, key=cv_auc.get) if args.meta == "auto" else args.meta
    print("Meta-judge, cross-validated AUC on the selection set: "
          + ", ".join(f"{k} {v:.4f}" for k, v in cv_auc.items()) + f"  -> {chosen}")

    def fit_and_score(kind):
        rich, make = candidates[kind]
        m = make().fit(X[rich][0], lab_s)
        ps, pt = m.predict_proba(X[rich][0])[:, 1], m.predict_proba(X[rich][1])[:, 1]
        thr, _ = best_threshold(ps, lab_s)
        r = dict(auc=auc(pt, lab_t), accuracy=float(((pt > thr) == lab_t.astype(bool)).mean()), threshold=thr,
                 false_alarms=float((pt > thr)[~ok].mean()), bumps_found=float((pt > thr)[ok].mean()),
                 kind=kind, cv_auc_selection=cv_auc[kind])
        return m, pt, thr, r

    meta, p_t, thr_meta, res["meta_judge"] = fit_and_score(chosen)
    rich_meta = candidates[chosen][0]
    if chosen != "simple":
        meta_simple, _, _, res["meta_judge_simple"] = fit_and_score("simple")
    else:
        meta_simple = meta
    avg_s = np.mean([z_max(z_sel[n], m_s) for n in names], 0)
    avg_t = np.mean([z_max(z_test[n], m_t) for n in names], 0)
    thr_avg, _ = best_threshold(avg_s, lab_s)
    res["judges_average"] = dict(auc=auc(avg_t, lab_t), accuracy=float(((avg_t > thr_avg) == lab_t.astype(bool)).mean()),
                                 threshold=thr_avg, false_alarms=float((avg_t > thr_avg)[~ok].mean()),
                                 bumps_found=float((avg_t > thr_avg)[ok].mean()))
    feature_names = [f"{n}:{k}" for n in names for k in ("Zmax", "position", "width")] + ["agreement"]
    weights = dict(zip(feature_names, meta_simple[-1].coef_[0].round(3).tolist()))   # the simple meta-judge's weights

    # ---------------- per background family ----------------
    per_family = {}
    for f, fam_name in enumerate(test["families"]):
        k = test["family"] == f
        if k.sum() < 20 or len(np.unique(lab_t[k])) < 2:
            continue
        per_family[str(fam_name)] = {n: round(auc(z_max(z_test[n][k], m_t[k]), lab_t[k]), 3) for n in names}
        per_family[str(fam_name)]["meta_judge"] = round(auc(p_t[k], lab_t[k]), 3)
        per_family[str(fam_name)]["oracle"] = round(auc(z_max(test["true_z"][k], m_t[k]), lab_t[k]), 3)

    # ---------------- comparison with the old scan of the first challenge (if old_scan.py has run) ----------------
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    old = compare_old_scan(args.test, test, z_test, names, p_t, res, out)

    # ---------------- saving ----------------
    with open(out / "results.json", "w") as f:
        json.dump(dict(judges=res, meta_judge_weights=weights, auc_per_family=per_family, old_scan_comparison=old,
                       n_selection=int(len(lab_s)), n_test=int(len(lab_t))), f, indent=2)
    lines = ["| Judge | AUC | Accuracy | Bumps found | False alarms | Z error at peak (mean ± spread) | ms / histo |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for n, r in res.items():
        ez = f"{r['peak_z_err_mean']:+.2f} ± {r['peak_z_err_spread']:.2f}" if "peak_z_err_mean" in r else "—"
        ms = f"{r['ms_per_histo']:.2f}" if "ms_per_histo" in r and r["ms_per_histo"] == r["ms_per_histo"] else "—"
        lines.append(f"| {n} | {r['auc']:.3f} | {r['accuracy']:.1%} | {r['bumps_found']:.1%} | {r['false_alarms']:.1%} | {ez} | {ms} |")
    table = "\n".join(lines)
    (out / "table.md").write_text(table + f"\n\nMeta-judge: {chosen} (cross-validated AUC on the selection set: "
                                  + ", ".join(f"{k} {v:.4f}" for k, v in cv_auc.items()) + ")\n"
                                  "\nWeights of the simple meta-judge (standardized features):\n\n" +
                                  "\n".join(f"- {k}: {v}" for k, v in weights.items()) + "\n")
    print(table)
    with open(out / "meta_judge.pkl", "wb") as f:
        pickle.dump(dict(meta=meta, rich=rich_meta, kind=chosen, names=names, threshold_meta=thr_meta,
                         thresholds={n: res[n]["threshold"] for n in names}), f)
    np.savez_compressed(out / "test_predictions.npz", **{f"z_{n}": z_test[n] for n in names}, p_meta=p_t,
                        bkg_j3=bkg_j3 if bkg_j3 is not None else np.zeros(1))

    figures(test, z_test, names, p_t, lab_t, bkg_j3, res, Path(args.figures))
    print(f"Results: {out / 'table.md'} | figures: {args.figures}/")


def compare_old_scan(test_path, test, z_test, names, p_t, res, out):
    """Compares all judges with the old scan (first challenge) on the SAME subset of the test set.
    Each judge keeps the threshold chosen on the selection set; the old scan keeps its original rule (Z > 3.5)."""
    f = Path(test_path).with_name(Path(test_path).stem + "_old_scan.npz")
    if not f.exists():
        return None
    a = np.load(f)
    keep = a["idx"] < len(test["label"])
    idx, za = a["idx"][keep], a["z"][keep]
    lab = test["label"][idx]
    m = test["mask"][idx]
    lines = [f"Common subset: {len(idx)} test histos, drawn at random.", "",
             "| Judge | AUC | Accuracy | Bumps found | False alarms |", "| --- | --- | --- | --- | --- |"]
    comp = {}

    def line(name, score, thr):
        d = score > thr
        r = dict(auc=auc(score, lab), accuracy=float((d == lab.astype(bool)).mean()),
                 bumps_found=float(d[lab == 1].mean()), false_alarms=float(d[lab == 0].mean()))
        comp[name] = r
        lines.append(f"| {name} | {r['auc']:.3f} | {r['accuracy']:.1%} | {r['bumps_found']:.1%} | {r['false_alarms']:.1%} |")

    line("old scan (Z > 3.5)", za, 3.5)
    for n in names:
        line(n, z_max(z_test[n][idx], m), res[n]["threshold"])
    line("meta-judge", p_t[idx], res["meta_judge"]["threshold"])
    line("oracle", z_max(test["true_z"][idx], m), res["oracle"]["threshold"])
    text = "\n".join(lines)
    (out / "old_scan_comparison.md").write_text(text + "\n")
    print("\nComparison with the old scan of the first challenge:\n" + text)
    return comp


def figures(test, z_test, names, p_t, lab_t, bkg_j3, res, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    colors = dict(zip(names + ["oracle", "meta_judge"], plt.cm.tab10.colors))
    m_t = test["mask"]

    # 1. What the jury sees: one histo with a medium bump, and its Z curves
    ok = np.where((lab_t == 1) & (test["wanted_z"] > 4) & (test["wanted_z"] < 6))[0]
    i = int(ok[0]) if len(ok) else int(np.argmax(lab_t))
    L = int(test["nbins"][i])
    x = np.linspace(test["m_min"][i], test["m_max"][i], L + 1)
    fig, (h, b) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.3]))
    h.stairs(test["counts"][i, :L], x, color="black", label="data (Poisson)")
    h.stairs(test["bkg"][i, :L], x, color="grey", ls="--", label="true background")
    if bkg_j3 is not None:
        h.stairs(bkg_j3[i, :L], x, color=colors.get("J3", "C2"), label="background guessed by J3/J6")
    h.set_yscale("log"); h.set_ylabel("events"); h.legend(frameon=False)
    h.set_title(f"Injected bump: Z = {test['wanted_z'][i]:.1f}")
    for n in names:
        b.stairs(z_test[n][i, :L], x, color=colors[n], label=n, lw=1.3)
    b.stairs(test["true_z"][i, :L], x, color="black", lw=2, label="true Z (oracle)")
    top = max(8.0, float(test["true_z"][i, :L].max()) + 3)
    b.set_ylim(-4, top)                      # a badly trained judge must not squash the scale
    b.axhline(0, color="grey", lw=0.5); b.set_ylabel("Z"); b.set_xlabel("mass"); b.legend(frameon=False, ncol=3, fontsize=9)
    fig.tight_layout(); fig.savefig(folder / "1_what_the_jury_sees.png", dpi=160); plt.close(fig)

    # 2. Predicted Z versus true Z at the bump bin (as in the BumpNet paper)
    ok = lab_t == 1
    sb = test["sig_bin"]
    ai = [n for n in names if n.startswith("J")] or names
    fig, axes = plt.subplots(1, len(ai), figsize=(4.2 * len(ai), 4), squeeze=False)
    for ax, n in zip(axes[0], ai):
        vz, pz = test["true_z"][ok, sb[ok]], z_test[n][ok, sb[ok]]
        ax.hexbin(vz, pz, gridsize=40, mincnt=1, cmap="Blues", extent=(-2, 12, -2, 12))
        ax.plot([-2, 12], [-2, 12], color="black", lw=0.8)
        ax.set_title(f"{n}: error {res[n]['peak_z_err_mean']:+.2f} ± {res[n]['peak_z_err_spread']:.2f}")
        ax.set_xlabel("true Z (known background)"); ax.set_ylabel("predicted Z")
    fig.tight_layout(); fig.savefig(folder / "2_predicted_vs_true_z.png", dpi=160); plt.close(fig)

    # 3. ROC curves
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for n in names + ["oracle"]:
        s = z_max(test["true_z"] if n == "oracle" else z_test[n], m_t)
        fp, tp = roc(s, lab_t)
        ax.plot(fp, tp, color=colors[n], lw=2.5 if n == "oracle" else 1.5, ls="--" if n == "oracle" else "-",
                label=f"{n} (AUC {res[n]['auc']:.3f})")
    fp, tp = roc(p_t, lab_t)
    ax.plot(fp, tp, color="black", lw=2.5, label=f"meta-judge (AUC {res['meta_judge']['auc']:.3f})")
    ax.set_xlabel("false alarm rate"); ax.set_ylabel("bumps found rate"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(folder / "3_roc_curves.png", dpi=160); plt.close(fig)

    # 4. Speed
    t = {n: res[n]["ms_per_histo"] for n in names if res[n]["ms_per_histo"] == res[n]["ms_per_histo"]}
    if t:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(list(t), list(t.values()), color=[colors[n] for n in t])
        ax.set_xscale("log"); ax.set_xlabel("milliseconds per histogram (log scale)")
        fig.tight_layout(); fig.savefig(folder / "4_speed.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
