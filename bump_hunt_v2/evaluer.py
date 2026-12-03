"""
Étape 4 : le méta-juge et l'examen sur simulations.

  1. Chaque juge calcule sa courbe Z(m) sur le lot de SÉLECTION et sur le lot de TEST.
  2. Le méta-juge (régression logistique, ~20 poids) apprend sur la SÉLECTION à combiner :
     Z max, position et largeur du pic de chaque juge + accord entre juges.
     On le compare toujours à la version naïve : moyenne des Z max.
  3. Seuils choisis sur la SÉLECTION ; tous les chiffres finaux viennent du TEST, vu une seule fois.

Sorties : resultats/tableau.md, resultats/resultats.json, resultats/predictions_test.npz, figures/*.png

    python evaluer.py                       # meilleurs modèles de chaque famille
    python evaluer.py --jury lignees        # + les 3 meilleures lignées de chaque population
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commun import auc, charger_stock, meilleur_seuil, z_max
from juges import calculer_juges, charger_modeles, indices


def roc(score, label, n=200):
    seuils = np.quantile(score, np.linspace(0, 1, n))
    lab = label.astype(bool)
    return np.array([((score > t) & ~lab).sum() / max((~lab).sum(), 1) for t in seuils]), \
        np.array([((score > t) & lab).sum() / max(lab.sum(), 1) for t in seuils])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", default="stocks/selection.npz")
    p.add_argument("--test", default="stocks/test.npz")
    p.add_argument("--modeles", default="modeles")
    p.add_argument("--jury", choices=["meilleurs", "lignees"], default="meilleurs")
    p.add_argument("--n_max", type=int, default=None, help="limiter le nombre d'histos (essais rapides)")
    p.add_argument("--sortie", default="resultats")
    p.add_argument("--figures", default="figures")
    args = p.parse_args()

    sel = charger_stock(args.selection, args.n_max)
    test = charger_stock(args.test, args.n_max)
    modeles = charger_modeles(args.modeles)
    if args.jury == "lignees":
        modeles.update(charger_modeles(args.modeles, "*_lignee*.pt"))
    print(f"Juges IA : {list(modeles)} | sélection {len(sel['label'])} | test {len(test['label'])}")

    z_sel, _, _ = calculer_juges(sel, modeles)
    z_test, temps, fond_j3 = calculer_juges(test, modeles)
    noms = list(z_test)

    # ---------------- juges seuls ----------------
    lab_s, lab_t = sel["label"], test["label"]
    m_s, m_t = sel["mask"], test["mask"]
    res = {}
    sb = test["sig_bin"]
    ok = lab_t == 1
    for n in noms + ["oracle"]:
        zt = test["true_z"] if n == "oracle" else z_test[n]
        zs_ = sel["true_z"] if n == "oracle" else z_sel[n]
        s_sel, s_test = z_max(zs_, m_s), z_max(zt, m_t)
        seuil, _ = meilleur_seuil(s_sel, lab_s)
        am = np.where(m_t, zt, -np.inf).argmax(1)
        detecte = s_test > seuil
        res[n] = dict(
            auc=auc(s_test, lab_t),
            precision=float((detecte == lab_t.astype(bool)).mean()),
            seuil=seuil,
            fausses_alarmes=float(detecte[~ok].mean()),
            bosses_trouvees=float(detecte[ok].mean()),
            bonne_position=float((np.abs(am[ok] - sb[ok]) <= 1)[detecte[ok]].mean()) if detecte[ok].any() else float("nan"),
            ecart_z_pic_moyen=float((zt[ok, sb[ok]] - test["true_z"][ok, sb[ok]]).mean()),
            ecart_z_pic_dispersion=float((zt[ok, sb[ok]] - test["true_z"][ok, sb[ok]]).std()),
            ms_par_histo=temps.get(n, float("nan")),
        )

    # ---------------- méta-juge ----------------
    X_s, X_t = indices(z_sel, m_s, noms), indices(z_test, m_t, noms)
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    meta.fit(X_s, lab_s)
    p_s, p_t = meta.predict_proba(X_s)[:, 1], meta.predict_proba(X_t)[:, 1]
    seuil_meta, _ = meilleur_seuil(p_s, lab_s)
    res["meta_juge"] = dict(auc=auc(p_t, lab_t), precision=float(((p_t > seuil_meta) == lab_t.astype(bool)).mean()),
                            seuil=seuil_meta, fausses_alarmes=float((p_t > seuil_meta)[~ok].mean()),
                            bosses_trouvees=float((p_t > seuil_meta)[ok].mean()))
    moy_s = np.mean([z_max(z_sel[n], m_s) for n in noms], 0)
    moy_t = np.mean([z_max(z_test[n], m_t) for n in noms], 0)
    seuil_moy, _ = meilleur_seuil(moy_s, lab_s)
    res["moyenne_des_juges"] = dict(auc=auc(moy_t, lab_t), precision=float(((moy_t > seuil_moy) == lab_t.astype(bool)).mean()),
                                    seuil=seuil_moy, fausses_alarmes=float((moy_t > seuil_moy)[~ok].mean()),
                                    bosses_trouvees=float((moy_t > seuil_moy)[ok].mean()))
    noms_indices = [f"{n}:{k}" for n in noms for k in ("Zmax", "position", "largeur")] + ["accord"]
    poids = dict(zip(noms_indices, meta[-1].coef_[0].round(3).tolist()))

    # ---------------- par famille de fond ----------------
    par_famille = {}
    for f, nom_f in enumerate(test["familles"]):
        k = test["famille"] == f
        if k.sum() < 20 or len(np.unique(lab_t[k])) < 2:
            continue
        par_famille[str(nom_f)] = {n: round(auc(z_max(z_test[n][k], m_t[k]), lab_t[k]), 3) for n in noms}
        par_famille[str(nom_f)]["meta_juge"] = round(auc(p_t[k], lab_t[k]), 3)
        par_famille[str(nom_f)]["oracle"] = round(auc(z_max(test["true_z"][k], m_t[k]), lab_t[k]), 3)

    # ---------------- comparaison avec l'ancien scan du premier challenge (si ancien_scan.py a tourné) ----------------
    out = Path(args.sortie)
    out.mkdir(exist_ok=True)
    ancien = comparer_ancien_scan(args.test, test, z_test, noms, p_t, res, out)

    # ---------------- sauvegardes ----------------
    with open(out / "resultats.json", "w") as f:
        json.dump(dict(juges=res, poids_meta_juge=poids, auc_par_famille=par_famille, comparaison_ancien_scan=ancien,
                       n_selection=int(len(lab_s)), n_test=int(len(lab_t))), f, indent=2)
    lignes = ["| Juge | AUC | Précision | Bosses trouvées | Fausses alarmes | Écart Z au pic (moy. ± disp.) | ms / histo |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for n, r in res.items():
        ez = f"{r['ecart_z_pic_moyen']:+.2f} ± {r['ecart_z_pic_dispersion']:.2f}" if "ecart_z_pic_moyen" in r else "—"
        ms = f"{r['ms_par_histo']:.2f}" if r.get("ms_par_histo") == r.get("ms_par_histo") and "ms_par_histo" in r else "—"
        lignes.append(f"| {n} | {r['auc']:.3f} | {r['precision']:.1%} | {r['bosses_trouvees']:.1%} | {r['fausses_alarmes']:.1%} | {ez} | {ms} |")
    tableau = "\n".join(lignes)
    (out / "tableau.md").write_text(tableau + "\n\nPoids du méta-juge (indices centrés-réduits) :\n\n" +
                                    "\n".join(f"- {k} : {v}" for k, v in poids.items()) + "\n")
    print(tableau)
    import pickle
    with open(out / "meta_juge.pkl", "wb") as f:
        pickle.dump(dict(meta=meta, noms=noms, seuil_meta=seuil_meta, seuils={n: res[n]["seuil"] for n in noms}), f)
    np.savez_compressed(out / "predictions_test.npz", **{f"z_{n}": z_test[n] for n in noms}, p_meta=p_t,
                        fond_j3=fond_j3 if fond_j3 is not None else np.zeros(1))

    figures(test, z_test, noms, p_t, lab_t, fond_j3, res, Path(args.figures))
    print(f"Résultats : {out / 'tableau.md'} | figures : {args.figures}/")


def comparer_ancien_scan(chemin_test, test, z_test, noms, p_t, res, out):
    """Compare tous les juges à l'ancien scan (premier challenge) sur le MÊME sous-ensemble du test.
    Chaque juge garde le seuil choisi sur la sélection ; l'ancien scan garde sa règle d'origine (Z > 3,5)."""
    f = Path(chemin_test).with_name(Path(chemin_test).stem + "_ancien_scan.npz")
    if not f.exists():
        return None
    a = np.load(f)
    garde = a["idx"] < len(test["label"])
    idx, za = a["idx"][garde], a["z"][garde]
    lab = test["label"][idx]
    m = test["mask"][idx]
    lignes = [f"Sous-ensemble commun : {len(idx)} histos du test, tirés au hasard.", "",
              "| Juge | AUC | Précision | Bosses trouvées | Fausses alarmes |", "| --- | --- | --- | --- | --- |"]
    comp = {}

    def ligne(nom, score, seuil):
        d = score > seuil
        r = dict(auc=auc(score, lab), precision=float((d == lab.astype(bool)).mean()),
                 bosses_trouvees=float(d[lab == 1].mean()), fausses_alarmes=float(d[lab == 0].mean()))
        comp[nom] = r
        lignes.append(f"| {nom} | {r['auc']:.3f} | {r['precision']:.1%} | {r['bosses_trouvees']:.1%} | {r['fausses_alarmes']:.1%} |")

    ligne("ancien scan (Z > 3,5)", za, 3.5)
    for n in noms:
        ligne(n, z_max(z_test[n][idx], m), res[n]["seuil"])
    ligne("méta-juge", p_t[idx], res["meta_juge"]["seuil"])
    ligne("oracle", z_max(test["true_z"][idx], m), res["oracle"]["seuil"])
    texte = "\n".join(lignes)
    (out / "comparaison_ancien_scan.md").write_text(texte + "\n")
    print("\nComparaison avec l'ancien scan du premier challenge :\n" + texte)
    return comp


def figures(test, z_test, noms, p_t, lab_t, fond_j3, res, dossier):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dossier.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    couleurs = dict(zip(noms + ["oracle", "meta_juge"], plt.cm.tab10.colors))
    m_t = test["mask"]

    # 1. Ce que voit le jury : un histo avec bosse moyenne, ses courbes Z
    ok = np.where((lab_t == 1) & (test["wanted_z"] > 4) & (test["wanted_z"] < 6))[0]
    i = int(ok[0]) if len(ok) else int(np.argmax(lab_t))
    L = int(test["nbins"][i])
    x = np.linspace(test["m_min"][i], test["m_max"][i], L + 1)
    fig, (h, b) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.3]))
    h.stairs(test["counts"][i, :L], x, color="black", label="données (Poisson)")
    h.stairs(test["bkg"][i, :L], x, color="grey", ls="--", label="vrai fond")
    if fond_j3 is not None:
        h.stairs(fond_j3[i, :L], x, color=couleurs.get("J3", "C2"), label="fond deviné par J3")
    h.set_yscale("log"); h.set_ylabel("événements"); h.legend(frameon=False)
    h.set_title(f"Bosse injectée : Z = {test['wanted_z'][i]:.1f}")
    for n in noms:
        b.stairs(z_test[n][i, :L], x, color=couleurs[n], label=n, lw=1.3)
    b.stairs(test["true_z"][i, :L], x, color="black", lw=2, label="vrai Z (oracle)")
    haut = max(8.0, float(test["true_z"][i, :L].max()) + 3)
    b.set_ylim(-4, haut)                     # un juge mal entraîné ne doit pas écraser l'échelle
    b.axhline(0, color="grey", lw=0.5); b.set_ylabel("Z"); b.set_xlabel("masse"); b.legend(frameon=False, ncol=3, fontsize=9)
    fig.tight_layout(); fig.savefig(dossier / "1_ce_que_voit_le_jury.png", dpi=160); plt.close(fig)

    # 2. Z prédit contre vrai Z au bin de la bosse (comme l'article BumpNet)
    ok = lab_t == 1
    sb = test["sig_bin"]
    ia = [n for n in noms if n.startswith("J")] or noms
    fig, axes = plt.subplots(1, len(ia), figsize=(4.2 * len(ia), 4), squeeze=False)
    for ax, n in zip(axes[0], ia):
        vz, pz = test["true_z"][ok, sb[ok]], z_test[n][ok, sb[ok]]
        ax.hexbin(vz, pz, gridsize=40, mincnt=1, cmap="Blues", extent=(-2, 12, -2, 12))
        ax.plot([-2, 12], [-2, 12], color="black", lw=0.8)
        ax.set_title(f"{n} : écart {res[n]['ecart_z_pic_moyen']:+.2f} ± {res[n]['ecart_z_pic_dispersion']:.2f}")
        ax.set_xlabel("vrai Z (fond connu)"); ax.set_ylabel("Z prédit")
    fig.tight_layout(); fig.savefig(dossier / "2_z_predit_contre_vrai_z.png", dpi=160); plt.close(fig)

    # 3. Courbes ROC
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for n in noms + ["oracle"]:
        s = z_max(test["true_z"] if n == "oracle" else z_test[n], m_t)
        fp, vp = roc(s, lab_t)
        ax.plot(fp, vp, color=couleurs[n], lw=2.5 if n == "oracle" else 1.5, ls="--" if n == "oracle" else "-",
                label=f"{n} (AUC {res[n]['auc']:.3f})")
    fp, vp = roc(p_t, lab_t)
    ax.plot(fp, vp, color="black", lw=2.5, label=f"méta-juge (AUC {res['meta_juge']['auc']:.3f})")
    ax.set_xlabel("taux de fausses alarmes"); ax.set_ylabel("taux de bosses trouvées"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(dossier / "3_courbes_roc.png", dpi=160); plt.close(fig)

    # 4. Vitesse
    t = {n: res[n]["ms_par_histo"] for n in noms if res[n]["ms_par_histo"] == res[n]["ms_par_histo"]}
    if t:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(list(t), list(t.values()), color=[couleurs[n] for n in t])
        ax.set_xscale("log"); ax.set_xlabel("millisecondes par histogramme (échelle log)")
        fig.tight_layout(); fig.savefig(dossier / "4_vitesse.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
