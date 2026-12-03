"""
One-off: renames the files produced before the repository was translated to English (3 December 2026),
so that the new scripts find them. Run it ONCE, from bump_hunt_v2/, when no training is running:

    python migrate_to_english.py            # shows what it would do
    python migrate_to_english.py --apply    # does it

What it does (nothing is deleted; existing English files are never overwritten):
  - stocks/entrainement.npz -> stocks/train.npz, stocks/*_infos.yaml -> stocks/*_info.yaml,
    stocks/test_ancien_scan.npz -> stocks/test_old_scan.npz, stocks/entrainement/ -> stocks/train/
    (also works on files downloaded from the stocks-v1 release; the old keys inside the .npz files
    are read by common.load_stock, so the 2 GB file is not rewritten);
  - modeles/ -> models/, resultats/ -> results/;
  - in models/: *_meilleur.pt -> *_best.pt, *_lignee<i>.pt -> *_lineage<i>.pt, *_journal.csv -> *_log.csv,
    *_resume.json -> *_summary.json; the .pt checkpoints are rewritten with English key names
    (same weights, checked by reloading them into networks.Network).
"""
import argparse
import re
from pathlib import Path

RENAMES = [
    ("stocks/entrainement.npz", "stocks/train.npz"),
    ("stocks/entrainement_infos.yaml", "stocks/train_info.yaml"),
    ("stocks/selection_infos.yaml", "stocks/selection_info.yaml"),
    ("stocks/test_infos.yaml", "stocks/test_info.yaml"),
    ("stocks/test_ancien_scan.npz", "stocks/test_old_scan.npz"),
    ("stocks/entrainement", "stocks/train"),
    ("modeles", "models"),
    ("resultats", "results"),
]
FILE_PATTERNS = [
    (re.compile(r"^(J\d)_meilleur\.pt$"), r"\1_best.pt"),
    (re.compile(r"^(J\d)_lignee(\d+)\.pt$"), r"\1_lineage\2.pt"),
    (re.compile(r"^(.+)_journal\.csv$"), r"\1_log.csv"),
    (re.compile(r"^(.+)_resume\.json$"), r"\1_summary.json"),
]
SETTINGS_KEYS = {"famille": "family", "largeur": "width", "profondeur": "depth"}
CHECKPOINT_KEYS = {"reglages": "settings", "etat": "state", "auc_selection": "selection_auc", "err_z": "z_err",
                   "tour": "round", "lignee": "lineage"}
LAYER_PREFIXES = {"entree.": "stem.", "blocs.": "blocks.", "tete.": "head."}


def convert_checkpoint(src, dst):
    import torch
    from networks import build
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if "settings" in ck:                                   # already in English
        torch.save(ck, dst)
        return
    new = {CHECKPOINT_KEYS.get(k, k): v for k, v in ck.items()}
    new["settings"] = {SETTINGS_KEYS.get(k, k): v for k, v in ck["reglages"].items()}
    state = {}
    for k, v in ck["etat"].items():
        for old, eng in LAYER_PREFIXES.items():
            if k.startswith(old):
                k = eng + k[len(old):]
                break
        state[k] = v
    new["state"] = state
    build(new["settings"]).load_state_dict(state)          # raises if anything does not match
    torch.save(new, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true", help="really rename (otherwise only show)")
    args = p.parse_args()
    act = "renamed" if args.apply else "would rename"
    n = 0

    for old, new in RENAMES:
        o, e = Path(old), Path(new)
        if not o.exists():
            continue
        if e.exists():
            print(f"  skipped {o}: {e} already exists")
            continue
        if args.apply:
            o.rename(e)
        print(f"  {act} {o} -> {e}")
        n += 1

    models = Path("models") if args.apply or not Path("modeles").exists() else Path("modeles")
    if models.exists():
        for f in sorted(models.iterdir()):
            for pat, repl in FILE_PATTERNS:
                if pat.match(f.name):
                    dst = f.with_name(pat.sub(repl, f.name))
                    if dst.exists():
                        print(f"  skipped {f}: {dst} already exists")
                    else:
                        if args.apply:
                            if f.suffix == ".pt":
                                convert_checkpoint(f, dst)
                                f.unlink()
                            else:
                                f.rename(dst)
                        print(f"  {act} {f} -> {dst.name}" + (" (keys translated)" if f.suffix == ".pt" else ""))
                        n += 1
                    break

    if n == 0:
        print("Nothing to rename: everything is already in English.")
    elif not args.apply:
        print("\nNothing has been changed yet. Run again with --apply to do it.")
    else:
        print(f"\nDone: {n} items renamed.")


if __name__ == "__main__":
    main()
