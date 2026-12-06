"""
Step 1: produce the simulation stocks with the OFFICIAL Bump_Generation generator.

Bump_Generation is never modified: this script writes settings files (YAML) into the output
folder, runs the repository's two scripts (sample_functions.py then generate.py) and gathers
the result into a single .npz file "padded" to a fixed length, convenient for PyTorch.

Each stock has its own seeds AT BOTH STAGES: the backgrounds of the selection and test sets
are never those of the training set.

Examples (in a terminal, NOT in Jupyter):
    python generate_stocks.py --bumpgen ../../Bump_Generation --name quick_test --histos 2000    --backgrounds 500    --seed 101
    python generate_stocks.py --bumpgen ../../Bump_Generation --name train      --histos 2000000 --backgrounds 200000 --seed 1
    python generate_stocks.py --bumpgen ../../Bump_Generation --name selection  --histos 20000   --backgrounds 20000  --seed 2
    python generate_stocks.py --bumpgen ../../Bump_Generation --name test       --histos 50000   --backgrounds 50000  --seed 3

Option --without exponential linear ... : removes background shapes ("hidden family" test).
Option --only cosh_half                 : keeps only these shapes (to test on a hidden family).
Options --nbins 30 200 --y_min 8 60 --y_max 150 5000 --rescale_minimum 0 --pad 200 : histos shaped like the first challenge's
    (fewer events, more bins), used to adapt the networks (see run_challenge.ps1).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

FUNCTIONS = ["exponential", "linear", "one_over_x", "one_over_x_squared", "one_over_x_cubed",
             "one_over_x_to_4th", "one_over_x_to_nth", "parabola_half", "ln_negative",
             "cos_quarter", "cosh_half"]


def write_config(bumpgen, folder, args, functions):
    """Starts from the repository's config and only changes what is needed (seeds, sizes, folders, % signal)."""
    with open(Path(bumpgen) / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["functions"].update(output_dir=str((folder / "functions").resolve()),
                            seed=int(args.seed) * 1000 + 17,
                            number_of_samples=int(args.backgrounds),
                            background_functions=functions)
    cfg["generate"].update(input_paths=[str((folder / "functions").resolve())],
                           output_dir=str((folder / "generated").resolve()),
                           seed=int(args.seed) * 1000 + 29,
                           pool=int(args.cores),
                           number_of_samples=int(args.histos),
                           percent_with_signal=float(args.pct_signal))
    if args.z_range:
        cfg["generate"]["z_range"] = list(args.z_range)
    for key in ("nbins", "y_min", "y_max"):                     # e.g. histos shaped like the first challenge's
        if getattr(args, key):
            v = getattr(args, key)
            cfg["functions"]["ranges"][key] = [int(x) for x in v] if key == "nbins" else [float(x) for x in v]
    if args.rescale_minimum is not None:                       # Bump_Generation bends every curve down to 1 event by default
        cfg["functions"]["rescale_minimum"] = float(args.rescale_minimum)
    path = folder / "config_bumpgen.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path, cfg


def run(bumpgen, script, config):
    t = time.time()
    subprocess.run([sys.executable, script, "--config", str(config.resolve())], cwd=bumpgen, check=True)
    return time.time() - t


def gather(folder, n_pad):
    """Reads the .npy files (one entry per histo, variable lengths) and builds (M, n_pad) arrays."""
    d = folder / "generated"
    L = lambda name: np.load(d / f"{name}.npy", allow_pickle=True)
    counts, bkg, tz, sig, edges = L("bin_content"), L("background"), L("true_z"), L("signal_shape"), L("bin_edges")
    wm, names = L("wanted_z_and_mu"), L("names")
    M = len(counts)
    nb = np.array([len(c) for c in counts])
    if nb.max() > n_pad:
        raise SystemExit(f"A histo has {nb.max()} bins > --pad {n_pad}: increase --pad.")
    out = {k: np.zeros((M, n_pad), np.float32) for k in ("counts", "bkg", "true_z", "sig")}
    mask = np.zeros((M, n_pad), bool)
    lo, hi = np.zeros(M, np.float32), np.zeros(M, np.float32)
    for i in range(M):
        k = nb[i]
        out["counts"][i, :k] = counts[i]
        out["bkg"][i, :k] = bkg[i]
        out["true_z"][i, :k] = tz[i]
        out["sig"][i, :k] = sig[i]
        mask[i, :k] = True
        lo[i], hi[i] = edges[i][0], edges[i][-1]
    mu = wm[:, 1].astype(np.float32)
    label = (mu > 0).astype(np.int8)
    sig_bin = np.where(label == 1, out["sig"].argmax(1), -1).astype(np.int16)
    fam_txt = [str(np.ravel(n)[0]) for n in names]
    by_length = sorted(FUNCTIONS, key=len, reverse=True)
    families = sorted({next(f for f in by_length if t.startswith(f)) for t in fam_txt})
    fam = np.array([families.index(next(f for f in by_length if t.startswith(f))) for t in fam_txt], np.int8)
    return dict(**out, mask=mask, nbins=nb.astype(np.int16), label=label, sig_bin=sig_bin,
                wanted_z=wm[:, 0].astype(np.float32), mu=mu, family=fam,
                families=np.array(families), m_min=lo, m_max=hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bumpgen", required=True, help="path to YOUR local copy (clone) of Bump_Generation")
    p.add_argument("--name", required=True, help="stock name, e.g. train / selection / test")
    p.add_argument("--histos", type=int, default=2000)
    p.add_argument("--backgrounds", type=int, default=500,
                   help="number of different smooth backgrounds (repeated with other fluctuations)")
    p.add_argument("--seed", type=int, required=True, help="A DIFFERENT SEED FOR EACH STOCK")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--pct_signal", type=float, default=0.5)
    p.add_argument("--z_range", type=float, nargs=2, default=None, help="default: Bump_Generation's (1 to 10)")
    p.add_argument("--nbins", type=int, nargs=2, default=None, help="range of bin numbers [min, max); default: Bump_Generation's (30 to 100)")
    p.add_argument("--y_min", type=float, nargs=2, default=None, help="range of the background content of the last bin")
    p.add_argument("--y_max", type=float, nargs=2, default=None, help="range of the background content of the first bin")
    p.add_argument("--rescale_minimum", type=float, default=None,
                   help="minimum the curves are bent to (Bump_Generation: 1); 0 = off, so that --y_min is kept")
    p.add_argument("--without", nargs="*", default=[], help="background shapes to remove")
    p.add_argument("--only", nargs="*", default=[], help="keep only these shapes")
    p.add_argument("--pad", type=int, default=128)
    p.add_argument("--out", default="stocks")
    args = p.parse_args()

    functions = args.only or [f for f in FUNCTIONS if f not in args.without]
    folder = Path(args.out) / args.name
    folder.mkdir(parents=True, exist_ok=True)
    config, cfg = write_config(args.bumpgen, folder, args, functions)
    print(f"Stock '{args.name}': {args.histos} histos from {args.backgrounds} backgrounds ({len(functions)} shapes)")

    t1 = run(args.bumpgen, "sample_functions.py", config)
    t2 = run(args.bumpgen, "generate.py", config)
    stock = gather(folder, args.pad)
    np.savez_compressed(Path(args.out) / f"{args.name}.npz", **stock)
    with open(Path(args.out) / f"{args.name}_info.yaml", "w") as f:
        yaml.safe_dump(dict(name=args.name, histos=int(len(stock["label"])), with_bump=int(stock["label"].sum()),
                            functions=functions, background_seconds=round(t1, 1), generation_seconds=round(t2, 1),
                            histos_per_second=round(len(stock["label"]) / t2, 1), config_bumpgen=cfg), f,
                       sort_keys=False, allow_unicode=True)
    print(f"Done: {Path(args.out) / (args.name + '.npz')}  ({len(stock['label'])} histos, "
          f"{len(stock['label']) / t2:.1f} histos/s for stage 2)")


if __name__ == "__main__":
    main()
