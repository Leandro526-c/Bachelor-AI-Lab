"""
Step 3: train one family of judges, alone (--population 1) or as an evolutionary population (PBT).

Population Based Training (DeepMind, 2017):
  1. create P networks with varied architectures (width, depth) and settings (lr, weight decay);
  2. one "round" = each network trains for `--steps` steps;
  3. each one is scored on the SELECTION set (AUC of "max predicted Z": bump or not);
  4. the worst quarter copies a network from the best quarter (architecture + weights + optimizer),
     then its lr and weight decay are perturbed (× 0.8 or × 1.25, × 0.5 or × 2);
  5. repeat. The best network (EMA-averaged weights) is saved at every round.

Examples:
    python train.py --family J1 --population 1  --rounds 20 --steps 1000     # a single model, as a check
    python train.py --family J1 --population 16 --rounds 40 --steps 1000     # the population

Default stocks: stocks/train.npz and stocks/selection.npz (see generate_stocks.py).
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import DEVICE, auc, inputs, load_stock, scan_z, stock_to_gpu, to_tensors, z_max
from networks import DEFAULT_DEPTHS, FAMILIES, build, n_parameters

AMP = DEVICE.type == "cuda"


# ----------------------------------------------------------------------------------------------
class EMA:
    """Moving average of the weights (often slightly better and more stable than the raw weights).
    The rate ramps up to `decay`, so that the EMA follows from the very first steps."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        for q in self.module.parameters():
            q.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update_parameters(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, q in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(q.detach(), alpha=1 - d)
            else:
                e.copy_(q)

    def state_dict(self):
        return dict(module=self.module.state_dict(), n=self.n)

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd["module"])
        self.n = sd["n"]


def prepare_batch(stock, idx, family, fresh_noise, gen):
    batch = to_tensors(stock, idx)
    if fresh_noise:
        # New Poisson fluctuation for every batch: unlimited data (only for J3/J6, which learn the BACKGROUND,
        # because true_z depends on the fluctuation and cannot be recomputed on the fly).
        lam = batch["bkg"] + batch["mu"].unsqueeze(1) * batch["sig"]
        batch["counts"] = torch.poisson(lam.clamp(min=0), generator=gen) * batch["mask"]
        batch.pop("poly_bkg", None)
    return batch


def output_and_z(model, batch, family, with_z=True):
    """Returns (per_bin, glob, z); for J3/J6, per_bin is the predicted BACKGROUND and z comes from the scan."""
    x, extras = inputs(batch, FAMILIES[family]["input"])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        per_bin, glob = model(x, batch["mask"])
    per_bin, glob = per_bin.float(), glob.float()
    if FAMILIES[family]["output"] == "background":
        bkg = torch.exp(torch.log(extras["ref_bkg"].clamp(min=1e-3)) + per_bin.clamp(-5, 5)) * batch["mask"]
        z = scan_z(batch["counts"], bkg.detach(), batch["mask"]) if with_z else None
        return bkg, glob, z
    return per_bin, glob, per_bin


def loss_fn(model, batch, family):
    output, glob, _ = output_and_z(model, batch, family, with_z=False)
    m = batch["mask"].float()
    if FAMILIES[family]["output"] == "background":
        b = batch["bkg"].clamp(min=1e-3)
        per_bin = ((output - b) ** 2 / b).clamp(max=1e4)        # deviation from the true background, in units of σ²
    else:
        tz = batch["true_z"]
        weight = 1 + tz.abs().clamp(max=10)                     # the peak counts more than the rest
        per_bin = weight * (output - tz) ** 2
    l_bin = (per_bin * m).sum() / m.sum()
    l_glob = F.binary_cross_entropy_with_logits(glob, batch["label"].float())
    return l_bin + 0.1 * l_glob


@torch.no_grad()
def evaluate(model, stock, family, n_max=4000, batch_size=256):
    model.eval()
    M = min(len(stock["label"]), n_max)
    zs = []
    for a in range(0, M, batch_size):
        batch = to_tensors(stock, np.arange(a, min(M, a + batch_size)))
        zs.append(output_and_z(model, batch, family)[2].cpu().numpy())
    model.train()
    z = np.concatenate(zs)
    m, lab = stock["mask"][:M], stock["label"][:M]
    sb = stock["sig_bin"][:M]
    ok = lab == 1
    err = np.abs(z[ok, sb[ok]] - stock["true_z"][:M][ok, sb[ok]]).mean()
    return auc(z_max(z, m), lab), float(err)


# ----------------------------------------------------------------------------------------------
class Member:
    def __init__(self, settings, lr, wd, gen):
        self.settings, self.lr, self.wd = settings, lr, wd
        self.model = build(settings).to(DEVICE)
        self.ema = EMA(self.model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.score, self.err, self.steps = float("nan"), float("nan"), 0
        self.lineage = f"{settings['width']}x{settings['depth']}-{gen}"

    def set_opt(self):
        for g in self.opt.param_groups:
            g["lr"], g["weight_decay"] = self.lr, self.wd

    def copy_from(self, other, rng):
        self.settings = dict(other.settings)
        self.model = copy.deepcopy(other.model)
        self.ema = EMA(self.model)
        self.ema.load_state_dict(other.ema.state_dict())
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=other.lr, weight_decay=other.wd)
        self.opt.load_state_dict(other.opt.state_dict())
        self.lr = other.lr * rng.choice([0.8, 1.25])
        self.wd = other.wd * rng.choice([0.5, 2.0])
        self.lineage = other.lineage
        self.set_opt()

    def state(self):
        return dict(settings=self.settings, lr=self.lr, wd=self.wd, lineage=self.lineage, score=self.score,
                    err=self.err, steps=self.steps, model=self.model.state_dict(), ema=self.ema.state_dict(),
                    opt=self.opt.state_dict())

    @classmethod
    def from_state(cls, st):
        mb = cls(st["settings"], st["lr"], st["wd"], 0)
        mb.model.load_state_dict(st["model"])
        mb.ema.load_state_dict(st["ema"])
        mb.opt.load_state_dict(st["opt"])
        mb.lineage, mb.score, mb.err, mb.steps = st["lineage"], st["score"], st["err"], st["steps"]
        mb.set_opt()
        return mb


def save_population(path, members, rnd, best_overall, rng, gen):
    """Whole population after each round (weights, EMA, optimizers, random generators), so that --resume can
    continue after a crash or a restart. Written to a temporary file first: a crash while saving keeps the old one."""
    tmp = path.with_suffix(".tmp")
    torch.save(dict(round=rnd, best_overall=best_overall, members=[m.state() for m in members],
                    rng=rng.bit_generator.state, gen=gen.get_state()), tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=list(FAMILIES), required=True)
    p.add_argument("--train", default="stocks/train.npz")
    p.add_argument("--selection", default="stocks/selection.npz")
    p.add_argument("--population", type=int, default=1)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--steps", type=int, default=400, help="training steps per network and per round")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--widths", type=int, nargs="+", default=[128, 160, 192],
                   help="widths drawn at random: with depths 8/12/16, from 0.55 to 2.41 M parameters")
    p.add_argument("--depths", type=int, nargs="+", default=None,
                   help="blocks (J1-J3, default 8 12 16) or transformer layers (J4-J6, default 2 3 4)")
    p.add_argument("--n_selection", type=int, default=4000, help="selection histos used for scoring")
    p.add_argument("--fresh_noise", action="store_true", help="J3/J6: new Poisson fluctuation for every batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stock_on_cpu", action="store_true",
                   help="keep the training stock in RAM instead of copying it to the GPU (slower)")
    p.add_argument("--out", default="models")
    p.add_argument("--resume", action="store_true",
                   help="continue the population from its last finished round (file <family>_pop<P>_state.pt)")
    p.add_argument("--init", default=None,
                   help="start every network of the population from this saved model (e.g. models/J3_best.pt), "
                        "with varied learning rates; --rounds then counts the extra rounds")
    p.add_argument("--finetune", action="store_true",
                   help="with --init and a new kind of stock: forget the saved model's score (measured on other data), "
                        "so that the first new round is saved")
    args = p.parse_args()

    if args.finetune and not args.init:
        raise SystemExit("--finetune needs --init <model>.")
    if args.depths is None:
        args.depths = DEFAULT_DEPTHS[args.family]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(args.seed)
    fam = FAMILIES[args.family]
    if args.fresh_noise and fam["output"] != "background":
        raise SystemExit("--fresh_noise only makes sense for J3/J6 (true_z depends on the fluctuation).")
    if fam["input"] == "gp":
        for s in (args.train, args.selection):
            if "gp_bkg" not in np.load(s).files:
                raise SystemExit(f"{s} has no GP background: first run  python add_backgrounds.py {s}")

    tr = load_stock(args.train)
    sel = load_stock(args.selection, n_max=args.n_selection)
    M = len(tr["label"])
    print(f"Device: {DEVICE} | training: {M} histos | selection: {len(sel['label'])} histos")
    if not args.stock_on_cpu:
        useful = ["counts", "mask", "label"]
        useful += ["bkg", "poly_bkg"] if fam["output"] == "background" else ["true_z"]
        useful += ["gp_bkg"] if fam["input"] == "gp" else []
        useful += ["mu", "sig"] if args.fresh_noise else []
        tr = {k: tr[k] for k in useful}                 # drop the unused columns (RAM)
        tr = stock_to_gpu(tr, useful)
    on_gpu = isinstance(tr["counts"], torch.Tensor)

    P = args.population
    folder = Path(args.out)
    folder.mkdir(exist_ok=True)
    name = f"{args.family}_pop{P}"
    state_path = folder / f"{name}_state.pt"
    first_round, best_overall = 1, -1.0
    members = []
    if args.resume:
        if not state_path.exists():
            raise SystemExit(f"--resume: {state_path} not found (it is written after each finished round).")
        saved = torch.load(state_path, map_location=DEVICE, weights_only=False)
        members = [Member.from_state(m) for m in saved["members"]]
        if len(members) != P:
            raise SystemExit(f"--resume: the saved population has {len(members)} networks, not {P}.")
        rng.bit_generator.state = saved["rng"]
        gen.set_state(saved["gen"].cpu())                # torch.load(map_location=cuda) moved it to the GPU
        first_round, best_overall = saved["round"] + 1, saved["best_overall"]
        print(f"Resuming {name} after round {saved['round']} (best selection AUC so far {best_overall:.4f})")
    elif args.init:
        ck = torch.load(args.init, map_location=DEVICE, weights_only=False)
        if ck["settings"]["family"] != args.family:
            raise SystemExit(f"--init: {args.init} is a {ck['settings']['family']} model, not {args.family}.")
        for k in range(P):
            factor = 1.0 if k == 0 else float(2 ** rng.uniform(-1, 1))      # network 0 keeps the saved lr
            mb = Member(dict(ck["settings"]), ck.get("lr", 5e-4) * factor, ck.get("wd", 1e-4), k)
            mb.model.load_state_dict(ck["state"])
            mb.ema.module.load_state_dict(ck["state"])
            mb.ema.n = 10 ** 6                                                # EMA already warmed up
            mb.lineage = ck.get("lineage", "init")
            members.append(mb)
        best_overall = -1.0 if args.finetune else float(ck.get("selection_auc", -1.0))
        print(f"Starting from {args.init} (selection AUC {best_overall:.4f}), learning rates varied around {ck.get('lr', 5e-4):.1e}")
    for k in range(P if not members else 0):
        st = dict(family=args.family, width=int(rng.choice(args.widths)),
                  depth=int(rng.choice(args.depths)), dropout=float(rng.choice([0.0, 0.05, 0.1])))
        if P == 1:
            st.update(width=max(args.widths), depth=max(args.depths))
        lr = float(10 ** rng.uniform(-3.7, -2.7)) if P > 1 else 5e-4
        wd = float(10 ** rng.uniform(-5, -2)) if P > 1 else 1e-4
        members.append(Member(st, lr, wd, k))
    for k, mb in enumerate(members):
        print(f"  network {k:2d}: {mb.settings['width']}x{mb.settings['depth']}, "
              f"{n_parameters(mb.model) / 1e6:.2f} M parameters, lr {mb.lr:.1e}")

    log_path = folder / f"{name}_log.csv"
    continuing = (args.resume or args.init) and log_path.exists()
    log = open(log_path, "a" if continuing else "w", newline="")       # resume / init: keep the previous rounds
    wr = csv.writer(log)
    if not continuing:
        wr.writerow(["round", "network", "lineage", "width", "depth", "lr", "wd", "loss", "selection_auc", "z_err_at_peak", "seconds"])
    if args.init:
        try:                                                              # number the new rounds after the old ones
            with open(log_path) as f:
                first_round = 1 + max(int(r[0]) for r in csv.reader(f) if r and r[0].isdigit())
        except (OSError, ValueError):
            pass
        args.rounds += first_round - 1
    t0 = time.time()

    for rnd in range(first_round, args.rounds + 1):
        for k, mb in enumerate(members):
            ts = time.time()
            loss_sum = torch.zeros((), device=DEVICE)
            for _ in range(args.steps):
                if on_gpu:
                    idx = torch.randint(0, M, (args.batch,), device=DEVICE, generator=gen)
                else:
                    idx = np.sort(rng.integers(0, M, args.batch))
                batch = prepare_batch(tr, idx, args.family, args.fresh_noise, gen)
                l = loss_fn(mb.model, batch, args.family)
                mb.opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(mb.model.parameters(), 1.0)
                mb.opt.step()
                mb.ema.update_parameters(mb.model)
                loss_sum += l.detach()                 # no .item() at every step: the GPU doesn't wait for the CPU
                mb.steps += 1
            mb.score, mb.err = evaluate(mb.ema.module, sel, args.family, n_max=args.n_selection)
            wr.writerow([rnd, k, mb.lineage, mb.settings["width"], mb.settings["depth"], f"{mb.lr:.2e}",
                         f"{mb.wd:.2e}", f"{loss_sum.item() / args.steps:.4f}", f"{mb.score:.4f}", f"{mb.err:.3f}",
                         f"{time.time() - ts:.1f}"])
            log.flush()
        ranked = sorted(members, key=lambda m: -m.score)
        top = ranked[0]
        dt = time.time() - t0
        done = rnd - first_round + 1
        print(f"round {rnd:3d}/{args.rounds} | best AUC {top.score:.4f} (Z err at peak {top.err:.2f}, "
              f"{top.settings['width']}x{top.settings['depth']}) | median "
              f"{np.median([m.score for m in members]):.4f} | {dt / 60:.1f} min, ~{dt / done * (args.rounds - rnd) / 60:.0f} min left",
              flush=True)
        if top.score > best_overall:
            best_overall = top.score
            torch.save(dict(settings=top.settings, state=top.ema.module.state_dict(), selection_auc=top.score,
                            z_err=top.err, round=rnd, lr=top.lr, wd=top.wd, lineage=top.lineage),
                       folder / f"{args.family}_best.pt")
        if P >= 4 and rnd < args.rounds:
            q = max(1, P // 4)
            for loser in ranked[-q:]:
                loser.copy_from(ranked[int(rng.integers(0, q))], rng)
        if P > 1:
            save_population(state_path, members, rnd, best_overall, rng, gen)
    # At the end, also keep the best network of each lineage (for a varied jury)
    lineages = {}
    for mb in sorted(members, key=lambda m: -m.score):
        lineages.setdefault(mb.lineage, mb)
    for i, mb in enumerate(list(lineages.values())[:3]):
        torch.save(dict(settings=mb.settings, state=mb.ema.module.state_dict(), selection_auc=mb.score,
                        z_err=mb.err, lineage=mb.lineage), folder / f"{args.family}_lineage{i + 1}.pt")
    log.close()
    with open(folder / f"{name}_summary.json", "w") as f:
        json.dump(dict(family=args.family, population=P, rounds=args.rounds, steps=args.steps, batch=args.batch,
                       best_selection_auc=best_overall, minutes=round((time.time() - t0) / 60, 1),
                       training_histos=M, fresh_noise=args.fresh_noise), f, indent=2)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best selection AUC: {best_overall:.4f} "
          f"-> {folder / (args.family + '_best.pt')}")


if __name__ == "__main__":
    main()
