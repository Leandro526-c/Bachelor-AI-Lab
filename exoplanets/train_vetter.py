"""Level 2: train one judge (J1..J6) to tell planets from impostors on folded TESS light curves.

The networks are those of the bump hunt (bump_hunt_v2/networks.py), unchanged except for their first
layer (the "stem"), which must read the transit channels instead of the histogram channels:
  - global output ("bump or not" in the bump hunt) -> "planet or not";
  - per-bin output (Z per bin in the bump hunt)   -> "is this bin inside the transit" (auxiliary task).
With --init, the architecture AND the weights come from a bump-hunt model (e.g. models_turnon/J1_best.pt);
the stem is rebuilt, but the weights that read the counts are copied with a minus sign onto the weights
that read the folded dip (and onto the significance channel for the families with a background): the
dip is shown to the judge as a bump. With --scratch, the same architecture starts from random weights:
comparing both answers "does what the judge learned on bumps help here?".
If --init is a vetting judge saved by this script (e.g. models_vet/J1_init.pt), it is fine-tuned as it is
(used for the ultra-short-period judges, models_usp/).

Usage: python train_vetter.py --family J1 --init ../bump_hunt_v2/models_turnon/J1_best.pt \
           --train stocks/vet_train.npz --val stocks/vet_val.npz --out models_vet [--scratch]
"""
import argparse, csv, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bump_hunt_v2"))
sys.path.insert(0, HERE)
from networks import build, FAMILIES        # noqa: E402
from views import CHANNELS                  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KIND_OF = {f: v["input"] for f, v in FAMILIES.items()}          # raw / gp / poly, as in the bump hunt
# which new channel receives which old stem channel (old: 0 counts, 1 mask, 2 pulls, 3 log background)
TRANSFER = {"raw": {0: (0, -1.0), 5: (1, 1.0)},
            "gp": {0: (0, -1.0), 5: (1, 1.0), 11: (2, -1.0)},
            "poly": {0: (0, -1.0), 5: (1, 1.0), 13: (2, -1.0)}}


def build_vetter(family, init_path, scratch=False, seed=0):
    torch.manual_seed(seed)
    ck = torch.load(init_path, map_location="cpu", weights_only=False)
    if "channels" in ck:                                   # already a vetting judge: fine-tune it as it is
        if ck["family"] != family:
            raise SystemExit(f"{init_path} is a {ck['family']} judge, not {family}")
        settings = dict(ck["settings"])
        model = build(settings)
        q = settings["width"] // 4
        model.stem = nn.ModuleList([nn.Conv1d(len(ck["channels"]), q, k, padding=k // 2) for k in (3, 5, 9, 15)])
        model.load_state_dict(ck["state"])
        return model, settings, list(ck["channels"])
    settings = dict(ck["settings"])
    if settings["family"] != family:
        raise SystemExit(f"{init_path} is a {settings['family']} model, not {family}")
    model = build(settings)
    old_stem = None
    if not scratch:
        model.load_state_dict(ck["state"])
        old_stem = [(c.weight.detach().clone(), c.bias.detach().clone()) for c in model.stem]
    kind = KIND_OF[family]
    chans = CHANNELS[kind]
    q = settings["width"] // 4
    model.stem = nn.ModuleList([nn.Conv1d(len(chans), q, k, padding=k // 2) for k in (3, 5, 9, 15)])
    if old_stem is not None:
        with torch.no_grad():
            for conv, (w, b) in zip(model.stem, old_stem):
                conv.weight.mul_(0.1)                       # new channels start small
                conv.bias.copy_(b)
                for new_c, (old_c, sign) in TRANSFER[kind].items():
                    conv.weight[:, chans.index(new_c)] = sign * w[:, old_c]
    return model, settings, chans


def load(path, chans):
    d = np.load(path)
    x = torch.tensor(d["x"][:, chans].astype(np.float32))
    y = torch.tensor(d["label"].astype(np.float32))
    m = torch.tensor(d["in_transit"].astype(np.float32))
    return x, y, m, d


def auc(score, label):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def augment(x, mask_bins, gen):
    """Time reversal (a transit is symmetric) and odd/even swap, applied to whole examples."""
    flip = torch.rand(x.shape[0], generator=gen, device=x.device) < 0.5
    x = torch.where(flip[:, None, None], x.flip(-1), x)
    mask_bins = torch.where(flip[:, None], mask_bins.flip(-1), mask_bins)
    return x, mask_bins


@torch.no_grad()
def predict(model, x, batch=1024):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(DEVICE)
        mask = torch.ones(xb.shape[0], xb.shape[2], dtype=torch.bool, device=DEVICE)
        _, g = model(xb, mask)
        out.append(g.float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--init", required=True, help="bump-hunt model giving the architecture (and the weights unless --scratch)")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="models_vet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux", type=float, default=0.3, help="weight of the per-bin in-transit task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=None, help="for quick tests")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.family}_{'scratch' if a.scratch else 'init'}"

    model, settings, chans = build_vetter(a.family, a.init, a.scratch, a.seed)
    model.to(DEVICE)
    xt, yt, mt, _ = load(a.train, chans)
    xv, yv, _, _ = load(a.val, chans)
    if a.max_train:
        xt, yt, mt = xt[:a.max_train], yt[:a.max_train], mt[:a.max_train]
    xt, yt, mt = xt.to(DEVICE), yt.to(DEVICE), mt.to(DEVICE)
    n = len(xt)
    steps_per_epoch = max(n // a.batch, 1)
    total = a.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    gen = torch.Generator(device=DEVICE); gen.manual_seed(a.seed)
    pos_weight = ((1 - yt.mean()) / yt.mean()).detach().clone()   # balance planets / impostors
    print(f"{tag}: {settings}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
          f"{n} training examples ({int(yt.sum())} planets), {len(xv)} validation, device {DEVICE}", flush=True)

    log = open(os.path.join(a.out, f"{tag}_log.csv"), "w", newline="")
    wr = csv.writer(log); wr.writerow(["epoch", "train_loss", "val_auc", "seconds"])
    best, t0 = -1.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen, device=DEVICE)
        tot = 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * a.batch:(s + 1) * a.batch]
            xb, mb = augment(xt[idx], mt[idx], gen)
            mask = torch.ones(xb.shape[0], xb.shape[2], dtype=torch.bool, device=DEVICE)
            per_bin, glob = model(xb, mask)
            loss = F.binary_cross_entropy_with_logits(glob, yt[idx], pos_weight=pos_weight) \
                + a.aux * F.binary_cross_entropy_with_logits(per_bin, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item()
        va = auc(predict(model, xv), yv.numpy())
        wr.writerow([ep, f"{tot / steps_per_epoch:.4f}", f"{va:.4f}", f"{time.time() - t0:.0f}"]); log.flush()
        print(f"  epoch {ep:2d}: loss {tot / steps_per_epoch:.4f}, validation AUC {va:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if va > best:
            best = va
            torch.save(dict(settings=settings, state=model.state_dict(), family=a.family, channels=chans,
                            scratch=a.scratch, init=a.init, val_auc=va, epoch=ep), os.path.join(a.out, f"{tag}.pt"))
    print(f"{tag}: best validation AUC {best:.4f}")


if __name__ == "__main__":
    main()
