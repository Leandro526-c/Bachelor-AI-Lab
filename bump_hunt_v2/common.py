"""
Shared tools: loading the stocks, polynomial background, vectorized likelihood scan (GPU),
network inputs, metrics (AUC…).

The scan reproduces EXACTLY the definition of Bump_Generation's `true_z` (workspace.py):
hypothesis = Gaussian of width 1 bin centred on each bin, normalized to 1 over the histo,
μ̂ fitted by Poisson likelihood with the background FIXED, q0 = 2 [NLL(0) − NLL(μ̂)], Z = sign(μ̂)·√q0.
The only difference: all bins of all histos are done at once (vectorized Newton) instead of
a Python loop, hence a ~1000× speed-up.
"""
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Stocks generated before the repository was translated to English (e.g. release stocks-v1) use these key names.
OLD_KEYS = {"famille": "family", "familles": "families"}


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def load_stock(path, n_max=None):
    d = np.load(path, allow_pickle=False)
    s = {OLD_KEYS.get(k, k): d[k] for k in d.files}
    if n_max is not None:
        M = len(s["label"])
        for k, v in s.items():
            if k != "families" and v.ndim >= 1 and len(v) == M:
                s[k] = v[:n_max]
    return s


def to_tensors(stock, idx, keys=("counts", "bkg", "true_z", "sig", "mask", "label", "mu", "gp_bkg", "poly_bkg"), device=DEVICE):
    out = {}
    for k in keys:
        if k in stock:
            v = stock[k]
            if isinstance(v, torch.Tensor):            # stock already on the GPU: plain indexing, nothing to copy
                out[k] = v[idx]
            else:
                out[k] = torch.from_numpy(np.ascontiguousarray(v[idx])).to(device, non_blocking=True)
    out["mask"] = out["mask"].bool()
    return out


def stock_to_gpu(stock, keys):
    """Copies the useful columns of the stock into GPU memory once and for all (and frees the RAM).
    Batches are then drawn directly on the GPU: no more waiting for the CPU between two steps.
    Returns the modified stock, or the stock unchanged if the card doesn't have enough memory."""
    if DEVICE.type != "cuda":
        return stock
    gpu = {}
    try:
        for k in keys:
            if k in stock:
                v = torch.from_numpy(stock[k])
                gpu[k] = (v.bool() if k == "mask" else v).to(DEVICE)
    except torch.OutOfMemoryError:
        del gpu
        torch.cuda.empty_cache()
        print("  not enough GPU memory: the stock stays in RAM (slower, but it works)")
        return stock
    stock = dict(stock)
    stock.update(gpu)
    gb = sum(v.numel() * v.element_size() for v in gpu.values()) / 1e9
    print(f"  training stock copied to the GPU: {', '.join(gpu)} ({gb:.1f} GB)")
    return stock


# ----------------------------------------------------------------------------------------------
# "Classical" background: log-polynomial Poisson regression (IRLS), vectorized
# ----------------------------------------------------------------------------------------------
def polynomial_basis(mask, degree):
    """x ∈ [-1, 1] over the valid bins of each histo; returns (B, N, degree+1) Legendre polynomials."""
    B, N = mask.shape
    L = mask.sum(1, keepdim=True).clamp(min=2).double()
    i = torch.arange(N, device=mask.device).double().expand(B, N)
    x = (2 * i / (L - 1) - 1).clamp(-1, 1)
    P = [torch.ones_like(x), x]
    for n in range(1, degree):
        P.append(((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1))
    return torch.stack(P[: degree + 1], -1)


def _irls(n, m, X, iterations):
    D = X.shape[-1]
    eye = 1e-8 * torch.eye(D, dtype=torch.float64, device=n.device)
    z = torch.log(n + 0.5)              # start: weighted least squares on log(n + 0.5)
    W = (n + 0.5) * m
    for _ in range(iterations + 1):
        XtW = X.transpose(1, 2) * W.unsqueeze(1)
        beta = torch.linalg.solve(XtW @ X + eye, (XtW @ z.unsqueeze(-1))).squeeze(-1)
        eta = (X @ beta.unsqueeze(-1)).squeeze(-1).clamp(-30, 30)
        lam = torch.exp(eta)
        z = eta + (n - lam) / lam
        W = lam * m
    dev = (2 * (lam - n + torch.where(n > 0, n * torch.log(n / lam), torch.zeros_like(n))) * m).sum(1)
    return lam * m, dev


@torch.no_grad()
def polynomial_background(counts, mask, degree=6, iterations=25, edges=(0.25, 1, 4, 16, 1e6)):
    """"Classical" background: Poisson regression with log(background) = Legendre polynomial of degree `degree`
    + log(1 + ε − u) (drop at the end of the spectrum, like the dijet function) + log(u + 1/L) (slope at the start).
    Several ε (in units of bins) are tried and, for each histo, the best fit is kept.
    On Bump_Generation backgrounds this is clearly better than a polynomial alone (lab notebook, 3 Dec.)."""
    n, m = counts.double(), mask.double()
    B, N = mask.shape
    L = mask.sum(1, keepdim=True).double().clamp(min=2)
    u = (torch.arange(N, device=mask.device).double()[None] / (L - 1)).clamp(0, 1)
    P = polynomial_basis(mask, degree)
    best, dev_min = None, None
    for e in edges:
        X = torch.cat([P, torch.log(1 + e / L - u).unsqueeze(-1), torch.log(u + 1 / L).unsqueeze(-1)], -1)
        X = X * m.unsqueeze(-1)
        lam, dev = _irls(n, m, X, iterations)
        if best is None:
            best, dev_min = lam, dev
        else:
            k = dev < dev_min
            best, dev_min = torch.where(k[:, None], lam, best), torch.minimum(dev, dev_min)
    return best.float()


# ----------------------------------------------------------------------------------------------
# Vectorized likelihood scan (given background)
# ----------------------------------------------------------------------------------------------
def templates(mask, width=1.0):
    """S[b, j, i]: Gaussian (σ = `width` bins) centred on bin j, evaluated at bins i, sum = 1."""
    B, N = mask.shape
    i = torch.arange(N, device=mask.device, dtype=torch.float64)
    S = torch.exp(-0.5 * ((i[None, :] - i[:, None]) / width) ** 2)  # (j, i)
    S = S.unsqueeze(0) * mask.double().unsqueeze(1)                  # invalid bins set to 0
    return S / S.sum(-1, keepdim=True).clamp(min=1e-300)


@torch.no_grad()
def scan_z(counts, background, mask, width=1.0, iterations=30, batch=128):
    """Z(bin) for a Gaussian hypothesis at each bin, background fixed. Returns (B, N), 0 outside the histo."""
    outputs = []
    for a in range(0, counts.shape[0], batch):
        n = counts[a:a + batch].double().unsqueeze(1)               # (b, 1, N)
        b = background[a:a + batch].double().clamp(min=1e-12).unsqueeze(1)
        mk = mask[a:a + batch]
        S = templates(mk, width)                                     # (b, N, N)
        m = mk.double().unsqueeze(1)
        # lower bound on μ: b + μ s > 0 everywhere
        ratio = torch.where(S > 1e-12, b / S.clamp(min=1e-300), torch.full_like(S, float("inf")))
        mu_min = -ratio.min(-1).values * (1 - 1e-6)                 # (b, N)
        # start: one Newton step from μ = 0
        g0 = (S * (1 - n / b) * m).sum(-1)
        h0 = (S * S * n / b ** 2 * m).sum(-1).clamp(min=1e-12)
        mu = torch.maximum(-g0 / h0, mu_min)
        for _ in range(iterations):
            lam = (b + mu.unsqueeze(-1) * S).clamp(min=1e-12)
            g = (S * (1 - n / lam) * m).sum(-1)
            h = (S * S * n / lam ** 2 * m).sum(-1)
            step = torch.where(h > 1e-12, g / h.clamp(min=1e-12), torch.sign(g) * 1e30)
            new = mu - step
            mu = torch.where(new <= mu_min, 0.5 * (mu + mu_min), new)
        lam = (b + mu.unsqueeze(-1) * S).clamp(min=1e-12)
        nll_alt = ((lam - n * torch.log(lam)) * m).sum(-1)
        nll_0 = ((b - n * torch.log(b)) * m).sum(-1)                # (b, 1) -> broadcast
        q0 = (2 * (nll_0 - nll_alt)).clamp(min=0)
        z = torch.sign(mu) * torch.sqrt(q0)
        outputs.append((z * mk.double()).float())
    return torch.cat(outputs)


# ----------------------------------------------------------------------------------------------
# Network inputs
# ----------------------------------------------------------------------------------------------
def log_normalize(counts, mask):
    y = torch.log(counts.float() + 0.5)
    m = mask.float()
    k = m.sum(1, keepdim=True).clamp(min=1)
    mean = (y * m).sum(1, keepdim=True) / k
    std = torch.sqrt((((y - mean) * m) ** 2).sum(1, keepdim=True) / k).clamp(min=1e-3)
    return ((y - mean) / std) * m, mean, std


def pulls(counts, background, mask, cut=20.0):
    p = (counts.float() - background) / torch.sqrt(background.clamp(min=0.5))
    return p.clamp(-cut, cut) * mask.float()


def inputs(batch, kind):
    """Stacks the input channels. kind ∈ {'raw', 'poly', 'gp'}. Returns (x, extras)."""
    n, mk = batch["counts"], batch["mask"]
    ln, mean, std = log_normalize(n, mk)
    channels = [ln, mk.float()]
    extras = {"mean": mean, "std": std}
    if kind in ("poly", "gp"):
        if kind == "poly":
            bkg = batch.get("poly_bkg")
            if bkg is None:
                bkg = polynomial_background(n, mk)
                batch["poly_bkg"] = bkg
        else:
            bkg = batch["gp_bkg"].float()
        channels.append(pulls(n, bkg, mk) / 5)
        channels.append(((torch.log(bkg.clamp(min=1e-3)) - mean) / std) * mk.float())
        extras["ref_bkg"] = bkg
    return torch.stack(channels, 1), extras


N_CHANNELS = {"raw": 2, "poly": 4, "gp": 4}


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def auc(score, label):
    """Area under the ROC curve (probability that a histo with a bump scores higher than one without)."""
    score, label = np.asarray(score, float), np.asarray(label).astype(bool)
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def z_max(z, mask):
    return np.where(mask, z, -np.inf).max(1)


def best_threshold(score, label):
    """Threshold that maximizes accuracy (chosen on the SELECTION set, never on the test set)."""
    s = np.unique(np.round(score, 3))
    acc = [((score > t) == label.astype(bool)).mean() for t in s]
    i = int(np.argmax(acc))
    return float(s[i]), float(acc[i])
