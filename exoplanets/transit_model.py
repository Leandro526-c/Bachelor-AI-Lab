"""Simple physical models used to inject fake signals into real TESS light curves (level 2).

Planet transit: circular orbit, quadratic limb darkening, small-planet approximation of Mandel & Agol
(2002): the flux lost is the overlapping area of the two disks times the local surface brightness of
the star under the planet. Exact enough for training (errors well below the TESS noise).

Eclipsing binary (EB): the same geometry with a large radius ratio gives the primary eclipse
(often V-shaped when grazing); a secondary eclipse half an orbit later (or slightly off 0.5 for an
eccentric orbit) with a depth ratio set by the two stars' surface brightness; optional ellipsoidal
variation (tidally deformed stars, two bumps per orbit). A "blended" EB is a binary star on the same
pixels as the target: all its signals are diluted by the flux of the target, so it can mimic a small planet.
"""
import numpy as np

U1, U2 = 0.40, 0.25          # typical quadratic limb darkening in the TESS band for a Sun-like star


def overlap_fraction(z, k):
    """Area of the star (radius 1) covered by a disk of radius k at distance z, divided by pi*k^2."""
    z = np.abs(z)
    out = np.zeros_like(z, dtype=float)
    full = z <= 1 - k
    out[full] = 1.0 if k <= 1 else 1.0 / k**2
    part = (z > abs(1 - k)) & (z < 1 + k)
    zp = z[part]
    k0 = np.arccos(np.clip((k**2 + zp**2 - 1) / (2 * k * zp), -1, 1))
    k1 = np.arccos(np.clip((1 - k**2 + zp**2) / (2 * zp), -1, 1))
    area = k**2 * k0 + k1 - 0.5 * np.sqrt(np.clip(4 * zp**2 - (1 + zp**2 - k**2) ** 2, 0, None))
    out[part] = area / (np.pi * k**2)
    if k > 1:                                    # companion bigger than the star: total eclipse possible
        out[z <= k - 1] = 1.0 / k**2
    return out


def intensity(r, u1=U1, u2=U2):
    mu = np.sqrt(np.clip(1 - r**2, 0, 1))
    return (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)   # normalised to the mean


def eclipse(t, t0, period, k, a_rs, b, phase_offset=0.0):
    """Fraction of the star's light lost at times t (>= 0). phase_offset shifts the eclipse (0.5 = secondary)."""
    ph = 2 * np.pi * (((t - t0) / period - phase_offset + 0.5) % 1.0 - 0.5)
    front = np.cos(ph) > 0
    z = np.sqrt((a_rs * np.sin(ph)) ** 2 + (b * np.cos(ph)) ** 2)
    lost = np.zeros_like(t, dtype=float)
    zf = z[front]
    lost[front] = k**2 * overlap_fraction(zf, k) * intensity(np.minimum(zf, 1.0))
    return np.minimum(lost, 1.0)


def a_over_rstar(period, rstar=1.0):
    """Kepler's third law, mass from a rough main-sequence relation M ~ R^1.25 (solar units)."""
    mstar = np.clip(rstar, 0.1, 3.0) ** 1.25
    return 4.2083 * period ** (2 / 3) * mstar ** (1 / 3) / rstar


def duration(period, a_rs, k, b):
    """Total transit duration (days), circular orbit."""
    x = np.sqrt(np.clip((1 + k) ** 2 - b**2, 0, None)) / a_rs
    return period / np.pi * np.arcsin(np.clip(x, 0, 1))


def planet(t, rng, rstar, period=None, depth=None):
    """Random planet transit. Returns (relative flux model, parameters)."""
    P = period if period is not None else np.exp(rng.uniform(np.log(0.5), np.log(13.5)))
    d = depth if depth is not None else np.exp(rng.uniform(np.log(1e-4), np.log(3e-2)))
    k = np.sqrt(d)
    b = rng.uniform(0, 0.9)
    a = a_over_rstar(P, rstar)
    t0 = rng.uniform(t.min(), t.min() + P)
    model = 1 - eclipse(t, t0, P, k, a, b)
    return model, dict(kind="planet", period=P, t0=t0, k=k, b=b, a_rs=a,
                       duration=duration(P, a, k, b), depth=float(1 - model.min()) if model.min() < 1 else d)


def binary(t, rng, rstar, blended=False, prange=None):
    """Random eclipsing binary, on the target (deep) or blended with it (diluted). prange = (Pmin, Pmax) in days."""
    lo, hi = prange if prange is not None else (0.5, 13.5)
    P = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    k = rng.uniform(0.2, 1.2)                  # companion radius / primary radius
    a = a_over_rstar(P, rstar) * rng.uniform(0.8, 1.6)   # two stars: larger total mass
    grazing = rng.random() < 0.5
    b = rng.uniform(max(0.0, 1 + k - 0.6 * k), 1 + 0.9 * k) if grazing else rng.uniform(0, max(0.0, 1 - k) + 0.3)
    t0 = rng.uniform(t.min(), t.min() + P)
    sb_ratio = rng.uniform(0.05, 1.0) if rng.random() < 0.8 else 0.02  # companion / primary surface brightness
    ecc_shift = rng.normal(0, 0.03) if rng.random() < 0.2 else 0.0     # eccentric: secondary not exactly at 0.5
    l2 = k**2 * sb_ratio                       # companion light, in units of the primary's light
    prim = eclipse(t, t0, P, k, a, b) / (1 + l2)                       # fraction of the TOTAL light lost
    sec = eclipse(t, t0, P, 1 / k, a / k, b / k, phase_offset=0.5 + ecc_shift) * l2 / (1 + l2)
    ell = rng.uniform(0, 0.1) * prim.max() * (rng.random() < 0.4)
    ellip = ell * (1 - np.cos(4 * np.pi * (t - t0) / P)) / 2
    lost = prim + sec + ellip
    dil = np.exp(rng.uniform(np.log(0.003), np.log(0.3))) if blended else 1.0
    model = 1 - dil * lost
    return model, dict(kind="blended_binary" if blended else "binary", period=P, t0=t0, k=k, b=b, a_rs=a,
                       duration=duration(P, a, min(k, 1.0), min(b, 1 + min(k, 1.0) - 1e-3)),
                       depth=float(dil * prim.max()), secondary=float(dil * sec.max()), dilution=dil)


def contact_binary(t, rng, blended=False):
    """W UMa-type contact binary: continuous light variation with two minima per orbit (often almost equal).
    Orbital periods 0.22-0.6 d, as for most contact binaries; amplitude 5-60 % on the target, diluted if blended.
    Returns (model, parameters); 'period' is the orbital period."""
    P = np.exp(rng.uniform(np.log(0.22), np.log(0.6)))
    A = np.exp(rng.uniform(np.log(0.05), np.log(0.6)))
    gamma = rng.uniform(1.0, 3.0)                      # sharper minima for larger gamma
    B = A * rng.uniform(0, 0.15)                       # unequal minima
    t0 = rng.uniform(t.min(), t.min() + P)
    ph = 2 * np.pi * (t - t0) / P
    lost = A * ((1 + np.cos(2 * ph)) / 2) ** gamma + B * (1 + np.cos(ph)) / 2
    dil = np.exp(rng.uniform(np.log(0.003), np.log(0.3))) if blended else 1.0
    model = 1 - dil * lost
    # duration of the "dip" seen by a box search: the part of each minimum deeper than half its depth
    dur = P / 2 * np.arccos(2 * 0.5 ** (1 / gamma) - 1) / np.pi
    return model, dict(kind="contact", period=P, t0=t0, depth=float(dil * (A + B)), secondary=float(dil * A),
                       duration=float(dur), dilution=dil, a_rs=np.inf, k=1.0)


def pulsator(t, rng, blended=False):
    """delta Scuti / gamma Doradus-like pulsations: 1-6 sine modes, periods 0.02-0.3 d (0.3-3 d for one
    slow mode in 30 % of the stars), amplitude of the main mode 0.2-20 ppt (diluted if blended)."""
    n = rng.integers(1, 7)
    periods = np.exp(rng.uniform(np.log(0.02), np.log(0.3), n))
    if rng.random() < 0.3:
        periods[0] = np.exp(rng.uniform(np.log(0.3), np.log(3.0)))
    amps = np.exp(rng.uniform(np.log(2e-4), np.log(2e-2))) * np.concatenate([[1.0], rng.uniform(0.05, 0.8, n - 1)])
    phases = rng.uniform(0, 2 * np.pi, n)
    var = np.sum(amps[:, None] * np.sin(2 * np.pi * t[None, :] / periods[:, None] + phases[:, None]), axis=0)
    dil = np.exp(rng.uniform(np.log(0.003), np.log(0.3))) if blended else 1.0
    return 1 + dil * var, dict(kind="pulsator", periods=periods, amplitudes=amps * dil)
