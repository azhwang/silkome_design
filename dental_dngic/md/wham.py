"""
1D weighted histogram analysis (WHAM) for umbrella sampling, with a
self-test against a known potential.

Run: python3 wham.py   (self-test)
"""

import numpy as np

KT_300 = 2.494339  # kJ/mol at 300 K


def wham(samples, centers, k, bins, kT=KT_300, tol=1e-7, max_iter=100000):
    """Unbiased free-energy profile from harmonic umbrella windows.

    samples: list of 1D arrays (reaction coordinate per window)
    centers: window centers; k: force constant (energy / coord^2),
    bias = 0.5 k (x - c)^2. Returns bin centers and F (kT units -> kJ/mol).
    """
    edges = bins
    mid = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(s, edges)[0] for s in samples], float)   # (W, B)
    N = H.sum(1)
    total = H.sum(0)
    bias = 0.5 * k * (mid[None, :] - np.asarray(centers)[:, None]) ** 2 / kT   # (W, B)
    f = np.zeros(len(samples))
    for _ in range(max_iter):
        denom = (N[:, None] * np.exp(f[:, None] - bias)).sum(0)
        p = np.where(total > 0, total / denom, 0.0)
        f_new = -np.log((p[None, :] * np.exp(-bias)).sum(1))
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    with np.errstate(divide="ignore"):
        F = -np.log(p / p.sum()) * kT
    F[~np.isfinite(F)] = np.nan
    return mid, F


def self_test(seed=0):
    """Sample a double well W(x) under umbrella biases; WHAM must recover W."""
    rng = np.random.default_rng(seed)
    kT = KT_300
    W = lambda x: 12.0 * ((x - 5) ** 2 - 1.0) ** 2 / 2 - 3.0 * x  # kJ/mol
    centers = np.arange(2.5, 8.01, 0.4)
    k = 40.0
    grid = np.linspace(0, 10, 20001)
    samples = []
    for c in centers:
        p = np.exp(-(W(grid) + 0.5 * k * (grid - c) ** 2) / kT)
        p /= p.sum()
        samples.append(rng.choice(grid, size=4000, p=p))
    bins = np.linspace(2.5, 8.0, 56)
    mid, F = wham(samples, centers, k, bins, kT)
    ref = W(mid)
    ok = np.isfinite(F)
    err = (F[ok] - F[ok].mean()) - (ref[ok] - ref[ok].mean())
    return np.sqrt(np.mean(err ** 2)), np.ptp(ref[ok])


if __name__ == "__main__":
    rms, span = self_test()
    print(f"WHAM self-test: RMS error {rms:.2f} kJ/mol over a {span:.0f} kJ/mol profile")
