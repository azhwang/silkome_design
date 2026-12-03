"""
Optics model: how closely must DN-GIC's glass match its matrix in refractive
index for light to cure a 4 mm layer and for the material to look
translucent?

Physics
-------
* Mie theory (Bohren & Huffman algorithm, written here in numpy) gives the
  scattering efficiency Q_sca and asymmetry g of a glass sphere of index
  n_p in a matrix of index n_m at the curing wavelength (470 nm).
* Filler at volume fraction f with diameter d gives a scattering
  coefficient mu_s = f * Q_sca * 3 / (2 d) and a reduced (transport)
  coefficient mu_s' = mu_s (1 - g). Independent scattering is assumed;
  dense packing actually lowers scattering somewhat, so the index-match
  tolerance found here is on the strict (conservative) side.
* Camphorquinone in the resin share of the matrix absorbs (mu_a).
* Light falls off with depth as exp(-mu_eff z), with the diffusion
  approximation mu_eff = sqrt(3 mu_a (mu_a + mu_s')), floored at
  mu_a (pure absorption). A depth cures when its
  irradiance is at least a fraction F_c of the surface value
  (assumption: F_c = 0.10, varied 0.05-0.20).
* Translucency: diffuse transmittance of a 1 mm slab (Kubelka-Munk with
  S = 0.75 mu_s', K = 2 mu_a).

Not modeled: the silica-gel shell that forms on glass particles during
the acid-base reaction (index ~1.45; a known reason glass ionomers look
opaque), porosity, pigments, and photobleaching of camphorquinone.

Refractive indices for the matrix are approximate ranges, not sourced
measurements; the output is a *tolerance* on index mismatch plus the
matrix index window the glass must hit, which should then be checked by
measuring a few glass melts and set matrix films.

Run: python3 optics_cure.py
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

LAMBDA_UM = 0.470          # curing light (blue LED peak)
F_FILL = 0.50              # glass volume fraction in the set paste
SIZES_UM = ((3.0, 0.7), (0.5, 0.3))   # (diameter, volume share): bimodal glass
F_C = 0.10                 # cure threshold: fraction of surface irradiance

# Camphorquinone absorption in the resin phase at 470 nm (approximate):
# molar absorptivity ~40 L/(mol cm), 0.5 wt% CQ, MW 166, density 1.1 g/cm3
CQ_MU_A_RESIN_PER_MM = 2.303 * 40 * (0.005 * 1.1 / 166 * 1000) / 10
BACKGROUND_MU_A_PER_MM = 0.02   # weak absorption of glass and gel (assumed)

# Matrix refractive index ranges (approximate, from memory: verify)
N_GEL = (1.48, 1.46, 1.50)        # polyacrylate salt hydrogel
N_RESIN_CURED = (1.515, 1.50, 1.53)
CURE_SHIFT = (0.02, 0.015, 0.03)  # resin index rise on polymerization


# ------------------------------------------------------------------- Mie

def mie_qsca_g(m, x):
    """Scattering efficiency and asymmetry parameter of a sphere.

    m: relative refractive index (real or complex), x: size parameter
    2 pi r n_medium / lambda. Bohren & Huffman (1983) BHMIE recurrences.
    """
    nstop = int(x + 4 * x ** (1 / 3) + 2)
    y = m * x
    nmx = int(max(nstop, abs(y))) + 16
    D = np.zeros(nmx + 1, dtype=complex)
    for n in range(nmx, 0, -1):
        D[n - 1] = n / y - 1 / (D[n] + n / y)
    psi0, psi1 = np.cos(x), np.sin(x)
    chi0, chi1 = -np.sin(x), np.cos(x)
    xi1 = psi1 - 1j * chi1
    a = np.zeros(nstop + 2, dtype=complex)
    b = np.zeros(nstop + 2, dtype=complex)
    for n in range(1, nstop + 1):
        psi = (2 * n - 1) * psi1 / x - psi0
        chi = (2 * n - 1) * chi1 / x - chi0
        xi = psi - 1j * chi
        da = D[n] / m + n / x
        db = m * D[n] + n / x
        a[n] = (da * psi - psi1) / (da * xi - xi1)
        b[n] = (db * psi - psi1) / (db * xi - xi1)
        psi0, psi1 = psi1, psi
        chi0, chi1 = chi1, chi
        xi1 = psi1 - 1j * chi1
    n = np.arange(1, nstop + 1)
    an, bn = a[1:nstop + 1], b[1:nstop + 1]
    qsca = 2 / x ** 2 * np.sum((2 * n + 1) * (np.abs(an) ** 2 + np.abs(bn) ** 2))
    an1, bn1 = a[2:nstop + 2], b[2:nstop + 2]
    gq = 4 / x ** 2 * (np.sum(n * (n + 2) / (n + 1) * np.real(an * np.conj(an1) + bn * np.conj(bn1)))
                       + np.sum((2 * n + 1) / (n * (n + 1)) * np.real(an * np.conj(bn))))
    return qsca, (gq / qsca if qsca > 0 else 0.0)


def verify_mie():
    """Rayleigh limit and large-sphere extinction paradox checks."""
    m, x = 1.05, 0.05
    q, _ = mie_qsca_g(m, x)
    ray = 8 / 3 * x ** 4 * abs((m ** 2 - 1) / (m ** 2 + 2)) ** 2
    q_big, _ = mie_qsca_g(1.5, 400.0)
    return ray, q, q_big


# --------------------------------------------------------------- transport

def reduced_scattering(n_p, n_m, f=F_FILL, sizes=SIZES_UM, spread=0.25, n_pts=9):
    """mu_s' (1/mm) of a polydisperse filler, lognormal spread around each mode."""
    if abs(n_p - n_m) < 1e-6:
        return 0.0
    mus_red = 0.0
    z = np.linspace(-2, 2, n_pts)
    w = np.exp(-z ** 2 / 2)
    w /= w.sum()
    for d0, share in sizes:
        for zi, wi in zip(z, w):
            d = d0 * np.exp(spread * zi)
            x = np.pi * d * n_m / LAMBDA_UM
            q, g = mie_qsca_g(n_p / n_m, x)
            mus = f * share * wi * q * 3 / (2 * d) * 1000.0     # 1/um -> 1/mm
            mus_red += mus * (1 - g)
    return mus_red


def mu_a(phi, f=F_FILL):
    return CQ_MU_A_RESIN_PER_MM * phi * (1 - f) + BACKGROUND_MU_A_PER_MM


def mu_eff(mua, musr):
    """Diffusion-approximation attenuation, floored at pure absorption.

    For weak scattering this slightly overstates attenuation (sqrt(3) mu_a
    vs mu_a), i.e. errs toward a shallower, more conservative cure depth.
    """
    return max(np.sqrt(3 * mua * (mua + musr)), mua)


def depth_of_cure(mua, musr, Fc=F_C):
    return np.log(1 / Fc) / mu_eff(mua, musr)


def km_transmittance(mua, musr, thickness_mm=1.0):
    S, K = 0.75 * musr, 2 * mua
    if S < 1e-9:
        return np.exp(-K * thickness_mm)
    a = 1 + K / S
    b = np.sqrt(a * a - 1)
    return b / (a * np.sinh(b * S * thickness_mm) + b * np.cosh(b * S * thickness_mm))


def matrix_index(phi, n_gel, n_resin_cured, shift, cured):
    n_res = n_resin_cured if cured else n_resin_cured - shift
    return (1 - phi) * n_gel + phi * n_res


# ------------------------------------------------------------------- main

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("1. Mie verification")
    ray, q, qb = verify_mie()
    print(f"   Rayleigh limit: analytic {ray:.4e}, Mie {q:.4e}  (rel err {abs(q-ray)/ray:.1e})")
    print(f"   large sphere x=400: Q_sca = {qb:.3f} (should approach 2)")

    phi = 0.60   # resin fraction chosen by the shrinkage model
    n_m = 1.50
    print(f"\n2. Mismatch tolerance at phi = {phi} (matrix n = {n_m}, f = {F_FILL}, bimodal 3 / 0.5 um)")
    print(f"   camphorquinone mu_a in resin = {CQ_MU_A_RESIN_PER_MM:.2f} /mm; paste mu_a = {mu_a(phi):.3f} /mm")
    dns = np.concatenate([[0.0], np.geomspace(0.001, 0.08, 40)])
    rows = []
    for dn in dns:
        musr = reduced_scattering(n_m + dn, n_m)
        ma = mu_a(phi)
        rows.append((dn, musr, depth_of_cure(ma, musr), depth_of_cure(ma, musr, 0.05),
                     depth_of_cure(ma, musr, 0.20), km_transmittance(ma, musr)))
    rows = np.array(rows)
    print("   |dn|    mu_s' (/mm)  depth of cure mm (Fc .10 / .05 / .20)  T(1 mm)")
    for r in rows[::5]:
        print(f"   {r[0]:.4f}  {r[1]:10.2f}  {r[2]:6.1f} / {r[3]:5.1f} / {r[4]:5.1f}            {r[5]:.2f}")

    def tol(col, target=4.0):
        ok = rows[rows[:, col] >= target]
        return ok[-1, 0] if len(ok) else 0.0
    t10, t05, t20 = tol(2), tol(3), tol(4)
    print(f"   largest |dn| still curing 4 mm: {t10:.4f} (Fc 0.10); range {t20:.4f}-{t05:.4f} over Fc 0.20-0.05")

    print("\n3. Matrix index window the glass must hit (Monte Carlo over index ranges)")
    rng = np.random.default_rng(7)
    tri = lambda t: rng.triangular(t[1], t[0], t[2])
    unc, cur = [], []
    for _ in range(5000):
        g, r, s = tri(N_GEL), tri(N_RESIN_CURED), tri(CURE_SHIFT)
        unc.append(matrix_index(phi, g, r, s, cured=False))
        cur.append(matrix_index(phi, g, r, s, cured=True))
    unc, cur = np.array(unc), np.array(cur)
    print(f"   matrix n before cure: median {np.median(unc):.4f} (5-95 % {np.percentile(unc,5):.4f}-{np.percentile(unc,95):.4f})")
    print(f"   matrix n after cure:  median {np.median(cur):.4f} (5-95 % {np.percentile(cur,5):.4f}-{np.percentile(cur,95):.4f})")
    shift_phi = np.median(cur - unc)
    print(f"   index rise on cure at phi={phi}: {shift_phi:.4f}  -> glass matched midway stays within "
          f"+/-{shift_phi/2:.4f} of both states")
    target = 0.5 * (np.median(unc) + np.median(cur))
    print(f"   target glass index ~{target:.3f}; tolerance band +/-{t10:.3f} for 4 mm light cure")
    if shift_phi / 2 > t10:
        print("   NOTE: the cure-induced index shift alone exceeds the tolerance -> 4 mm light cure "
              "needs the redox dark cure; light cure alone cannot cover both states.")

    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(rows[1:, 0], rows[1:, 2], label="F_c = 0.10")
    ax[0].fill_between(rows[1:, 0], rows[1:, 4], rows[1:, 3], alpha=0.2, label="F_c 0.05-0.20")
    ax[0].axhline(4, color="k", lw=0.7, ls="--")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("|glass - matrix| refractive index")
    ax[0].set_ylabel("light-cure depth (mm)")
    ax[0].set_title(f"Depth of cure vs index mismatch (phi={phi})", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[1].hist(unc, bins=60, alpha=0.6, label="matrix before cure")
    ax[1].hist(cur, bins=60, alpha=0.6, label="matrix after cure")
    ax[1].set_xlabel("refractive index")
    ax[1].set_title("Matrix index the glass must match (uncertainty)", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "optics_tolerance.png"), dpi=150)
    print("\n   wrote figures/optics_tolerance.png")
