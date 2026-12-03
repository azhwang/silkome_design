"""
Finite-element model of shrinkage and water-expansion stress in a filled tooth.

What it models
--------------
A 2D plane-strain bucco-lingual section of a molar with a 4 mm x 4 mm
cavity (a Class I / MOD-style box), filled with a restorative that is
perfectly bonded to the cavity walls and floor. The restorative carries an
eigenstrain (a stress-free volume change): shrinkage while it cures, then
expansion as it absorbs water. The model reports:

  * normal stress across the bonded interface (tension = pulls the bond
    apart, the cause of gaps, microleakage and secondary caries);
  * cusp deflection (how far the cusp tips are pulled together or pushed
    apart, linked to post-op sensitivity and cusp cracking);

at two times: right after cure (before any water uptake) and after 7 days
in water.

Physics and numerics
--------------------
* Linear elasticity, plane strain, 4-node bilinear quads (2x2 Gauss), on a
  structured grid; written from scratch with numpy + scipy.sparse.
* Isotropic eigenstrain eps* = S_vol/3 in all three directions; in plane
  strain its in-plane load is (E/(1-2nu)) eps* [1, 1, 0].
* Curing is applied in increments of post-gel conversion. In increment k
  the modulus is E * a_k**m, so early shrinkage (soft material) builds less
  stress than late shrinkage (stiff material). Only post-gel shrinkage
  counts: before gelation the paste flows.
* Water expansion is applied afterwards in increments while the modulus
  softens from E to E_wet. A retention factor rho (0-1) optionally lets the
  cure stress partly relax by 7 days.
* Because the problem is linear for a fixed restorative modulus, unit-strain
  responses are precomputed on a grid of moduli and superposed; this makes
  Monte Carlo over material uncertainty cheap.

Known limits (read before trusting numbers)
-------------------------------------------
* 2D plane strain: real cavities are 3D; absolute stresses are indicative.
* Perfect bonding: once stress exceeds bond strength the real interface
  fails and stress redistributes; the model shows the *demand*, not what
  happens after debonding.
* Re-entrant corners (cavity floor corners, wall tops) are mathematical
  stress singularities; corner peak values grow with mesh refinement and
  are excluded from reported metrics (see CORNER_EXCLUSION_MM).
* Linear elastic restorative; viscoelastic relaxation only via rho.
* Material inputs are approximate literature ranges (see materials.py).

Run: python3 fe_shrinkage.py
"""

import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import materials as M

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")

# Geometry (mm)
W, HT = 10.0, 8.0                 # crown section width, height (base fixed)
ENAMEL_OCC_Y = 6.0                # enamel above this height
ENAMEL_LAT_T, CEJ_Y = 1.2, 3.0    # lateral enamel thickness, down to CEJ height
CAV_X0, CAV_X1, CAV_Y0 = 3.0, 7.0, 4.0   # cavity 4 mm wide, 4 mm deep
PULP = (3.5, 6.5, 1.0, 2.5)       # pulp chamber void x0, x1, y0, y1
CORNER_EXCLUSION_MM = 0.25        # exclude this close to singular corners

MAT_VOID, MAT_DENTIN, MAT_ENAMEL, MAT_REST = 0, 1, 2, 3

UNIT_SVOL = 1.0                   # unit load: 1 % volumetric shrinkage


# ---------------------------------------------------------------- elements

def plane_strain_D(E, nu):
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array([[1 - nu, nu, 0.0],
                         [nu, 1 - nu, 0.0],
                         [0.0, 0.0, (1 - 2 * nu) / 2]])


def _q4_B(xi, eta, h):
    """Strain-displacement matrix of a square Q4 element of side h."""
    dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
    dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
    dN_dx, dN_dy = dN_dxi * 2 / h, dN_deta * 2 / h
    B = np.zeros((3, 8))
    B[0, 0::2] = dN_dx
    B[1, 1::2] = dN_dy
    B[2, 0::2] = dN_dy
    B[2, 1::2] = dN_dx
    return B


def q4_templates(h):
    """Return Gauss-point B matrices, centroid B, and eigen-load vector g.

    g = integral of B^T [1, 1, 0]^T over the element, so the eigenstrain
    nodal force is (E / (1 - 2 nu)) * eps* * g.
    """
    gp = 1 / np.sqrt(3)
    Bs = [_q4_B(x, y, h) for x in (-gp, gp) for y in (-gp, gp)]
    detJ = (h / 2) ** 2
    g = sum(B.T @ np.array([1.0, 1.0, 0.0]) for B in Bs) * detJ
    return Bs, _q4_B(0.0, 0.0, h), detJ, g


def q4_stiffness(E, nu, Bs, detJ):
    D = plane_strain_D(E, nu)
    return sum(B.T @ D @ B for B in Bs) * detJ


# -------------------------------------------------------------------- mesh

class Mesh:
    """Structured quad grid over [0, Lx] x [0, Ly] with per-element material."""

    def __init__(self, Lx, Ly, h, mat_fn):
        self.h = h
        self.nx, self.ny = int(round(Lx / h)), int(round(Ly / h))
        i, j = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="xy")
        self.ei, self.ej = i.ravel(), j.ravel()
        self.xc = (self.ei + 0.5) * h
        self.yc = (self.ej + 0.5) * h
        self.mat = mat_fn(self.xc, self.yc)
        nn = self.nx + 1
        n0 = self.ej * nn + self.ei
        self.conn = np.stack([n0, n0 + 1, n0 + 1 + nn, n0 + nn], axis=1)
        self.n_nodes = nn * (self.ny + 1)
        self.node_x = (np.arange(self.n_nodes) % nn) * h
        self.node_y = (np.arange(self.n_nodes) // nn) * h
        self.Bs, self.Bc, self.detJ, self.g = q4_templates(h)
        dofs = np.empty((len(self.conn), 8), dtype=np.int64)
        dofs[:, 0::2] = 2 * self.conn
        dofs[:, 1::2] = 2 * self.conn + 1
        self.dofs = dofs

    def elem_index(self, i, j):
        return j * self.nx + i


def solve_eigenstrain(mesh, props, eig_lin, fixed_dofs):
    """Solve K u = f for a given eigenstrain field.

    props: dict mat_id -> (E, nu); eig_lin: per-element linear eigenstrain.
    Returns nodal displacement u and element centroid stresses
    (sxx, syy, sxy, szz) in the same units as E.
    """
    active = mesh.mat != MAT_VOID
    n_dof = 2 * mesh.n_nodes
    rows, cols, vals = [], [], []
    f = np.zeros(n_dof)
    for mid, (E, nu) in props.items():
        sel = np.where((mesh.mat == mid) & active)[0]
        if len(sel) == 0:
            continue
        Ke = q4_stiffness(E, nu, mesh.Bs, mesh.detJ)
        d = mesh.dofs[sel]
        rows.append(np.repeat(d, 8, axis=1).ravel())
        cols.append(np.tile(d, (1, 8)).ravel())
        vals.append(np.tile(Ke.ravel(), len(sel)))
        c = E / (1 - 2 * nu)
        fe = (c * eig_lin[sel])[:, None] * mesh.g[None, :]
        np.add.at(f, d.ravel(), fe.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_dof, n_dof))
    # Nodes touched by no active element get fixed too.
    used = np.zeros(mesh.n_nodes, bool)
    used[mesh.conn[active].ravel()] = True
    unused = np.where(~used)[0]
    fixed = np.unique(np.concatenate([fixed_dofs, 2 * unused, 2 * unused + 1]))
    free = np.setdiff1d(np.arange(n_dof), fixed)
    u = np.zeros(n_dof)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])

    # Centroid stresses
    ue = u[mesh.dofs]                       # (n_el, 8)
    eps = ue @ mesh.Bc.T                    # (n_el, 3): exx, eyy, gxy
    stress = np.zeros((len(mesh.mat), 4))
    for mid, (E, nu) in props.items():
        sel = np.where(mesh.mat == mid)[0]
        D = plane_strain_D(E, nu)
        s = eps[sel] @ D.T
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        c = E / (1 - 2 * nu)
        s[:, 0] -= c * eig_lin[sel]
        s[:, 1] -= c * eig_lin[sel]
        szz = lam * (eps[sel, 0] + eps[sel, 1]) - c * eig_lin[sel]
        stress[sel, :3] = s
        stress[sel, 3] = szz
    stress[~active] = 0.0
    return u, stress


# ------------------------------------------------------------ verification

def verify_constrained_block():
    """Fully clamped block with uniform eigenstrain: sigma = -E/(1-2nu) eps*."""
    E, nu, eps = 10.0, 0.3, -1e-3
    mesh = Mesh(2.0, 2.0, 0.25, lambda x, y: np.full_like(x, MAT_REST, dtype=int))
    bnd = np.where((mesh.node_x < 1e-9) | (mesh.node_x > 2 - 1e-9) |
                   (mesh.node_y < 1e-9) | (mesh.node_y > 2 - 1e-9))[0]
    fixed = np.concatenate([2 * bnd, 2 * bnd + 1])
    _, s = solve_eigenstrain(mesh, {MAT_REST: (E, nu)}, np.full(len(mesh.mat), eps), fixed)
    exact = -E / (1 - 2 * nu) * eps
    err = np.max(np.abs(s[:, :2] - exact)) / abs(exact)
    return exact, s[:, 0].mean(), err


def verify_circular_inclusion(h=0.02):
    """Shrinking circular inclusion in a large plate vs the exact solution.

    Inclusion (E1, nu1, isotropic eigenstrain eps*) of radius a in an
    infinite matrix (E2, nu2), plane strain. Inside, the in-plane stress is
    uniform and hydrostatic, s, with
        s * [ (1+nu1)(1-2nu1)/E1 + 1/(2 mu2) ] = -(1+nu1) eps*.
    Quarter model with symmetry; plate edge at 8a (free) gives ~1-2 %
    finite-plate error on top of discretization error.
    """
    a, R = 1.0, 8.0
    E1, nu1, E2, nu2, eps = 10.0, 0.3, 18.0, 0.31, -1e-3
    mu2 = E2 / (2 * (1 + nu2))
    exact = -(1 + nu1) * eps / ((1 + nu1) * (1 - 2 * nu1) / E1 + 1 / (2 * mu2))
    mesh = Mesh(R, R, h, lambda x, y: np.where(x ** 2 + y ** 2 < a ** 2, MAT_REST, MAT_DENTIN))
    left = np.where(mesh.node_x < 1e-9)[0]
    bottom = np.where(mesh.node_y < 1e-9)[0]
    fixed = np.concatenate([2 * left, 2 * bottom + 1])
    eig = np.where(mesh.mat == MAT_REST, eps, 0.0)
    _, s = solve_eigenstrain(mesh, {MAT_REST: (E1, nu1), MAT_DENTIN: (E2, nu2)}, eig, fixed)
    inner = (mesh.mat == MAT_REST) & (mesh.xc ** 2 + mesh.yc ** 2 < (0.7 * a) ** 2)
    fe = 0.5 * (s[inner, 0].mean() + s[inner, 1].mean())
    return exact, fe, abs(fe - exact) / abs(exact)


# -------------------------------------------------------------- tooth model

def tooth_materials(x, y):
    mat = np.full(x.shape, MAT_DENTIN, dtype=int)
    mat[y > ENAMEL_OCC_Y] = MAT_ENAMEL
    mat[((x < ENAMEL_LAT_T) | (x > W - ENAMEL_LAT_T)) & (y > CEJ_Y)] = MAT_ENAMEL
    mat[(x > PULP[0]) & (x < PULP[1]) & (y > PULP[2]) & (y < PULP[3])] = MAT_VOID
    mat[(x > CAV_X0) & (x < CAV_X1) & (y > CAV_Y0)] = MAT_REST
    return mat


class ToothModel:
    """Precomputes unit-shrinkage responses on a grid of restorative moduli."""

    def __init__(self, h=0.05, E_grid=None, nu_rest=0.30, verbose=True):
        self.mesh = Mesh(W, HT, h, tooth_materials)
        m = self.mesh
        base = np.where(m.node_y < 1e-9)[0]
        self.fixed = np.concatenate([2 * base, 2 * base + 1])
        self.nu_rest = nu_rest
        self.E_grid = np.geomspace(0.02, 20.0, 28) if E_grid is None else np.asarray(E_grid)
        self.eig_unit = np.where(m.mat == MAT_REST, -UNIT_SVOL / 100 / 3, 0.0)
        self._interface_sets()
        self._tip_nodes()
        t0 = time.time()
        self.U, self.S = [], []
        for E in self.E_grid:
            u, s = solve_eigenstrain(m, self._props(E), self.eig_unit, self.fixed)
            self.U.append(u)
            self.S.append(s * 1000.0)          # GPa -> MPa
        self.U, self.S = np.array(self.U), np.array(self.S)
        if verbose:
            print(f"  precomputed {len(self.E_grid)} unit solves on {len(m.mat)} elements "
                  f"(h = {h} mm) in {time.time() - t0:.1f} s")

    def _props(self, E_rest):
        return {MAT_DENTIN: (M.TOOTH["dentin"]["E"], M.TOOTH["dentin"]["nu"]),
                MAT_ENAMEL: (M.TOOTH["enamel"]["E"], M.TOOTH["enamel"]["nu"]),
                MAT_REST: (E_rest, self.nu_rest)}

    def _interface_sets(self):
        """Pairs (restorative element, tooth element, normal axis) along the bond."""
        m = self.mesh
        h = m.h
        i0, i1 = int(round(CAV_X0 / h)), int(round(CAV_X1 / h))
        j0 = int(round(CAV_Y0 / h))
        pairs = []                                   # (rest_el, tooth_el, axis, s_along)
        for j in range(j0, m.ny):                    # walls
            y = (j + 0.5) * h
            pairs.append((m.elem_index(i0, j), m.elem_index(i0 - 1, j), 0, "wall", y))
            pairs.append((m.elem_index(i1 - 1, j), m.elem_index(i1, j), 0, "wall", y))
        for i in range(i0, i1):                      # floor
            x = (i + 0.5) * h
            pairs.append((m.elem_index(i, j0), m.elem_index(i, j0 - 1), 1, "floor", x))
        self.pairs = pairs
        # Distance from each pair to the nearest singular point: floor
        # corners (x0, y0), (x1, y0) and wall tops at the free surface.
        keep = []
        for (_, _, ax, kind, s) in pairs:
            if kind == "wall":
                d = min(abs(s - CAV_Y0), abs(HT - s))
            else:
                d = min(abs(s - CAV_X0), abs(CAV_X1 - s))
            keep.append(d > CORNER_EXCLUSION_MM)
        self.pair_keep = np.array(keep)
        self.pair_kind = np.array([p[3] for p in pairs])
        self.pair_r = np.array([p[0] for p in pairs])
        self.pair_t = np.array([p[1] for p in pairs])
        self.pair_ax = np.array([p[2] for p in pairs])

    def _tip_nodes(self):
        m = self.mesh
        nn = m.nx + 1
        self.tip_left = m.ny * nn + 0           # node at (0, HT)
        self.tip_right = m.ny * nn + m.nx       # node at (W, HT)

    # -- response interpolation (linear in log E) --
    def _interp(self, arr, E):
        lg = np.log(self.E_grid)
        x = np.log(max(E, self.E_grid[0]))
        k = np.clip(np.searchsorted(lg, x) - 1, 0, len(lg) - 2)
        w = (x - lg[k]) / (lg[k + 1] - lg[k])
        w = min(max(w, 0.0), 1.0)
        out = (1 - w) * arr[k] + w * arr[k + 1]
        if E < self.E_grid[0]:
            out = out * (E / self.E_grid[0])
        return out

    def history(self, mat, rho=1.0, n_cure=20, n_water=10):
        """Superpose increments for one material history.

        mat: dict with scalar E, E_wet, S_pg, H7, m.
        Returns dict of fields (stress MPa, displacement mm) after cure and at 7 d.
        """
        S_cure = np.zeros_like(self.S[0])
        U_cure = np.zeros_like(self.U[0])
        for k in range(n_cure):
            a = (k + 0.5) / n_cure
            E_k = mat["E"] * a ** mat["m"]
            dS = mat["S_pg"] / n_cure / UNIT_SVOL
            S_cure += dS * self._interp(self.S, E_k)
            U_cure += dS * self._interp(self.U, E_k)
        S_w = np.zeros_like(S_cure)
        U_w = np.zeros_like(U_cure)
        for k in range(n_water):
            t = (k + 0.5) / n_water
            E_k = (1 - t) * mat["E"] + t * mat["E_wet"]
            dS = -mat["H7"] / n_water / UNIT_SVOL        # expansion = negative shrinkage
            S_w += dS * self._interp(self.S, E_k)
            U_w += dS * self._interp(self.U, E_k)
        return {"S_cure": S_cure, "U_cure": U_cure,
                "S_7d": rho * S_cure + S_w, "U_7d": rho * U_cure + U_w}

    def metrics(self, S, U):
        """Interface normal stress (MPa) and cusp deflection (um)."""
        sn = 0.5 * (S[self.pair_r, self.pair_ax] + S[self.pair_t, self.pair_ax])
        k = self.pair_keep
        wall = k & (self.pair_kind == "wall")
        floor = k & (self.pair_kind == "floor")
        closing = (U[2 * self.tip_left] - U[2 * self.tip_right]) * 1000.0
        return {"wall_mean": sn[wall].mean(), "floor_mean": sn[floor].mean(),
                "iface_p95": np.percentile(sn[k], 95), "iface_p05": np.percentile(sn[k], 5),
                "cusp_closing_um": closing, "sn": sn}


# ---------------------------------------------------------------- studies

def mesh_convergence():
    rows = []
    mat = {k: M.point(v) for k, v in M.RESTORATIVES["Conventional composite (single 4 mm bulk)"].items()
           if k in ("E", "E_wet", "S_pg", "H7", "m")}
    for h in (0.1, 0.05, 0.025):
        tm = ToothModel(h=h, E_grid=np.geomspace(0.02, 20.0, 12), verbose=False)
        r = tm.metrics(**dict(zip(("S", "U"), (tm.history(mat)["S_cure"], tm.history(mat)["U_cure"]))))
        rows.append((h, r["wall_mean"], r["floor_mean"], r["iface_p95"], r["cusp_closing_um"]))
    return rows


def compare_materials(tm, rng, n_mc=400):
    """Point estimates plus Monte Carlo 5-95 % bands for each restorative."""
    out = {}
    for name, p in M.RESTORATIVES.items():
        pt = {k: M.point(p[k]) for k in ("E", "E_wet", "S_pg", "H7", "m")}
        h = tm.history(pt)
        c, w = tm.metrics(h["S_cure"], h["U_cure"]), tm.metrics(h["S_7d"], h["U_7d"])
        mc = []
        for _ in range(n_mc):
            s = _sample(p, rng)
            hh = tm.history(s, rho=rng.uniform(0.5, 1.0))
            cc = tm.metrics(hh["S_cure"], hh["U_cure"])
            ww = tm.metrics(hh["S_7d"], hh["U_7d"])
            bond = rng.triangular(*_tri(p["bond_MPa"]))
            mc.append((cc["iface_p95"], ww["wall_mean"], cc["cusp_closing_um"],
                       ww["cusp_closing_um"], cc["iface_p95"] / bond))
        mc = np.array(mc)
        out[name] = {"cure": c, "d7": w, "bond": M.point(p["bond_MPa"]),
                     "mc_q": np.percentile(mc, [5, 50, 95], axis=0),
                     "p_debond_risk": float(np.mean(mc[:, 4] > 0.5))}
    return out


def _tri(t):
    v, lo, hi = t
    return lo, v, hi


def _sample(p, rng, keys=("E", "E_wet", "S_pg", "H7")):
    s = {k: rng.triangular(*_tri(p[k])) for k in keys}
    s["E_wet"] = min(s["E_wet"], s["E"])
    s["m"] = M.point(p["m"]) if "m" in p else 1.0
    return s


def dngic_sweep(tm, rng, phis, n_mc=1000, early_sf=0.5, wall_band=3.0):
    """Monte Carlo over DN-GIC end-member uncertainty, as a function of phi.

    Acceptance (assumptions, adjustable):
      * early:  95th-percentile interface tension right after cure
                <= early_sf x bond strength (safety factor 2 by default);
      * 7 days: mean wall normal stress within +/- wall_band MPa, i.e.
                neither still pulling the bond apart nor pushing hard on
                the cavity walls (the professor's pain / pressure concern).
    """
    ion, res = M.DNGIC_ENDMEMBERS["ionomer_end"], M.DNGIC_ENDMEMBERS["resin_end"]
    early = np.zeros((n_mc, len(phis)))
    wall7 = np.zeros_like(early)
    cusp7 = np.zeros_like(early)
    bond = np.zeros(n_mc)
    phi_zero = np.full(n_mc, np.nan)
    for s in range(n_mc):
        i_s = _sample(ion, rng)
        i_s["m"] = M.point(ion["m"])
        r_s = _sample(res, rng)
        r_s["m"] = M.point(res["m"])
        rho = rng.uniform(0.5, 1.0)
        bond[s] = rng.triangular(*_tri(M.DNGIC_ENDMEMBERS["bond_MPa"]))
        for k, phi in enumerate(phis):
            mat = M.dngic_props(phi, i_s, r_s)
            h = tm.history(mat, rho=rho, n_cure=12, n_water=6)
            early[s, k] = tm.metrics(h["S_cure"], h["U_cure"])["iface_p95"]
            w = tm.metrics(h["S_7d"], h["U_7d"])
            wall7[s, k] = w["wall_mean"]
            cusp7[s, k] = w["cusp_closing_um"]
        sign = np.sign(wall7[s])
        cross = np.where(np.diff(sign) != 0)[0]
        if len(cross):
            k = cross[0]
            phi_zero[s] = phis[k] - wall7[s, k] * (phis[k + 1] - phis[k]) / (wall7[s, k + 1] - wall7[s, k])
    ok_early = early <= early_sf * bond[:, None]
    ok_wall = np.abs(wall7) <= wall_band
    return {"phis": phis, "early": early, "wall7": wall7, "cusp7": cusp7, "bond": bond,
            "p_ok_early": ok_early.mean(0), "p_ok_wall": ok_wall.mean(0),
            "p_ok_both": (ok_early & ok_wall).mean(0), "phi_zero": phi_zero}


def required_bond(sweep, safety=2.0):
    """Bond strength (MPa) needed so early tension <= bond / safety.

    Returns per-phi median and 95th percentile over material uncertainty,
    i.e. what the bond must reach for the design to work, without assuming
    the 20 MPa target is met.
    """
    need = safety * sweep["early"]
    return np.median(need, axis=0), np.percentile(need, 95, axis=0)


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def sensitivity(tm, rng, phi, n_mc=1500):
    """Rank correlation of each uncertain input with the two key outputs."""
    ion, res = M.DNGIC_ENDMEMBERS["ionomer_end"], M.DNGIC_ENDMEMBERS["resin_end"]
    names, X, Y = None, [], []
    for _ in range(n_mc):
        i_s, r_s = _sample(ion, rng), _sample(res, rng)
        i_s["m"], r_s["m"] = M.point(ion["m"]), M.point(res["m"])
        rho = rng.uniform(0.5, 1.0)
        h = tm.history(M.dngic_props(phi, i_s, r_s), rho=rho, n_cure=12, n_water=6)
        row = {**{f"ionomer {k}": v for k, v in i_s.items() if k != "m"},
               **{f"resin {k}": v for k, v in r_s.items() if k != "m"},
               "stress retention rho": rho}
        names = list(row)
        X.append([row[n] for n in names])
        Y.append((tm.metrics(h["S_cure"], h["U_cure"])["iface_p95"],
                  tm.metrics(h["S_7d"], h["U_7d"])["wall_mean"]))
    X, Y = np.array(X), np.array(Y)
    return [(n, _spearman(X[:, j], Y[:, 0]), _spearman(X[:, j], Y[:, 1])) for j, n in enumerate(names)]


# ---------------------------------------------------------------- figures

def plot_field(tm, S, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = tm.mesh
    # Max in-plane principal stress
    sxx, syy, sxy = S[:, 0], S[:, 1], S[:, 2]
    s1 = 0.5 * (sxx + syy) + np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)
    grid = np.full((m.ny, m.nx), np.nan)
    grid[m.ej, m.ei] = np.where(m.mat == MAT_VOID, np.nan, s1)
    fig, ax = plt.subplots(figsize=(6, 5))
    lim = np.nanpercentile(np.abs(grid), 99)
    im = ax.imshow(grid, origin="lower", extent=(0, W, 0, HT), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.plot([CAV_X0, CAV_X0, CAV_X1, CAV_X1], [HT, CAV_Y0, CAV_Y0, HT], "k-", lw=0.8)
    ax.axhline(ENAMEL_OCC_Y, color="0.4", lw=0.5, ls=":")
    ax.set_xlabel("mm")
    ax.set_ylabel("mm")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="max principal stress (MPa)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phis = res["phis"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, lab in (("early", "right after cure: interface tension (95th pct)"),
                     ("wall7", "after 7 days in water: mean wall stress")):
        q = np.percentile(res[key], [5, 50, 95], axis=0)
        axes[0].plot(phis, q[1], label=lab)
        axes[0].fill_between(phis, q[0], q[2], alpha=0.2)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("resin fraction of matrix, phi")
    axes[0].set_ylabel("interface normal stress (MPa, + = tension)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Median and 5-95 % band over material uncertainty", fontsize=9)
    axes[1].plot(phis, res["p_ok_early"], label="early stress <= bond / 2")
    axes[1].plot(phis, res["p_ok_wall"], label="|7-day wall stress| <= 3 MPa")
    axes[1].plot(phis, res["p_ok_both"], "k", lw=2, label="both")
    axes[1].set_xlabel("resin fraction of matrix, phi")
    axes[1].set_ylabel("probability criterion met")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- main

if __name__ == "__main__":
    rng = np.random.default_rng(20261203)

    print("1. Verification")
    ex, fe, err = verify_constrained_block()
    print(f"   clamped block:      exact {ex*1000:8.3f} MPa  FE {fe*1000:8.3f} MPa  max err {err:.1e}")
    ex, fe, err = verify_circular_inclusion()
    print(f"   circular inclusion: exact {ex*1000:8.3f} MPa  FE {fe*1000:8.3f} MPa  err {err*100:.1f} %")

    print("\n2. Mesh convergence (conventional composite, right after cure)")
    print("   h (mm)  wall mean  floor mean  iface p95  cusp closing (um)")
    for h, wm, fm, p95, cd in mesh_convergence():
        print(f"   {h:6.3f}  {wm:9.2f}  {fm:10.2f}  {p95:9.2f}  {cd:8.2f}")

    print("\n3. Tooth model")
    tm = ToothModel(h=0.05)

    print("\n4. Restorative comparison (point estimate; MC 5/50/95 %)")
    comp = compare_materials(tm, rng)
    hdr = ("   material", "cure p95", "7d wall", "cusp cure", "cusp 7d", "P(stress > bond/2)")
    print(f"{hdr[0]:52s} {hdr[1]:>9s} {hdr[2]:>8s} {hdr[3]:>10s} {hdr[4]:>8s} {hdr[5]:>19s}")
    for name, r in comp.items():
        q = r["mc_q"]
        print(f"   {name:49s} {r['cure']['iface_p95']:9.1f} {r['d7']['wall_mean']:8.1f} "
              f"{r['cure']['cusp_closing_um']:10.1f} {r['d7']['cusp_closing_um']:8.1f} "
              f"{r['p_debond_risk']:19.2f}")
        print(f"   {'  MC 5-95 %':49s} {q[0,0]:4.1f}-{q[2,0]:<4.1f} {q[0,1]:4.1f}-{q[2,1]:<4.1f}"
              f" {q[0,2]:4.1f}-{q[2,2]:<5.1f} {q[0,3]:4.1f}-{q[2,3]:<4.1f}")

    print("\n5. DN-GIC resin-fraction sweep (Monte Carlo)")
    phis = np.round(np.arange(0.0, 1.0001, 0.05), 3)
    t0 = time.time()
    sw = dngic_sweep(tm, rng, phis, n_mc=600)
    print(f"   ({time.time() - t0:.0f} s)")
    print("   phi  early p95 (median)  7d wall (median)  P(early ok)  P(7d ok)  P(both)")
    for k, phi in enumerate(phis):
        print(f"   {phi:4.2f}  {np.median(sw['early'][:, k]):17.1f}  {np.median(sw['wall7'][:, k]):16.1f}"
              f"  {sw['p_ok_early'][k]:11.2f}  {sw['p_ok_wall'][k]:8.2f}  {sw['p_ok_both'][k]:7.2f}")
    pz = sw["phi_zero"]
    frac = np.mean(~np.isnan(pz))
    print(f"   zero-stress resin fraction at 7 d: median {np.nanmedian(pz):.2f}, "
          f"5-95 % {np.nanpercentile(pz, 5):.2f}-{np.nanpercentile(pz, 95):.2f} "
          f"(crossing exists in {frac*100:.0f} % of samples)")
    best = phis[np.argmax(sw["p_ok_both"])]
    print(f"   best resin fraction: {best:.2f}  (P both criteria = {sw['p_ok_both'].max():.2f})")
    med, p95 = required_bond(sw)
    print("   bond strength needed (2x safety on early tension), MPa:")
    for k in range(0, len(phis), 2):
        print(f"     phi {phis[k]:.2f}: median {med[k]:5.1f}, 95th pct {p95[k]:5.1f}")

    print(f"\n   Sensitivity at phi = {best:.2f} (Spearman rank correlation)")
    print(f"   {'input':28s} {'early tension':>14s} {'7-day wall stress':>18s}")
    for n, a, b in sorted(sensitivity(tm, rng, best), key=lambda r: -max(abs(r[1]), abs(r[2]))):
        print(f"   {n:28s} {a:14.2f} {b:18.2f}")

    print("\n6. Figures")
    os.makedirs(FIG_DIR, exist_ok=True)
    comp_pt = {k: M.point(v) for k, v in M.RESTORATIVES["Conventional composite (single 4 mm bulk)"].items()
               if k in ("E", "E_wet", "S_pg", "H7", "m")}
    h = tm.history(comp_pt)
    plot_field(tm, h["S_cure"], "Conventional composite, right after cure", os.path.join(FIG_DIR, "field_composite_cure.png"))
    dn = M.dngic_props(best)
    h = tm.history(dn)
    plot_field(tm, h["S_cure"], f"DN-GIC phi={best:.2f}, right after cure", os.path.join(FIG_DIR, "field_dngic_cure.png"))
    plot_field(tm, h["S_7d"], f"DN-GIC phi={best:.2f}, after 7 days in water", os.path.join(FIG_DIR, "field_dngic_7d.png"))
    plot_sweep(sw, os.path.join(FIG_DIR, "dngic_sweep.png"))
    np.savez(os.path.join(HERE, "results_sweep.npz"), **{k: v for k, v in sw.items()})
    print("   wrote figures/ and results_sweep.npz")
