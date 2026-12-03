"""
Hydroxyapatite (HAp) crystal and surface-slab builder.

Ca10(PO4)6(OH)2, space group P6_3/m, a = 9.424 A, c = 6.879 A.
Fractional coordinates of the asymmetric unit follow the classic
single-crystal refinement (Kay, Young & Posner, Nature 1964), recalled
from memory; the self-checks below confirm the recalled values give the
right stoichiometry, P-O bond lengths, Ca-O contacts and density.

The OH columns are disordered in P6_3/m (half occupancy); here each column
is ordered with all O-H pointing the same way (the monoclinic P2_1/b
arrangement locally), which is the usual choice in simulations.

Surfaces: the {100} family (prism faces) dominates the surface of the
long, c-axis-oriented crystallites in enamel and dentin, so the slab
exposes a (100)-type face. Built from the orthohexagonal cell
A = a, B = a*sqrt(3), C = c, cut normal to B, then rotated so the surface
normal is z.

Run: python3 hap.py   (prints the structural self-checks)
"""

import numpy as np

A_HEX, C_HEX = 9.424, 6.879

ASYM = [  # element, label, x, y, z  (fractional)
    ("Ca", "Ca1", 1 / 3, 2 / 3, 0.0010),
    ("Ca", "Ca2", 0.2464, 0.9938, 0.25),
    ("P", "P", 0.3982, 0.3689, 0.25),
    ("O", "O1", 0.3272, 0.4846, 0.25),
    ("O", "O2", 0.5899, 0.4652, 0.25),
    ("O", "O3", 0.3434, 0.2579, 0.0705),
]
# Ordered OH column: O at z and z+1/2, H on the -z side of each O.
OH_SITES = [("O", "OH", 0.0, 0.0, 0.1979), ("H", "HO", 0.0, 0.0, 0.0610),
            ("O", "OH", 0.0, 0.0, 0.6979), ("H", "HO", 0.0, 0.0, 0.5610)]

SYMOPS = [
    lambda x, y, z: (x, y, z), lambda x, y, z: (-y, x - y, z), lambda x, y, z: (-x + y, -x, z),
    lambda x, y, z: (-x, -y, z + .5), lambda x, y, z: (y, -x + y, z + .5), lambda x, y, z: (x - y, x, z + .5),
    lambda x, y, z: (-x, -y, -z), lambda x, y, z: (y, -x + y, -z), lambda x, y, z: (x - y, x, -z),
    lambda x, y, z: (x, y, -z + .5), lambda x, y, z: (-y, x - y, -z + .5), lambda x, y, z: (-x + y, -x, -z + .5),
]

MASS = {"Ca": 40.078, "P": 30.974, "O": 15.999, "H": 1.008}


def hex_to_cart(f):
    a, c = A_HEX, C_HEX
    M = np.array([[a, -a / 2, 0.0], [0.0, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, c]])
    return np.asarray(f) @ M.T


def unit_cell():
    """Return (elements, labels, fractional coords) of one hexagonal cell (44 atoms)."""
    els, labs, fr = [], [], []
    for el, lab, x, y, z in ASYM:
        for op in SYMOPS:
            p = np.mod(op(x, y, z), 1.0)
            if any(np.max(np.abs(((p - q) + 0.5) % 1.0 - 0.5)) < 1e-3 for q in fr):
                continue
            els.append(el)
            labs.append(lab)
            fr.append(p)
    for el, lab, x, y, z in OH_SITES:
        els.append(el)
        labs.append(lab)
        fr.append(np.array([x, y, z]))
    return els, labs, np.array(fr)


def ortho_cell():
    """Orthohexagonal cell (A=a, B=a*sqrt3, C=c), 88 atoms, Cartesian coords."""
    els, labs, fr = unit_cell()
    A, B = A_HEX, A_HEX * np.sqrt(3)
    out_e, out_l, out_x = [], [], []
    for n1 in range(-2, 3):
        for n2 in range(-2, 3):
            xyz = hex_to_cart(fr + np.array([n1, n2, 0]))
            for e, l, p in zip(els, labs, xyz):
                if -1e-6 <= p[0] < A - 1e-6 and -1e-6 <= p[1] < B - 1e-6:
                    out_e.append(e)
                    out_l.append(l)
                    out_x.append(p)
    return out_e, out_l, np.array(out_x), np.array([A, B, C_HEX])


def group_units(els, labs, xyz, box):
    """Group atoms into chemical units: Ca, PO4, OH (minimum-image bonding)."""
    n = len(els)
    used = np.zeros(n, bool)
    units = []

    def mic(d):
        return d - box * np.round(d / box)
    for i in range(n):
        if els[i] == "Ca":
            units.append(("CA", [i]))
            used[i] = True
    for i in range(n):
        if els[i] == "P":
            d = np.linalg.norm(mic(xyz - xyz[i]), axis=1)
            o = [j for j in np.argsort(d) if els[j] == "O" and labs[j] != "OH" and d[j] < 1.7][:4]
            units.append(("PO4", [i] + o))
            used[[i] + o] = True
    for i in range(n):
        if labs[i] == "OH":
            d = np.linalg.norm(mic(xyz - xyz[i]), axis=1)
            h = [j for j in np.argsort(d) if els[j] == "H" and d[j] < 1.2][:1]
            units.append(("OH", [i] + h))
            used[[i] + h] = True
    assert used.all(), "some atoms not assigned to a unit"
    return units


def supercell(nx, ny, nz):
    els, labs, xyz, box = ortho_cell()
    E, L, X = [], [], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                E += els
                L += labs
                X.append(xyz + box * np.array([i, j, k]))
    return E, L, np.vstack(X), box * np.array([nx, ny, nz])


def slab(nx, n_layers, nz, y_cut=None):
    """(100)-type slab, surface normal rotated to +z.

    Lateral size nx*a by nz*c; thickness n_layers*B. Units are kept whole
    and assigned by their anchor atom (Ca, P, O of OH). The cut height is
    chosen to minimize the slab's dipole along the normal (a nonpolar,
    stoichiometric termination). Returns elements, labels, xyz (A),
    lateral box (Lx, Ly), units, and the top-surface z.
    """
    els, labs, xyz, box = supercell(nx, n_layers + 1, nz)
    units = group_units(els, labs, xyz, box)
    B = A_HEX * np.sqrt(3)
    q = {"CA": 2.0, "PO4": -3.0, "OH": -1.0}

    def anchor_y(u):
        return xyz[u[1][0], 1]

    def pick(y0):
        return [u for u in units if y0 <= anchor_y(u) < y0 + n_layers * B]
    if y_cut is None:
        best = None
        for y0 in np.linspace(0, B, 200, endpoint=False):
            sel = pick(y0)
            charge = sum(q[u[0]] for u in sel)
            if abs(charge) > 1e-9:
                continue
            dip = sum(q[u[0]] * anchor_y(u) for u in sel)
            if best is None or abs(dip) < abs(best[1]):
                best = (y0, dip)
        y_cut = best[0]
    sel = pick(y_cut)
    idx = [i for u in sel for i in u[1]]
    # Unwrap each unit across the lateral periodic boundaries (x, z).
    new_xyz = []
    for u in sel:
        ref = xyz[u[1][0]]
        for i in u[1]:
            d = xyz[i] - ref
            d[[0, 2]] -= box[[0, 2]] * np.round(d[[0, 2]] / box[[0, 2]])
            new_xyz.append(ref + d)
    new_xyz = np.array(new_xyz)
    # Rotate: (x, y, z)_crystal -> (x, z, y): surface normal (crystal y) becomes z.
    rot = new_xyz[:, [0, 2, 1]]
    rot[:, 2] -= rot[:, 2].min()
    units_out, k = [], 0
    for u in sel:
        units_out.append((u[0], list(range(k, k + len(u[1])))))
        k += len(u[1])
    return ([els[i] for i in idx], [labs[i] for i in idx], rot,
            np.array([box[0], box[2]]), units_out, float(rot[:, 2].max()))


def checks():
    els, labs, fr = unit_cell()
    xyz = hex_to_cart(fr)
    counts = {e: els.count(e) for e in ("Ca", "P", "O", "H")}
    M = np.array([[A_HEX, -A_HEX / 2, 0], [0, A_HEX * np.sqrt(3) / 2, 0], [0, 0, C_HEX]])
    vol = abs(np.linalg.det(M))
    mass = sum(MASS[e] for e in els)
    rho = mass / 6.02214076e23 / (vol * 1e-24)
    # Distances with periodic images
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    imgs = np.vstack([hex_to_cart(fr + s) for s in shifts])
    img_el = els * len(shifts)
    po, cao, oh = [], [], []
    for i, e in enumerate(els):
        d = np.linalg.norm(imgs - xyz[i], axis=1)
        if e == "P":
            po += sorted(d[[j for j, f in enumerate(img_el) if f == "O"]])[:4]
        if e == "Ca":
            cao.append(min(d[[j for j, f in enumerate(img_el) if f == "O"]]))
        if labs[i] == "OH":
            oh.append(min(d[[j for j, f in enumerate(img_el) if f == "H"]]))
    return counts, rho, np.array(po), np.array(cao), np.array(oh)


if __name__ == "__main__":
    counts, rho, po, cao, oh = checks()
    print("HAp unit cell self-checks")
    print(f"  atoms per cell: {counts}  (expect Ca 10, P 6, O 26, H 2)")
    print(f"  density: {rho:.3f} g/cm3  (expect ~3.16)")
    print(f"  P-O bonds: {po.min():.3f}-{po.max():.3f} A, mean {po.mean():.3f}  (expect ~1.52-1.55)")
    print(f"  shortest Ca-O per Ca: {cao.min():.3f}-{cao.max():.3f} A  (expect ~2.3-2.5)")
    print(f"  O-H: {oh.mean():.3f} A")
    e, l, x, box = ortho_cell()
    print(f"  orthohexagonal cell: {len(e)} atoms (expect 88), box {np.round(box, 3)} A")
    se, sl, sx, lat, units, ztop = slab(3, 2, 4)
    qmap = {"CA": 2, "PO4": -3, "OH": -1}
    print(f"  slab 3a x 4c x 2B: {len(se)} atoms, {len(units)} units, net formal charge "
          f"{sum(qmap[u[0]] for u in units)}, lateral {np.round(lat, 2)} A, thickness {ztop:.2f} A")
