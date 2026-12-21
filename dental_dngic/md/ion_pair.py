"""
Solution check of the Ca-anion balance: Ca(HAp type) + one anion in TIP3P.

The surface Ca model (charge +1.5, LJ from validate_bulk.py) is placed as
a free ion in water with one adsorbate anion. Umbrella sampling along the
Ca-to-binding-group distance gives the potential of mean force W(r), and
from it the standard association constant, compared with measured
Ca-acetate and Ca-dihydrogen-phosphate pairing. This is the calibration
target for ecc.py's NBFIX scale. The surface adsorption ranking is not
used for fitting, so it stays an independent test.

Experimental targets (25 C, zero ionic strength; literature compilations,
quoted ranges reflect scatter between sources):
  Ca2+ + acetate        log K = 0.5-1.2   dG = -3 to -7 kJ/mol
  Ca2+ + H2PO4-         log K = 1.0-1.4   dG = -6 to -8 kJ/mol
Isobutyrate stands in for acetate; methyl phosphate for H2PO4-.

Run: python ion_pair.py run <isobutyrate|methyl_phosphate> [--ns 0.5] [--threads 1]
     python ion_pair.py analyze <name> [...]
"""

import argparse
import json
import os
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import ecc
import hap_forcefield as hff
import wham
from run_adsorption import CA_SIGMA, MOLECULES, _anchor_atoms, _molecule

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("HAP_IP_DIR", "runs_ionpair"))
BOX_NM = 3.2
R_WINDOWS = np.round(np.arange(2.6, 11.01, 0.4), 2)   # A
K_UMB = 2000.0       # kJ/mol/nm^2
DT_PS = 0.004
SAMPLE_EVERY = 250   # 1 ps
EPS_TIP3P = 94.0     # static dielectric constant of TIP3P (for the Coulomb tail)
KT = wham.KT_300
TARGETS = {"isobutyrate": (-7.0, -3.0), "methyl_phosphate": (-8.0, -6.0)}


def _tag():
    return f"ecc{int(ecc.ECC)}_lam{ecc.NBFIX_LAMBDA:.2f}"


def build(name):
    from openmmforcefields.generators import GAFFTemplateGenerator
    os.makedirs(OUT, exist_ok=True)
    mol, anchor = _molecule(name)
    path = hff.write_xml(os.path.join(OUT, "hap_ff.xml"), CA_SIGMA)
    ff = app.ForceField("amber14/tip3p.xml", path)
    gen = GAFFTemplateGenerator(molecules=[mol], forcefield="gaff-2.11",
                                cache=os.path.join(OUT, "gaff_cache.json"))
    ff.registerTemplateGenerator(gen.generator)
    top = app.Topology()
    r = top.addResidue("HCA", top.addChain("C"))
    top.addAtom("CA", app.Element.getBySymbol("Ca"), r)
    m = app.Modeller(top, [mm.Vec3(1.0, 1.6, 1.6)] * u.nanometer)
    mpos = mol.conformers[0].m_as("nanometer")
    mpos = mpos - mpos.mean(0) + np.array([2.0, 1.6, 1.6])
    m.add(mol.to_topology().to_openmm(), mpos * u.nanometer)
    m.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * u.nanometer,
                 neutralize=False, residueTemplates={next(m.topology.residues()): "HCA"})
    tmpl = {res: "HCA" for res in m.topology.residues() if res.name == "HCA"}
    system = ff.createSystem(m.topology, residueTemplates=tmpl, nonbondedMethod=app.PME,
                             nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds,
                             hydrogenMass=1.5 * u.amu)
    mol_idx = [a.index for res in m.topology.residues() if res.chain.index == 1 for a in res.atoms()]
    q_mol = mol.total_charge.m_as("elementary_charge")
    if ecc.ECC:
        q_mol = ecc.apply_ecc(system, mol_idx, mol, [])
    ecc.add_nbfix(system, [0], [mol_idx[k] for k in ecc.ionic_oxygens(mol)], ecc.NBFIX_LAMBDA)
    anchor_idx = [mol_idx[k] for k in _anchor_atoms(mol, anchor)]
    f = mm.CustomCentroidBondForce(2, "0.5*k_umb*(distance(g1,g2)-r0_umb)^2")
    f.addGlobalParameter("k_umb", K_UMB)
    f.addGlobalParameter("r0_umb", R_WINDOWS[-1] / 10)
    f.addGroup([0])
    f.addGroup(anchor_idx)
    f.addBond([0, 1], [])
    f.setUsesPeriodicBoundaryConditions(True)
    system.addForce(f)
    system.addForce(mm.MonteCarloBarostat(1 * u.bar, 300 * u.kelvin, 25))
    ow = [a.index for a in m.topology.atoms() if a.residue.name == "HOH" and a.element.symbol == "O"]
    return {"topology": m.topology, "positions": m.positions, "system": system,
            "anchor_idx": anchor_idx, "ow": ow, "q_mol": q_mol, "mol": mol}


def run(name, ns, threads):
    b = build(name)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, DT_PS * u.picosecond)
    sim = app.Simulation(b["topology"], b["system"], integ,
                         mm.Platform.getPlatformByName(os.environ.get("OMM_PLATFORM", "CPU")),
                         {"Threads": str(threads)} if os.environ.get("OMM_PLATFORM", "CPU") == "CPU"
                         else {"Precision": "mixed"} if os.environ.get("OMM_PLATFORM") in ("CUDA", "OpenCL")
                         else {})
    sim.context.setPositions(b["positions"])
    tag = _tag()
    npz = os.path.join(OUT, f"{name}_{tag}.npz")
    state = os.path.join(OUT, f"{name}_{tag}_state.xml")
    samples = dict(np.load(npz)) if os.path.exists(npz) else {}
    todo = [r for r in R_WINDOWS[::-1] if f"{r:.2f}" not in samples]
    if samples and os.path.exists(state):
        sim.loadState(state)
    else:
        sim.minimizeEnergy(maxIterations=2000)
        sim.context.setVelocitiesToTemperature(300 * u.kelvin)
        sim.context.setParameter("r0_umb", todo[0] / 10)
        sim.step(int(100 / DT_PS))
    # Ca hydration shell check (first Ca-O_water peak), from the far window
    rdf = []
    for _ in range(100):
        sim.step(SAMPLE_EVERY)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        p = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
        L = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom))
        d = p[b["ow"]] - p[0]
        d -= L * np.round(d / L)
        rdf.append(np.linalg.norm(d, axis=1))
    rdf = np.concatenate(rdf)
    h, e = np.histogram(rdf[rdf < 3.2], bins=np.arange(1.8, 3.21, 0.02))
    meta = {"name": name, "tag": tag, "q_mol": b["q_mol"], "n_atoms": b["topology"].getNumAtoms(),
            "ca_ow_peak_A": float(0.5 * (e[h.argmax()] + e[h.argmax() + 1])),
            "ca_cn": float(np.sum(rdf < 3.2) / 100), "ns_per_window": ns}
    print(json.dumps(meta), flush=True)
    with open(os.path.join(OUT, f"{name}_{tag}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    t0 = time.time()
    for r0 in todo:
        sim.context.setParameter("r0_umb", r0 / 10)
        sim.step(int(40 / DT_PS))
        n = int(ns * 1000 / DT_PS / SAMPLE_EVERY)
        rs = np.empty(n)
        for i in range(n):
            sim.step(SAMPLE_EVERY)
            st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            p = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
            L = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom))
            d = p[b["anchor_idx"]].mean(0) - p[0]
            d -= L * np.round(d / L)
            rs[i] = np.linalg.norm(d)
        samples[f"{r0:.2f}"] = rs
        print(f"  window {r0:5.2f} A: mean {rs.mean():5.2f} +/- {rs.std():.2f}  ({time.time() - t0:.0f} s)",
              flush=True)
        np.savez(npz, **samples)
        sim.saveState(state)


def analyze(name, tag=None, r_cut=(5.0, 6.0, 7.0)):
    tag = tag or _tag()
    d = np.load(os.path.join(OUT, f"{name}_{tag}.npz"))
    meta = json.load(open(os.path.join(OUT, f"{name}_{tag}_meta.json")))
    centers = np.array([float(k) for k in d.files])
    bins = np.arange(2.0, 11.61, 0.1)

    def pmf(sl):
        s = [d[k][sl(len(d[k]))] for k in d.files]
        mid, F = wham.wham(s, centers, K_UMB / 100, bins)
        W = F + 2 * KT * np.log(mid)          # remove the r^2 volume term
        # Pin the far end to the screened Coulomb tail between the two ions
        coul = 138.935458 * 1.5 * meta["q_mol"] / (EPS_TIP3P * mid / 10)
        far = (mid >= 8.5) & (mid <= 10.5) & np.isfinite(W)
        W = W - np.nanmean((W - coul)[far])
        return mid, W

    def dG(mid, W, rc):
        m = (mid <= rc) & np.isfinite(W)
        K_A3 = np.sum(4 * np.pi * mid[m] ** 2 * np.exp(-W[m] / KT)) * 0.1
        K_M = K_A3 * 6.02214076e23 * 1e-27
        return -KT * np.log(K_M), np.log10(K_M)

    mid, W = pmf(lambda n: slice(0, n))
    _, W1 = pmf(lambda n: slice(0, n // 2))
    _, W2 = pmf(lambda n: slice(n // 2, n))
    out = {"name": name, "tag": tag, "ca_ow_peak_A": meta["ca_ow_peak_A"], "ca_cn": meta["ca_cn"],
           "W_min": float(np.nanmin(W)), "r_min": float(mid[np.nanargmin(W)])}
    for rc in r_cut:
        g, lk = dG(mid, W, rc)
        e = abs(dG(mid, W1, rc)[0] - dG(mid, W2, rc)[0]) / 2
        out[f"dG_rc{rc:.0f}"] = float(g)
        out[f"dG_rc{rc:.0f}_err"] = float(e)
        out[f"logK_rc{rc:.0f}"] = float(lk)
    out["target_dG"] = TARGETS.get(name)
    return out, mid, W


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--ns", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    for n in a.names:
        if a.cmd == "run":
            run(n, a.ns, a.threads)
        else:
            print(json.dumps(analyze(n, a.tag)[0]))
