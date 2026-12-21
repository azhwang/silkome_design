"""
Adsorption free energy of DN-GIC binding groups on a hydroxyapatite
(100)-type surface in water, by umbrella sampling + WHAM.

System: frozen HAp slab (prism face, the dominant face of enamel and
dentin crystallites), TIP3P water, one adsorbate (GAFF2, AM1-BCC charges)
plus Na+ counterions. The reaction coordinate is the height above the
surface of the adsorbate's binding group (phosphorus for phosphates,
carboxyl carbon for carboxylates, heavy-atom centroid for the control).

Binding free energy = depth of the free-energy profile relative to bulk
water (the plateau beyond ~9 A). Statistical error from comparing the
first and second halves of each window.

Usage:
  python run_adsorption.py speedtest <name>
  python run_adsorption.py run <name> [--ns-per-window 0.3] [--threads 4]
  python run_adsorption.py analyze <name> [<name> ...]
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
import hap
import hap_forcefield as hff
import wham

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.environ.get("HAP_RUN_DIR", "runs")   # e.g. runs_ecc for the refit model
OUT = os.path.join(HERE, RUN_DIR)

CA_SIGMA = float(os.environ.get("HAP_CA_SIGMA", "0.285"))   # set from validate_bulk.py

MOLECULES = {
    # name: (SMILES, anchor) ; anchor = "P", "COO", or "heavy"
    "methyl_phosphate": ("COP(=O)(O)[O-]", "P"),
    "isobutyrate": ("CC(C)C(=O)[O-]", "COO"),
    "hema": ("CC(=C)C(=O)OCCO", "heavy"),
    "mdp": ("CC(=C)C(=O)OCCCCCCCCCCOP(=O)(O)[O-]", "P"),
    "acrylate_trimer": ("CC(C(=O)[O-])CC(C(=O)[O-])CC(C)C(=O)[O-]", "COO"),
}

SLAB = dict(nx=2, n_layers=1, nz=3)   # 18.8 x 20.6 A face, 16.3 A thick
WATER_A = 32.0                        # water layer thickness (A)
Z_WINDOWS = np.round(np.arange(2.0, 10.01, 0.5), 2)   # A above surface
K_UMB = 2000.0                        # kJ/mol/nm^2 (= 20 kJ/mol/A^2)
DT_PS = 0.004                         # with hydrogen mass repartitioning
SAMPLE_EVERY = 250                    # steps (1 ps)


def _ff(mol):
    from openmmforcefields.generators import GAFFTemplateGenerator
    path = hff.write_xml(os.path.join(OUT, "hap_ff.xml"), CA_SIGMA)
    ff = app.ForceField("amber14/tip3p.xml", path)
    gen = GAFFTemplateGenerator(molecules=[mol], forcefield="gaff-2.11",
                                cache=os.path.join(OUT, "gaff_cache.json"))
    ff.registerTemplateGenerator(gen.generator)
    return ff


def _molecule(name):
    from openff.toolkit import Molecule
    smi, anchor = MOLECULES[name]
    mol = Molecule.from_smiles(smi, allow_undefined_stereo=True)
    mol.generate_conformers(n_conformers=1)
    return mol, anchor


def _anchor_atoms(mol, anchor):
    els = [a.symbol for a in mol.atoms]
    if anchor == "P":
        return [i for i, e in enumerate(els) if e == "P"]
    if anchor == "COO":
        out = []
        for a in mol.atoms:
            if a.symbol == "C" and sum(1 for n in a.bonded_atoms if n.symbol == "O") == 2:
                out.append(a.molecule_atom_index)
        return out
    return [i for i, e in enumerate(els) if e != "H"]


WATER_PER_A3 = 0.03334   # TIP3P-like bulk density, molecules per A^3
# Water count calibrated so the bulk-like middle of the water layer is at
# ~1.0 g/cm3 (see calibrate_water); interfacial layering makes a simple
# volume estimate undercount by ~15 %.
N_WATER = int(os.environ.get("HAP_N_WATER", "440"))


def _pack(n_water, n_na, solute_xyz_A, box_A, z_lo, z_hi, seed=11):
    """Place waters and Na+ with packmol around the fixed solute.

    Returns an OpenMM Topology (HOH residues, then NA) and positions (nm).
    """
    import subprocess
    import tempfile
    d = tempfile.mkdtemp(prefix="pack_", dir=OUT)
    with open(os.path.join(d, "w.xyz"), "w") as f:
        f.write("3\nwater\nO 0.000 0.000 0.000\nH 0.957 0.000 0.000\nH -0.240 0.927 0.000\n")
    with open(os.path.join(d, "na.xyz"), "w") as f:
        f.write("1\nna\nNa 0.0 0.0 0.0\n")
    with open(os.path.join(d, "solute.xyz"), "w") as f:
        f.write(f"{len(solute_xyz_A)}\nsolute\n")
        for p in solute_xyz_A:
            f.write(f"C {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
    m = 0.8   # margin at lateral periodic edges (packmol is not periodic)
    region = f"inside box {m} {m} {z_lo} {box_A[0]-m} {box_A[1]-m} {z_hi}"
    inp = [f"tolerance 1.9", f"filetype xyz", f"seed {seed}", f"output {d}/out.xyz",
           f"structure {d}/solute.xyz", " number 1", " fixed 0. 0. 0. 0. 0. 0.", "end structure",
           f"structure {d}/w.xyz", f" number {n_water}", f" {region}", "end structure"]
    if n_na:
        inp += [f"structure {d}/na.xyz", f" number {n_na}", f" {region}", "end structure"]
    with open(os.path.join(d, "pack.inp"), "w") as f:
        f.write("\n".join(inp) + "\n")
    subprocess.run(f"packmol < {d}/pack.inp > {d}/pack.log", shell=True, check=True)
    xyz = np.loadtxt(os.path.join(d, "out.xyz"), skiprows=2, usecols=(1, 2, 3))[len(solute_xyz_A):]
    top = app.Topology()
    ch = top.addChain("W")
    E = app.Element.getBySymbol
    for k in range(n_water):
        r = top.addResidue("HOH", ch)
        o = top.addAtom("O", E("O"), r)
        h1 = top.addAtom("H1", E("H"), r)
        h2 = top.addAtom("H2", E("H"), r)
        top.addBond(o, h1)
        top.addBond(o, h2)
    ch2 = top.addChain("I")
    for k in range(n_na):
        r = top.addResidue("NA", ch2)
        top.addAtom("NA", E("Na"), r)
    return top, xyz / 10.0


def build(name):
    """Build the slab + adsorbate + water system. Returns a dict."""
    os.makedirs(OUT, exist_ok=True)
    els, labs, xyz, lat, units, ztop = hap.slab(**SLAB)
    top = app.Topology()
    pos = []
    hff.add_hap_units(top, pos, els, xyz, units)
    n_slab = len(pos)
    slab_z = np.array(pos)[:, 2] * 10
    top_layer = slab_z > slab_z.max() - 1.0
    z_surf = float(slab_z[top_layer].mean())
    Lz = (slab_z.max() - slab_z.min()) + WATER_A
    box = np.array([lat[0], lat[1], Lz]) / 10.0
    top.setPeriodicBoxVectors(np.diag(box) * u.nanometer)
    modeller = app.Modeller(top, np.array(pos) * u.nanometer)

    mol, anchor = _molecule(name)
    mtop = mol.to_topology().to_openmm()
    mpos = mol.conformers[0].m_as("nanometer")
    mpos = mpos - mpos.mean(0) + np.array([box[0] / 2, box[1] / 2, (z_surf + 10.0) / 10.0])
    modeller.add(mtop, mpos * u.nanometer)

    ff = _ff(mol)
    # Water at bulk density in the gap between the slab and its periodic image,
    # leaving ~1.5 A of contact distance at each face.
    gap_lo, gap_hi = slab_z.max() + 1.5, Lz + slab_z.min() - 1.5
    n_water = N_WATER if N_WATER else int(round(WATER_PER_A3 * box[0] * box[1] * 100 * (gap_hi - gap_lo)))
    n_na = int(round(-mol.total_charge.m_as("elementary_charge")))
    wtop, wpos = _pack(n_water, n_na, mpos * 10, box * 10, gap_lo, gap_hi)
    modeller.add(wtop, wpos * u.nanometer)

    # The water/ion force field also has a single-atom Ca2+ template; pin slab Ca to HCA.
    tmpl = {r: "HCA" for r in modeller.topology.residues() if r.name == "HCA"}
    system = ff.createSystem(modeller.topology, residueTemplates=tmpl, nonbondedMethod=app.PME,
                             nonbondedCutoff=0.9 * u.nanometer, constraints=app.HBonds,
                             hydrogenMass=1.5 * u.amu)
    mol_res = [r for r in modeller.topology.residues() if r.chain.index == 1]
    mol_idx0 = [a.index for r in mol_res for a in r.atoms()]
    if ecc.ECC:
        ecc.apply_ecc(system, mol_idx0, mol,
                      [a.index for a in modeller.topology.atoms() if a.residue.name == "NA"])
    if ecc.NBFIX_LAMBDA != 1.0:
        ca_idx = [a.index for a in modeller.topology.atoms() if a.residue.name == "HCA"]
        ecc.add_nbfix(system, ca_idx, [mol_idx0[k] for k in ecc.ionic_oxygens(mol)],
                      ecc.NBFIX_LAMBDA)
    # Freeze the slab and drop constraints touching frozen atoms
    for i in range(n_slab):
        system.setParticleMass(i, 0.0)
    for c in reversed(range(system.getNumConstraints())):
        i, j, _ = system.getConstraintParameters(c)
        if i < n_slab or j < n_slab:
            system.removeConstraint(c)
    # Adsorbate indices
    res = [r for r in modeller.topology.residues() if r.chain.index == 1]
    mol_idx = [a.index for r in res for a in r.atoms()]
    anchor_idx = [mol_idx[k] for k in _anchor_atoms(mol, anchor)]
    # Umbrella restraint on anchor centroid height
    f = mm.CustomCentroidBondForce(1, "0.5*k_umb*(z1-z0_umb)^2")
    f.addGlobalParameter("k_umb", K_UMB)
    f.addGlobalParameter("z0_umb", (z_surf + 10.0) / 10.0)
    f.addGroup(anchor_idx)
    f.addBond([0], [])
    system.addForce(f)
    charge = sum(system.getForce(k).getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                 for k in range(system.getNumForces())
                 if isinstance(system.getForce(k), mm.NonbondedForce)
                 for i in range(system.getNumParticles()))
    n_water = sum(1 for r in modeller.topology.residues() if r.name == "HOH")
    return {"topology": modeller.topology, "positions": modeller.getPositions(), "system": system,
            "n_slab": n_slab, "z_surf": z_surf, "anchor_idx": anchor_idx, "mol_idx": mol_idx,
            "box": box, "net_charge": charge, "n_water": n_water}


def _sim(b, threads):
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, DT_PS * u.picosecond)
    name = os.environ.get("OMM_PLATFORM", "CPU")
    plat = mm.Platform.getPlatformByName(name)
    if name == "CPU":
        props = {"Threads": str(threads)}
    elif name in ("CUDA", "OpenCL"):
        props = {"Precision": "mixed"}
    else:
        props = {}
    sim = app.Simulation(b["topology"], b["system"], integ, plat, props)
    sim.context.setPositions(b["positions"])
    return sim


def _anchor_z(sim, b):
    p = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
    return float(p[b["anchor_idx"], 2].mean() - b["z_surf"])


def speedtest(name, threads=4, steps=2500):
    b = build(name)
    sim = _sim(b, threads)
    sim.minimizeEnergy(maxIterations=1000)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin)
    sim.step(250)
    t0 = time.time()
    sim.step(steps)
    dt = time.time() - t0
    ns_day = steps * DT_PS / 1000 / (dt / 86400)
    print(f"{name}: {b['topology'].getNumAtoms()} atoms ({b['n_slab']} frozen slab), "
          f"{b['n_water']} waters, net charge {b['net_charge']:+.3f}, {ns_day:.0f} ns/day on {sim.context.getPlatform().getName()}"
          f"{f' ({threads} threads)' if sim.context.getPlatform().getName() == 'CPU' else ''}")
    return ns_day


def water_density(sim, b, n_frames=50, every=250):
    """Mean water density (g/cm3) in the bulk-like middle of the water layer."""
    top = b["topology"]
    ow = [a.index for a in top.atoms() if a.residue.name == "HOH" and a.element.symbol == "O"]
    zs = []
    for _ in range(n_frames):
        sim.step(every)
        p = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
        zs.append(p[ow, 2] - b["z_surf"])
    zs = np.concatenate(zs)
    lo, hi = 10.0, 16.0   # middle of the water layer, away from both faces
    n = np.sum((zs > lo) & (zs < hi)) / n_frames
    vol = b["box"][0] * b["box"][1] * 100 * (hi - lo)
    return n * 18.015 / 6.02214076e23 / (vol * 1e-24)


def calibrate_water(name="methyl_phosphate", n_start=440, threads=4, target=0.997, iters=4):
    """Adjust the water count until the bulk-region density hits target."""
    global N_WATER
    n = n_start
    for it in range(iters):
        N_WATER = n
        b = build(name)
        sim = _sim(b, threads)
        sim.minimizeEnergy(maxIterations=1000)
        sim.context.setVelocitiesToTemperature(300 * u.kelvin)
        sim.context.setParameter("z0_umb", (b["z_surf"] + 10.0) / 10.0)
        sim.step(int(60 / DT_PS))
        rho = water_density(sim, b, n_frames=80)
        print(f"  n_water {n}: bulk density {rho:.3f} g/cm3", flush=True)
        if abs(rho - target) < 0.015:
            return n, rho
        # bulk region ~22 A of the layer responds roughly linearly
        n = int(round(n + (target - rho) / 0.997 * WATER_PER_A3 * b["box"][0] * b["box"][1] * 100 * 22.0))
    return n, rho


def run(name, ns_per_window=0.3, threads=4, eq_ps=40):
    """Umbrella sampling, resumable.

    Completed windows are kept in <name>_umbrella.npz and the simulation
    state is checkpointed to <name>_state.xml after each window. On restart,
    finished windows are skipped; the run continues from the checkpoint, or,
    if there is none, from a freshly built system re-equilibrated (100 ps)
    at the first unfinished window.
    """
    b = build(name)
    sim = _sim(b, threads)
    npz_path = os.path.join(OUT, f"{name}_umbrella.npz")
    state_path = os.path.join(OUT, f"{name}_state.xml")
    samples = dict(np.load(npz_path)) if os.path.exists(npz_path) else {}
    todo = [z for z in Z_WINDOWS[::-1] if f"{z:.2f}" not in samples]
    if not todo:
        print(f"{name}: all windows done", flush=True)
        return
    if samples and os.path.exists(state_path):
        sim.loadState(state_path)
        print(f"{name}: resuming from checkpoint, {len(samples)} windows done", flush=True)
    else:
        sim.minimizeEnergy(maxIterations=2000)
        sim.context.setVelocitiesToTemperature(300 * u.kelvin)
        sim.context.setParameter("z0_umb", (b["z_surf"] + todo[0]) / 10.0)
        sim.step(int(100 / DT_PS))
        if samples:
            print(f"{name}: no checkpoint; re-equilibrated at {todo[0]:.2f} A, "
                  f"{len(samples)} windows done", flush=True)
    rho = water_density(sim, b)
    meta = {"name": name, "smiles": MOLECULES[name][0], "ca_sigma": CA_SIGMA, "k_umb": K_UMB,
            "windows": Z_WINDOWS.tolist(), "ns_per_window": ns_per_window,
            "n_atoms": b["topology"].getNumAtoms(), "n_water": b["n_water"],
            "net_charge": b["net_charge"], "bulk_water_density": rho,
            "ecc": ecc.ECC, "nbfix_lambda": ecc.NBFIX_LAMBDA}
    print(json.dumps(meta), flush=True)
    t0 = time.time()
    # Walk the restraint from far to near; each window starts from the previous
    for z0 in todo:
        sim.context.setParameter("z0_umb", (b["z_surf"] + z0) / 10.0)
        sim.step(int(eq_ps / DT_PS))
        n = int(ns_per_window * 1000 / DT_PS / SAMPLE_EVERY)
        zs = np.empty(n)
        for i in range(n):
            sim.step(SAMPLE_EVERY)
            zs[i] = _anchor_z(sim, b)
        samples[f"{z0:.2f}"] = zs
        print(f"  window {z0:5.2f} A: mean {zs.mean():5.2f} +/- {zs.std():.2f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        np.savez(npz_path, **samples)
        sim.saveState(state_path)
    with open(os.path.join(OUT, f"{name}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    app.PDBFile.writeFile(b["topology"], sim.context.getState(getPositions=True).getPositions(),
                          open(os.path.join(OUT, f"{name}_final.pdb"), "w"))


def analyze_one(name, bulk_from=8.5):
    d = np.load(os.path.join(OUT, f"{name}_umbrella.npz"))
    centers = np.array([float(k) for k in d.files])
    k_A = K_UMB / 100.0      # kJ/mol/A^2
    bins = np.arange(1.0, 11.01, 0.1)

    def profile(slicer):
        s = [d[f][slicer(len(d[f]))] for f in d.files]
        mid, F = wham.wham(s, centers, k_A, bins)
        bulk = np.nanmean(F[mid >= bulk_from])
        return mid, F - bulk
    mid, F = profile(lambda n: slice(0, n))
    _, F1 = profile(lambda n: slice(0, n // 2))
    _, F2 = profile(lambda n: slice(n // 2, n))
    dG = np.nanmin(F)
    zmin = mid[np.nanargmin(F)]
    err = abs(np.nanmin(F1) - np.nanmin(F2)) / 2
    # Adsorption constant (A): integral of (exp(-F/kT) - 1) below the bulk region
    m = (mid < bulk_from) & np.isfinite(F)
    K = np.sum(np.exp(-F[m] / wham.KT_300) - 1) * 0.1
    return {"name": name, "dG_kJ": dG, "dG_err_kJ": err, "z_min_A": zmin, "K_ads_A": K,
            "mid": mid, "F": F}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["speedtest", "run", "analyze", "calibrate"])
    ap.add_argument("names", nargs="*", default=["methyl_phosphate"])
    ap.add_argument("--ns-per-window", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        print(calibrate_water(a.names[0], threads=a.threads))
    elif a.cmd == "speedtest":
        for n in a.names:
            speedtest(n, a.threads)
    elif a.cmd == "run":
        for n in a.names:
            run(n, a.ns_per_window, a.threads)
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        rows = []
        for n in a.names:
            r = analyze_one(n)
            rows.append(r)
            print(f"{n:18s} dG_bind = {r['dG_kJ']:6.1f} +/- {r['dG_err_kJ']:.1f} kJ/mol at "
                  f"{r['z_min_A']:.1f} A; K_ads = {r['K_ads_A']:.3g} A")
            ax.plot(r["mid"], r["F"], label=f"{n} ({r['dG_kJ']:.0f} kJ/mol)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("height of binding group above HAp surface (A)")
        ax.set_ylabel("free energy (kJ/mol)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        os.makedirs(os.path.join(HERE, "..", "figures"), exist_ok=True)
        fig.savefig(os.path.join(HERE, "..", "figures", f"md_adsorption_pmf{RUN_DIR[4:]}.png"), dpi=150)
        with open(os.path.join(OUT, "summary.json"), "w") as fh:
            json.dump([{k: v for k, v in r.items() if k not in ("mid", "F")} for r in rows], fh, indent=1,
                      default=float)
