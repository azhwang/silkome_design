"""
Calibrate and validate the HAp force field against the experimental lattice.

Runs fully flexible bulk HAp (2 x 2 x 3 orthohexagonal cells, 1056 atoms)
at 300 K and 1 bar with an anisotropic barostat, and compares the
equilibrium lattice to experiment (a = 9.424 A, c = 6.879 A, density
3.16 g/cm3). Scans the Ca Lennard-Jones sigma, the one fitted parameter,
and checks the crystal stays intact (no unit drifts from its site).

Run: python3 validate_bulk.py [sigma_nm ...]
"""

import sys
import time

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import hap
import hap_forcefield as hff

NX, NY, NZ = 2, 2, 3


def build(ca_sigma):
    els, labs, xyz, box = hap.supercell(NX, NY, NZ)
    units = hap.group_units(els, labs, xyz, box)
    # Unwrap each unit across all periodic boundaries (bonds are not PBC-aware)
    xyz = xyz.copy()
    for _, idx in units:
        ref = xyz[idx[0]].copy()
        for i in idx[1:]:
            d = xyz[i] - ref
            xyz[i] = ref + d - box * np.round(d / box)
    top = app.Topology()
    pos = []
    hff.add_hap_units(top, pos, els, xyz, units)
    top.setPeriodicBoxVectors(np.diag(box / 10.0) * u.nanometer)
    path = hff.write_xml("/tmp/hap_ff_bulk.xml", ca_sigma)
    ff = app.ForceField(path)
    sysm = ff.createSystem(top, nonbondedMethod=app.PME, nonbondedCutoff=0.8 * u.nanometer,
                           constraints=None, rigidWater=False)
    return top, sysm, np.array(pos), box, units


def run(ca_sigma, eq_ps=40, prod_ps=60, threads=4):
    top, sysm, pos, box, units = build(ca_sigma)
    sysm.addForce(mm.MonteCarloAnisotropicBarostat(mm.Vec3(1, 1, 1) * u.bar, 300 * u.kelvin, True, True, True, 25))
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 2 / u.picosecond, 0.001 * u.picosecond)
    plat = mm.Platform.getPlatformByName("CPU")
    sim = app.Simulation(top, sysm, integ, plat, {"Threads": str(threads)})
    sim.context.setPositions(pos * u.nanometer)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin)
    t0 = time.time()
    sim.step(int(eq_ps * 1000))
    boxes, ca_disp = [], []
    ca_idx = [idx[0] for kind, idx in units if kind == "CA"]
    st0 = sim.context.getState(getPositions=True)
    for _ in range(int(prod_ps / 0.5)):
        sim.step(500)
        st = sim.context.getState(getPositions=True)
        v = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom)
        boxes.append(np.diag(v))
    boxes = np.array(boxes)
    # Crystal integrity: Ca displacement relative to box-scaled start
    p0 = st0.getPositions(asNumpy=True).value_in_unit(u.angstrom)[ca_idx]
    p1 = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)[ca_idx]
    b0 = np.diag(st0.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom))
    b1 = boxes[-1]
    d = p1 - p0 * (b1 / b0)
    d -= b1 * np.round(d / b1)
    d -= d.mean(0)
    rms_ca = np.sqrt((d ** 2).sum(1).mean())
    mean = boxes.mean(0)
    a = mean[0] / NX
    b_over = mean[1] / NY / np.sqrt(3)
    c = mean[2] / NZ
    mass = sum(hap.MASS[e] for e in hap.supercell(NX, NY, NZ)[0])
    rho = mass / 6.02214076e23 / (np.prod(mean) * 1e-24)
    ns_day = (eq_ps + prod_ps) / 1000 / ((time.time() - t0) / 86400)
    return {"sigma": ca_sigma, "a": a, "a_from_B": b_over, "c": c, "rho": rho,
            "rms_ca": rms_ca, "ns_day": ns_day}


if __name__ == "__main__":
    sigmas = [float(s) for s in sys.argv[1:]] or [0.26, 0.28, 0.30, 0.32]
    print("Ca sigma  a (A)   a from B   c (A)   density   Ca RMS disp (A)   speed (ns/day)")
    print("expt      9.424   9.424      6.879   3.16")
    for s in sigmas:
        r = run(s)
        print(f"{s:.3f}     {r['a']:.3f}   {r['a_from_B']:.3f}      {r['c']:.3f}   {r['rho']:.3f}"
              f"     {r['rms_ca']:.3f}             {r['ns_day']:.0f}", flush=True)
