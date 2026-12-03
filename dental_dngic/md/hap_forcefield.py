"""
OpenMM force field for hydroxyapatite, compatible with GAFF2 + TIP3P.

Charges follow the reduced-ionic convention used by interface force
fields for apatite in water: 75 % of formal charge on each unit
(Ca +1.5, PO4 -2.25, OH -0.75), which keeps the crystal stable with
fixed charges without overbinding water and ions. Lennard-Jones terms for
P, O and H are GAFF-like; the Ca size (sigma) is the one parameter fitted,
to the experimental lattice in validate_bulk.py. Mixing is
Lorentz-Berthelot with 1-4 scaling 0.8333 / 0.5 to match GAFF/AMBER.

These parameters are a working set built for this study, not a published
force field. The bulk-lattice check and the adsorption ranking against
experiment (run_adsorption.py) are what justify using them.
"""

import numpy as np
import openmm.app as app
import openmm.unit as u

# Charges (e)
Q = {"Ca": 1.5, "P": 1.0, "Op": -0.8125, "Oh": -1.1, "Ho": 0.35}
# Lennard-Jones: sigma (nm), epsilon (kJ/mol). Ca sigma set by calibration.
LJ = {"P": (0.374, 0.8368), "Op": (0.2960, 0.8786), "Oh": (0.3066, 0.8803), "Ho": (0.10, 0.0)}
CA_EPS = 0.50  # kJ/mol


def xml(ca_sigma_nm):
    s = f"""<ForceField>
 <AtomTypes>
  <Type name="hap-Ca" class="hap-Ca" element="Ca" mass="40.078"/>
  <Type name="hap-P" class="hap-P" element="P" mass="30.974"/>
  <Type name="hap-Op" class="hap-Op" element="O" mass="15.999"/>
  <Type name="hap-Oh" class="hap-Oh" element="O" mass="15.999"/>
  <Type name="hap-Ho" class="hap-Ho" element="H" mass="1.008"/>
 </AtomTypes>
 <Residues>
  <Residue name="HCA"><Atom name="CA" type="hap-Ca"/></Residue>
  <Residue name="HPO"><Atom name="P" type="hap-P"/><Atom name="O1" type="hap-Op"/><Atom name="O2" type="hap-Op"/><Atom name="O3" type="hap-Op"/><Atom name="O4" type="hap-Op"/>
   <Bond atomName1="P" atomName2="O1"/><Bond atomName1="P" atomName2="O2"/><Bond atomName1="P" atomName2="O3"/><Bond atomName1="P" atomName2="O4"/></Residue>
  <Residue name="HAO"><Atom name="O" type="hap-Oh"/><Atom name="H" type="hap-Ho"/><Bond atomName1="O" atomName2="H"/></Residue>
 </Residues>
 <HarmonicBondForce>
  <Bond class1="hap-P" class2="hap-Op" length="0.1540" k="400000"/>
  <Bond class1="hap-Oh" class2="hap-Ho" length="0.0950" k="462750"/>
 </HarmonicBondForce>
 <HarmonicAngleForce>
  <Angle class1="hap-Op" class2="hap-P" class3="hap-Op" angle="1.9106" k="500"/>
 </HarmonicAngleForce>
 <NonbondedForce coulomb14scale="0.8333333333" lj14scale="0.5">
  <Atom type="hap-Ca" charge="{Q['Ca']}" sigma="{ca_sigma_nm}" epsilon="{CA_EPS}"/>
  <Atom type="hap-P" charge="{Q['P']}" sigma="{LJ['P'][0]}" epsilon="{LJ['P'][1]}"/>
  <Atom type="hap-Op" charge="{Q['Op']}" sigma="{LJ['Op'][0]}" epsilon="{LJ['Op'][1]}"/>
  <Atom type="hap-Oh" charge="{Q['Oh']}" sigma="{LJ['Oh'][0]}" epsilon="{LJ['Oh'][1]}"/>
  <Atom type="hap-Ho" charge="{Q['Ho']}" sigma="{LJ['Ho'][0]}" epsilon="{LJ['Ho'][1]}"/>
 </NonbondedForce>
</ForceField>"""
    return s


def write_xml(path, ca_sigma_nm):
    with open(path, "w") as f:
        f.write(xml(ca_sigma_nm))
    return path


def add_hap_units(topology, positions_nm, els, xyz_A, units, chain=None):
    """Append HAp units (from hap.py) to an OpenMM Topology."""
    E = app.Element.getBySymbol
    chain = chain or topology.addChain("H")
    for kind, idx in units:
        if kind == "CA":
            r = topology.addResidue("HCA", chain)
            topology.addAtom("CA", E("Ca"), r)
        elif kind == "PO4":
            r = topology.addResidue("HPO", chain)
            p = topology.addAtom("P", E("P"), r)
            for k in range(4):
                o = topology.addAtom(f"O{k+1}", E("O"), r)
                topology.addBond(p, o)
        else:
            r = topology.addResidue("HAO", chain)
            o = topology.addAtom("O", E("O"), r)
            h = topology.addAtom("H", E("H"), r)
            topology.addBond(o, h)
        for i in idx:
            positions_nm.append(np.asarray(xyz_A[i]) / 10.0)
    return chain


def formal_check():
    """Unit charges must be Ca +1.5, PO4 -2.25, OH -0.75 (75 % formal)."""
    po4 = Q["P"] + 4 * Q["Op"]
    oh = Q["Oh"] + Q["Ho"]
    cell = 10 * Q["Ca"] + 6 * po4 + 2 * oh
    return po4, oh, cell


if __name__ == "__main__":
    po4, oh, cell = formal_check()
    print(f"PO4 charge {po4:+.4f}, OH charge {oh:+.4f}, unit cell net {cell:+.4f}")
