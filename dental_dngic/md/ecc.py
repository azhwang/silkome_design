"""
Consistent charge scaling (electronic continuum correction, ECC) and an
optional Ca-O pair correction (NBFIX) for the HAp adsorption models.

Why: the HAp force field carries 75 % of formal charge on every ion, the
ECC convention for fixed-charge models in water. The first adsorption
runs left the adsorbate anions and Na+ at full charge, which over-hydrates
the anions relative to their pull on the surface. ECC applies the same
0.75 factor to every ionic group in the system.

How: the anion's ionic group (carboxylate C + 2 O; phosphate P + its
non-ester O and any H on them) is shifted uniformly so the molecule's net
charge becomes 0.75 x formal. AM1-BCC charge polarity within the group is
kept. Na+ is scaled to +0.75 with its Lennard-Jones term unchanged.
Intramolecular 1-4 electrostatic exceptions are recomputed for the new
charges.

NBFIX: an extra Lennard-Jones term between chosen Ca and O atoms,
(lambda - 1) x the Lorentz-Berthelot pair term, i.e. a scale on the Ca-O
well depth. Fitted only to solution ion pairing (ion_pair.py), never to
the surface result it is used to predict.

Settings come from the environment so every script agrees:
  HAP_ECC=1            turn on charge scaling (default 0: original model)
  HAP_NBFIX_LAMBDA=1.0 Ca-O(anion) well-depth scale
"""

import os

import openmm as mm
import openmm.unit as u

ECC = os.environ.get("HAP_ECC", "0") == "1"
NBFIX_LAMBDA = float(os.environ.get("HAP_NBFIX_LAMBDA", "1.0"))
SCALE = 0.75


def ionic_group(mol):
    """Indices of the anionic group atoms (carboxylate / phosphate)."""
    out = set()
    for a in mol.atoms:
        oxy = [n for n in a.bonded_atoms if n.symbol == "O"]
        if a.symbol == "C":
            term = [o for o in oxy if len(list(o.bonded_atoms)) == 1]
            if len(term) == 2:
                out |= {a.molecule_atom_index} | {o.molecule_atom_index for o in term}
        elif a.symbol == "P":
            out.add(a.molecule_atom_index)
            for o in oxy:
                if not any(n.symbol == "C" for n in o.bonded_atoms):
                    out.add(o.molecule_atom_index)
                    out |= {h.molecule_atom_index for h in o.bonded_atoms if h.symbol == "H"}
    return sorted(out)


def ionic_oxygens(mol):
    """Oxygens of the anionic group(s); empty for a neutral molecule."""
    if round(mol.total_charge.m_as("elementary_charge")) == 0:
        return []
    els = [a.symbol for a in mol.atoms]
    return [i for i in ionic_group(mol) if els[i] == "O"]


def _nb(system):
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def apply_ecc(system, mol_idx, mol, cation_idx):
    """Scale the adsorbate's ionic group and the given cations to 0.75 x formal."""
    nb = _nb(system)
    old = {}
    formal = round(mol.total_charge.m_as("elementary_charge"))
    if formal != 0:
        grp = [mol_idx[k] for k in ionic_group(mol)]
        shift = (SCALE - 1.0) * formal / len(grp)
        for i in grp:
            q, s, e = nb.getParticleParameters(i)
            old[i] = q.value_in_unit(u.elementary_charge)
            nb.setParticleParameters(i, (old[i] + shift) * u.elementary_charge, s, e)
    for i in cation_idx:
        q, s, e = nb.getParticleParameters(i)
        old[i] = q.value_in_unit(u.elementary_charge)
        nb.setParticleParameters(i, old[i] * SCALE * u.elementary_charge, s, e)
    # Recompute 1-4 electrostatics for pairs whose charges changed
    for k in range(nb.getNumExceptions()):
        i, j, qq, s, e = nb.getExceptionParameters(k)
        qq = qq.value_in_unit(u.elementary_charge ** 2)
        if qq == 0 or (i not in old and j not in old):
            continue
        qi_o = old.get(i, nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge))
        qj_o = old.get(j, nb.getParticleParameters(j)[0].value_in_unit(u.elementary_charge))
        qi = nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
        qj = nb.getParticleParameters(j)[0].value_in_unit(u.elementary_charge)
        if qi_o * qj_o != 0:
            nb.setExceptionParameters(k, i, j, qq * qi * qj / (qi_o * qj_o) * u.elementary_charge ** 2, s, e)
    return sum(nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge) for i in mol_idx)


def add_nbfix(system, ca_idx, o_idx, lam):
    """Add (lam - 1) x the Lorentz-Berthelot LJ term between ca_idx and o_idx."""
    if lam == 1.0 or not ca_idx or not o_idx:
        return None
    nb = _nb(system)
    f = mm.CustomNonbondedForce(
        "dl*4*eps*((sig/r)^12-(sig/r)^6); sig=0.5*(s1+s2); eps=sqrt(e1*e2)")
    f.addGlobalParameter("dl", lam - 1.0)
    f.addPerParticleParameter("s")
    f.addPerParticleParameter("e")
    for i in range(system.getNumParticles()):
        _, s, e = nb.getParticleParameters(i)
        f.addParticle([s.value_in_unit(u.nanometer), e.value_in_unit(u.kilojoule_per_mole)])
    f.addInteractionGroup(set(ca_idx), set(o_idx))
    f.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    f.setCutoffDistance(nb.getCutoffDistance())
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        f.addExclusion(i, j)
    system.addForce(f)
    return f


if __name__ == "__main__":
    from openff.toolkit import Molecule
    for smi in ["CC(C)C(=O)[O-]", "COP(=O)(O)[O-]", "CC(C(=O)[O-])CC(C(=O)[O-])CC(C)C(=O)[O-]",
                "CC(=C)C(=O)OCCO"]:
        m = Molecule.from_smiles(smi, allow_undefined_stereo=True)
        els = [a.symbol for a in m.atoms]
        g = ionic_group(m)
        print(f"{smi:45s} group {''.join(els[i] for i in g):12s} ionic O {len(ionic_oxygens(m))}")
