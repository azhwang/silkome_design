"""Compute chemical descriptors for each distinct N-terminal cap.

Run once, by hand, with RDKit; the result is pasted into
`simpson2025_moduli.CAP_DESCRIPTORS` so the module stays dependency-free.
See this directory's README for why the offline/ split exists.

    /tmp/rdkit-venv/bin/python -I derive_cap_descriptors.py \
        ../../data/simpson2025_moduli.csv

Why these descriptors. Finding 15 showed the cap carries real signal that an
identity one-hot cannot learn, because 17 caps over 32 compounds means a
held-out compound's cap is usually absent from training. Continuous
descriptors are shared across caps, so a cap seen for the first time at test
time still lands somewhere sensible in feature space. The set is chosen for
what is believed to drive supramolecular gelation in these systems, and kept
deliberately small because the corpus has 13 identity clusters:

  aromatic_rings, largest_fused_aromatic : pi-stacking capacity. This is the
      main mechanistic hypothesis for why Fmoc (fluorenyl, 13 fused atoms)
      and naphthalene caps gel at all.
  halogens                               : halogen bonding and sterics; the
      library deliberately varies Br/Cl substitution on the naphthalene.
  clogp                                  : hydrophobicity, the usual driver
      of aggregation.
  tpsa, hbd, hba                         : polarity and hydrogen bonding.
  heavy_atoms                            : bulk, to separate size from the
      aromatic terms.
"""
import csv
import sys
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')


def largest_fused_aromatic(mol):
    """Heavy atoms in the biggest fused, fully aromatic ring system.

    Benzene 6, naphthalene 10, fluorenyl 13. Distinguishes the caps the
    aromatic_rings count alone would tie.
    """
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()
             if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    merged = True
    while merged:
        merged = False
        for i in range(len(rings)):
            for j in range(i + 1, len(rings)):
                if rings[i] & rings[j]:
                    rings[i] |= rings.pop(j)
                    merged = True
                    break
            if merged:
                break
    return max((len(r) for r in rings), default=0)


def describe_cap(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable cap SMILES: {smiles!r}")
    halogens = sum(1 for a in mol.GetAtoms()
                   if a.GetSymbol() in ("F", "Cl", "Br", "I"))
    return {
        "cap_aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "cap_largest_fused_aromatic": float(largest_fused_aromatic(mol)),
        "cap_halogens": float(halogens),
        "cap_clogp": round(float(Crippen.MolLogP(mol)), 3),
        "cap_tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 2),
        "cap_hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "cap_hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "cap_heavy_atoms": float(Descriptors.HeavyAtomCount(mol)),
    }


def main():
    # Caps come from the verified structure table, not re-derived here.
    sys.path.insert(0, "..")
    from simpson2025_moduli import VERIFIED_STRUCTURES
    caps = sorted({ncap for _, ncap, _, _ in VERIFIED_STRUCTURES.values()})
    print(f"# {len(caps)} distinct N-caps")
    print("CAP_DESCRIPTORS = {")
    for cap in caps:
        d = describe_cap(cap)
        items = ", ".join(f"{k!r}: {v!r}" for k, v in sorted(d.items()))
        print(f"    {cap!r}: {{{items}}},")
    print("}")


if __name__ == "__main__":
    main()
