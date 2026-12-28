"""Stacking-interface descriptors for each N-cap.

Run once, by hand, with RDKit; the result is pasted into
`simpson2025_moduli.STACKING_DESCRIPTORS`.

    /tmp/.../rdkit-venv/bin/python -I derive_stacking_descriptors.py

Why these and not more whole-molecule descriptors
-------------------------------------------------
Finding 16 established that cheap whole-molecule chemistry (rings, logP,
TPSA, halogen count) does not reach the cap effect, and Finding 17 established
that the corpus is large enough that this is a real failure rather than a
power problem. The diagnostic detail from Finding 16 is that the 17 caps
collapse to 12 descriptor vectors, and *every* collapse is a set of positional
isomers: 1-Nap vs 2-Nap, the Br isomers, the Cl isomers, three OMe isomers.
Whole-molecule counts are invariant to where a substituent sits, and where it
sits is most of what this library varies.

These descriptors are therefore all defined RELATIVE TO THE ATTACHMENT POINT,
which is the geometric feature a stacking interface actually has:

  attach_subst_bonds   topological distance, aromatic anchor -> substituent.
  subst_same_ring      substituent on the anchor's own ring or the distal one.
  peri                 1,8-type crowding, which obstructs face-to-face stacking.
  subst_angle_deg      angle at the ring-system centroid between the anchor
      direction and the substituent direction, in the aromatic plane. This is
      the descriptor that separates positional isomers, and the reason the
      script embeds a conformer at all.
  subst_radial_A       how far out the substituent sits from the centroid.
  anchor_alpha         alpha (peri-adjacent) vs beta attachment. Without this
      1-Nap and 2-Nap are identical on every other descriptor, since neither
      carries a substituent -- and they are a real pair in the corpus.
  surface_atoms        atoms in the conjugated aromatic surface.
  long_axis_A          in-plane extent of that surface.
  planarity_rms        out-of-plane RMS, since the surface may include rings
      joined by a biaryl bond rather than fused, and those can twist.
  linker_bonds         acyl carbon -> aromatic anchor, i.e. the tether length
      that sets how far the aromatic face can sit from the peptide backbone.
  linker_rotatable     rotatable bonds in that tether (conformational cost).
  anchor_charge        Gasteiger partial charge at the anchor, as a cheap
      stand-in for the electronics of the stacking face.

Geometry comes from one ETKDG conformer with a fixed seed plus MMFF
optimisation. A single conformer is adequate because every quantity used here
is a property of a rigid fused aromatic system (plane, centroid, in-plane
angles), not of the flexible tether; the tether is described topologically
instead, which is why no conformer average is taken.
"""
import sys
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms  # noqa: F401
import numpy as np

RDLogger.DisableLog('rdApp.*')


def aromatic_surface(mol):
    """Atom indices of the largest CONJUGATED aromatic surface, and its rings.

    Not the largest *fused* system. Fluorene's two benzene rings share no
    atoms -- they are a biaryl bridged by an sp3 carbon -- so a fused-only
    merge sees a single benzene and reports Fmoc as having a benzene-sized
    face. That is chemically defensible about aromaticity and wrong about
    stacking: the fluorenyl unit is near-planar and stacks as one surface, and
    Fmoc is the archetypal gelator cap in this library. So rings joined by a
    direct ring-to-ring bond are merged as well, and `stack_planarity_rms`
    reports how planar the resulting surface actually is, rather than assuming
    it.
    """
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()
             if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    if not rings:
        return set(), []

    def linked(a, b):
        if a & b:
            return True
        for i in a:
            for nb in mol.GetAtomWithIdx(int(i)).GetNeighbors():
                if nb.GetIdx() in b:
                    return True
        return False

    merged = True
    while merged:
        merged = False
        for i in range(len(rings)):
            for j in range(i + 1, len(rings)):
                if linked(rings[i], rings[j]):
                    rings[i] |= rings.pop(j)
                    merged = True
                    break
            if merged:
                break
    best = max(rings, key=len)
    own = [r for r in [set(r) for r in mol.GetRingInfo().AtomRings()]
           if r <= best]
    return best, own


def acyl_carbon(mol):
    """The carbon that bonds to the peptide nitrogen.

    In these cap SMILES the acyl group is written with its open valence as an
    implicit hydrogen (O=CCO... for naphthoxyacetyl, CC(C)(C)OC=O for Boc), so
    the attachment carbon is the carbonyl carbon carrying an implicit H. The
    caller asserts uniqueness rather than guessing between candidates.
    """
    found = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C" or atom.GetIsAromatic():
            continue
        if atom.GetTotalNumHs() < 1:
            continue
        for bond in atom.GetBonds():
            if (bond.GetBondType() == Chem.BondType.DOUBLE
                    and bond.GetOtherAtom(atom).GetSymbol() == "O"):
                found.append(atom.GetIdx())
                break
    return found


def describe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable: {smiles}")
    system, rings = aromatic_surface(mol)
    acyl = acyl_carbon(mol)
    if len(acyl) != 1:
        raise ValueError(f"{smiles}: expected 1 acyl carbon, found {acyl}")
    acyl_idx = acyl[0]

    out = {
        "stack_attach_subst_bonds": 0.0,
        "stack_subst_same_ring": 0.0,
        "stack_peri": 0.0,
        "stack_subst_angle_deg": 0.0,
        "stack_subst_radial_A": 0.0,
        "stack_long_axis_A": 0.0,
        "stack_linker_bonds": 0.0,
        "stack_linker_rotatable": 0.0,
        "stack_anchor_charge": 0.0,
        "stack_anchor_alpha": 0.0,
        "stack_surface_atoms": 0.0,
        "stack_planarity_rms": 0.0,
    }
    if not system:
        return out

    dmat = Chem.GetDistanceMatrix(mol)
    # anchor: aromatic atom of the system closest to the acyl carbon
    anchor = min(system, key=lambda i: dmat[acyl_idx][i])
    out["stack_linker_bonds"] = float(dmat[acyl_idx][anchor])
    out["stack_surface_atoms"] = float(len(system))

    # alpha vs beta attachment: is the anchor adjacent to a ring-fusion atom?
    # This is the 1-Nap / 2-Nap distinction, and without it those two caps are
    # identical on every other descriptor here -- they carry no substituent, so
    # the whole substituent block is zero for both. It is also the library's
    # most-varied regiochemical choice.
    fusion = {
        int(i) for i in system
        if sum(1 for r in rings if i in r) > 1
    }
    out["stack_anchor_alpha"] = float(
        any(nb.GetIdx() in fusion for nb in
            mol.GetAtomWithIdx(int(anchor)).GetNeighbors())
        or int(anchor) in fusion
    )

    # rotatable bonds strictly inside the tether
    path = Chem.GetShortestPath(mol, acyl_idx, int(anchor))
    rot = 0
    for a, b in zip(path, path[1:]):
        bond = mol.GetBondBetweenAtoms(int(a), int(b))
        if (bond.GetBondType() == Chem.BondType.SINGLE
                and not bond.IsInRing()
                and mol.GetAtomWithIdx(int(a)).GetDegree() > 1
                and mol.GetAtomWithIdx(int(b)).GetDegree() > 1):
            rot += 1
    out["stack_linker_rotatable"] = float(rot)

    # substituents: heavy atoms hanging off the aromatic system, excluding the
    # tether itself
    in_path = set(int(i) for i in path)
    substituents = []
    for idx in system:
        for nb in mol.GetAtomWithIdx(int(idx)).GetNeighbors():
            j = nb.GetIdx()
            if j in system or j in in_path:
                continue
            substituents.append((int(idx), int(j)))

    Chem.rdPartialCharges.ComputeGasteigerCharges(mol)
    out["stack_anchor_charge"] = round(
        float(mol.GetAtomWithIdx(int(anchor)).GetDoubleProp("_GasteigerCharge")), 4
    )

    mol3d = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    if AllChem.EmbedMolecule(mol3d, params) != 0:
        raise ValueError(f"{smiles}: embedding failed")
    AllChem.MMFFOptimizeMolecule(mol3d, maxIters=2000)
    conf = mol3d.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(int(i))) for i in sorted(system)])
    centroid = coords.mean(axis=0)
    # aromatic plane by SVD; the two leading axes span it
    _, _, vt = np.linalg.svd(coords - centroid)
    e1, e2 = vt[0], vt[1]

    def in_plane(idx):
        p = np.array(list(conf.GetAtomPosition(int(idx)))) - centroid
        return np.array([float(p @ e1), float(p @ e2)])

    ring_pts = coords - centroid
    proj = np.stack([ring_pts @ e1, ring_pts @ e2], axis=1)
    out["stack_long_axis_A"] = round(
        float(max(np.linalg.norm(a - b) for a in proj for b in proj)), 3
    )
    out["stack_planarity_rms"] = round(
        float(np.sqrt(np.mean(((coords - centroid) @ vt[2]) ** 2))), 3
    )

    if substituents:
        anchor_vec = in_plane(anchor)
        best = None
        for ring_atom, sub_atom in substituents:
            sub_vec = in_plane(sub_atom)
            d = float(dmat[anchor][ring_atom])
            # nearest substituent to the anchor defines the interface; it is
            # the one that can obstruct the stacking contact
            if best is None or d < best[0]:
                best = (d, ring_atom, sub_atom, sub_vec)
        d, ring_atom, sub_atom, sub_vec = best
        out["stack_attach_subst_bonds"] = float(d)
        out["stack_subst_same_ring"] = float(
            any(anchor in r and ring_atom in r for r in rings)
        )
        # peri: 1,8-type, three bonds apart across a ring fusion
        out["stack_peri"] = float(
            d == 3 and not any(anchor in r and ring_atom in r for r in rings)
        )
        na, ns = np.linalg.norm(anchor_vec), np.linalg.norm(sub_vec)
        if na > 1e-6 and ns > 1e-6:
            cosine = float(np.clip((anchor_vec @ sub_vec) / (na * ns), -1.0, 1.0))
            out["stack_subst_angle_deg"] = round(float(np.degrees(np.arccos(cosine))), 1)
        out["stack_subst_radial_A"] = round(float(ns), 3)
    return out


def main():
    sys.path.insert(0, "..")
    from simpson2025_moduli import VERIFIED_STRUCTURES
    caps = sorted({ncap for _, ncap, _, _ in VERIFIED_STRUCTURES.values()})
    print(f"# {len(caps)} distinct N-caps")
    print("STACKING_DESCRIPTORS = {")
    for cap in caps:
        d = describe(cap)
        items = ", ".join(f"{k!r}: {v!r}" for k, v in sorted(d.items()))
        print(f"    {cap!r}: {{{items}}},")
    print("}")


if __name__ == "__main__":
    main()
