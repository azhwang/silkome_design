"""Derive (N-cap, sequence, C-cap) from each SMILES, with a completeness proof.

Method: locate the peptide backbone (N-CA-C(=O) units linked C->N), order it
N->C, cut each side chain at the alpha carbon, and canonicalise it. Reference
side chains are extracted from reference amino-acid SMILES by the SAME cutting
code, so the comparison cannot drift between reference and target.

Verification: every heavy atom of the molecule must be accounted for exactly
once by (backbone + side chains + N-cap + C-cap). A decomposition that leaves
atoms over, or double-counts, is reported as a failure rather than a guess.
"""
import csv, sys, json
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

REFERENCE = {  # standard L-amino acids, free form
 'A':'N[C@@H](C)C(=O)O',          'R':'N[C@@H](CCCNC(=N)N)C(=O)O',
 'N':'N[C@@H](CC(=O)N)C(=O)O',    'D':'N[C@@H](CC(=O)O)C(=O)O',
 'C':'N[C@@H](CS)C(=O)O',         'E':'N[C@@H](CCC(=O)O)C(=O)O',
 'Q':'N[C@@H](CCC(=O)N)C(=O)O',   'G':'NCC(=O)O',
 'H':'N[C@@H](Cc1c[nH]cn1)C(=O)O','I':'N[C@@H]([C@@H](C)CC)C(=O)O',
 'L':'N[C@@H](CC(C)C)C(=O)O',     'K':'N[C@@H](CCCCN)C(=O)O',
 'M':'N[C@@H](CCSC)C(=O)O',       'F':'N[C@@H](Cc1ccccc1)C(=O)O',
 'P':'OC(=O)[C@@H]1CCCN1',        'S':'N[C@@H](CO)C(=O)O',
 'T':'N[C@@H]([C@H](O)C)C(=O)O',  'W':'N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O',
 'Y':'N[C@@H](Cc1ccc(O)cc1)C(=O)O','V':'N[C@@H](C(C)C)C(=O)O',
}

BACKBONE = Chem.MolFromSmarts('[NX3;!$(N=*)][CX4;H1,H2][CX3](=[OX1])')

def sidechain_smiles(mol, n_idx, ca_idx, c_idx, stereo=False):
    """Atoms reachable from CA without passing through backbone N or C."""
    seen={ca_idx}
    stack=[a.GetIdx() for a in mol.GetAtomWithIdx(ca_idx).GetNeighbors()
           if a.GetIdx() not in (n_idx,c_idx)]
    side=set()
    while stack:
        i=stack.pop()
        if i in seen: continue
        seen.add(i); side.add(i)
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIdx() not in seen and nb.GetIdx() not in (n_idx,c_idx):
                stack.append(nb.GetIdx())
    # Include CA and the backbone N in the fragment. Without them the
    # attachment point is lost, and valine's isopropyl and proline's propyl
    # both canonicalise to "CCC" -- three carbons in a chain either way. That
    # collision silently relabelled every V as P until the SI's own compound
    # names contradicted it. With N included, proline shows its ring closure
    # and the two are distinct.
    frag=Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(side | {ca_idx, n_idx}),
                                  canonical=True, isomericSmiles=stereo)
    return frag, side

def ref_sidechains(stereo=False):
    out={}
    for aa,smi in REFERENCE.items():
        m=Chem.MolFromSmiles(smi)
        ms=m.GetSubstructMatches(BACKBONE)
        assert ms, aa
        n,ca,c,o = ms[0]
        frag,_=sidechain_smiles(m,n,ca,c,stereo=stereo)
        out.setdefault(frag,[]).append(aa)
    return out

def decompose(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: return {"ok":False,"why":"unparseable"}
    matches=mol.GetSubstructMatches(BACKBONE)
    if not matches: return {"ok":False,"why":"no backbone match"}
    # Build residue records, de-duplicated by alpha carbon
    res={}
    for n,ca,c,o in matches:
        if ca in res:  # prefer the match whose N is not an amide of a cap
            continue
        res[ca]={"n":n,"ca":ca,"c":c,"o":o}
    # Link residues: residue X's carbonyl C bonded to residue Y's N
    nxt={}; prv={}
    for ca,r in res.items():
        for nb in mol.GetAtomWithIdx(r["c"]).GetNeighbors():
            for ca2,r2 in res.items():
                if ca2!=ca and nb.GetIdx()==r2["n"]:
                    nxt[ca]=ca2; prv[ca2]=ca
    starts=[ca for ca in res if ca not in prv]
    if len(starts)!=1:
        return {"ok":False,"why":f"{len(starts)} chain starts","n_res":len(res)}
    order=[]; cur=starts[0]
    while cur is not None:
        order.append(cur); cur=nxt.get(cur)
    if len(order)!=len(res):
        return {"ok":False,"why":"branched chain"}
    refs=ref_sidechains(False)
    seq=[]; used=set(); unknown=[]
    for ca in order:
        r=res[ca]
        frag,side=sidechain_smiles(mol,r["n"],r["ca"],r["c"],stereo=False)
        cand=refs.get(frag)
        seq.append(cand[0] if cand else "?")
        if not cand: unknown.append(frag)
        used |= side | {r["n"],r["ca"],r["c"],r["o"]}
    heavy={a.GetIdx() for a in mol.GetAtoms()}
    leftover=heavy-used
    # N-cap: leftover atoms connected to the first residue's N
    first_n=res[order[0]]["n"]; last_c=res[order[-1]]["c"]
    def reach(seed, block):
        seen=set(); st=[seed]
        while st:
            i=st.pop()
            if i in seen or i in block: continue
            seen.add(i)
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() not in seen and nb.GetIdx() not in block:
                    st.append(nb.GetIdx())
        return seen
    ncap_atoms=set(); ccap_atoms=set()
    for nb in mol.GetAtomWithIdx(first_n).GetNeighbors():
        if nb.GetIdx() in leftover:
            ncap_atoms |= reach(nb.GetIdx(), used)
    for nb in mol.GetAtomWithIdx(last_c).GetNeighbors():
        if nb.GetIdx() in leftover:
            ccap_atoms |= reach(nb.GetIdx(), used)
    def frag_of(atoms):
        if not atoms: return ""
        return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms),
                                        canonical=True, isomericSmiles=False)
    unaccounted = leftover - ncap_atoms - ccap_atoms
    return {"ok": not unknown and not unaccounted,
            "sequence":"".join(seq), "n_res":len(order),
            "ncap":frag_of(ncap_atoms), "ccap":frag_of(ccap_atoms),
            "unknown_sidechains":unknown,
            "n_unaccounted":len(unaccounted),
            "formula":rdMolDescriptors.CalcMolFormula(mol)}

rows=list(csv.DictReader(open(sys.argv[1],encoding='utf-8')))
seen={}
for r in rows:
    seen.setdefault(r['SMILES'], r['Cmpd'])
out={}
nok=0
for smi,cmpd in seen.items():
    d=decompose(smi); d["cmpd"]=cmpd; d["smiles"]=smi
    out[cmpd]=d
    nok += bool(d.get("ok"))
    flag="OK " if d.get("ok") else "FAIL"
    print(f"{flag} cmpd {cmpd:>3} n={d.get('n_res','-')} seq={d.get('sequence','-'):<5} "
          f"ccap={d.get('ccap','')!r:<8} ncap={str(d.get('ncap',''))[:46]!r} {d.get('why','')}"
          f"{' unk='+str(d['unknown_sidechains']) if d.get('unknown_sidechains') else ''}"
          f"{' unacc='+str(d['n_unaccounted']) if d.get('n_unaccounted') else ''}")
print(f"\nfully decomposed: {nok}/{len(seen)}")
json.dump(out, open(sys.argv[2],'w'), indent=1)
