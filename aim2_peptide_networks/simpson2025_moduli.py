"""Network modulus data: Simpson et al., Adv. Mater. 2025 (the first real moduli).

Why this module matters
-----------------------
Every other corpus in `aim2_peptide_networks/` stops short of the thing Aim 2
is actually about. `ap_dataset` gives a simulator's aggregation propensity,
`xu2023_gelation` gives gel/no-gel and morphology, `peptideminer_phases`
gives a phase label. None carries a mechanical property, and
`mechanics_extraction` established that excerpt-level literature mining does
not supply one either.

This is the first corpus with a modulus. Simpson et al., "Predicting the
Mechanical Properties of Supramolecular Gels", Adv. Mater. 37, 2415031 (2025),
doi 10.1002/adma.202415031, is the proposal's reference 18. Table S1 of its
supplementary information reports G' and G'' for a library of low-molecular
-weight gelators at three concentrations.

Reaching it required correcting a recorded dead end. The paper is behind
Wiley and its PMC copy serves a CAPTCHA to automated clients, both of which
this session cannot pass. But it is CC-BY, and Europe PMC mirrors open-access
supplementary files on a host the session *can* reach:

    https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11854865/supplementaryFiles

The lesson generalises past this one paper: "the publisher blocks us" is not
the same as "the data is unreachable", and for anything CC-BY it is worth
checking the open-access mirrors before recording a dead end.

What the data is, and what it is not
------------------------------------
96 measurements of G' and G'' as **log10(Pa)**, over 35 compounds at 2.5, 5
and 10 mg/mL (30 compounds at all three). G' > G'' in 88 of 96 rows, as
expected for gels.

Three things about its shape matter more than its size:

1. **35 compounds, not 96 data points.** Three concentrations of one compound
   are repeated measures on one molecule. Row-level folds would leak exactly
   as they did on `peptideminer_phases`, where grouping by sequence cost
   0.357 AUC. The authors split by compound; so does this module, and it also
   reports the identity-cluster count, because 21 distinct sequences over 32
   peptides is the number that bounds what a sequence model can learn.

2. **Three compounds are not peptides at all.** One is a stilbene
   bolaamphiphile with a phenylalanine on each end of a central linker; two
   are benzylidene-protected carbohydrates, one of which contains no amino
   acid whatsoever. A sequence-keyed model cannot represent these, so they
   are excluded by name and by reason (`EXCLUDED_COMPOUNDS`) rather than
   coerced into a sequence field.

3. **The sequence is not the discriminating variable -- the cap is.** Eight
   of the 32 peptides are `FF`, differing only in their N-terminal aromatic
   cap, and their G' spans 0.93 log10 units (9x) at one concentration. See
   `within_sequence_spread_report()`: this places a *floor* on the error of
   any sequence-only model here, measured rather than assumed.

How the structures were assigned
--------------------------------
Table S1 gives SMILES, not sequences, while this whole directory is
sequence-keyed. `VERIFIED_STRUCTURES` holds the mapping from compound number
to (sequence, N-cap SMILES, C-cap SMILES, cap label). It was derived once,
offline, with RDKit in a throwaway virtual environment -- not at import time,
so this module stays dependency-free apart from the numpy that `ap_model`
already needs.

The derivation walked the peptide backbone, cut each side chain at its alpha
carbon, and matched it against side chains extracted from reference amino
acids *by the same code*, so reference and target could not drift apart. Every
heavy atom had to be accounted for exactly once by backbone + side chains +
caps; a decomposition leaving atoms over was reported as a failure, which is
how the three non-peptides surfaced.

It was then cross-checked against the SI's own compound names, which the
synthesis section gives for 8 of the 35 (the rest say only "prepared as
described elsewhere"). All 8 agree: compound 1 is 1Br2NapFF, 7 is 1NapFL, 8
is 1Br2NapFV, 11 is 6OMe2NapFI, 12 is 6Br2NapAVL, 13 is 1Br2NapLFF, 16 is
4Cl1NapIF, 18 is 4Me1NapAFF.

That cross-check earned its keep. The first version of the derivation
reported compound 8 as `FP`, against the SI's `FV`. The cause was that a bare
side-chain fragment loses its attachment point, so valine's isopropyl and
proline's propyl both canonicalise to "CCC" -- three carbons in a chain either
way. Every valine in the library had been silently relabelled proline,
turning `2NapVVV` into `2NapPPP` and `6Br2NapAVL` into `APL`. Including the
alpha carbon and backbone nitrogen in the fragment separates them, since
proline's ring closure then shows. Nothing in the aggregate looked wrong: 32
of 35 compounds decomposed cleanly either way, with every atom accounted for.
Only the comparison against an independent source caught it, which is the
same lesson as proposal section C.6 and the `mechanics_extraction` traps.

Run `python3 -I simpson2025_moduli.py` for the self-check.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from ap_dataset import describe  # noqa: E402
from ap_model import RidgeRegressor  # noqa: E402
from baselines import (  # noqa: E402
    SingleCovariateBaseline,
    TrivialBaseline,
    evaluate,
    mae,
    spearman,
)
from identity_holdout import cluster_by_identity  # noqa: E402
from xu2023_gelation import grouped_kfold  # noqa: E402

DOI = "10.1002/adma.202415031"
PMCID = "PMC11854865"
DATA_URL = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest/"
    + PMCID
    + "/supplementaryFiles"
)
DEFAULT_PATH = os.path.join(
    os.path.dirname(_HERE), "data", "simpson2025_moduli.csv"
)
AUTHOR_SPLITS_PATH = os.path.join(
    os.path.dirname(_HERE), "data", "simpson2025_author_splits.csv"
)

#: Concentrations the authors measured every gelator at. Unlike `xu2023`,
#: where concentration escalates until gelation and is therefore determined
#: by the label, this grid is set independently of the outcome, so here
#: concentration is a legitimate covariate. `protocol_escalation_report()`
#: from `dataset_schema` should confirm that rather than be taken on trust.
CONCENTRATIONS_MG_ML = (2.5, 5.0, 10.0)


class DatasetNotAvailableError(FileNotFoundError):
    """The Simpson table is not on disk, with instructions to fetch it."""


class StructureError(ValueError):
    """A compound in the CSV has no verified structure assignment."""


# --------------------------------------------------------------------------
# Verified structure assignments (see module docstring for provenance)
# --------------------------------------------------------------------------

#: compound number -> (sequence, N-cap SMILES, C-cap SMILES, cap label or None)
#: A label is None where the SI gave no name to confirm it against; the cap is
#: still distinguished by its canonical SMILES, which is what the model uses.
#: Inventing a name for an unconfirmed cap would make guesses look verified.
VERIFIED_STRUCTURES: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    '1': ('FF', 'O=CCOc1ccc2ccccc2c1Br', 'O', '1Br2Nap'),
    '2': ('FF', 'O=COCC1c2ccccc2-c2ccccc21', 'O', 'Fmoc'),
    '3': ('FF', 'O=CCOc1ccc2ccccc2c1', 'O', '2Nap'),
    '4': ('LG', 'O=COCC1c2ccccc2-c2ccccc21', 'O', 'Fmoc'),
    '5': ('FW', 'CC(C)(C)OC=O', 'O', 'Boc'),
    '7': ('FL', 'O=CCOc1cccc2ccccc12', 'O', '1Nap'),
    '8': ('FV', 'O=CCOc1ccc2ccccc2c1Br', 'O', '1Br2Nap'),
    '9': ('VVV', 'O=CCOc1ccc2ccccc2c1', 'O', '2Nap'),
    '10': ('A', 'O=CCn1c2ccccc2c2ccccc21', 'O', None),
    '11': ('FI', 'COc1ccc2cc(OCC=O)ccc2c1', 'O', '6OMe2Nap'),
    '12': ('AVL', 'O=CCOc1ccc2cc(Br)ccc2c1', 'O', '6Br2Nap'),
    '13': ('LFF', 'O=CCOc1ccc2ccccc2c1Br', 'O', '1Br2Nap'),
    '14': ('FF', 'COc1ccc2cc(OCC=O)ccc2c1', 'O', '6OMe2Nap'),
    '15': ('AV', 'O=CCOc1ccc2cc(Br)ccc2c1', 'O', '6Br2Nap'),
    '16': ('IF', 'O=CCOc1ccc(Cl)c2ccccc12', 'O', '4Cl1Nap'),
    '17': ('FF', 'O=CCOc1cccc2c1CCCC2', 'O', None),
    '18': ('AFF', 'Cc1ccc(C=O)c2ccccc12', 'O', '4Me1Nap'),
    '19': ('MFA', 'O=CCOc1ccc2cc(C(=O)c3ccccc3)ccc2c1', 'O', None),
    '20': ('VG', 'O=CCOc1ccc2ccccc2c1', 'O', '2Nap'),
    '21': ('FIF', 'O=CCOc1ccc(C(F)(F)F)cc1', 'O', None),
    '22': ('A', 'COc1ccc2cc(OCC=O)ccc2c1', 'O', '6OMe2Nap'),
    '23': ('FV', 'O=CCOc1ccc2ccccc2c1', 'O', '2Nap'),
    '24': ('AG', 'O=COCC1c2ccccc2-c2ccccc21', 'O', 'Fmoc'),
    '25': ('FF', 'O=CCOc1cccc2ccccc12', 'O', '1Nap'),
    '26': ('FF', 'O=CCOc1cc2ccccc2oc1=O', 'O', None),
    '27': ('VG', 'O=CCOc1ccc2ccccc2c1Br', 'O', '1Br2Nap'),
    '28': ('LIF', 'O=CCOc1cc(Cl)c2ccccc2c1', 'O', None),
    '29': ('I', 'O=CCn1c2ccccc2c2ccccc21', 'O', None),
    '30': ('VF', 'O=CCOc1ccc2ccccc2c1Br', 'O', '1Br2Nap'),
    '31': ('IF', 'COc1ccc2ccc(OCC=O)cc2c1', 'O', None),
    '32': ('FF', 'COc1cc2ccccc2cc1OCC=O', 'O', None),
    '33': ('FA', 'O=COCC1c2ccccc2-c2ccccc21', 'O', 'Fmoc'),
}

#: Compounds in Table S1 that are not linear peptides. Excluded by name and
#: reason so the exclusion is auditable, rather than dropped silently or
#: forced into a sequence field they do not have.
EXCLUDED_COMPOUNDS: Dict[str, str] = {
    '6': 'stilbene bolaamphiphile: one Phe on each end of a central linker, '
         'not a linear peptide chain',
    '34': 'benzylidene-protected carbohydrate with two benzoic acids: '
          'contains no amino acid at all',
    '35': 'same carbohydrate core as 34 with a glycine on each end: '
          'two chains, not a linear peptide',
}

#: The 8 compounds whose assignment the SI's own synthesis section names.
#: Checked at import-adjacent time by `verify_against_si_names()`.
SI_NAME_CHECKS: Dict[str, Tuple[str, str]] = {
    '1': ('FF', '1Br2Nap'), '7': ('FL', '1Nap'), '8': ('FV', '1Br2Nap'),
    '11': ('FI', '6OMe2Nap'), '12': ('AVL', '6Br2Nap'),
    '13': ('LFF', '1Br2Nap'), '16': ('IF', '4Cl1Nap'),
    '18': ('AFF', '4Me1Nap'),
}


def verify_against_si_names() -> None:
    """Re-check the structure table against the SI's own compound names.

    Cheap, and it is the check that caught the valine/proline collision, so
    it runs in the self-check rather than living only in a commit message.
    """
    for cmpd, (seq, cap) in SI_NAME_CHECKS.items():
        got = VERIFIED_STRUCTURES.get(cmpd)
        if got is None:
            raise StructureError(f"compound {cmpd} missing from the table")
        if got[0] != seq or got[3] != cap:
            raise StructureError(
                f"compound {cmpd}: table says {got[3]}{got[0]}, "
                f"SI says {cap}{seq}"
            )


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _missing_message(path: str) -> str:
    return "\n".join([
        "The Simpson et al. 2025 modulus table was not found at:",
        f"  {path}",
        "",
        f"Source: doi {DOI} ({PMCID}), Table S1 of the supplementary",
        "information. The article is CC-BY; Wiley and PMC block automated",
        "clients, but Europe PMC mirrors the supplementary files:",
        "",
        f"  curl -L -o supp.zip '{DATA_URL}'",
        "  unzip -j supp.zip 'ADMA-37-2415031-s001.docx' -d .",
        "",
        "Then extract the first table of the .docx to CSV with the columns",
        "Cmpd, SMILES, G'+-error, G''+-error, Conc (mg/mL).",
        "Third-party data: gitignored, not committed.",
    ])


def _leading_number(text: str) -> Optional[float]:
    """First number in a cell like '3.96+-0.07', tolerating a unicode minus."""
    match = re.match(r"\s*(-?\d+(?:\.\d+)?)", (text or "").replace("\u2212", "-"))
    return float(match.group(1)) if match else None


def _error_term(text: str) -> Optional[float]:
    match = re.search(r"[\u00b1+\-]\s*(\d+(?:\.\d+)?)\s*$", (text or "").strip())
    return float(match.group(1)) if match else None


@dataclass(frozen=True)
class ModulusRecord:
    """One rheology measurement of one gelator at one concentration."""

    compound: str
    sequence: str
    ncap_smiles: str
    ccap_smiles: str
    cap_label: Optional[str]
    smiles: str
    concentration_mg_ml: float
    log10_g_prime: float
    log10_g_prime_err: Optional[float]
    log10_g_double_prime: float
    log10_g_double_prime_err: Optional[float]

    @property
    def g_prime_pa(self) -> float:
        return 10.0 ** self.log10_g_prime

    @property
    def is_gel_like(self) -> bool:
        """G' > G'': the rheological definition of a gel."""
        return self.log10_g_prime > self.log10_g_double_prime

    @property
    def identity_key(self) -> str:
        """Sequence plus cap, so two caps on one sequence stay distinct.

        `identity_holdout` splits on sequence identity, which is right for a
        library that varies the sequence. Here eight compounds share `FF`, so
        a sequence-only key would merge molecules with a 9x spread in G'.
        """
        return f"{self.cap_label or self.ncap_smiles}-{self.sequence}"


def load_moduli(path: Optional[str] = None) -> List[ModulusRecord]:
    """Load Table S1, keeping only the linear capped peptides."""
    path = path or DEFAULT_PATH
    if not os.path.exists(path):
        raise DatasetNotAvailableError(_missing_message(path))

    out: List[ModulusRecord] = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cmpd = (row.get("Cmpd") or "").strip()
            if not cmpd or cmpd in EXCLUDED_COMPOUNDS:
                continue
            assignment = VERIFIED_STRUCTURES.get(cmpd)
            if assignment is None:
                raise StructureError(
                    f"compound {cmpd} has no verified structure assignment; "
                    f"add it to VERIFIED_STRUCTURES or EXCLUDED_COMPOUNDS "
                    f"rather than guessing a sequence"
                )
            sequence, ncap, ccap, label = assignment
            gp_col = next((k for k in row if k.startswith("G\u2032")), None)
            gpp_col = next((k for k in row if k.startswith("G\u2033")), None)
            conc_col = next((k for k in row if k.startswith("Conc")), None)
            gp = _leading_number(row.get(gp_col or "", ""))
            gpp = _leading_number(row.get(gpp_col or "", ""))
            conc = _leading_number(row.get(conc_col or "", ""))
            if gp is None or gpp is None or conc is None:
                continue
            out.append(ModulusRecord(
                compound=cmpd,
                sequence=sequence,
                ncap_smiles=ncap,
                ccap_smiles=ccap,
                cap_label=label,
                smiles=(row.get("SMILES") or "").strip(),
                concentration_mg_ml=conc,
                log10_g_prime=gp,
                log10_g_prime_err=_error_term(row.get(gp_col or "", "")),
                log10_g_double_prime=gpp,
                log10_g_double_prime_err=_error_term(row.get(gpp_col or "", "")),
            ))
    return out


# --------------------------------------------------------------------------
# The irreducible floor on a sequence-only model
# --------------------------------------------------------------------------

@dataclass
class SpreadReport:
    """How much G' varies between compounds that share a sequence.

    This is the error floor for any model keyed on sequence alone: it cannot
    tell these compounds apart, so it must predict one value where the
    measurements differ.
    """

    n_records: int
    n_compounds: int
    n_sequences: int
    shared_sequences: Dict[str, List[str]]
    groups: List[Tuple[str, float, float, List[Tuple[str, float]]]]
    corpus_range: float

    @property
    def median_spread(self) -> Optional[float]:
        spreads = sorted(g[2] for g in self.groups)
        if not spreads:
            return None
        mid = len(spreads) // 2
        if len(spreads) % 2:
            return spreads[mid]
        return 0.5 * (spreads[mid - 1] + spreads[mid])

    @property
    def max_spread(self) -> Optional[float]:
        return max((g[2] for g in self.groups), default=None)

    @property
    def floor_fraction(self) -> Optional[float]:
        """Median within-sequence spread as a fraction of the whole range."""
        med = self.median_spread
        if med is None or not self.corpus_range:
            return None
        return med / self.corpus_range

    def format(self) -> str:  # noqa: A003 - matches the other modules
        lines: List[str] = []
        add = lines.append
        add("=" * 72)
        add("WITHIN-SEQUENCE SPREAD (the floor for a sequence-only model)")
        add("=" * 72)
        add(f"measurements                : {self.n_records}")
        add(f"compounds (linear peptides) : {self.n_compounds}")
        add(f"distinct sequences          : {self.n_sequences}")
        add("")
        add("sequences carried by more than one compound (cap differs):")
        for seq, cmpds in sorted(
            self.shared_sequences.items(), key=lambda kv: (-len(kv[1]), kv[0])
        ):
            add(f"  {seq:5s} x{len(cmpds):<2d} compounds {sorted(cmpds, key=int)}")
        add("")
        add("G' spread within a sequence at one concentration:")
        for seq, conc, spread, members in sorted(
            self.groups, key=lambda g: -g[2]
        )[:6]:
            shown = ", ".join(
                f"{c}:{v:.2f}" for c, v in sorted(members, key=lambda t: int(t[0]))
            )
            add(
                f"  {seq:5s} @ {conc:>4g} mg/mL  spread {spread:.2f} log10 "
                f"= {10 ** spread:.0f}x   [{shown}]"
            )
        med = self.median_spread
        if med is not None:
            add("")
            add(
                f"median within-sequence spread : {med:.2f} log10 "
                f"({10 ** med:.0f}x in Pa)"
            )
            add(f"full corpus G' range          : {self.corpus_range:.2f} log10")
            add(
                f"=> sequence-only error floor  : {self.floor_fraction:.0%} "
                f"of the corpus range"
            )
        add("=" * 72)
        return "\n".join(lines)


def within_sequence_spread_report(records: Sequence[ModulusRecord]) -> SpreadReport:
    """Measure, rather than assume, what a sequence-only model cannot explain."""
    if not records:
        raise StructureError("no records supplied")
    by_sequence: Dict[str, set] = {}
    for rec in records:
        by_sequence.setdefault(rec.sequence, set()).add(rec.compound)
    shared = {s: sorted(c) for s, c in by_sequence.items() if len(c) > 1}

    groups: List[Tuple[str, float, float, List[Tuple[str, float]]]] = []
    buckets: Dict[Tuple[str, float], List[Tuple[str, float]]] = {}
    for rec in records:
        buckets.setdefault(
            (rec.sequence, rec.concentration_mg_ml), []
        ).append((rec.compound, rec.log10_g_prime))
    for (seq, conc), members in buckets.items():
        if len(members) > 1:
            values = [v for _, v in members]
            groups.append((seq, conc, max(values) - min(values), members))

    all_gp = [r.log10_g_prime for r in records]
    return SpreadReport(
        n_records=len(records),
        n_compounds=len({r.compound for r in records}),
        n_sequences=len(by_sequence),
        shared_sequences=shared,
        groups=groups,
        corpus_range=max(all_gp) - min(all_gp),
    )


# --------------------------------------------------------------------------
# Cap chemistry (see offline/derive_cap_descriptors.py for provenance)
# --------------------------------------------------------------------------

#: Chemical descriptors for each distinct N-terminal cap, computed once
#: offline with RDKit and checked in, like `VERIFIED_STRUCTURES`, so this
#: module needs no cheminformatics dependency at import time.
#:
#: Finding 15 motivates them: an identity one-hot cannot work at 17 caps over
#: 32 compounds, because a held-out compound's cap is usually absent from
#: training. Continuous descriptors are shared across caps, so an unseen cap
#: still lands somewhere sensible.
#:
#: The known limitation is in `cap_descriptor_collapse()`: these are
#: whole-molecule descriptors and cannot see regiochemistry, so the 17 caps
#: collapse to 12 distinct vectors. Every collapse is a set of positional
#: isomers (1-Nap vs 2-Nap, the Br and Cl isomers, three OMe isomers), and
#: varying exactly that is part of how this library was designed.
CAP_DESCRIPTORS = {
    'CC(C)(C)OC=O': {'cap_aromatic_rings': 0.0, 'cap_clogp': 0.958, 'cap_halogens': 0.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 7.0, 'cap_largest_fused_aromatic': 0.0, 'cap_tpsa': 26.3},
    'COc1cc2ccccc2cc1OCC=O': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.426, 'cap_halogens': 0.0, 'cap_hba': 3.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 16.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 35.53},
    'COc1ccc2cc(OCC=O)ccc2c1': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.426, 'cap_halogens': 0.0, 'cap_hba': 3.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 16.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 35.53},
    'COc1ccc2ccc(OCC=O)cc2c1': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.426, 'cap_halogens': 0.0, 'cap_hba': 3.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 16.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 35.53},
    'Cc1ccc(C=O)c2ccccc12': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.961, 'cap_halogens': 0.0, 'cap_hba': 1.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 13.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 17.07},
    'O=CCOc1cc(Cl)c2ccccc2c1': {'cap_aromatic_rings': 2.0, 'cap_clogp': 3.071, 'cap_halogens': 1.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 15.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCOc1cc2ccccc2oc1=O': {'cap_aromatic_rings': 2.0, 'cap_clogp': 1.371, 'cap_halogens': 0.0, 'cap_hba': 4.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 15.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 56.51},
    'O=CCOc1ccc(C(F)(F)F)cc1': {'cap_aromatic_rings': 1.0, 'cap_clogp': 2.283, 'cap_halogens': 3.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 14.0, 'cap_largest_fused_aromatic': 6.0, 'cap_tpsa': 26.3},
    'O=CCOc1ccc(Cl)c2ccccc12': {'cap_aromatic_rings': 2.0, 'cap_clogp': 3.071, 'cap_halogens': 1.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 15.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCOc1ccc2cc(Br)ccc2c1': {'cap_aromatic_rings': 2.0, 'cap_clogp': 3.18, 'cap_halogens': 1.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 15.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCOc1ccc2cc(C(=O)c3ccccc3)ccc2c1': {'cap_aromatic_rings': 3.0, 'cap_clogp': 3.649, 'cap_halogens': 0.0, 'cap_hba': 3.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 22.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 43.37},
    'O=CCOc1ccc2ccccc2c1': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.418, 'cap_halogens': 0.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 14.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCOc1ccc2ccccc2c1Br': {'cap_aromatic_rings': 2.0, 'cap_clogp': 3.18, 'cap_halogens': 1.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 15.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCOc1cccc2c1CCCC2': {'cap_aromatic_rings': 1.0, 'cap_clogp': 2.143, 'cap_halogens': 0.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 14.0, 'cap_largest_fused_aromatic': 6.0, 'cap_tpsa': 26.3},
    'O=CCOc1cccc2ccccc12': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.418, 'cap_halogens': 0.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 14.0, 'cap_largest_fused_aromatic': 10.0, 'cap_tpsa': 26.3},
    'O=CCn1c2ccccc2c2ccccc21': {'cap_aromatic_rings': 3.0, 'cap_clogp': 2.993, 'cap_halogens': 0.0, 'cap_hba': 1.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 16.0, 'cap_largest_fused_aromatic': 13.0, 'cap_tpsa': 22.0},
    'O=COCC1c2ccccc2-c2ccccc21': {'cap_aromatic_rings': 2.0, 'cap_clogp': 2.972, 'cap_halogens': 0.0, 'cap_hba': 2.0, 'cap_hbd': 0.0, 'cap_heavy_atoms': 17.0, 'cap_largest_fused_aromatic': 6.0, 'cap_tpsa': 26.3},
}


def cap_descriptor_collapse() -> Dict[Tuple[float, ...], List[str]]:
    """Caps that share a descriptor vector, keyed by that vector.

    Reported rather than hidden: it bounds what these descriptors can do
    before any model is fitted. If two caps are indistinguishable here and
    their gels differ, that difference is unreachable by this feature set,
    and `cap_isomer_spread()` measures how much is at stake.
    """
    groups: Dict[Tuple[float, ...], List[str]] = {}
    for cap, descriptors in CAP_DESCRIPTORS.items():
        key = tuple(v for _, v in sorted(descriptors.items()))
        groups.setdefault(key, []).append(cap)
    return groups


def cap_isomer_spread(
    records: Sequence["ModulusRecord"],
) -> List[Tuple[str, float, float, List[Tuple[str, float]]]]:
    """G' spread between compounds that share BOTH a sequence and a cap vector.

    These are the comparisons the cap descriptors cannot make. A small spread
    means the collapse costs little; a large one means the feature set has a
    second error floor on top of the sequence-only floor in
    `within_sequence_spread_report`.
    """
    collapsed = {
        cap: index
        for index, caps in enumerate(cap_descriptor_collapse().values())
        if len(caps) > 1
        for cap in caps
    }
    buckets: Dict[Tuple[str, float, int], List[Tuple[str, float]]] = {}
    for rec in records:
        if rec.ncap_smiles not in collapsed:
            continue
        key = (rec.sequence, rec.concentration_mg_ml, collapsed[rec.ncap_smiles])
        buckets.setdefault(key, []).append((rec.compound, rec.log10_g_prime))
    out = []
    for (sequence, conc, _), members in buckets.items():
        if len(members) > 1:
            values = [v for _, v in members]
            out.append((sequence, conc, max(values) - min(values), members))
    return sorted(out, key=lambda t: -t[2])


#: Stacking-interface descriptors per cap, computed once offline with RDKit
#: (`offline/derive_stacking_descriptors.py`) and checked in.
#:
#: Finding 16 ruled out cheap whole-molecule chemistry, and Finding 17 showed
#: the corpus is large enough that this was a real failure. The diagnostic
#: detail was that all 17 caps collapsed to 12 whole-molecule vectors, and
#: every collapse was a set of positional isomers -- so these descriptors are
#: defined relative to the ATTACHMENT POINT, which is what a stacking
#: interface has and a whole-molecule count does not. All 17 caps are
#: distinct here (`stacking_descriptor_collapse()` verifies it).
#:
#: Two bugs were fixed before any model saw these, both in exactly the
#: regiochemistry they exist to capture: the aromatic surface must merge rings
#: joined by a biaryl bond, not only fused rings (fluorene's two benzenes
#: share no atoms, so Fmoc read as a benzene-sized face), and alpha vs beta
#: attachment must be explicit (1-Nap and 2-Nap carry no substituent, so every
#: substituent descriptor is zero for both and they were identical).
STACKING_DESCRIPTORS = {
    'CC(C)(C)OC=O': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.0, 'stack_attach_subst_bonds': 0.0, 'stack_linker_bonds': 0.0, 'stack_linker_rotatable': 0.0, 'stack_long_axis_A': 0.0, 'stack_peri': 0.0, 'stack_planarity_rms': 0.0, 'stack_subst_angle_deg': 0.0, 'stack_subst_radial_A': 0.0, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 0.0},
    'COc1cc2ccccc2cc1OCC=O': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.162, 'stack_attach_subst_bonds': 1.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.074, 'stack_peri': 0.0, 'stack_planarity_rms': 0.002, 'stack_subst_angle_deg': 35.6, 'stack_subst_radial_A': 3.9, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'COc1ccc2cc(OCC=O)ccc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1201, 'stack_attach_subst_bonds': 5.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.084, 'stack_peri': 0.0, 'stack_planarity_rms': 0.0, 'stack_subst_angle_deg': 173.1, 'stack_subst_radial_A': 3.857, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'COc1ccc2ccc(OCC=O)cc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1201, 'stack_attach_subst_bonds': 4.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.075, 'stack_peri': 0.0, 'stack_planarity_rms': 0.0, 'stack_subst_angle_deg': 141.1, 'stack_subst_radial_A': 3.854, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'Cc1ccc(C=O)c2ccccc12': {'stack_anchor_alpha': 1.0, 'stack_anchor_charge': 0.0221, 'stack_attach_subst_bonds': 3.0, 'stack_linker_bonds': 1.0, 'stack_linker_rotatable': 1.0, 'stack_long_axis_A': 5.106, 'stack_peri': 0.0, 'stack_planarity_rms': 0.0, 'stack_subst_angle_deg': 114.2, 'stack_subst_radial_A': 3.187, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1cc(Cl)c2ccccc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1216, 'stack_attach_subst_bonds': 2.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.095, 'stack_peri': 0.0, 'stack_planarity_rms': 0.003, 'stack_subst_angle_deg': 82.5, 'stack_subst_radial_A': 3.41, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1cc2ccccc2oc1=O': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.2058, 'stack_attach_subst_bonds': 1.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.061, 'stack_peri': 0.0, 'stack_planarity_rms': 0.002, 'stack_subst_angle_deg': 39.1, 'stack_subst_radial_A': 3.74, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1ccc(C(F)(F)F)cc1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1195, 'stack_attach_subst_bonds': 3.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 2.821, 'stack_peri': 0.0, 'stack_planarity_rms': 0.003, 'stack_subst_angle_deg': 179.9, 'stack_subst_radial_A': 2.922, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 6.0},
    'O=CCOc1ccc(Cl)c2ccccc12': {'stack_anchor_alpha': 1.0, 'stack_anchor_charge': 0.1274, 'stack_attach_subst_bonds': 3.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.101, 'stack_peri': 0.0, 'stack_planarity_rms': 0.013, 'stack_subst_angle_deg': 114.6, 'stack_subst_radial_A': 3.408, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1ccc2cc(Br)ccc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1201, 'stack_attach_subst_bonds': 5.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.065, 'stack_peri': 0.0, 'stack_planarity_rms': 0.006, 'stack_subst_angle_deg': 174.0, 'stack_subst_radial_A': 4.382, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1ccc2cc(C(=O)c3ccccc3)ccc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1201, 'stack_attach_subst_bonds': 5.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.077, 'stack_peri': 0.0, 'stack_planarity_rms': 0.005, 'stack_subst_angle_deg': 174.2, 'stack_subst_radial_A': 3.985, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1ccc2ccccc2c1': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1201, 'stack_attach_subst_bonds': 0.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.064, 'stack_peri': 0.0, 'stack_planarity_rms': 0.006, 'stack_subst_angle_deg': 0.0, 'stack_subst_radial_A': 0.0, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1ccc2ccccc2c1Br': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1343, 'stack_attach_subst_bonds': 1.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.085, 'stack_peri': 0.0, 'stack_planarity_rms': 0.007, 'stack_subst_angle_deg': 52.3, 'stack_subst_radial_A': 3.587, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 10.0},
    'O=CCOc1cccc2c1CCCC2': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': 0.1229, 'stack_attach_subst_bonds': 1.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 2.815, 'stack_peri': 0.0, 'stack_planarity_rms': 0.009, 'stack_subst_angle_deg': 59.8, 'stack_subst_radial_A': 2.923, 'stack_subst_same_ring': 1.0, 'stack_surface_atoms': 6.0},
    'O=CCOc1cccc2ccccc12': {'stack_anchor_alpha': 1.0, 'stack_anchor_charge': 0.1273, 'stack_attach_subst_bonds': 0.0, 'stack_linker_bonds': 3.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 5.077, 'stack_peri': 0.0, 'stack_planarity_rms': 0.001, 'stack_subst_angle_deg': 0.0, 'stack_subst_radial_A': 0.0, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 10.0},
    'O=CCn1c2ccccc2c2ccccc21': {'stack_anchor_alpha': 1.0, 'stack_anchor_charge': -0.3332, 'stack_attach_subst_bonds': 0.0, 'stack_linker_bonds': 2.0, 'stack_linker_rotatable': 2.0, 'stack_long_axis_A': 6.887, 'stack_peri': 0.0, 'stack_planarity_rms': 0.009, 'stack_subst_angle_deg': 0.0, 'stack_subst_radial_A': 0.0, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 13.0},
    'O=COCC1c2ccccc2-c2ccccc21': {'stack_anchor_alpha': 0.0, 'stack_anchor_charge': -0.0292, 'stack_attach_subst_bonds': 0.0, 'stack_linker_bonds': 4.0, 'stack_linker_rotatable': 3.0, 'stack_long_axis_A': 6.887, 'stack_peri': 0.0, 'stack_planarity_rms': 0.009, 'stack_subst_angle_deg': 0.0, 'stack_subst_radial_A': 0.0, 'stack_subst_same_ring': 0.0, 'stack_surface_atoms': 12.0},
}


def stacking_descriptor_collapse() -> Dict[Tuple[float, ...], List[str]]:
    """Caps sharing a stacking-descriptor vector; the Finding 16 check again."""
    groups: Dict[Tuple[float, ...], List[str]] = {}
    for cap, descriptors in STACKING_DESCRIPTORS.items():
        key = tuple(v for _, v in sorted(descriptors.items()))
        groups.setdefault(key, []).append(cap)
    return groups


def constant_stacking_descriptors() -> List[str]:
    """Descriptors with no variation across the caps in this corpus.

    Worth reporting rather than silently carrying: a constant column cannot
    contribute, and naming it says which part of the hypothesis this library
    cannot test at all. `stack_peri` is the case here -- no cap in the corpus
    has a peri substituent, so the crowding idea is untested, not refuted.
    """
    keys = sorted(next(iter(STACKING_DESCRIPTORS.values())))
    constant = []
    for key in keys:
        values = {d[key] for d in STACKING_DESCRIPTORS.values()}
        if len(values) <= 1:
            constant.append(key)
    return constant


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def build_features(
    records: Sequence[ModulusRecord],
    use_concentration: bool = True,
    use_cap: bool = True,
    use_cap_descriptors: bool = False,
    use_stacking: bool = False,
    use_sequence: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Descriptors for each measurement.

    Three blocks, switchable so their contributions can be separated:

    * sequence descriptors, from `ap_dataset.describe` -- the same 29
      `bio_tools` numbers used for AP and for Xu, so results are comparable
      across corpora rather than resting on a new feature set;
    * log10 concentration, which is a legitimate covariate here (the grid is
      fixed, not escalated to the point of gelation as in Xu);
    * the N-cap, either as an identity one-hot (`use_cap`) or as chemical
      descriptors (`use_cap_descriptors`) -- Finding 15 is that the first
      cannot work at this cardinality and the second is the replacement.

    `use_sequence` exists so the sequence block can be switched off without
    hand-building a feature matrix at the call site, which is how the
    concentration-only baseline is constructed.
    """
    caps = sorted({r.ncap_smiles for r in records})
    rows: List[List[float]] = []
    names: List[str] = []
    for index, rec in enumerate(records):
        values: List[float] = []
        if use_sequence:
            descriptors = describe(rec.sequence)
            keys = sorted(descriptors)
            values.extend(float(descriptors[k]) for k in keys)
            if index == 0:
                names = list(keys)
        if use_concentration:
            values.append(float(np.log10(rec.concentration_mg_ml)))
            if index == 0:
                names.append("log10_concentration_mg_ml")
        if use_cap:
            values.extend(
                1.0 if rec.ncap_smiles == cap else 0.0 for cap in caps
            )
            if index == 0:
                names.extend(f"cap[{c}]" for c in caps)
        if use_cap_descriptors:
            cap_row = CAP_DESCRIPTORS.get(rec.ncap_smiles)
            if cap_row is None:
                raise StructureError(
                    f"no cap descriptors for {rec.ncap_smiles!r} (compound "
                    f"{rec.compound}); re-run offline/derive_cap_descriptors.py"
                )
            cap_keys = sorted(cap_row)
            values.extend(float(cap_row[k]) for k in cap_keys)
            if index == 0:
                names.extend(cap_keys)
        if use_stacking:
            stack_row = STACKING_DESCRIPTORS.get(rec.ncap_smiles)
            if stack_row is None:
                raise StructureError(
                    f"no stacking descriptors for {rec.ncap_smiles!r} (compound "
                    f"{rec.compound}); re-run "
                    f"offline/derive_stacking_descriptors.py"
                )
            drop = set(constant_stacking_descriptors())
            stack_keys = [k for k in sorted(stack_row) if k not in drop]
            values.extend(float(stack_row[k]) for k in stack_keys)
            if index == 0:
                names.extend(stack_keys)
        rows.append(values)
    return np.asarray(rows, dtype=float), names


def identity_cluster_groups(
    records: Sequence[ModulusRecord], threshold: float = 0.6
) -> Tuple[List[int], int]:
    """Fold groups that keep near-duplicate *sequences* together.

    Grouping by compound alone still lets `FF` and `LFF` sit on opposite
    sides of a fold boundary. Clustering the sequences first is the stricter
    test, and on a 21-sequence library it is expected to collapse hard --
    which is the point: the cluster count, not the row count, is the
    effective sample size.
    """
    sequences = sorted({r.sequence for r in records})
    result = cluster_by_identity(sequences, threshold=threshold)
    groups = [result.cluster_of[r.sequence] for r in records]
    return groups, result.n_clusters


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

#: Ridge penalties searched by the nested selector.
ALPHA_GRID: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)


def out_of_fold_ridge_nested(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[Sequence[int]],
    groups: Sequence[int],
    alphas: Sequence[float] = ALPHA_GRID,
    seed: int = 0,
) -> Tuple[np.ndarray, List[float]]:
    """Out-of-fold prediction with the ridge penalty chosen inside training.

    Why this exists rather than a fixed alpha. A sweep over alpha scored on
    the held-out rows, with the best value reported, is not an honest result:
    it selects a hyperparameter on the test set. On this corpus it is not a
    small effect either -- the cap-descriptor model moves from rho 0.434 at
    alpha=1 to 0.569 at alpha=100, so whichever alpha is quoted decides the
    conclusion.

    Here each outer fold picks its own alpha by an inner grouped split of its
    *training* compounds only, so no held-out row influences the choice. The
    chosen alphas are returned alongside the predictions, because if they
    disagree wildly across folds the model is not stable enough to believe
    whatever its score says.
    """
    predictions = np.zeros(len(y), dtype=float)
    chosen: List[float] = []
    for fold in folds:
        test = sorted(set(fold))
        train = [i for i in range(len(y)) if i not in set(test)]
        if not train or not test:
            continue
        inner_groups = [groups[i] for i in train]
        n_inner = min(4, len(set(inner_groups)))
        best_alpha, best_error = alphas[0], float("inf")
        if n_inner >= 2:
            inner_folds = grouped_kfold(inner_groups, n_folds=n_inner, seed=seed)
            for alpha in alphas:
                errors = []
                for inner in inner_folds:
                    inner_test = [train[i] for i in inner]
                    inner_train = [i for i in train if i not in set(inner_test)]
                    if not inner_train or not inner_test:
                        continue
                    model = RidgeRegressor(alpha=alpha).fit(
                        X[inner_train], y[inner_train]
                    )
                    errors.append(
                        float(np.mean(np.abs(
                            model.predict(X[inner_test]) - y[inner_test]
                        )))
                    )
                if errors and float(np.mean(errors)) < best_error:
                    best_error, best_alpha = float(np.mean(errors)), alpha
        chosen.append(best_alpha)
        model = RidgeRegressor(alpha=best_alpha).fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
    return predictions, chosen


def out_of_fold_ridge(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[Sequence[int]],
    alpha: float = 1.0,
) -> np.ndarray:
    """Predict every row from a model that never saw its group."""
    predictions = np.zeros(len(y), dtype=float)
    for fold in folds:
        test = sorted(set(fold))
        train = [i for i in range(len(y)) if i not in set(test)]
        if not train or not test:
            continue
        model = RidgeRegressor(alpha=alpha).fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
    return predictions


def run_evaluation(
    records: Sequence[ModulusRecord],
    target: str = "log10_g_prime",
    n_folds: int = 5,
    seed: int = 0,
    alpha: float = 1.0,
):
    """Out-of-fold comparison against the baselines, grouped three ways.

    The grouping is the experiment. Row-level folds are included *because*
    they are wrong: on `peptideminer_phases` they inflated AUC by up to
    0.357, and showing the same inflation here on a different corpus and a
    different task is worth more than asserting it.
    """
    y = np.asarray([getattr(r, target) for r in records], dtype=float)
    X, names = build_features(records)

    groupings: Dict[str, List[int]] = {}
    groupings["row-level (WRONG, shown for contrast)"] = list(range(len(records)))
    compounds = sorted({r.compound for r in records}, key=int)
    compound_index = {c: i for i, c in enumerate(compounds)}
    groupings["by compound"] = [compound_index[r.compound] for r in records]
    cluster_groups, n_clusters = identity_cluster_groups(records)
    groupings[f"by identity cluster ({n_clusters} clusters)"] = cluster_groups

    concentration = [r.concentration_mg_ml for r in records]
    # The baselines take plain sequences, not arrays.
    y_list = [float(v) for v in y]
    X_conc = np.asarray(
        [[float(np.log10(r.concentration_mg_ml))] for r in records], dtype=float
    )

    reports = {}
    for label, groups in groupings.items():
        folds = grouped_kfold(groups, n_folds=min(n_folds, len(set(groups))), seed=seed)
        predictions = out_of_fold_ridge(X, y, folds, alpha=alpha)
        # Score the baselines out-of-fold on the SAME folds. Fitting a
        # baseline on every row and scoring it in-sample, while the model is
        # scored out-of-fold, is not a comparison: it flatters whichever side
        # was fit on the test rows. Here that side was the baseline, so the
        # unfairness ran against the model -- which is the direction that
        # hides a real failure rather than inventing one, and is still wrong.
        trivial_oof = np.zeros(len(y_list))
        for fold in folds:
            test = sorted(set(fold))
            train = [i for i in range(len(y_list)) if i not in set(test)]
            if train and test:
                trivial_oof[test] = float(np.mean(y[train]))
        baselines = {
            "trivial": [float(v) for v in trivial_oof],
            "concentration_only": [
                float(v) for v in out_of_fold_ridge(X_conc, y, folds, alpha=alpha)
            ],
        }
        reports[label] = evaluate(
            target=target,
            y_true=y_list,
            predictions={"descriptor_ridge": [float(v) for v in predictions]},
            baselines=baselines,
            primary_model="descriptor_ridge",
            required_baselines=("trivial",),
        )
    return reports, names


def sequence_only_vs_with_cap(
    records: Sequence[ModulusRecord],
    n_folds: int = 5,
    seed: int = 0,
) -> Dict[str, Tuple[Optional[float], float, List[float]]]:
    """Does knowing the cap help, and by how much?

    Reported because `within_sequence_spread_report` predicts that it must:
    eight `FF` compounds cannot be told apart without it.
    """
    y = np.asarray([r.log10_g_prime for r in records], dtype=float)
    y_list = [float(v) for v in y]
    groups, _ = identity_cluster_groups(records)
    compounds = sorted({r.compound for r in records}, key=int)
    compound_index = {c: i for i, c in enumerate(compounds)}
    by_compound = [compound_index[r.compound] for r in records]
    folds = grouped_kfold(by_compound, n_folds=n_folds, seed=seed)

    out: Dict[str, Tuple[Optional[float], float, List[float]]] = {}
    for label, kwargs in (
        ("concentration only",
         dict(use_sequence=False, use_concentration=True, use_cap=False)),
        ("sequence + conc",
         dict(use_sequence=True, use_concentration=True, use_cap=False)),
        ("sequence + conc + cap one-hot",
         dict(use_sequence=True, use_concentration=True, use_cap=True)),
        ("sequence + conc + cap descriptors",
         dict(use_sequence=True, use_concentration=True, use_cap=False,
              use_cap_descriptors=True)),
        ("conc + cap descriptors (no sequence)",
         dict(use_sequence=False, use_concentration=True, use_cap=False,
              use_cap_descriptors=True)),
        ("cap descriptors only (no conc)",
         dict(use_sequence=False, use_concentration=False, use_cap=False,
              use_cap_descriptors=True)),
        ("conc + stacking",
         dict(use_sequence=False, use_concentration=True, use_cap=False,
              use_stacking=True)),
        ("sequence + conc + stacking",
         dict(use_sequence=True, use_concentration=True, use_cap=False,
              use_stacking=True)),
        ("conc + stacking + cap descriptors",
         dict(use_sequence=False, use_concentration=True, use_cap=False,
              use_cap_descriptors=True, use_stacking=True)),
        ("stacking only (no conc)",
         dict(use_sequence=False, use_concentration=False, use_cap=False,
              use_stacking=True)),
    ):
        X, _ = build_features(records, **kwargs)
        raw, chosen = out_of_fold_ridge_nested(X, y, folds, by_compound)
        predictions = [float(v) for v in raw]
        out[label] = (
            spearman(y_list, predictions), mae(y_list, predictions), chosen
        )
    return out


@dataclass
class RepresentationReport:
    """Feature-set comparison over several fold seeds, against one baseline.

    Single-seed numbers on this corpus are not trustworthy and that is not a
    hypothetical: with 32 compounds in 5 folds, seed 0 put the cap one-hot
    and the cap descriptors at rho 0.499 and 0.496 -- indistinguishable --
    while over twelve seeds they separate cleanly to 0.415 and 0.501. A
    conclusion drawn from either single run would have been wrong in a
    different direction.

    So the comparison is paired: every feature set sees the same folds for a
    given seed, and the report counts how often each one actually beats the
    baseline rather than comparing two averages.
    """

    seeds: List[int]
    baseline: str
    rho_mean: Dict[str, float]
    rho_sd: Dict[str, float]
    mae_mean: Dict[str, float]
    mae_sd: Dict[str, float]
    mae_wins: Dict[str, int]
    rho_delta: Dict[str, float]
    mae_delta: Dict[str, float]

    def format(self) -> str:  # noqa: A003
        lines: List[str] = []
        add = lines.append
        add("=" * 78)
        add(f"CAP REPRESENTATION, over {len(self.seeds)} fold seeds "
            f"(folds by compound, nested alpha)")
        add("=" * 78)
        add(f"{'feature set':38s} {'rho':>14}  {'MAE':>14}  vs base")
        add("-" * 78)
        for name in self.rho_mean:
            marker = "  [baseline]" if name == self.baseline else ""
            wins = (
                "" if name == self.baseline
                else f"  MAE {self.mae_wins[name]}/{len(self.seeds)}"
            )
            add(
                f"{name:38s} "
                f"{self.rho_mean[name]:+.3f}+-{self.rho_sd[name]:.3f}  "
                f"{self.mae_mean[name]:.3f}+-{self.mae_sd[name]:.3f}"
                f"{wins}{marker}"
            )
        add("")
        beat = [n for n, w in self.mae_wins.items() if w > len(self.seeds) // 2]
        if beat:
            add(f"Beats the baseline on MAE in most seeds: {', '.join(beat)}")
        else:
            add(
                f"NO feature set beats '{self.baseline}' on MAE in even half "
                f"the seeds."
            )
        add("=" * 78)
        return "\n".join(lines)


def cap_representation_report(
    records: Sequence[ModulusRecord],
    seeds: Sequence[int] = tuple(range(12)),
    baseline: str = "concentration only",
) -> RepresentationReport:
    """Run `sequence_only_vs_with_cap` over several seeds and pair the results."""
    rho: Dict[str, List[float]] = {}
    err: Dict[str, List[float]] = {}
    for seed in seeds:
        for name, (r, m, _) in sequence_only_vs_with_cap(records, seed=seed).items():
            rho.setdefault(name, []).append(float("nan") if r is None else r)
            err.setdefault(name, []).append(m)

    def mean(xs: Sequence[float]) -> float:
        return sum(xs) / len(xs)

    def sd(xs: Sequence[float]) -> float:
        if len(xs) < 2:
            return 0.0
        mu = mean(xs)
        return (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5

    base_rho, base_err = rho[baseline], err[baseline]
    return RepresentationReport(
        seeds=list(seeds),
        baseline=baseline,
        rho_mean={k: mean(v) for k, v in rho.items()},
        rho_sd={k: sd(v) for k, v in rho.items()},
        mae_mean={k: mean(v) for k, v in err.items()},
        mae_sd={k: sd(v) for k, v in err.items()},
        mae_wins={
            k: sum(1 for a, b in zip(v, base_err) if a < b) for k, v in err.items()
        },
        rho_delta={k: mean([a - b for a, b in zip(v, base_rho)])
                   for k, v in rho.items()},
        mae_delta={k: mean([a - b for a, b in zip(v, base_err)])
                   for k, v in err.items()},
    )


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------

def _check_structure_table() -> None:
    print("-- structure table")
    verify_against_si_names()
    print(f"   {len(SI_NAME_CHECKS)} assignments agree with the SI's own names")
    overlap = set(VERIFIED_STRUCTURES) & set(EXCLUDED_COMPOUNDS)
    assert not overlap, overlap
    total = len(VERIFIED_STRUCTURES) + len(EXCLUDED_COMPOUNDS)
    assert total == 35, total
    print(f"   {len(VERIFIED_STRUCTURES)} peptides + "
          f"{len(EXCLUDED_COMPOUNDS)} non-peptides = {total} compounds")
    for cmpd, (seq, ncap, ccap, _) in VERIFIED_STRUCTURES.items():
        assert seq and all(c in "ACDEFGHIKLMNPQRSTVWY" for c in seq), (cmpd, seq)
        assert ncap, cmpd
    # The collision that the SI cross-check caught must stay caught.
    assert VERIFIED_STRUCTURES['8'][0] == 'FV', "valine/proline collision is back"
    assert VERIFIED_STRUCTURES['9'][0] == 'VVV', "valine/proline collision is back"
    assert not any(
        'P' in seq for seq, *_ in VERIFIED_STRUCTURES.values()
    ), "a proline assignment reappeared; re-check against the SI names"
    print("   no proline assignments (the V/P collision stays fixed)")


def _check_parsing() -> None:
    print("-- cell parsing")
    assert _leading_number("3.96\u00b10.07") == 3.96
    assert _leading_number("\u22121.5\u00b10.2") == -1.5
    assert _error_term("3.96\u00b10.07") == 0.07
    assert _leading_number("") is None and _error_term("") is None
    print("   value and error terms parsed, unicode minus handled")


def _run_real_corpus() -> None:
    print()
    print("=" * 72)
    print("REAL CORPUS: Simpson et al. 2025, Table S1")
    print("=" * 72)
    try:
        records = load_moduli()
    except DatasetNotAvailableError as exc:
        print(exc)
        print("\n(Skipping the real-data section; the checks above passed.)")
        return

    print(f"loaded {len(records)} measurements over "
          f"{len({r.compound for r in records})} linear peptides")
    print(f"excluded {len(EXCLUDED_COMPOUNDS)} non-peptide compounds:")
    for cmpd, why in sorted(EXCLUDED_COMPOUNDS.items(), key=lambda kv: int(kv[0])):
        print(f"   compound {cmpd}: {why}")
    gel_like = sum(r.is_gel_like for r in records)
    print(f"G' > G'' in {gel_like}/{len(records)} measurements")

    spread = within_sequence_spread_report(records)
    print()
    print(spread.format())

    print()
    reports, names = run_evaluation(records)
    print(f"features: {len(names)}")
    for label, report in reports.items():
        print()
        print(f"### folds {label}")
        print(report.summary("descriptor_ridge"))

    print()
    groups = cap_descriptor_collapse()
    n_caps = len({r.ncap_smiles for r in records})
    n_cmpd = len({r.compound for r in records})
    print("=" * 78)
    print("CAP DESCRIPTOR RESOLUTION")
    print("=" * 78)
    print(f"  {n_caps} distinct N-caps across {n_cmpd} compounds, but only "
          f"{len(groups)} distinct descriptor vectors.")
    print("  Every collapse is a set of positional isomers: whole-molecule")
    print("  descriptors cannot see regiochemistry, and this library varies it.")
    isomers = cap_isomer_spread(records)
    if isomers:
        spreads = sorted(x[2] for x in isomers)
        median = spreads[len(spreads) // 2]
        print(f"  G' spread between compounds sharing a sequence AND a cap")
        print(f"  vector: median {median:.2f} log10 ({10 ** median:.1f}x), "
              f"max {max(spreads):.2f} ({10 ** max(spreads):.1f}x).")
        print("  Small against the 0.43 sequence-only floor, so the collapse")
        print("  costs little -- the limitation is real but not the problem.")
    print()
    print(cap_representation_report(records).format())


def main() -> None:
    print("=" * 72)
    print("SIMPSON 2025 MODULI -- SELF CHECK")
    print("=" * 72)
    _check_structure_table()
    _check_parsing()
    print("\nStructure and parsing checks passed.")
    _run_real_corpus()


if __name__ == "__main__":
    main()
