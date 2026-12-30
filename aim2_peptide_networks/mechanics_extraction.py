"""Mechanical-property extraction from peptide self-assembly literature.

Why this module exists
----------------------
Aim 2's chain of sub-questions ends at a *network modulus*, and the binding
constraint on the whole aim is that no corpus we have found carries one.
Three corpora are wired in (`ap_dataset`, `xu2023_gelation`,
`peptideminer_phases`); all three stop at gelation/morphology.

The one concrete route found so far: the PeptideMiner authors
(Yang et al., arXiv:2411.05421; Zenodo record 14791268) built a GPT
fine-tuning corpus of 75 excerpts of real source papers, and their
extraction schema targets *phase and conditions only* -- it has no
mechanical fields at all. Yet the excerpt text mentions "modulus" 41
times and "rheolog" 37 times. So the mechanics data is sitting in
literature that has already been mined, and was simply not among the
extraction targets.

This module asks the quantitative question that decides whether extending
that schema is worth doing: **of the mechanical properties mentioned in
these papers, how many can actually be turned into an attachable
(sequence, modulus, conditions) record?**

That is deliberately not the same question as "how often is a modulus
mentioned". The project has been burned by exactly that substitution once
already -- see proposal section C.6 and the silk result where traces were
99.4% grounded and still had negative rank correlation with the label. A
mention count is an aggregate; the attachable-record count is the thing
that would actually feed a model. They differ here by more than an order
of magnitude, and the gap is the finding.

What makes a hit *attachable*
-----------------------------
All four of:

1. A **property type** we can name (storage/loss/elastic/complex modulus).
2. An **absolute value with a unit**, not a ratio, not a bare
   order-of-magnitude, not a qualitative claim ("high stiffness").
3. A value that is **one system's**, not a range quoted across a whole
   literature ("values are in the range 10^3-10^6 Pa" describes a field,
   not a peptide).
4. At least the concentration, without which `dataset_schema` treats the
   record as uncomparable -- a hydrogel modulus moves by orders of
   magnitude with concentration, so a modulus with no concentration is
   not a measurement of anything.

Everything that fails one of these is still *counted and classified*,
because the breakdown of why things fail is what tells you whether a
better extractor would help or whether the information is simply absent
from the page.

Two OCR traps that a naive extractor walks straight into
--------------------------------------------------------
These excerpts are OCR'd PDF text, and the OCR destroys precisely the two
notations that matter most:

* **Primes become zeros.** In this corpus `G0` occurs 42 times against 14
  for a real `G'`, and `G00` 10 times against 12 for `G''`. An extractor
  keyed on the prime characters misses most of the storage-modulus
  mentions in the corpus. We therefore treat `G0`/`G00` as *candidate*
  prime notation and flag the normalisation rather than silently
  rewriting, because `dG0` (standard free energy) is a real and different
  quantity.

* **Superscripts are flattened.** "10^3-10^6 Pa" OCRs as "103-106 Pa". Read
  literally that is a range of 103 to 106 Pa -- wrong by four orders of
  magnitude, and wrong in the direction that looks plausible. We flag
  such ranges as suspect rather than parsing them, because a silent
  four-decade error in a training label is worse than a dropped record.

Dependency-free by design, like the rest of `aim2_peptide_networks/`.
Run `python3 mechanics_extraction.py` for the self-check.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


class MechanicsExtractionError(Exception):
    """Raised for malformed input to the extractor.

    Distinct from a missing-corpus error (`CorpusNotAvailableError`) so a
    caller can tell "you gave me something I cannot parse" apart from
    "the data file is not on disk", per this repo's convention of never
    using a generic exception for a condition a caller might want to
    branch on.
    """


class CorpusNotAvailableError(FileNotFoundError):
    """The excerpt corpus is not on disk, with instructions to fetch it."""


# --------------------------------------------------------------------------
# Corpus location
# --------------------------------------------------------------------------

ZENODO_RECORD = "14791268"
_ZENODO_FILE_URL = (
    "https://zenodo.org/api/records/" + ZENODO_RECORD + "/files/{name}/content"
)
CORPUS_FILES = ("trainset.jsonl", "testset.jsonl")
DEFAULT_CORPUS_DIR = os.path.join(os.path.dirname(_HERE), "data", "peptideminer_excerpts")


def _missing_corpus_message(directory: str) -> str:
    lines = [
        "The PeptideMiner excerpt corpus was not found at:",
        f"  {directory}",
        "",
        "It is the GPT fine-tuning corpus from Yang et al. (arXiv:2411.05421),",
        "Zenodo record " + ZENODO_RECORD + ". Fetch it with:",
        "",
        f"  mkdir -p {directory}",
    ]
    for name in CORPUS_FILES:
        lines.append(
            f"  curl -L -o {os.path.join(directory, name)} \\\n"
            f"    '{_ZENODO_FILE_URL.format(name=name)}'"
        )
    lines += [
        "",
        "These are third-party data: they are gitignored, not committed.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Units and property vocabulary
# --------------------------------------------------------------------------

# Multiplier to convert a quantity into pascals.
PRESSURE_UNITS: Dict[str, float] = {
    "pa": 1.0,
    "mpa": 1e-3,          # millipascal -- rare, but present in this corpus
    "kpa": 1e3,
    "gpa": 1e9,
    "dyn/cm2": 0.1,
    "dyn cm-2": 0.1,
}

# Case matters for m/M: mPa (milli) vs MPa (mega) differ by nine orders of
# magnitude. Resolve those two before case-folding anything.
_CASE_SENSITIVE_UNITS: Dict[str, float] = {
    "mPa": 1e-3,
    "MPa": 1e6,
}

_UNIT_ALTERNATION = r"(?:[kKmMG]?Pa|dyn\s*(?:/|\s)\s*cm\s*[-\u2212]?2)"

# Singular and plural: papers write "storage modulus" and "storage moduli"
# interchangeably, and keying on the singular alone silently reclassifies
# every plural mention as an unspecified modulus.
_MODULUS = r"modul(?:us|i)"

# Property types we are willing to name. Order matters: the more specific
# patterns must be tried first ("loss modulus" before "modulus").
PROPERTY_PATTERNS: Sequence[Tuple[str, str]] = (
    ("loss_modulus", r"loss\s+" + _MODULUS + r"|viscous\s+" + _MODULUS + r"|\bG\u2033|\bG''|\bG00\b"),
    ("storage_modulus", r"storage\s+" + _MODULUS + r"|elastic\s+" + _MODULUS + r"\b|\bG\u2032|\bG'|\bG0\b"),
    ("complex_modulus", r"complex\s+" + _MODULUS + r"|\bG\*"),
    ("youngs_modulus", r"young'?s?\s+" + _MODULUS + r"|tensile\s+" + _MODULUS + r"|\bE\s*" + _MODULUS),
    ("compressive_modulus", r"compressive\s+" + _MODULUS),
    ("yield_stress", r"yield\s+stress|yield\s+point|gel[-\s]?to[-\s]?sol\s+transition"),
    ("unspecified_modulus", r"\bmodulus\b|\bmoduli\b|\bstiffness\b"),
)

# Terms that mark a sentence as mechanical even with no modulus word.
RHEOLOGY_CONTEXT = (
    r"rheolog|frequency\s+sweep|strain\s+sweep|amplitude\s+sweep|"
    r"stress\s+sweep|oscillator|viscoelastic"
)

# Classification of what a mention actually yields.
ABSOLUTE = "absolute"
RANGE = "range"
LITERATURE_RANGE = "literature_range"
RATIO_ONLY = "ratio_only"
ORDER_OF_MAGNITUDE = "order_of_magnitude"
QUALITATIVE = "qualitative"
SUSPECT_OCR_EXPONENT = "suspect_ocr_exponent"
INSTRUMENT_SETTING = "instrument_setting"
NON_POINT = "non_point_value"
#: Several values in one sentence with no parsed value-to-system mapping.
MULTI_SYSTEM = "multi_system"
#: A flattened table row or review summary table, not prose.
TABLE_ROW = "table_row"

#: Classifications that can become a training label as-is.
USABLE_VALUE_KINDS = (ABSOLUTE,)


# --------------------------------------------------------------------------
# OCR normalisation
# --------------------------------------------------------------------------

#: Ligatures and dashes the PDF text layer mangles.
_LIGATURES = {
    "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",
    "\ufb03": "ffi", "\ufb04": "ffl",
    "\u2212": "-", "\u2013": "-", "\u2014": "-",
    "\u00a0": " ",
}


def normalise_text(text: str) -> str:
    """Repair OCR damage that changes meaning, leaving the rest alone.

    Ligatures and the several dash characters are collapsed, because
    "fibre"/"\ufb01bre" and "10\u20133"/"10-3" should not be different tokens to
    a regex. Prime-vs-zero is deliberately *not* repaired here -- see
    `prime_ocr_candidates`, which reports it instead.
    """
    if not isinstance(text, str):
        raise MechanicsExtractionError(
            f"expected str, got {type(text).__name__}"
        )
    for bad, good in _LIGATURES.items():
        text = text.replace(bad, good)
    return text


def prime_ocr_candidates(text: str) -> Dict[str, int]:
    """Count prime-notation tokens and their zero-OCR'd impostors.

    Returns counts for ``G'``/``G''`` (true primes) and ``G0``/``G00``
    (the OCR rendering). We report rather than rewrite: ``dG0`` is a
    standard free energy, not a storage modulus, and a blanket rewrite
    would turn thermodynamics into rheology.

    The ratio is the point. In the PeptideMiner corpus the impostors
    outnumber the real primes roughly 3:1, so an extractor that keys on
    the prime characters alone silently drops most of the signal.
    """
    text = normalise_text(text)
    # Count G00 before G0 so the two-zero form is not double counted.
    g00 = len(re.findall(r"(?<![A-Za-z0-9])G00(?![0-9])", text))
    g0 = len(re.findall(r"(?<![A-Za-z0-9])G0(?![0-9])", text))
    return {
        "G_prime": len(re.findall(r"G\u2032|G'", text)),
        "G_double_prime": len(re.findall(r"G\u2033|G''", text)),
        "G0_ocr": g0,
        "G00_ocr": g00,
        "delta_G0_thermodynamic": len(
            re.findall(r"(?:\u0394|\bdelta\s*)G0\b", text, re.I)
        ),
    }


# --------------------------------------------------------------------------
# Sentence segmentation
# --------------------------------------------------------------------------

#: Abbreviations whose trailing period does not end a sentence. Without
#: these, "Fig. 2 shows" and "0.5 kPa" both split in the wrong place --
#: the decimal case is how "a storage modulus of about 0.5 kPa" became
#: the two fragments "5 kPa, while ..." and "... of about 0." in a first
#: pass over this corpus.
_ABBREVIATIONS = (
    "fig", "figs", "eq", "eqs", "ref", "refs", "approx", "ca", "cf",
    "e.g", "i.e", "vs", "et al", "no", "vol", "pp", "wt", "mol",
    "min", "max", "temp", "conc", "calc", "obs", "resp", "etc",
    "dr", "prof", "mr", "ms", "inc", "ltd", "co",
)
_ABBREV_RE = re.compile(
    r"(?:\b(?:" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")\.)$",
    re.I,
)


def split_sentences(text: str) -> List[str]:
    """Split into sentences without breaking decimals or abbreviations.

    A period ends a sentence only when it is not between two digits, not
    the tail of a known abbreviation, and not after a single capital
    (initials). Whitespace is collapsed first, because the PDF text layer
    wraps mid-sentence and a newline inside a number is common.
    """
    text = re.sub(r"\s+", " ", normalise_text(text)).strip()
    if not text:
        return []
    out: List[str] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?=\s|$)", text):
        end = m.end()
        before = text[:m.start() + 1]
        # Decimal point: digit immediately either side.
        nxt = text[end:end + 1]
        if m.group().startswith(".") and before[-2:-1].isdigit() and nxt.isdigit():
            continue
        if _ABBREV_RE.search(before):
            continue
        # Single initial, e.g. "J. Smith".
        if re.search(r"(?:^|\s)[A-Z]\.$", before):
            continue
        sentence = text[start:end].strip()
        if sentence:
            out.append(sentence)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


# --------------------------------------------------------------------------
# Quantity parsing
# --------------------------------------------------------------------------

_NUMBER = r"\d+(?:\.\d+)?"
_QUANTITY_RE = re.compile(
    r"(?P<approx>about|approximately|roughly|~|ca\.?|up\s+to|nearly|around)?\s*"
    r"(?P<low>" + _NUMBER + r")"
    r"(?:\s*(?:-|to|and)\s*(?P<high>" + _NUMBER + r"))?"
    r"\s*(?:\u00d7|x)?\s*(?:10\s*(?P<exp>[-+]?\d+))?"
    r"\s*(?P<unit>" + _UNIT_ALTERNATION + r")",
    re.I,
)

_RATIO_RE = re.compile(
    r"(?:factor\s+of\s+(?:about\s+)?" + _NUMBER + r"|"
    r"\b(?:one|two|three|four|five)\s+orders?\s+of\s+magnitude|"
    r"\b" + _NUMBER + r"\s*(?:-|\s)fold|"
    r"\b" + _NUMBER + r"\s*times\s+(?:higher|greater|larger|lower|smaller))",
    re.I,
)

_ORDER_RE = re.compile(
    r"\b(?:order\s+of\s+(?:magnitude|\s*10)|10\s*[-+]?\d+\s*" + _UNIT_ALTERNATION + r")",
    re.I,
)

#: Phrases that mark a quoted range as describing a literature/field
#: span rather than one measured system.
_LITERATURE_RANGE_CUES = (
    r"values?\s+of[^.]{0,40}\bare\b", r"\bin\s+the\s+(?:remarkable\s+)?range\b",
    r"\btypically\b", r"reported\s+(?:values|to)", r"\bvary\s+(?:from|between)\b",
    r"\bspan(?:ning)?\b", r"literature", r"such\s+(?:gels|hydrogels|systems)",
)


def _unit_multiplier(raw: str) -> float:
    raw = raw.strip()
    if raw in _CASE_SENSITIVE_UNITS:
        return _CASE_SENSITIVE_UNITS[raw]
    key = re.sub(r"\s+", "", raw).lower()
    if key.startswith("dyn"):
        return 0.1
    if key in PRESSURE_UNITS:
        return PRESSURE_UNITS[key]
    raise MechanicsExtractionError(f"unrecognised pressure unit: {raw!r}")


def _looks_like_flattened_exponent(low: str, high: Optional[str]) -> bool:
    """True when a range looks like OCR of 10^a-10^b.

    "10^3-10^6 Pa" flattens to "103-106 Pa". The tell is both endpoints
    beginning with "10" followed by one or two digits, with the implied
    linear range being narrow while the exponent reading is wide. We only
    need to be suspicious, not certain: the response is to refuse the
    value, not to guess an interpretation.
    """
    if high is None:
        return False
    if not (re.fullmatch(r"10\d{1,2}", low) and re.fullmatch(r"10\d{1,2}", high)):
        return False
    return True


@dataclass
class Quantity:
    """A parsed pressure quantity, normalised to pascals."""

    low_pa: Optional[float]
    high_pa: Optional[float]
    unit_text: str
    approximate: bool
    raw: str

    @property
    def is_range(self) -> bool:
        return self.high_pa is not None and self.high_pa != self.low_pa

    def __str__(self) -> str:  # pragma: no cover - display only
        if self.low_pa is None:
            return f"<unparsed {self.raw!r}>"
        if self.is_range:
            return f"{self.low_pa:g}-{self.high_pa:g} Pa"
        return f"{'~' if self.approximate else ''}{self.low_pa:g} Pa"


def parse_quantities(sentence: str) -> List[Quantity]:
    """Find every pressure quantity in one sentence."""
    out: List[Quantity] = []
    for m in _QUANTITY_RE.finditer(normalise_text(sentence)):
        unit = m.group("unit")
        try:
            mult = _unit_multiplier(unit)
        except MechanicsExtractionError:
            continue
        exp = m.group("exp")
        scale = mult * (10.0 ** int(exp)) if exp else mult
        low = float(m.group("low")) * scale
        high = float(m.group("high")) * scale if m.group("high") else None
        out.append(
            Quantity(
                low_pa=low,
                high_pa=high,
                unit_text=unit,
                approximate=bool(m.group("approx")),
                raw=m.group(0).strip(),
            )
        )
    return out


# --------------------------------------------------------------------------
# Condition capture
# --------------------------------------------------------------------------

#: Measurement conditions without which `dataset_schema` refuses a record.
#: Concentration is the one that is *mandatory* for a modulus: a hydrogel's
#: storage modulus moves by orders of magnitude across the concentrations a
#: single paper reports, so a modulus with no concentration is not a
#: measurement of anything in particular.
#: A value stated as "39 +- 7.8 Pa" has ONE measurement and one uncertainty.
#: Parsing the uncertainty as the measurement is a 10x error that looks
#: entirely plausible, and it was the single most damaging failure mode when
#: this extractor was first run on full texts: five of its twenty-seven
#: "attachable" records were error terms ("5.7 +- 0.55 kPa" -> 550 Pa instead
#: of 5700). Spotted only by hand-reading, never by any aggregate.
_ERROR_TERM = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:\u00b1|\+[/-]?-|\+/-)\s*(\d+(?:\.\d+)?)"
)

#: Physically possible peptide gel concentrations. Outside these a parse is
#: wrong, not interesting: 0.004 mg/mL cannot gel and 29.58 % w/v was picked
#: out of a shear-strain figure. Bounds are deliberately generous -- they
#: reject nonsense, not unusual experiments.
CONCENTRATION_BOUNDS: Dict[str, Tuple[float, float]] = {
    "concentration_mg_ml": (0.05, 500.0),
    "concentration_wt_pct": (0.01, 25.0),
    "concentration_mM": (0.05, 1000.0),
}

#: Cues that a "sentence" is really a flattened table row or a review-article
#: summary table. The plain-text rendition of a paper collapses tables into
#: prose, producing pseudo-sentences carrying many values and many conditions
#: at once; attaching any one pairing from those is guesswork.
TABLE_ROW_CUES = (
    r"\bsummary of\b",
    r"\bpeptide sequences or composition\b",
    r"\bmechanical properties\b\s+\bbioactivity\b",
    r"\bRefs?\.\s*$",
    r"\[\s*\[\d+\]",
)

_CONDITION_PATTERNS: Sequence[Tuple[str, str]] = (
    ("concentration_mM", r"(" + _NUMBER + r")\s*mM\b"),
    ("concentration_mg_ml", r"(" + _NUMBER + r")\s*mg\s*(?:/|\s+per\s+)\s*m[lL]\b"),
    ("concentration_wt_pct", r"(" + _NUMBER + r")\s*%?\s*\(?\s*w\s*/\s*[vw]\s*\)?"),
    ("angular_frequency_rad_s", r"(" + _NUMBER + r")\s*rad\s*(?:/|\s)\s*s\b"),
    ("frequency_Hz", r"(" + _NUMBER + r")\s*Hz\b"),
    ("strain_pct", r"strain[^.]{0,30}?(" + _NUMBER + r")\s*%"),
    ("temperature_C", r"(" + _NUMBER + r")\s*(?:\u00b0|deg(?:rees)?\s*)\s*C\b"),
    ("pH", r"pH\s*(?:of\s*|=\s*)?(" + _NUMBER + r")"),
    ("aging_h", r"aged?\s+for\s+(" + _NUMBER + r")\s*h"),
)


def extract_conditions(text: str) -> Dict[str, float]:
    """Pull measurement conditions out of a text window.

    First match wins per key. This is a window-local heuristic, not a
    parse of the methods section: a value found here is a *candidate*
    condition for a nearby modulus, and the yield report treats it as
    such.
    """
    text = normalise_text(text)
    found: Dict[str, float] = {}
    for key, pat in _CONDITION_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            try:
                found[key] = float(m.group(1))
            except (TypeError, ValueError):
                continue
    return found


#: Species whose concentration is *not* the peptide concentration. Reading
#: "the hydrogel formed at 30 mM Cu2+" as a peptide concentration is the
#: single most dangerous error available here: it produces a record that
#: passes every structural check while describing the wrong variable. Metal
#: ions and buffer salts are the common offenders, because crosslinked and
#: salt-triggered gels are usually indexed by the trigger concentration.
CO_SOLUTE_CUES = (
    r"Cu\s*2\s*\+?", r"Zn\s*2\s*\+?", r"Ca\s*2\s*\+?", r"Mg\s*2\s*\+?",
    r"Fe\s*3\s*\+?", r"Ag\s*\+", r"Na\s*\+", r"K\s*\+",
    r"\bNaCl\b", r"\bKCl\b", r"\bCaCl2\b", r"\bNaOH\b", r"\bHCl\b",
    r"calcium\s+(?:nitrate|chloride)", r"sodium\s+(?:nitrate|chloride|phosphate)",
    r"\bGdL\b", r"glucono", r"\bbuffer\b", r"\bPBS\b", r"\bsalt\b",
    r"\bcrosslinker\b", r"\bmetal\b", r"\bion\b",
)


def concentration_species_is_peptide(
    window: str,
    key: str,
    clause_radius: int = 60,
) -> bool:
    """True when the concentration `extract_conditions` found is the peptide's.

    The clause tested is the one around the *same* regex match that produced
    the condition, not around any occurrence of the bare number. Searching
    for the number alone is wrong in a way that silently passes: in a
    400-character window the digits "30" also occur in "130", "300" and page
    numbers, so a clean occurrence elsewhere masks the "30 mM Cu2+" that
    actually produced the value. This cost the first version of this guard a
    false negative on precisely the record it existed to catch.

    Deliberately conservative: a refused record costs one data point, while
    an accepted wrong one mislabels the covariate a modulus depends on most.
    """
    window = normalise_text(window)
    pattern = dict(_CONDITION_PATTERNS).get(key)
    if pattern is None:
        raise MechanicsExtractionError(f"not a condition key: {key!r}")
    m = re.search(pattern, window, re.I)
    if m is None:
        return True  # nothing to judge
    clause = window[max(0, m.start() - clause_radius): m.end() + clause_radius]
    return not any(re.search(c, clause, re.I) for c in CO_SOLUTE_CUES)


#: Phrases marking a pressure value as an instrument *setting* rather than a
#: measured property. "frequency sweeps were recorded using a controlled
#: stress of 2.00 Pa" is a knob on the rheometer, not a result, and it sits
#: in the methods paragraph right next to the real conditions -- so it is
#: exactly the value most likely to be picked up with a full condition set.
INSTRUMENT_SETTING_CUES = (
    r"controlled\s+stress", r"constant\s+stress", r"applied\s+stress\s+of",
    r"using\s+a\s+stress", r"at\s+a\s+stress\s+of", r"stress\s+of\s+%s",
    r"were\s+recorded\s+using", r"was\s+set\s+(?:to|at)",
    r"in\s+the\s+(?:linear\s+)?viscoelastic\s+r[ae]gion",
)

#: Phrases marking a value as a bound or a time course rather than a point
#: measurement of one state.
NON_POINT_CUES = (
    r"\bup\s+to\b", r"\band\s+beyond\b", r"\bat\s+least\b",
    r"\bover\s+time\b", r"\bincreas(?:es|ed|ing)\s+from\b",
    r"\bfrom\s+" + _NUMBER + r"\s*k?Pa\s+to\b", r"\bage[-\s]?dependent\b",
    r"\bas\s+the\s+self-assembly\s+proceeded\b",
)

#: Any one of these satisfies requirement 4 (a concentration is present).
CONCENTRATION_KEYS = (
    "concentration_mM", "concentration_mg_ml", "concentration_wt_pct",
)


# --------------------------------------------------------------------------
# Hits
# --------------------------------------------------------------------------

@dataclass
class MechanicsHit:
    """One mechanical-property mention and what it does or does not yield."""

    property_type: str
    value_kind: str
    sentence: str
    quantities: List[Quantity] = field(default_factory=list)
    conditions: Dict[str, float] = field(default_factory=dict)
    ocr_normalised: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def has_absolute_value(self) -> bool:
        return self.value_kind in USABLE_VALUE_KINDS and bool(self.quantities)

    #: Set by `extract_mechanics` when the concentration found in the window
    #: belongs to a co-solute (metal ion, salt, buffer) rather than the
    #: peptide. Kept as a field rather than recomputed so the reason survives
    #: into the yield report.
    concentration_is_co_solute: bool = False

    @property
    def has_concentration(self) -> bool:
        if self.concentration_is_co_solute:
            return False
        return any(k in self.conditions for k in CONCENTRATION_KEYS)

    @property
    def is_attachable(self) -> bool:
        """All four requirements from the module docstring."""
        return (
            self.property_type != "unspecified_modulus"
            and self.has_absolute_value
            and self.has_concentration
        )

    def why_not_attachable(self) -> List[str]:
        reasons = []
        if self.property_type == "unspecified_modulus":
            reasons.append("property type not identified")
        if not self.has_absolute_value:
            reasons.append(f"no absolute value ({self.value_kind})")
        if not self.has_concentration:
            if self.concentration_is_co_solute:
                reasons.append("concentration found is a co-solute, not the peptide")
            else:
                reasons.append("no concentration in window")
        return reasons


def _classify_property(sentence: str) -> Tuple[Optional[str], bool]:
    """Return (property_type, ocr_normalised) for a sentence."""
    s = normalise_text(sentence)
    # Guard: a standard free energy is not a modulus.
    thermo = bool(re.search(r"(?:\u0394|\bdelta\s*)G0\b", s, re.I))
    # Take the property named EARLIEST in the sentence, not the first entry in
    # the pattern list. "a storage modulus plateau of 294 Pa, a G'/G'' ratio of
    # ~10:1" names the storage modulus and merely mentions the loss modulus in
    # a ratio, but list order alone labelled it loss_modulus. The subject of
    # the sentence comes first; a ratio mentioned afterwards does not rename it.
    candidates = []
    for order, (name, pat) in enumerate(PROPERTY_PATTERNS):
        m = re.search(pat, s, re.I)
        if not m:
            continue
        token = m.group(0)
        ocr = bool(re.fullmatch(r"G0{1,2}", token.strip()))
        if ocr and thermo and not re.search(r"modulus|rheolog|storage|loss", s, re.I):
            # "dG0" with no rheology context nearby: thermodynamics.
            continue
        candidates.append((m.start(), order, name, ocr))
    if not candidates:
        return None, False
    _, _, name, ocr = min(candidates)
    return name, ocr


#: "577.6, 905.0, and 33.4 Pa" states three measurements sharing one unit.
#: `parse_quantities` sees only the unit-bearing one, so the several-values
#: guard never fires and an arbitrary member of the list is attached to
#: whatever condition is nearby. Found by hand-reading the survivors of the
#: first guard pass, not by any count.
_SHARED_UNIT_LIST = re.compile(
    r"\d+(?:\.\d+)?\s*(?:,|\band\b|\bor\b|\bversus\b|\bvs\.?\b)\s*"
    r"(?:and\s+)?\d+(?:\.\d+)?\s*(?:k|m|M|G)?Pa\b",
    re.I,
)

#: An order-of-magnitude claim, often carrying a citation, is not a
#: measurement of this paper's own system. "on the order of 10^3 Pa [38]"
#: flattens to "103 Pa", which parses as a plausible point value and is wrong
#: by a factor of ten.
_ORDER_CUES = (
    r"\bon\s+the\s+order\s+of\b",
    r"\border\s+of\s+magnitude\b",
    r"\btypically\s+(?:in\s+the\s+)?range\b",
)


def shares_one_unit_across_values(sentence: str) -> bool:
    """Whether the sentence lists several measurements sharing a single unit."""
    return bool(_SHARED_UNIT_LIST.search(normalise_text(sentence)))


def looks_like_table_row(sentence: str) -> bool:
    """Whether this pseudo-sentence is a flattened table row."""
    s = normalise_text(sentence)
    if any(re.search(c, s, re.I) for c in TABLE_ROW_CUES):
        return True
    # A genuine sentence rarely carries four or more pressure values; a
    # flattened comparison table routinely does.
    return len(parse_quantities(s)) >= 4


def implausible_conditions(conditions: Dict[str, float]) -> List[str]:
    """Condition keys whose values fall outside what an experiment can be."""
    bad = []
    for key, (low, high) in CONCENTRATION_BOUNDS.items():
        if key in conditions and not (low <= conditions[key] <= high):
            bad.append(f"{key}={conditions[key]:g}")
    return bad


def strip_error_terms(sentence: str) -> str:
    """Remove the uncertainty half of every "x +- y" so only measurements parse.

    Replaces "5.7 +- 0.55 kPa" with "5.7 kPa". The unit stays attached to the
    measurement, which is what `parse_quantities` keys on.
    """
    return _ERROR_TERM.sub(lambda m: m.group(1), normalise_text(sentence))


def _classify_value(sentence: str, quantities: Sequence[Quantity]) -> Tuple[str, List[str]]:
    notes: List[str] = []
    s = normalise_text(sentence)

    # Flattened exponent check runs before anything else: a suspect range
    # must not be reported as a usable absolute value.
    for m in _QUANTITY_RE.finditer(s):
        if _looks_like_flattened_exponent(m.group("low"), m.group("high")):
            notes.append(
                f"range {m.group('low')}-{m.group('high')} looks like OCR of "
                f"10^x-10^y (superscripts flattened); refusing to guess"
            )
            return SUSPECT_OCR_EXPONENT, notes

    if quantities:
        if any(re.search(cue, s, re.I) for cue in INSTRUMENT_SETTING_CUES):
            notes.append(
                "pressure value is a rheometer setting, not a measured property"
            )
            return INSTRUMENT_SETTING, notes
        if any(re.search(cue, s, re.I) for cue in NON_POINT_CUES):
            notes.append(
                "value is a bound or a time course, not a point measurement"
            )
            return NON_POINT, notes
        literature = any(
            re.search(cue, s, re.I) for cue in _LITERATURE_RANGE_CUES
        )
        if any(q.is_range for q in quantities):
            if literature:
                notes.append("range is quoted across systems, not one measurement")
                return LITERATURE_RANGE, notes
            return RANGE, notes
        if literature:
            notes.append("value appears in a cross-system statement")
            return LITERATURE_RANGE, notes
        return ABSOLUTE, notes

    if _RATIO_RE.search(s):
        notes.append("relative change only, no absolute value")
        return RATIO_ONLY, notes
    if _ORDER_RE.search(s):
        return ORDER_OF_MAGNITUDE, notes
    return QUALITATIVE, notes


def extract_mechanics(
    text: str,
    condition_window: int = 400,
) -> List[MechanicsHit]:
    """Extract mechanical-property mentions from a block of paper text.

    `condition_window` is how many characters either side of a sentence
    are searched for measurement conditions. Conditions are usually in a
    neighbouring sentence ("Rheology was performed at 1 Hz and 0.1%
    strain. The storage modulus reached 2.4 kPa."), so a sentence-local
    search finds almost nothing; a window that is too wide starts picking
    up a different sample's conditions. 400 characters is about two
    sentences either side.
    """
    text = normalise_text(text)
    collapsed = re.sub(r"\s+", " ", text).strip()
    sentences = split_sentences(collapsed)
    hits: List[MechanicsHit] = []
    cursor = 0
    for sentence in sentences:
        idx = collapsed.find(sentence, cursor)
        if idx < 0:
            idx = cursor
        cursor = idx + len(sentence)

        prop, ocr = _classify_property(sentence)
        if prop is None:
            # A rheology sentence with no modulus noun still matters if it
            # carries a value: "G0 reached 2 kPa" is caught above, but
            # "the gel stiffened to 2 kPa during the frequency sweep" is
            # only caught here.
            if not re.search(RHEOLOGY_CONTEXT, sentence, re.I):
                continue
            if not parse_quantities(sentence):
                continue
            prop, ocr = "unspecified_modulus", False

        # Error terms are stripped BEFORE parsing, so "39 +- 7.8 Pa" yields the
        # measurement and not the uncertainty.
        measured = strip_error_terms(sentence)
        quantities = parse_quantities(measured)
        kind, notes = _classify_value(sentence, quantities)
        if kind in (SUSPECT_OCR_EXPONENT, LITERATURE_RANGE,
                    INSTRUMENT_SETTING, NON_POINT):
            quantities = []  # refuse to hand back a value we do not trust
        if any(re.search(c, sentence, re.I) for c in _ORDER_CUES):
            kind, quantities = ORDER_OF_MAGNITUDE, []
            notes = notes + ["order-of-magnitude claim, not a point measurement"]
        elif shares_one_unit_across_values(sentence):
            kind, quantities = MULTI_SYSTEM, []
            notes = notes + [
                "several values share one unit; value-to-system mapping not "
                "parsed"
            ]
        elif looks_like_table_row(sentence):
            kind, quantities = TABLE_ROW, []
            notes = notes + ["flattened table row or review summary table"]
        elif len(quantities) > 1:
            n_values = len(quantities)
            # N values and M systems in one sentence, with no parsed mapping
            # between them. The commonest full-text failure mode by far, and
            # the one most likely to look like a success: the value is real,
            # but which system and which concentration it belongs to is a
            # guess. Refuse rather than attach an arbitrary pairing.
            kind, quantities = MULTI_SYSTEM, []
            notes = notes + [
                f"{n_values} values in one sentence; value-to-system mapping "
                f"not parsed"
            ]

        window = collapsed[max(0, idx - condition_window): cursor + condition_window]
        conditions = extract_conditions(window)
        # A concentration stated IN the sentence beats one found in the window:
        # window pollution otherwise overwrites a correct in-sentence value with
        # a neighbouring sample's (observed as 0.8 % w/v read as 1.0).
        in_sentence = extract_conditions(sentence)
        for key in CONCENTRATION_KEYS:
            if key in in_sentence:
                conditions = dict(conditions)
                conditions[key] = in_sentence[key]
        bad = implausible_conditions(conditions)
        if bad:
            conditions = {
                k: v for k, v in conditions.items()
                if k not in CONCENTRATION_BOUNDS
                or not implausible_conditions({k: v})
            }

        co_solute = False
        for key in CONCENTRATION_KEYS:
            if key in conditions:
                if not concentration_species_is_peptide(window, key):
                    co_solute = True
                    notes.append(
                        f"{key}={conditions[key]:g} appears alongside a metal/salt "
                        f"cue; not treated as the peptide concentration"
                    )
                break

        hits.append(
            MechanicsHit(
                property_type=prop,
                value_kind=kind,
                sentence=sentence.strip(),
                quantities=quantities,
                conditions=conditions,
                ocr_normalised=ocr,
                notes=notes,
                concentration_is_co_solute=co_solute,
            )
        )
    return hits


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------

@dataclass
class Excerpt:
    """One source-paper excerpt plus the authors' own extracted labels."""

    index: int
    source_file: str
    text: str
    labels: List[Dict[str, object]]

    @property
    def sequences(self) -> List[str]:
        out = []
        for lab in self.labels:
            seq = lab.get("peptide_sequence")
            if isinstance(seq, str) and seq.strip():
                out.append(seq.strip())
        return sorted(set(out))


def load_excerpts(directory: Optional[str] = None) -> List[Excerpt]:
    """Load the PeptideMiner fine-tuning excerpts.

    Each JSONL line is a chat record: a system prompt, the paper text as
    the user turn, and the authors' extracted JSON as the assistant turn.
    That assistant turn is the useful part here -- it is hand-checked
    ground truth for the *phase* fields, and it supplies the peptide
    sequence a mechanical value would be attached to.
    """
    directory = directory or DEFAULT_CORPUS_DIR
    paths = [os.path.join(directory, n) for n in CORPUS_FILES]
    if not all(os.path.exists(p) for p in paths):
        raise CorpusNotAvailableError(_missing_corpus_message(directory))

    out: List[Excerpt] = []
    for path in paths:
        name = os.path.basename(path)
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                msgs = rec.get("messages") or []
                user = next(
                    (m.get("content", "") for m in msgs if m.get("role") == "user"), ""
                )
                raw = next(
                    (m.get("content", "") for m in msgs if m.get("role") == "assistant"),
                    "",
                )
                try:
                    labels = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    labels = []
                if isinstance(labels, dict):
                    labels = [labels]
                labels = [x for x in labels if isinstance(x, dict)]
                out.append(
                    Excerpt(
                        index=len(out),
                        source_file=name,
                        text=normalise_text(user),
                        labels=labels,
                    )
                )
    return out


# --------------------------------------------------------------------------
# Yield report
# --------------------------------------------------------------------------

GO = "go"
MARGINAL = "marginal"
NO_GO = "no-go"


def deduplicate_hits(hits: Sequence["MechanicsHit"]) -> List["MechanicsHit"]:
    """Collapse repeats of one measurement within a paper.

    A paper states its headline number in the abstract, again in the results
    and again in the conclusion. Those are one measurement, and counting them
    separately inflates a yield figure threefold -- observed exactly, with a
    294 Pa plateau appearing three times in one paper, twice under a property
    label the sentence itself contradicts. Keeps the first occurrence whose
    property type is not the unspecified fallback.
    """
    seen: Dict[Tuple, "MechanicsHit"] = {}
    for hit in hits:
        if not hit.quantities:
            continue
        # Key on the VALUE alone, not the value plus conditions. The same
        # measurement restated in the abstract and the results often picks up a
        # different subset of nearby conditions, so a conditions-aware key
        # fails to collapse it -- observed with one 294 Pa plateau surviving
        # twice. Among repeats, keep the richest: a named property over the
        # fallback, then the most conditions.
        key = tuple(sorted((q.low_pa, q.high_pa) for q in hit.quantities))
        current = seen.get(key)
        if current is None:
            seen[key] = hit
            continue
        named = (current.property_type == "unspecified_modulus"
                 and hit.property_type != "unspecified_modulus")
        richer = (current.property_type == hit.property_type
                  and len(hit.conditions) > len(current.conditions))
        if named or richer:
            seen[key] = hit
    return list(seen.values())


@dataclass
class YieldReport:
    """What a mechanics extraction over a corpus would actually produce."""

    n_excerpts: int
    n_excerpts_with_mention: int
    n_excerpts_attachable: int
    n_hits: int
    hits_by_property: Dict[str, int]
    hits_by_value_kind: Dict[str, int]
    failure_reasons: Dict[str, int]
    n_attachable_hits: int
    n_sequences_covered: int
    ocr_counts: Dict[str, int]
    ocr_dependent_hits: int

    @property
    def mention_rate(self) -> float:
        return self.n_excerpts_with_mention / self.n_excerpts if self.n_excerpts else 0.0

    @property
    def attachable_rate(self) -> float:
        return self.n_excerpts_attachable / self.n_excerpts if self.n_excerpts else 0.0

    @property
    def mention_to_record_ratio(self) -> Optional[float]:
        """How many mentions it takes to get one attachable record."""
        if not self.n_attachable_hits:
            return None
        return self.n_hits / self.n_attachable_hits

    @property
    def verdict(self) -> str:
        """Is extending the extraction schema to mechanics worth doing?

        The thresholds are about whether a full mining run could plausibly
        reach the few hundred records an identity-split holdout needs, not
        about extraction quality in the abstract. At the observed rate,
        `n` source papers yield roughly `attachable_rate * n` records.
        """
        if self.attachable_rate >= 0.25:
            return GO
        if self.attachable_rate >= 0.08:
            return MARGINAL
        return NO_GO

    def format(self) -> str:  # noqa: A003 - mirrors the other modules
        L: List[str] = []
        a = L.append
        a("=" * 72)
        a("MECHANICS EXTRACTION YIELD")
        a("=" * 72)
        a(f"excerpts                       : {self.n_excerpts}")
        a(
            f"  with a mechanics mention     : {self.n_excerpts_with_mention} "
            f"({self.mention_rate:.1%})"
        )
        a(
            f"  yielding an attachable record: {self.n_excerpts_attachable} "
            f"({self.attachable_rate:.1%})"
        )
        a(f"mechanics mentions (hits)      : {self.n_hits}")
        a(f"  attachable                   : {self.n_attachable_hits}")
        if self.mention_to_record_ratio is not None:
            a(f"  mentions per usable record   : {self.mention_to_record_ratio:.1f}")
        a(f"sequences covered by a record  : {self.n_sequences_covered}")
        a("")
        a("hits by property type:")
        for k, v in sorted(self.hits_by_property.items(), key=lambda kv: -kv[1]):
            a(f"  {k:24s} {v:4d}")
        a("")
        a("hits by what the value is:")
        for k, v in sorted(self.hits_by_value_kind.items(), key=lambda kv: -kv[1]):
            a(f"  {k:24s} {v:4d}")
        a("")
        a("why hits are not attachable:")
        if self.failure_reasons:
            for k, v in sorted(self.failure_reasons.items(), key=lambda kv: -kv[1]):
                a(f"  {k:34s} {v:4d}")
        else:
            a("  (none)")
        a("")
        a("OCR prime-notation audit:")
        for k, v in self.ocr_counts.items():
            a(f"  {k:24s} {v:4d}")
        a(f"  hits found only via G0/G00 : {self.ocr_dependent_hits}")
        a("")
        a(f"VERDICT: {self.verdict.upper()}")
        a("=" * 72)
        return "\n".join(L)


def extraction_yield_report(excerpts: Sequence[Excerpt]) -> YieldReport:
    """Run the extractor over a corpus and report what it would produce."""
    if not excerpts:
        raise MechanicsExtractionError("no excerpts supplied")

    n_mention = 0
    n_attach = 0
    hits_total = 0
    by_prop: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    attachable_hits = 0
    ocr_total: Dict[str, int] = {}
    ocr_dependent = 0
    sequences: set = set()

    for ex in excerpts:
        for k, v in prime_ocr_candidates(ex.text).items():
            ocr_total[k] = ocr_total.get(k, 0) + v

        hits = extract_mechanics(ex.text)
        if hits:
            n_mention += 1
        any_attach = False
        for h in hits:
            hits_total += 1
            by_prop[h.property_type] = by_prop.get(h.property_type, 0) + 1
            by_kind[h.value_kind] = by_kind.get(h.value_kind, 0) + 1
            if h.ocr_normalised:
                ocr_dependent += 1
            if h.is_attachable:
                attachable_hits += 1
                any_attach = True
            else:
                for r in h.why_not_attachable():
                    reasons[r] = reasons.get(r, 0) + 1
        if any_attach:
            n_attach += 1
            sequences.update(ex.sequences)

    return YieldReport(
        n_excerpts=len(excerpts),
        n_excerpts_with_mention=n_mention,
        n_excerpts_attachable=n_attach,
        n_hits=hits_total,
        hits_by_property=by_prop,
        hits_by_value_kind=by_kind,
        failure_reasons=reasons,
        n_attachable_hits=attachable_hits,
        n_sequences_covered=len(sequences),
        ocr_counts=ocr_total,
        ocr_dependent_hits=ocr_dependent,
    )


# --------------------------------------------------------------------------
# Self-check
# --------------------------------------------------------------------------

def _check_sentence_splitting() -> None:
    print("-- sentence splitting")
    # The decimal case that broke a first pass over this corpus.
    s = ("The hydrogel formed at 20 mM has a storage modulus of about 0.5 kPa, "
         "while the hydrogel formed at 40 mM Cu2+ has a weaker gel with a "
         "storage modulus of about 0.2 kPa. See Fig. 3 for details.")
    parts = split_sentences(s)
    assert len(parts) == 2, parts
    assert "0.5 kPa" in parts[0] and "0.2 kPa" in parts[0], parts[0]
    assert parts[1].startswith("See Fig. 3"), parts[1]
    print(f"   decimals and 'Fig.' survive: {len(parts)} sentences")

    assert split_sentences("") == []
    assert len(split_sentences("One. Two. Three.")) == 3
    print("   trivial cases OK")


def _check_units() -> None:
    print("-- unit conversion")
    cases = [
        ("a storage modulus of 2.4 kPa", 2400.0),
        ("G0 of 697 Pa", 697.0),
        ("modulus of 1.5 MPa", 1.5e6),
        ("a loss modulus of 50 mPa", 0.05),
    ]
    for text, expected in cases:
        qs = parse_quantities(text)
        assert qs, text
        assert abs(qs[0].low_pa - expected) < 1e-9 * max(1.0, expected), (
            text, qs[0].low_pa, expected
        )
    # mPa and MPa must not collapse: nine orders of magnitude apart.
    lo = parse_quantities("50 mPa")[0].low_pa
    hi = parse_quantities("50 MPa")[0].low_pa
    assert hi / lo == 1e9, (lo, hi)
    print(f"   mPa vs MPa kept distinct: {lo:g} Pa vs {hi:g} Pa")

    q = parse_quantities("a modulus of 2 x 10 4 Pa")
    assert q and abs(q[0].low_pa - 2e4) < 1.0, q
    print("   scientific notation OK")


def _check_classification() -> None:
    print("-- value classification")
    cases = [
        ("The storage modulus reached 2.4 kPa at 1 Hz.", "storage_modulus", ABSOLUTE),
        ("The values of the storage modulus G0 are in the remarkable range of "
         "103-106 Pa.", "storage_modulus", SUSPECT_OCR_EXPONENT),
        # Property label changed from loss_modulus when _classify_property
        # moved to subject-first. G' is this sentence's subject and G'' is
        # named only in the comparison, so storage_modulus is the right label.
        # The pin was changed because real full texts showed the old list-order
        # rule mislabelling "a storage modulus plateau of 294 Pa, a G'/G''
        # ratio of ~10:1" as a loss modulus. The case's real purpose is the
        # RATIO_ONLY value kind, which is unchanged.
        ("G0 exceeds G00 by a factor of 12.", "storage_modulus", RATIO_ONLY),
        ("The gel showed high stiffness and good elasticity.",
         "unspecified_modulus", QUALITATIVE),
        ("Reported storage moduli for such gels vary from 100 to 500 Pa.",
         "storage_modulus", LITERATURE_RANGE),
    ]
    for text, want_prop, want_kind in cases:
        hits = extract_mechanics(text)
        assert hits, text
        h = hits[0]
        assert h.property_type == want_prop, (text, h.property_type, want_prop)
        assert h.value_kind == want_kind, (text, h.value_kind, want_kind)
        print(f"   {want_kind:22s} <- {text[:52]!r}")

    # A suspect exponent must not hand back a value.
    h = extract_mechanics("storage modulus G0 in the range of 103-106 Pa.")[0]
    assert h.quantities == [], h.quantities
    assert not h.has_absolute_value
    assert h.notes and "10^x" in h.notes[0]
    print("   suspect-exponent range yields no value (refuses to guess)")


def _check_instrument_and_bound_guards() -> None:
    """The three traps found by reading the real corpus by hand."""
    print("-- instrument-setting / bound / co-solute guards")

    # 1. A rheometer knob, sitting in the methods paragraph next to a full
    #    set of real conditions -- the value most likely to be harvested.
    h = extract_mechanics(
        "Gels were prepared at 20 mM and pH 7.4. After 1 h, frequency sweeps "
        "were recorded using a controlled stress of 2.00 Pa."
    )
    setting = next(x for x in h if x.value_kind == INSTRUMENT_SETTING)
    assert not setting.has_absolute_value
    assert setting.quantities == []
    print("   'controlled stress of 2.00 Pa' refused as an instrument setting")

    # 2. Bounds and time courses are not point measurements.
    for text in (
        "The hydrogels demonstrated a storage modulus of up to 29 kPa.",
        "The elastic modulus reached 50 kPa and beyond as self-assembly "
        "proceeded over time.",
        "The storage modulus increases from 697 Pa for a fresh gel to 146 kPa "
        "for a sample aged for 20 h.",
    ):
        hit = extract_mechanics(text)[0]
        assert hit.value_kind == NON_POINT, (text, hit.value_kind)
        assert not hit.has_absolute_value
    print("   bounds and time courses refused as non-point values")

    # 3. A trigger-ion concentration is not the peptide concentration. This
    #    is the one case that passed every structural check in the first
    #    version and still described the wrong variable.
    hit = next(
        x for x in extract_mechanics(
            "The rheology data shows that the hydrogel formed at 30 mM Cu2+ has "
            "an average loss modulus value of 1.5 kPa."
        )
        if x.has_absolute_value or x.concentration_is_co_solute
    )
    assert hit.concentration_is_co_solute, hit.conditions
    assert not hit.is_attachable
    assert "co-solute" in " ".join(hit.why_not_attachable())
    print("   '30 mM Cu2+' refused as a peptide concentration")

    # Regression: the guard must test the clause around the match that
    # produced the condition, not around any occurrence of the bare number.
    # With 130/300 elsewhere in the window, a bare-number search finds a
    # clean occurrence and wrongly passes the record.
    window = (
        "Samples were imaged at 300 nm and 130 kV. "
        "The hydrogel formed at 30 mM Cu2+ gave a loss modulus of 1.5 kPa."
    )
    assert not concentration_species_is_peptide(window, "concentration_mM")
    print("   guard survives decoy numbers elsewhere in the window")

    # A genuine peptide concentration still passes.
    assert concentration_species_is_peptide(
        "Hydrogels were formed at 25 mM peptide in water.", "concentration_mM"
    )
    print("   a real peptide concentration still passes")

    try:
        concentration_species_is_peptide("x", "not_a_key")
    except MechanicsExtractionError:
        print("   unknown condition key rejected")
    else:
        raise AssertionError("expected MechanicsExtractionError")


def _check_yield_stress() -> None:
    print("-- yield stress vs modulus")
    hit = extract_mechanics(
        "Rheometry revealed good resistance to applied stress, since the "
        "gel-to-sol transition was observed at 50 Pa."
    )[0]
    assert hit.property_type == "yield_stress", hit.property_type
    print("   'gel-to-sol transition at 50 Pa' is a yield stress, not a modulus")


def _check_thermodynamic_guard() -> None:
    print("-- free-energy guard")
    # dG0 with no rheology context must not be read as a storage modulus.
    hits = extract_mechanics(
        "The binding was spontaneous with a dG0 of -8.2 kcal/mol at 298 K."
    )
    assert not hits, [h.property_type for h in hits]
    print("   'dG0' alone is not a modulus")
    # With rheology context it is a modulus again.
    hits = extract_mechanics("Rheology gave a storage modulus G0 of 400 Pa at 20 mM.")
    assert hits and hits[0].property_type == "storage_modulus"
    print("   'G0' in a rheology sentence is a storage modulus")


def _check_attachability() -> None:
    print("-- attachability")
    good = extract_mechanics(
        "Rheological measurements were performed at 25 mM peptide, 1 Hz and "
        "0.1% strain. The storage modulus reached 2.4 kPa."
    )
    hit = next(h for h in good if h.has_absolute_value)
    assert hit.is_attachable, hit.why_not_attachable()
    assert hit.conditions.get("concentration_mM") == 25.0, hit.conditions
    print(f"   attachable with conditions: {hit.conditions}")

    # Same value, no concentration anywhere: not attachable.
    bare = extract_mechanics("The storage modulus reached 2.4 kPa.")[0]
    assert bare.has_absolute_value and not bare.is_attachable
    assert "no concentration in window" in bare.why_not_attachable()
    print("   same value without a concentration is refused")


def _check_ocr_audit() -> None:
    print("-- OCR prime audit")
    counts = prime_ocr_candidates("G0 rose while G00 fell; G\u2032 and G\u2033 agree.")
    assert counts["G0_ocr"] == 1 and counts["G00_ocr"] == 1, counts
    assert counts["G_prime"] == 1 and counts["G_double_prime"] == 1, counts
    print(f"   {counts}")


def _check_errors() -> None:
    print("-- error types")
    try:
        normalise_text(42)  # type: ignore[arg-type]
    except MechanicsExtractionError as exc:
        print(f"   MechanicsExtractionError: {exc}")
    else:
        raise AssertionError("expected MechanicsExtractionError")
    try:
        extraction_yield_report([])
    except MechanicsExtractionError:
        print("   empty corpus rejected")
    else:
        raise AssertionError("expected MechanicsExtractionError")


def _run_real_corpus() -> None:
    print()
    print("=" * 72)
    print("REAL CORPUS: PeptideMiner source-paper excerpts")
    print("=" * 72)
    try:
        excerpts = load_excerpts()
    except CorpusNotAvailableError as exc:
        print(exc)
        print("\n(Skipping the real-data section; the synthetic checks above passed.)")
        return
    print(f"loaded {len(excerpts)} excerpts "
          f"({sum(len(e.labels) for e in excerpts)} author-extracted records, "
          f"{len({s for e in excerpts for s in e.sequences})} unique sequences)")
    report = extraction_yield_report(excerpts)
    print()
    print(report.format())

    print()
    print("Every attachable record the extractor found:")
    n = 0
    for ex in excerpts:
        for h in extract_mechanics(ex.text):
            if not h.is_attachable:
                continue
            n += 1
            q = h.quantities[0]
            print(f"\n  [{n}] excerpt {ex.index} ({ex.source_file})")
            print(f"      property   : {h.property_type}"
                  f"{'  (via G0/G00 OCR)' if h.ocr_normalised else ''}")
            print(f"      value      : {q}")
            print(f"      conditions : {h.conditions}")
            print(f"      sequences  : {', '.join(ex.sequences[:6]) or '(none)'}")
            print(f"      sentence   : {h.sentence[:150]}")
    if not n:
        print("  (none)")


def main() -> None:
    print("=" * 72)
    print("MECHANICS EXTRACTION -- SELF CHECK")
    print("=" * 72)
    _check_sentence_splitting()
    _check_units()
    _check_classification()
    _check_thermodynamic_guard()
    _check_instrument_and_bound_guards()
    _check_yield_stress()
    _check_attachability()
    _check_ocr_audit()
    _check_errors()
    print("\nAll synthetic checks passed.")
    _run_real_corpus()


if __name__ == "__main__":
    main()
