"""Pilot: how many (peptide, concentration, G') records can open papers yield?

Peptide option 1. There is no public table pairing self-assembling peptide
sequences with measured storage modulus G', so this pilot asks whether one
can be mined. It scans Europe PMC open-access full-text XML for statements
that put a G' value next to a peptide identity and a concentration, and
reports how many usable records fall out and how much of G' the
concentration alone explains (the hydrogel analogue of the silk "length
shortcut": G' rises steeply with concentration, so a model that only learns
concentration has learned nothing about sequence).

Go/no-go gate (from the plan slide): >= 200 usable records AND sequence
features add signal beyond concentration.

Extraction is deliberately rule-based (no LLM): every record keeps the
sentence or table row it came from, so a person can audit it, and the
counts are a floor/ceiling pair rather than one trusted number:

- strict: G' value, peptide and concentration all in the same sentence/row;
- loose: G' value and concentration in the sentence/row, peptide taken
  from the paper's single dominant peptide when the sentence names none.

    python3 peptide_gprime_miner.py                    # built-in demo
    python3 peptide_gprime_miner.py --xml-dir <dir>    # dir of <PMCID>.xml
"""

import argparse
import collections
import glob
import json
import math
import os
import re
import xml.etree.ElementTree as ET

AA = "ACDEFGHIKLMNPQRSTVWY"

# Well-known self-assembling peptides, mapped to sequences where the sequence
# is unambiguous in the literature. Names only (value None) still count as an
# identity but cannot be featurized without the paper.
NAMED = {
    "RADA16": "RADARADARADARADA", "RADA16-I": "RADARADARADARADA",
    "PuraMatrix": "RADARADARADARADA", "KLD12": "KLDLKLDLKLDL",
    "EAK16": "AEAEAKAKAEAEAKAK", "EAK16-II": "AEAEAKAKAEAEAKAK",
    "MAX1": "VKVKVKVKVDPPTKVKVKVKV", "MAX8": "VKVKVKVKVDPPTKVEVKVKV",
    "Q11": "QQKFQFQFEQQ", "P11-4": "QQRFEWEFEQQ", "P11-8": "QQRFOWOFEQQ",
    "KFE8": "FKFEFKFE", "FEFK": "FEFKFEFK", "FEFEFKFK": "FEFEFKFK",
    "Fmoc-FF": "FF", "Fmoc-diphenylalanine": "FF", "IKVAV": "IKVAV",
    "h9e": "FLIVIGSIIGPGGDGPGGD", "MDP": None, "KLVFF": "KLVFF",
}

GPRIME = r"(?:G['′’]|G\s*prime|storage modul(?:us|i))"
NUM = r"(\d+(?:[.,]\d+)?(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?(?:\s*[x×]\s*10\^?\s*[-−]?\d+)?)"
UNIT = r"\s*(MPa|kPa|Pa)\b"
CONC = re.compile(r"(\d+(?:\.\d+)?)\s*(wt\s*%|%\s*\(?w/v\)?|w/v\s*%|mg\s*/?\s*m[Ll]|mg\s*m[Ll]\s*[-−]1|mM)(?![A-Za-z])")
SEQ = re.compile(r"(?<![A-Za-z])(?:Ac-)?([ACDEFGHIKLMNPQRSTVWY]{5,40})(?:-NH2)?(?![a-z])")
NAME = re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(k) for k in sorted(NAMED, key=len, reverse=True))
                  + r")(?![A-Za-z0-9])")


def to_pa(num, unit):
    s = num.replace(",", ".")
    s = re.split(r"±|\+/-", s)[0]
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:[x×]\s*10\^?\s*([-−]?\d+))?", s)
    v = float(m.group(1)) * (10 ** int(m.group(2).replace("−", "-")) if m.group(2) else 1)
    return v * {"Pa": 1, "kPa": 1e3, "MPa": 1e6}[unit]


def conc_to_wt(v, unit):
    """Rough common scale: 10 mg/mL ~ 1 wt% for dilute aqueous gels; mM kept apart."""
    u = unit.replace(" ", "").lower()
    if u.startswith("mg"):
        return v / 10, "wt%"
    if u == "mm":
        return v, "mM"
    return v, "wt%"


def plausible_seq(s):
    # Reject acronyms (DNA, PBS, SEM...) and all-same-letter runs.
    return len(set(s)) >= 2 and len(s) >= 5 and not re.fullmatch(r"[ACGT]+", s)


def units_of_text(xml_path):
    """Sentences from paragraphs + figure/table captions, and table rows."""
    root = ET.parse(xml_path).getroot()
    out = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "p":
            txt = " ".join("".join(el.itertext()).split())
            out += [("sent", s) for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", txt)]
        elif tag == "tr":
            cells = [" ".join("".join(c.itertext()).split()) for c in el]
            out.append(("row", " | ".join(cells)))
    return out


def extract(xml_path):
    units = units_of_text(xml_path)
    full = " ".join(t for _, t in units)
    peptides = collections.Counter(
        [m.group(0) for m in NAME.finditer(full)] +
        [m.group(1) for m in SEQ.finditer(full) if plausible_seq(m.group(1))])
    dominant = peptides.most_common(1)[0][0] if peptides else None
    if peptides and len(peptides) > 1 and peptides.most_common(2)[1][1] > 0.5 * peptides.most_common(1)[0][1]:
        dominant = None  # two peptides compete: no safe default
    recs = []
    gp = re.compile(GPRIME, re.I)
    val = re.compile(NUM + UNIT)
    for kind, t in units:
        if not gp.search(t):
            continue
        vals = [(m.group(1), m.group(2)) for m in val.finditer(t)]
        if not vals:
            continue
        concs = CONC.findall(t)
        names = [m.group(0) for m in NAME.finditer(t)] + \
                [m.group(1) for m in SEQ.finditer(t) if plausible_seq(m.group(1))]
        for v, u in vals:
            try:
                pa = to_pa(v, u)
            except Exception:
                continue
            if not (0.1 <= pa <= 1e8):
                continue
            pep = names[0] if names else dominant
            c = conc_to_wt(float(concs[0][0]), concs[0][1]) if concs else None
            recs.append({"paper": os.path.basename(xml_path)[:-4], "kind": kind,
                         "G_prime_Pa": pa, "peptide": pep, "peptide_in_text": bool(names),
                         "sequence": NAMED.get(pep, pep) if pep else None,
                         "conc": c[0] if c else None, "conc_unit": c[1] if c else None,
                         "text": t[:400]})
    return recs, peptides


def spearman(a, b):
    def rank(x):
        o = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def summarize(recs, n_papers):
    strict = [r for r in recs if r["peptide_in_text"] and r["conc"] is not None]
    loose = [r for r in recs if r["peptide"] and r["conc"] is not None]
    seq_ok = [r for r in loose if r["sequence"]]
    wt = [r for r in seq_ok if r["conc_unit"] == "wt%"]
    s = {"papers_scanned": n_papers,
         "papers_with_gprime_value": len({r["paper"] for r in recs}),
         "gprime_mentions": len(recs),
         "strict_records": len(strict), "loose_records": len(loose),
         "loose_with_sequence": len(seq_ok),
         "distinct_sequences": len({r["sequence"] for r in seq_ok}),
         "distinct_papers_in_loose": len({r["paper"] for r in loose})}
    if len(wt) >= 10:
        s["rho_logG_vs_conc_wt"] = spearman([math.log10(r["G_prime_Pa"]) for r in wt],
                                            [r["conc"] for r in wt])
        s["n_wt_records"] = len(wt)
    return s


DEMO = """<article><body><p>RADA16 hydrogels at 1 wt% reached a storage modulus G′ of 1.2 kPa,
and at 2 wt% G′ = 4.5 kPa. The KLD12 gel (10 mg/mL) gave G′ of 800 Pa.</p>
<table><tr><td>FEFKFEFK</td><td>3 wt%</td><td>G′ 12 kPa</td></tr></table>
<p>DNA staining was imaged by SEM.</p></body></article>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xml-dir")
    ap.add_argument("--out", default="peptide_gprime_records")
    args = ap.parse_args()
    if not args.xml_dir:
        import tempfile
        d = tempfile.mkdtemp()
        open(os.path.join(d, "DEMO.xml"), "w").write(DEMO)
        recs, _ = extract(os.path.join(d, "DEMO.xml"))
        for r in recs:
            print(f"  {r['peptide']:<10} {r['conc']} {r['conc_unit']}  G'={r['G_prime_Pa']:.0f} Pa")
        checks = [("finds 4 G' values", len(recs) == 4),
                  ("kPa converted", any(abs(r["G_prime_Pa"] - 4500) < 1 for r in recs)),
                  ("mg/mL mapped to wt%", any(r["peptide"] == "KLD12" and r["conc"] == 1.0 for r in recs)),
                  ("table row parsed", any(r["kind"] == "row" and r["sequence"] == "FEFKFEFK" for r in recs)),
                  ("wt% concentration found", sum(r["conc"] is not None for r in recs) == 4)]
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        return
    files = sorted(f for f in glob.glob(os.path.join(args.xml_dir, "*.xml")) if os.path.getsize(f) > 0)
    allrecs, bad = [], 0
    for f in files:
        try:
            allrecs += extract(f)[0]
        except ET.ParseError:
            bad += 1
    s = summarize(allrecs, len(files) - bad)
    print(json.dumps(s, indent=2))
    json.dump({"summary": s, "records": allrecs}, open(args.out + ".json", "w"), indent=1)
    print("wrote", args.out + ".json")


if __name__ == "__main__":
    main()
