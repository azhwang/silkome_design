#!/usr/bin/env python3
"""How many NEW FAMILIES could more sequencing actually buy?

Scoping check for the "assemble transcriptomes from SSDB SRA/TSA" proposal.
Family-held-out CV is the benchmark's protocol and 26 families is what limits
its power, so the question is not "how many more individuals" but "how many more
FAMILIES", and a family can only enter a supervised benchmark if it has BOTH a
sequence AND a measured fiber label.

Pulls the Spider Silkome Database's public API (no key) and compares its
measured-dragline coverage against the benchmark's 270 individuals.

    python3 ssdb_coverage.py                    # self-test, no network
    python3 ssdb_coverage.py --fetch --data-path sp_labels.parquet
"""
import argparse
import json
import subprocess
import time

import pandas as pd

BASE = "https://spider-silkome.org"
ENDPOINTS = {"mechanical_properties": "api/mechanical_properties",
             "organisms": "api/organisms",
             "individuals": "api/individuals"}


def fetch_all(endpoint, pause=0.25, max_pages=60):
    """The API pages at 25 records; it stops yielding new ids past the end."""
    out, seen = [], set()
    for page in range(1, max_pages + 1):
        raw = subprocess.run(["curl", "-s", "--max-time", "30",
                              f"{BASE}/{endpoint}?page={page}"],
                             capture_output=True, text=True).stdout
        try:
            recs = json.loads(raw)
        except json.JSONDecodeError:
            break
        if not recs:
            break
        fresh = [r for r in recs if json.dumps(r, sort_keys=True) not in seen]
        if not fresh:
            break
        seen.update(json.dumps(r, sort_keys=True) for r in fresh)
        out += fresh
        time.sleep(pause)
    return out


def coverage(measured, benchmark, organisms):
    """measured: SSDB records with all four properties (via ssdb_labels).
    benchmark: the 270 sequenced+measured individuals.
    organisms: SSDB's organism list (taxonomic coverage of the database)."""
    have = set(benchmark.idv.astype(int))
    un = measured[~measured.idvnum.isin(have)]
    meas_fams = set(measured.family.dropna())
    bench_fams = set(benchmark.family.dropna())
    return {
        "measured_individuals": int(len(measured)),
        "measured_families": len(meas_fams),
        "benchmark_individuals": int(len(benchmark)),
        "benchmark_families": len(bench_fams),
        "benchmark_genera": int(benchmark.genus.nunique()),
        "unsequenced_measured": int(len(un)),
        "new_families_available": sorted(meas_fams - bench_fams),
        "new_genera_available": len(set(un.genus.dropna()) - set(benchmark.genus.dropna())),
        "organism_families": int(organisms.family.nunique()),
        # set difference, not a subtraction: the two family sets are NOT nested
        # (a measured family can be absent from the organism list).
        "families_with_sequence_no_measurement":
            len(set(organisms.family.dropna()) - meas_fams),
        "measured_families_absent_from_organisms":
            sorted(meas_fams - set(organisms.family.dropna())),
        # the ceiling: a family needs BOTH a sequence and a measured label
        "max_families_by_sequencing_alone": len(meas_fams),
    }


def self_test():
    measured = pd.DataFrame({"idvnum": [1, 2, 3, 4], "family": ["A", "A", "B", "C"],
                             "genus": ["g1", "g2", "g3", "g4"], "species": list("wxyz")})
    benchmark = pd.DataFrame({"idv": [1, 3], "family": ["A", "B"],
                              "genus": ["g1", "g3"], "species": ["w", "y"]})
    organisms = pd.DataFrame({"family": ["A", "B", "C", "D", "E"]})
    c = coverage(measured, benchmark, organisms)
    assert c["measured_families"] == 3 and c["benchmark_families"] == 2
    assert c["new_families_available"] == ["C"], c["new_families_available"]
    assert c["unsequenced_measured"] == 2 and c["new_genera_available"] == 2
    # D and E have an organism record but no measured silk -> unusable as labels
    assert c["families_with_sequence_no_measurement"] == 2
    assert c["measured_families_absent_from_organisms"] == []
    assert c["max_families_by_sequencing_alone"] == 3
    print("ssdb_coverage self-test PASS")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="hit the SSDB API")
    ap.add_argument("--cache-dir", default=".")
    ap.add_argument("--data-path", help="sp_labels.parquet (the 270 individuals)")
    ap.add_argument("--out", default="ssdb_coverage.json")
    a = ap.parse_args()
    if not (a.fetch and a.data_path):
        self_test()
        return
    from species_model import load_idv_grouped
    from ssdb_labels import load_ssdb_measurements, _taxon
    paths = {}
    for name, ep in ENDPOINTS.items():
        p = f"{a.cache_dir}/ssdb_{name}.json"
        recs = fetch_all(ep)
        json.dump(recs, open(p, "w"))
        print(f"{ep}: {len(recs)} records -> {p}")
        paths[name] = p
    organisms = pd.DataFrame(json.load(open(paths["organisms"])))
    for c in ("genus", "species"):
        organisms[c] = organisms[c].map(_taxon)
    c = coverage(load_ssdb_measurements(paths["mechanical_properties"]),
                 load_idv_grouped(a.data_path), organisms)
    print(json.dumps(c, indent=2))
    json.dump(c, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
