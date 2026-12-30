"""Compute the aggregate and conditional cycle ratios for the directed panel.

Run python3 -B speedup.py [path/to/records.csv] with Python 3.9 or newer.
Each case counts once. The input contains primary trials only.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

EXPECTED = "792063987688612a135989b065e3104df21c77eb44c41d5c6f6a696028e63891"
ARMS = ("fixed", "muted", "static")
MATCH = ("variant", "site", "profile", "group", "support", "signature",
         "input_hash", "output_hash", "commits", "floor", "feasible")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compute(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == EXPECTED, "Unexpected input file. Use the frozen primary records.")
    cases = {}
    with path.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            key, arm = int(row["case"]), row["arm"]
            group = cases.setdefault(key, {})
            require(arm in ARMS and arm not in group, f"Duplicate or unknown arm in case {key}")
            group[arm] = row
    require(set(cases) == set(range(3068)), "Unexpected case IDs")
    sums, misses = Counter(), Counter({k: 0 for k in ARMS})
    groups, deltas, static_deltas, sites = Counter(), Counter(), Counter(), {}
    for key, triple in cases.items():
        require(len(triple) == 3, f"Incomplete case {key}")
        a, b, c = (triple[arm] for arm in ARMS)
        require(all(a[k] == b[k] == c[k] for k in MATCH), f"Unmatched case {key}")
        require(a["launch"] == b["launch"], f"Three-bit hints differ in case {key}")
        groups[a["group"]] += 1
        ticks = {arm: int(row["cycles"]) for arm, row in triple.items()}
        lo = int(a["floor"])
        hi = min(int(a["feasible"]), *ticks.values())
        require(0 < lo <= hi, f"Inconsistent bounds in case {key}")
        for arm, cost in ticks.items():
            sums[arm] += cost
            if 100 * cost > 102 * lo:
                require(100 * cost > 102 * hi, f"Unresolved case {key} in {arm}")
                misses[arm] += 1
        delta = ticks["muted"] - ticks["fixed"]
        deltas["saves" if delta > 0 else "ties" if delta == 0 else "costs"] += 1
        static_deltas[ticks["static"] - ticks["fixed"]] += 1
        # Select by source, profile and support without inspecting the outcome.
        if a["group"] != "canonical" and a["profile"] == "10":
            site = (a["variant"], a["site"])
            require(site not in sites, f"Duplicate original site in case {key}")
            sites[site] = (a["support"], ticks["fixed"], ticks["muted"], ticks["static"])
    require(groups == {"canonical": 1920, "pair": 30, "natural": 1118}, "Panel mismatch")
    require(misses == {"fixed": 0, "muted": 511, "static": 0}, "Deadline counts changed")
    require(static_deltas == {0: 3060, 5: 8}, "Static comparison changed")
    require(deltas == {"saves": 539, "ties": 2523, "costs": 6}, "Ablation counts changed")
    values = Counter(sites.values())
    require(values == {("011001", 11909, 14047, 11909): 426,
                       ("001101", 11909, 11909, 11909): 694}, "H3 panel changed")
    example = sites[("mnist_reference_6764", "4")]
    require(example == ("011001", 11909, 14047, 11909), "Wrong MNIST example")
    ratio = Decimal(sums["muted"]) / sums["fixed"]
    require(f"{ratio:.3f}" == "1.023", "Check the aggregate rounding")
    return {
        "records_sha256": digest, "cases": len(cases), "primary_launches": 3 * len(cases),
        "groups": groups, "rtl_cycles": sums, "certified_misses": misses,
        "fixed_vs_muted_counts": deltas,
        "speedup_definition": "sum of muted RTL cycles divided by sum of fixed RTL cycles",
        "muted_over_fixed": f"{ratio:.10f}",
        "cycle_reduction_percent": f"{100 * (1 - 1 / ratio):.8f}",
        "static_minus_fixed_total_cycles": sums["static"] - sums["fixed"],
        "static_minus_fixed_cycle_histogram": dict(sorted(static_deltas.items())),
        "profile_10_targeted_sites": len(sites),
        "targeted_by_support": {
            mask: {"sites": count, "fixed_cycles_each": f, "muted_cycles_each": m,
                   "static_cycles_each": s, "muted_over_fixed": f"{Decimal(m)/f:.10f}"}
            for (mask, f, m, s), count in sorted(values.items())
        },
        "scope": "Matched RTL grid cycles. Excludes host work and reverse repeats. Targeted case mix."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "data" / "records.csv")
    print(json.dumps(compute(parser.parse_args().csv), indent=2, sort_keys=True))
