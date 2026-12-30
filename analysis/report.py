"""Build a claim-level report from the validated r11 records. Python 3.9+."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parent
if not __debug__:
    raise SystemExit("Use Python without -O.")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_bytes())


def chip():
    folder = ROOT / "controller"
    costs = {r["name"]: r for r in rows(folder / "mapped.csv")}
    for entry in (folder / "hardware.sha").read_text().splitlines():
        digest, name = entry.split()
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    for name in ("mapped.csv", "proofs.csv"):
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == read(folder/"manifest.json")["hashes"][name]
    assert Counter((r["negative"], r["rc"]) for r in rows(folder/"proofs.csv")) == {("0","0"):10, ("1","1"):3}
    show = {}
    for name in ("direct6", "static11_case", "one_location"):
        r = costs[name]
        assert float(r["tns_20"]) == 0 and float(r["hold_ns"]) > 0 and float(r["setup_ns_20"]) > 0
        show[name] = {k:float(r[k]) for k in ("area_um2", "setup_ns_20", "hold_ns")}
    growth = show["one_location"]["area_um2"] / show["static11_case"]["area_um2"] - 1
    assert round(growth * 100, 2) == 14.91
    return dict(slices=show, area_increase=growth, scope="Archived SKY130 HD isolated controllers at 20 ns")


def diagnostic():
    table = rows(DATA / "slot-replay.csv")
    assert len(table) == 256
    missed = [0, 0]
    outcomes = Counter()
    margins = []
    for i in range(128):
        a, b = table[2*i:2*i+2]
        assert all(a[key] == b[key] for key in ("target","signature","support","word","answer","best") + tuple("y"+str(j) for j in range(6)))
        for j, r in enumerate((a, b)):
            assert [int(r[k]) for k in ("target","signature","variant","pos")] == [i, i, j, 261]
            missed[j] += 100*int(r["grid"]) > 102*int(r["best"])
            assert r["order"] == "".join(sorted("012345", key=lambda d:int(r["grant"+d])))
        delta = int(a["grid"]) - int(b["grid"])
        outcomes["faster" if delta > 0 else "tie" if not delta else "slower"] += 1
        if a["word"] in ("0","3","7"):
            assert delta > 0 and b["order"][1] == "2"
            margins.append(int(b["next_grant"]) - int(b["paid"]))
    assert missed == [76,0] and outcomes == {"faster":76,"tie":52} and set(margins) == {396}
    return dict(pairs=len(table)//2, misses_before_after=missed, outcomes=outcomes, margin_ticks=min(margins))


def main(out):
    report = read(out / "application.json")
    a = report["application"]
    gain = a["improved_sites"]
    app = DATA / "application"
    t = a["ticks"]
    per_image = rows(app / "images.csv")
    assert [int(r["image"]) for r in per_image] == list(range(10000))
    assert all(int(r["fixed"]) == int(r["static"]) <= int(r["muted"]) for r in per_image)
    for arm in t:
        assert sum(int(r[arm]) for r in per_image) == t[arm]
    fast = sum(int(r["fixed"]) < int(r["muted"]) for r in per_image)
    assert fast == 7415 and a["correct"] == 9630
    total_sites = gain["sites"] + gain["tied"]
    assert gain["sites"] == 20106 and total_sites == 240000
    saved = t["muted"] - t["fixed"]
    assert saved == gain["muted"] - gain["fixed"] == 33734426
    potential = t["muted"] - sum(int(r["lo"]) for r in per_image)
    bounds = read(DATA / "static-fit.json")
    assert potential == 34918300 and abs(saved / potential - bounds["captured_savings_lower"]) < 1e-12
    assert a["image_misses"] == {"muted":1626, "fixed":0, "static":0}
    assert a["image_unresolved"] == {"muted":52, "fixed":0, "static":0}
    comparison = read(app / "e3-comparison.json")
    assert all(x["mismatched_bytes"] == 0 and x["equal_bytes"] == 410000 for x in comparison["arms"].values())
    a.update(faster_images=fast, potential_savings_upper=potential, savings_share_lower=saved/potential,
             sites=total_sites, correct_fraction=a["correct"]/a["images"])
    report["controller"] = chip()
    report["two_slot_diagnostic"] = d = diagnostic()
    runs = read(DATA / "transfer.json")
    report["mnasnet"] = {}
    for k in ("single_uncached","single_cached","dual_uncached","dual_cached"):
        r = runs[k]
        assert r["reply_static_grid"]["n"] == 57600
        report["mnasnet"][k] = dict(sites=57600, reply_minus_static=r["reply_static_grid"]["delta"],
            reply_misses=r["reply_best"]["over"], static_misses=r["static_best"]["over"])
    primary = report["mnasnet"]["dual_uncached"]
    assert primary["reply_misses"] == 52868 and primary["static_misses"] == 0
    directed = read(out / "directed.json")
    assert directed["cases"] == 3068 and directed["certified_misses"]["muted"] == 511
    report["directed"] = directed
    results = {(r["owner"]+">"+r["neighbor"]):int(r["messages"]) for r in rows(DATA / "fixed.csv") if int(r["weight"]) == 4}
    directions = {r["directions"]:int(r["minimum"]) for r in rows(DATA / "directions.csv") if r["count"] == "1"}
    assert directions == results and sorted(k for k,v in results.items() if v == 8) == ["2>1","3>4"]
    report["one_detector_rows"] = results
    validation = read(ROOT/"cnn/validation/summary.json")
    report["same_simulator_validation"] = validation
    c = report["course"]
    pcg = c["pcg"]["fused"]
    sim = c["simulation"]
    same_output = validation["tile_native_over_overlap_with_logits"]
    assert round(same_output, 2) == 18.59
    assert [validation["cycles"][i] for i in ["tile_native","overlap","serial"]] == [sim["historical_cycles"],sim["overlap"],sim["serial"]]
    rtl = c["original_rtl"]
    times = c["placement_s"]
    assert round(pcg["vs_original"],3)==1.959 and pcg["faster"]==3
    assert round(sim["historical_ratio"],2)==23.83 and round(sim["ratio"],3)==1.437
    assert round(rtl["ratio"],3)==1.134
    e3 = read(out / "e3-output.json")
    assert e3["ticks"] == rtl["ticks"] and e3["correct"] == a["correct"]
    report["grid_output"] = e3
    checks = read(out / "training-and-area.json")
    report["training_and_area"] = checks
    train, test, area = (checks[k] for k in ("train","test_bounds","area_change_percent"))
    report["source"] = "Recomputed from archived r11 records. Fresh simulation has separate logs."
    (out / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = f"""# SCOPE r11 reproduction

Recalculation from archived observations. Each speedup is baseline cost divided by the comparison cost. The tests below use different baselines and cannot be multiplied.

## Single-core convolution, H3 stress trace

| Population | Muted feedback | Three-bit SCOPE | Speedup |
|---|---:|---:|---:|
| {gain['sites']:,} faster sites ({gain['share']:.2%}) | {gain['muted']:,} ticks | {gain['fixed']:,} ticks | **{gain['speedup']:.4f}×** |
| All {total_sites:,} sites | {t['muted']:,} ticks | {t['fixed']:,} ticks | **{a['muted_over_fixed']:.4f}×** |

The other {gain['tied']:,} sites tied. The four-bit static controller matched SCOPE at every site. Convolution was faster on {fast:,} of {a['images']:,} images. Muted feedback missed {a['image_misses']['muted']:,} image deadlines, with {a['image_unresolved']['muted']} unresolved. SCOPE missed none and left none unresolved.

SCOPE saved {saved:,} ticks out of an upper bound of {potential:,} ticks. The guaranteed share is at least 96.60%. The archived classifier matches all 100,000 reference scores with {a['correct']:,} labels correct ({a['correct_fraction']:.2%}). The H3 totals exclude host classification and reverse-order checks.

## A static alternative fitted on training images

We enumerated {train['candidates']:,} eight-row tables using only the {checks['input_sites']:,} training sites. The unique minimum had {train['train_misses']} training misses. With the rows frozen, the H3 timing bounds certify {test['late_sites']} late test sites across {test['affected_images']} images. All {test['certified_images']:,} image budgets pass. This is a calculation from timing bounds. The three-arm RTL comparison above uses a separate four-bit static controller.

## Limits and controls

- Of ten adjacent directions, only 2→1 and 3→4 require eight entries at weight four. The one-slot bound assumes six windows and the stated service model.
- The separate {directed['cases']:,}-triple stress panel has {directed['certified_misses']['muted']} muted misses and {float(directed['muted_over_fixed']):.3f}× aggregate speedup. Some individual launches slow down.
- MnasNet, two uncached slots. The original reply policy misses {primary['reply_misses']:,} of {primary['sites']:,} primary sites. Static misses {primary['static_misses']}. On a separate {d['pairs']}-signature diagnostic at one coordinate, realignment reduces misses from {d['misses_before_after'][0]} to {d['misses_before_after'][1]} with {d['margin_ticks']} ticks of margin. The latter is a post hoc diagnostic.
- The three-bit controller occupies {report['controller']['area_increase']:.2%} more area than static in isolated SKY130 HD synthesis. With 24 queue entries the area change relative to four-bit static is {area['field_24_vs_static11_case']:+.2f}% for packed hints and {area['readback8_24_vs_static11_case']:+.2f}% for one byte per hint. These are isolated synthesis results.

## Other comparisons

| Experiment | Baseline → alternative | Result |
|---|---|---:|
| Matched CNN simulation | Serial → overlap, B16 | {sim['ratio']:.3f}× |
| Historical simulation | Tiled → B16, different output writes and binaries | {sim['historical_ratio']:.2f}× |
| 16-NSM CNN RTL | {rtl['ticks'][0]:,} → {rtl['ticks'][-1]:,} cycles | {rtl['ratio']:.3f}× |
| Offline PCG | Original CUDA → graph with fusion, median of ten paired ratios | {pcg['vs_original']:.3f}× |
| Offline PCG | CPU → fused CUDA, GPU faster on {pcg['faster']}/10 systems | {pcg['vs_cpu']:.3f}× |
| Integrated placement | CPU / CUDA without graph / CUDA with graph, one seed | {times['ext-cpu']:.2f} / {times['fold']:.2f} / {times['graph']:.2f} s |

The archived 16-NSM run has {e3['predictions']:,} predictions and {e3['finite_logits']:,} finite scores. Every prediction matches the largest score. Asynchronous loads with the barrier retained gave {e3['async_vs_blocking_serial']:.3f}×. Removing the barrier under asynchronous loads gave another {e3['overlap_vs_serial_async']:.3f}×. Together they saved {e3['reduction_percent']:.2f}% of cycles. Removing the barrier saved {e3['saved_blocking']:,} cycles with blocking loads and {e3['saved_async']:,} with asynchronous loads.

A separate validation on 30 December 2026 used a single rebuilt simulator binary. The tiled kernel and prediction-only B16 reproduced the historical cycle totals. Requiring both kernels to store all logits gives {validation['cycles']['tile_native']:,} / {validation['cycles']['overlap_logits']:,} = **{same_output:.2f}×**. This is a supplementary implementation comparison. It does not measure SCOPE.

The offline solver result is specific to PCG. The integrated BiCGSTAB comparison favored the CPU. See results.json for exact counts, all four transfer configurations and timings.
"""
    (out / "REPORT.md").write_text(md, encoding="utf-8")
    print(f"PASS {a['correct']}/10000 correct, {gain['sites']} faster sites, {gain['speedup']:.4f}x on those sites, {a['muted_over_fixed']:.4f}x over all sites")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
