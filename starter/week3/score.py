"""Score a detector: precision, recall and F1 for each leak type and each tier.

Usage, from inside your llm/ folder:
    python score.py ../labels.json ../findings/llm/own.json
    python score.py ../labels.json ../findings/checks/own.json      # the Week 2 checker

To pool several benchmarks into one score, give more pairs of files, labels first:
    python score.py A/labels.json ../findings/llm/A.json B/labels.json ../findings/llm/B.json

The matching rule is the same as in compare.py (WEEK2.md, Step 5):
- A finding is a true positive (TP) when its type is labeled in the same script.
- It is a false positive (FP), a false alarm, when its type is not labeled there.
- A labeled type that no finding has is a false negative (FN), a miss.
- A true positive's lines are correct when it names at least one labeled line of that type.

Your job: fill in precision, recall and f1 below (WEEK3.md, Step 3). Every run
first tests them on the example in PRIMER 5.1, and stops if they are wrong.
"""
import json
import sys

TIERS = {
    "future_info": "syntactic",
    "zero_costs": "syntactic",
    "tiny_eval_set": "statistical",
    "best_of_many": "statistical",
    "test_used_for_selection": "semantic",
    "preprocessing_before_split": "semantic",
    "target_leakage": "semantic",
    "group_leakage": "semantic",
    "same_bar_trading": "semantic",
}


def precision(tp, fp):
    """Of everything flagged, the share that was really a leak.

    Return None when nothing was flagged (tp + fp == 0): then precision is undefined.
    """
    raise NotImplementedError("fill in precision() in score.py (WEEK3.md, Step 3)")


def recall(tp, fn):
    """Of all real leaks, the share that was found.

    Return None when there was nothing to find (tp + fn == 0): then recall is undefined.
    """
    raise NotImplementedError("fill in recall() in score.py (WEEK3.md, Step 3)")


def f1(p, r):
    """One number that balances precision p and recall r.

    Return None when p or r is None, and 0 when both are 0.
    """
    raise NotImplementedError("fill in f1() in score.py (WEEK3.md, Step 3)")


def test_formulas():
    """Check the three formulas on the example in PRIMER 5.1, and on the edge cases."""
    def close(a, b):
        return a is not None and abs(a - b) < 1e-6

    try:
        checks = [
            ("precision(7, 2) should be 7/9", close(precision(7, 2), 7 / 9)),
            ("recall(7, 3) should be 0.7", close(recall(7, 3), 0.7)),
            ("f1(7/9, 0.7) should be about 0.737", close(f1(7 / 9, 0.7), 0.7368421)),
            ("precision(0, 3) should be 0", close(precision(0, 3), 0)),
            ("precision(0, 0) should be None", precision(0, 0) is None),
            ("recall(0, 0) should be None", recall(0, 0) is None),
            ("f1(0, 0) should be 0", close(f1(0, 0), 0)),
            ("f1(None, 0.5) should be None", f1(None, 0.5) is None),
        ]
    except NotImplementedError as err:
        sys.exit(f"First {err}.")
    wrong = [name for name, ok in checks if not ok]
    if wrong:
        sys.exit("Your formulas are not right yet:\n  " + "\n  ".join(wrong))


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_type(flaws):
    """Merge one script's flaws into {type: set of lines}."""
    merged = {}
    for flaw in flaws:
        merged.setdefault(flaw["type"], set()).update(flaw.get("lines", []))
    return merged


def add_benchmark(labels, findings, labels_path, per_type, scripts):
    """Add one benchmark's counts to per_type and scripts."""
    for script in sorted(set(findings) - set(labels)):
        print(f"  warning: {script} has findings but no labels in {labels_path}, so it is ignored")
    for script in sorted(labels):
        if script not in findings:
            print(f"  warning: {script} has labels but no findings entry (was it checked?)")
        want = by_type(labels[script]["flaws"])
        got = by_type(findings.get(script, {"flaws": []})["flaws"])
        for t in want.keys() | got.keys():
            c = per_type.setdefault(t, {"tp": 0, "fp": 0, "fn": 0, "lines_ok": 0})
            if t in want and t in got:
                c["tp"] += 1
                c["lines_ok"] += bool(want[t] & got[t])
            elif t in got:
                c["fp"] += 1
            else:
                c["fn"] += 1
        kind = "leaky" if want else "clean"
        scripts[kind] += 1
        scripts[kind + "_flagged"] += bool(got)


def share(num, den, value):
    """Show a share with its counts, such as '7/9 (78%)', or '-' when it is undefined."""
    return "-" if value is None else f"{num}/{den} ({value:.0%})"


def row(name, tier, c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p, r = precision(tp, fp), recall(tp, fn)
    f = f1(p, r)
    f_text = "-" if f is None else f"{f:.2f}"
    lines_text = f"{c['lines_ok']}/{tp}" if tp else "-"
    return (f"{name:<28} {tier:<12} {tp:>3} {fp:>3} {fn:>3}   "
            f"{share(tp, tp + fp, p):<12} {share(tp, tp + fn, r):<12} {f_text:>5}   {lines_text}")


def total(counts):
    return {k: sum(c[k] for c in counts) for k in ("tp", "fp", "fn", "lines_ok")}


def main(paths):
    test_formulas()
    per_type = {}
    scripts = {"leaky": 0, "leaky_flagged": 0, "clean": 0, "clean_flagged": 0}
    for labels_path, findings_path in zip(paths[::2], paths[1::2]):
        add_benchmark(load(labels_path), load(findings_path), labels_path, per_type, scripts)

    n = scripts["leaky"] + scripts["clean"]
    print(f"{len(paths) // 2} benchmark(s), {n} scripts: {scripts['leaky']} leaky, {scripts['clean']} clean")
    print()
    print(f"{'Type':<28} {'Tier':<12} {'TP':>3} {'FP':>3} {'FN':>3}   "
          f"{'Precision':<12} {'Recall':<12} {'F1':>5}   Lines correct")
    for t in TIERS:
        if t in per_type:
            print(row(t, TIERS[t], per_type[t]))
    for t in sorted(per_type.keys() - TIERS.keys()):
        print(row(t, "unknown", per_type[t]))
    print()
    for tier in ("syntactic", "statistical", "semantic"):
        counts = [c for t, c in per_type.items() if TIERS.get(t) == tier]
        print(row(f"Tier: {tier}", "", total(counts)))
    print(row("All types", "", total(per_type.values())))
    print()
    leaky, clean = scripts["leaky"], scripts["clean"]
    missed, alarms = leaky - scripts["leaky_flagged"], scripts["clean_flagged"]
    print(f"Leaky scripts flagged: {scripts['leaky_flagged']}/{leaky}. "
          f"Miss rate: {share(missed, leaky, missed / leaky if leaky else None)}")
    print(f"Clean scripts flagged: {alarms}/{clean}. "
          f"False-alarm rate: {share(alarms, clean, alarms / clean if clean else None)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or len(args) % 2:
        sys.exit("Usage: python score.py <labels.json> <findings.json> [<labels.json> <findings.json> ...]")
    main(args)
