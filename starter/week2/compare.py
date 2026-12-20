"""Compare a detector's findings with the labels, script by script.

Usage, from inside your checks/ folder:
    python compare.py ../labels.json ../findings/checks/own.json

Matching rule (the same for everyone, so results can be compared):
- A finding counts as found when its type is labeled in the same script.
- Its lines count as placed correctly when it names at least one labeled line of that type.
- A finding whose type is not labeled in that script is a false alarm.
- A labeled type that no finding has is missed.
"""
import json
import sys

TYPES = {
    "future_info", "zero_costs", "tiny_eval_set", "best_of_many",
    "test_used_for_selection", "preprocessing_before_split",
    "target_leakage", "group_leakage", "same_bar_trading",
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_type(flaws, script, source):
    """Merge one script's flaws into {type: set of lines}, warning about unknown types."""
    merged = {}
    for flaw in flaws:
        if flaw["type"] not in TYPES:
            print(f"  warning: {source} uses an unknown type '{flaw['type']}' in {script}")
        merged.setdefault(flaw["type"], set()).update(flaw.get("lines", []))
    return merged


def main(labels_path, findings_path):
    labels = load(labels_path)
    findings = load(findings_path)
    for script in sorted(set(findings) - set(labels)):
        print(f"  warning: {script} has findings but no labels, so it is ignored")

    found = missed = false_alarms = lines_ok = 0
    leaky = leaky_flagged = clean = clean_flagged = 0
    for script in sorted(labels):
        if script not in findings:
            print(f"  warning: {script} has labels but no findings entry (was it checked?)")
        want = by_type(labels[script]["flaws"], script, "labels")
        got = by_type(findings.get(script, {"flaws": []})["flaws"], script, "findings")

        parts = []
        for t in sorted(want.keys() & got.keys()):
            ok = bool(want[t] & got[t])
            lines_ok += ok
            parts.append(f"found {t}" + ("" if ok else " (wrong lines)"))
        for t in sorted(want.keys() - got.keys()):
            parts.append(f"MISSED {t}")
        for t in sorted(got.keys() - want.keys()):
            parts.append(f"FALSE ALARM {t}")
        found += len(want.keys() & got.keys())
        missed += len(want.keys() - got.keys())
        false_alarms += len(got.keys() - want.keys())

        if want:
            leaky += 1
            leaky_flagged += bool(got)
        else:
            clean += 1
            clean_flagged += bool(got)
            if not got:
                parts.append("clean, nothing found")
        print(f"{script:<16} " + "; ".join(parts))

    print()
    print(f"Flaws:   found {found}, missed {missed}, false alarms {false_alarms}. "
          f"Lines placed correctly for {lines_ok} of the {found} found.")
    print(f"Scripts: {leaky_flagged} of {leaky} leaky scripts flagged, "
          f"{clean_flagged} of {clean} clean scripts flagged.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python compare.py <labels.json> <findings.json>")
    main(sys.argv[1], sys.argv[2])
