"""Run every check on a folder of scripts and save the findings as JSON.

Usage, from inside your checks/ folder:
    python run_checks.py ../scripts ../findings/own.json

You shouldn't need to change this file. Write your checks in rules.py and
stats_checks.py, and add each one to the list at the bottom of its file.
"""
import ast
import json
import sys
from pathlib import Path

from rules import RULES
from stats_checks import STATS_CHECKS

CHECKS = RULES + STATS_CHECKS


def check_source(source, script_name=""):
    """Run every check on one script. Return its findings, one per leak type."""
    tree = ast.parse(source)
    merged = {}
    for check in CHECKS:
        try:
            findings = check(tree, source)
        except Exception as err:  # one broken check shouldn't stop the whole run
            print(f"{script_name}: {check.__name__} crashed: {err!r}")
            continue
        for f in findings:
            if f["type"] in merged:  # two checks found the same type: merge them
                m = merged[f["type"]]
                m["lines"] = sorted(set(m["lines"]) | set(f["lines"]))
                m["reason"] += "; " + f["reason"]
            else:
                merged[f["type"]] = {"type": f["type"],
                                     "lines": sorted(set(f["lines"])),
                                     "reason": f["reason"]}
    return list(merged.values())


def main(folder, out_path):
    scripts = sorted(Path(folder).glob("*.py"))
    if not scripts:
        sys.exit(f"No .py files found in {folder}")
    results = {}
    for path in scripts:
        try:
            findings = check_source(path.read_text(encoding="utf-8"), path.name)
        except SyntaxError as err:
            print(f"{path.name}: could not parse it ({err}), so no findings")
            findings = []
        results[path.name] = {"flaws": findings}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    flagged = sum(1 for r in results.values() if r["flaws"])
    print(f"{len(results)} scripts checked, {flagged} flagged. Saved to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python run_checks.py <scripts_folder> <output.json>")
    main(sys.argv[1], sys.argv[2])
