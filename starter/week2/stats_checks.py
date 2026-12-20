"""Statistical checks: they find a number in the code (test rows, trades or tries)
and compare it with the project thresholds. PRIMER Part 4 explains the thresholds.

The checks work the same way as in rules.py: each takes (tree, source) and
returns a list of findings. Add every new check to STATS_CHECKS at the bottom.
"""
import ast
import math

from rules import finding, node_lines, number_value

MIN_TEST_ROWS = 100  # tiny_eval_set: fewer test rows than this
MIN_TRADES = 30      # tiny_eval_set: fewer trades than this
MIN_TRIES = 20       # best_of_many: the best of this many tries or more


def margin_of_error(accuracy, n):
    """Rough 95% margin of error for an accuracy measured on n rows (PRIMER 4.2)."""
    return 2 * math.sqrt(accuracy * (1 - accuracy) / n)


def check_small_test_size(tree, source):
    """tiny_eval_set: test_size written as a whole number below 100, such as test_size=20."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg != "test_size":
                    continue
                value = number_value(kw.value)
                if isinstance(value, int) and 0 < value < MIN_TEST_ROWS:
                    points = 100 * margin_of_error(0.8, value)
                    found.append(finding("tiny_eval_set", node_lines(node),
                                         f"only {value} test rows: an 80% score could be "
                                         f"off by about {points:.0f} points"))
    return found


# Your Week 2 checks go here (README, Week 2, Step 4).


STATS_CHECKS = [
    check_small_test_size,
]
