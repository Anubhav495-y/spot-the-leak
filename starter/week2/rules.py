"""Rule-based checks: they look for leak patterns in the code itself.

Every check is a function that takes two arguments:
    tree:   the script parsed with ast.parse
    source: the script as text
and returns a list of findings. Make each finding with finding(...) below.
Return an empty list when the check finds nothing.

Add every new check to the RULES list at the bottom of this file.
"""
import ast


def finding(type_id, lines, reason):
    """One finding: a leak type, the lines it is on, and a one-sentence reason."""
    return {"type": type_id, "lines": sorted(set(lines)), "reason": reason}


def node_lines(node):
    """Every line a piece of code covers. A call can span several lines."""
    return list(range(node.lineno, node.end_lineno + 1))


def number_value(node):
    """The value of a plain number written in the code, such as -1 or 20. Otherwise None."""
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None  # not a plain number, for example shift(n)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def check_negative_shift(tree, source):
    """future_info: .shift() with a negative number, such as shift(-1).

    Starter version. It also flags shift(-1) when it builds the target, which is
    correct code, so it raises false alarms. Fixing that is your first job.
    """
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "shift"):
            args = list(node.args) + [kw.value for kw in node.keywords if kw.arg == "periods"]
            for arg in args:
                value = number_value(arg)
                if value is not None and value < 0:
                    found.append(finding("future_info", node_lines(node),
                                         f"shift({value}) puts a later row's value on this row"))
    return found


# Your Week 2 checks go here (README, Week 2, Step 3).


RULES = [
    check_negative_shift,
]
