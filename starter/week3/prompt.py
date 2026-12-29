"""The prompt the LLM reads for each script. This is the file you improve this week.

run_llm.py calls build_messages(source) once for each script, and sends the
messages to the model. The model's reply must be JSON in the shape INSTRUCTIONS asks for.

Rules (WEEK3.md, Step 5):
- Change PROMPT_VERSION every time you change the prompt, and log each version's scores.
- Never put a benchmark script, or part of one, in the prompt. That includes your own:
  the model would then be scored on code it was shown the answer for. Write new examples.
- Describe the leak types, not your scripts. Don't mention your scripts' variable
  names, columns or datasets.
"""
import json

PROMPT_VERSION = "v1"

# The starter prompt is the one from PRIMER 5.2: one line for each type.
TYPES = """\
- future_info: uses values from later in time
- zero_costs: a backtest ignores trading costs
- tiny_eval_set: the score is measured on too little data
- best_of_many: many tries, and only the best is reported
- test_used_for_selection: the test score is used to make a choice
- preprocessing_before_split: a fitted step sees the test rows
- target_leakage: a feature carries the answer
- group_leakage: the same person or group is in train and test
- same_bar_trading: a backtest trades on the bar that made the signal"""

INSTRUCTIONS = """You are reviewing Python code for evaluation mistakes.
The possible types are:
""" + TYPES + """

Reply with JSON only, in this format:
{"flaws": [{"type": "<one of the types>", "lines": [<line numbers>], "reason": "<one sentence>"}]}
If the code has no flaw, reply {"flaws": []}."""

# Solved examples for few-shot prompting, as (code, answer) pairs. The answer is the
# reply you want, written as a Python dict. Write new short scripts for these: never
# copy a benchmark script, yours included. For example:
#
# EXAMPLES = [
#     ('import pandas as pd\n'
#      'df = pd.DataFrame({"price": [1.0, 2.0, 4.0, 3.0, 5.0]})\n'
#      'df["smooth"] = df["price"].rolling(3, center=True).mean()\n'
#      'X = df[["smooth"]].dropna()\n',
#      {"flaws": [{"type": "future_info", "lines": [3],
#                  "reason": "the centred window averages in the next row's price"}]}),
# ]
EXAMPLES = []


def number_lines(source):
    """Put each line's number in front of it. Models are bad at counting lines."""
    return "\n".join(f"{i:>3}: {line}" for i, line in enumerate(source.splitlines(), start=1))


def code_message(source):
    return "Code (each line starts with its number):\n" + number_lines(source)


def build_messages(source):
    """The chat messages for one script: the instructions, any examples, then the script."""
    messages = [{"role": "system", "content": INSTRUCTIONS}]
    for code, answer in EXAMPLES:
        messages.append({"role": "user", "content": code_message(code)})
        messages.append({"role": "assistant", "content": json.dumps(answer)})
    messages.append({"role": "user", "content": code_message(source)})
    return messages
