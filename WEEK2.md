# Week 2: Catch leaks with rules and statistics

Part of [Spot the Leak](README.md). The README has the project overview, Week 1 and the ground rules.

**Goal:** by the end of the week, you have a leak checker built from code rules and statistical checks. It reads a folder of scripts and writes its findings in the same format as `labels.json`. You have measured it on your own benchmark and, once, on the other mentees' benchmarks.

**Time:** about 6.5 hours.

**Why this matters:** in Week 3 a small LLM will read the same scripts, and in Week 4 you will compare it with this week's checker, type by type. That comparison is only fair if both write findings in the same format, are scored by the same rule, and are tested on scripts they weren't tuned on.

## Step 1: Learn (about 1 hour)

1. [PRIMER Part 4](PRIMER.md#part-4-tools-for-week-2) (about 40 minutes). Run the code blocks, especially the tricks for writing rules in [§4.1](PRIMER.md#41-reading-code-with-ast).
2. "Green Tree Snakes", page [Meet the Nodes](https://greentreesnakes.readthedocs.io/en/latest/nodes.html). Skim only the nodes you will use: `Call`, `Attribute`, `Name`, `keyword`, `Assign`, `For` and `Constant` (about 20 minutes).

## Step 2: Sync and set up (about 30 minutes)

1. Open your fork on GitHub and click **Sync fork**. This brings in this week's instructions and the starter code in `starter/week2/`.
2. Create a branch named `week2`: in the branch menu on GitHub, type `week2` and create it from `main`. If your Week 1 pull request hasn't been merged yet, create it from `week1` instead, so that it contains your own scripts.
3. Copy the four files from `starter/week2/` into a new `checks/` folder inside your own folder. By the end of the week, your folder will look like this:
   ```
   submissions/<your-github-username>/
     scripts/                      # from Week 1
     labels.json                   # from Week 1
     notes.md                      # from Week 1; you add a Week 2 section
     checks/
       run_checks.py               # runs every check on a folder of scripts: no need to change it
       rules.py                    # rule-based checks: you add to this
       stats_checks.py             # statistical checks: you add to this
       compare.py                  # compares findings with labels: no need to change it
     findings/
       checks/
         own.json                  # what your checker found in your own scripts
         <other-username>.json     # ... and in each other mentee's scripts
   ```
   `findings/checks/` holds what this week's checker found. In Week 3, the LLM's findings will go in `findings/llm/`.

This week you run code on files, so the github.com editor alone isn't enough. Work in one of two ways:
- **In Colab:** clone your fork and work there.
  ```
  !git clone -b week2 https://github.com/<your-github-username>/spot-the-leak
  %cd spot-the-leak
  !cp -r starter/week2 submissions/<your-github-username>/checks    # first time only
  %cd submissions/<your-github-username>/checks
  !python run_checks.py ../scripts ../findings/checks/own.json
  ```
  Edit files in Colab's file browser: double-click a file to open it. Colab forgets everything when the session ends, and it can't push to GitHub without a token. So at the end of every session, download the files you changed and upload them to your fork on github.com: open the right folder on the `week2` branch, then **Add file → Upload files**. For a folder that doesn't exist on GitHub yet, such as `findings/checks/`, use **Add file → Create new file**, type the full path (`findings/checks/own.json`) and paste the file's contents.
- **On your own computer:** clone your fork, run `git checkout week2`, copy the starter folder in your file explorer, and commit and push as usual.

The first run prints how many scripts were checked and flagged. The starter checker already flags `shift(-1)` lines, including correct ones. Fixing that is your first task.

## Step 3: Write rule-based checks (about 2 hours)

Each check is a function in `rules.py`. It takes the parsed code and the source text, and returns a list of findings. `run_checks.py` saves them in the same shape as `labels.json`, with `reason` in place of `note`. Every script gets an entry, with an empty list when nothing is found, and findings of the same type in one script are merged into one. Copy the shape of `check_negative_shift`, and add every new check to the `RULES` list at the bottom of the file. Before you run a new rule on your scripts, test it on a few lines in a string, as in [PRIMER §4.1](PRIMER.md#41-reading-code-with-ast).

Write these checks:

| Check | Type | Flag | Don't flag |
|---|---|---|---|
| Negative shift (in the starter) | `future_info` | `shift(-1)` used in a feature | `shift(-1)` that builds the target, and `signal * ret.shift(-1)` in a backtest ([PRIMER §2.5](PRIMER.md#25-how-a-backtest-works)). The starter flags both, so fix it first |
| Centred window | `future_info` | `rolling(..., center=True)` | `rolling(5)` |
| Back-fill | `future_info` | `.bfill()` or `.fillna(method="bfill")` | `.ffill()` |
| No costs | `zero_costs` | A backtest (a position multiplied by a return) with no cost term, or with a cost, fee or commission set to 0 | A backtest that subtracts a cost |
| One semantic type, your choice | `same_bar_trading` or `preprocessing_before_split` | A signal multiplied by a return with no `shift` on that line; or a `fit` or `fit_transform` on a line before the split, outside a `Pipeline` | `signal.shift(1) * ret`; a `Pipeline` evaluated with cross-validation |

If you have time, add one more: a shuffled `train_test_split` in a script with time-ordered data. You need a way to tell that the data is time-ordered, for example that the script uses `shift`, `rolling`, `pct_change`, dates or `yfinance`. Without that, the rule flags almost every ML script.

Rules for your rules:
- Report the lines you would label for that type ([PRIMER Part 3](PRIMER.md#part-3-the-9-leak-types)). For a call that spans several lines, use `node_lines(node)`.
- Keep each check simple. A rule that catches the common form and misses the odd ones is fine. Every miss is a result for Week 4.
- The semantic rule is expected to be rough. It gives Week 4 a rule to compare with the LLM on a semantic type, which tests our tier guesses.

## Step 4: Write statistical checks (about 1 hour)

A statistical check finds a number in the code (test rows, trades or tries) and compares it with the project thresholds. Put the statistics in the finding's reason, using `margin_of_error` or a luck level ([PRIMER §4.2](PRIMER.md#42-how-sure-is-a-score) and [§4.3](PRIMER.md#43-best-of-many-tries)). Add the checks to `stats_checks.py` and to the `STATS_CHECKS` list.

| Check | Type | How |
|---|---|---|
| Small test set (the starter catches `test_size=20`) | `tiny_eval_set` | Also catch `test_size` given as a fraction when the code shows how many rows there are. Examples are a small built-in dataset (keep a table of their sizes: iris has 150 rows, so `test_size=0.2` leaves 30) or `n_samples=200`. Also catch a test set cut with a slice, such as `iloc[-50:]` |
| Many tries | `best_of_many` | Count how many times the loops run (`loop_size` in PRIMER §4.1; nested loops multiply), or the size of a parameter grid. Flag 20 or more when the code keeps or reports the best: `max(`, a `best_...` variable, or `best_score_`. Add the luck level to the reason. Don't flag `GridSearchCV` on the training data followed by one test score |

If you have time: run the script and count the real number of test rows or trades. This only works for scripts that run without extra files.

## Step 5: Run it on your own benchmark and improve it (about 1 hour)

1. Run the checker, then compare its findings with your labels:
   ```
   python run_checks.py ../scripts ../findings/checks/own.json
   python compare.py ../labels.json ../findings/checks/own.json
   ```
   `compare.py` prints one line per script, then the totals:
   ```
   script_01.py     found preprocessing_before_split
   script_02.py     FALSE ALARM future_info
   script_03.py     found best_of_many; MISSED test_used_for_selection
   ...
   Flaws:   found 6, missed 5, false alarms 2. Lines placed correctly for 5 of the 6 found.
   Scripts: 7 of 10 leaky scripts flagged, 1 of 4 clean scripts flagged.
   ```
   A finding counts as found when its type is labeled in that script. Its lines count as correct when it names at least one labeled line of that type. Everyone uses the same `compare.py`, so everyone's numbers mean the same thing.
2. **Check your labels first.** Your checker may find a real leak that you didn't label. Two common ones: a backtest without costs is also `zero_costs`, and a small built-in dataset is also `tiny_eval_set` ([PRIMER Part 3](PRIMER.md#part-3-the-9-leak-types), type 3). If the checker is right, fix `labels.json` and list each change in `notes.md`. Never change a label just to improve a score.
3. Then improve your checks, using **your own scripts only**. Fix false alarms first: a checker that flags everything is useless. Stop when the remaining misses are things a rule can't see, such as a leak hidden in a helper function, or a column whose meaning gives it away. Write those down for Week 4.

## Step 6: Run it once on the other mentees' benchmarks (about 30 minutes)

Do this at the end, after your checks are final. You don't need the other mentees' folders in your branch. Clone this repo into a separate folder and point your checker at it. In Colab:

```
!git clone https://github.com/Anubhav495-y/spot-the-leak /content/everyone
!python run_checks.py /content/everyone/submissions/<other-username>/scripts ../findings/checks/<other-username>.json
!python compare.py /content/everyone/submissions/<other-username>/labels.json ../findings/checks/<other-username>.json
```

On your own computer, clone it next to your fork, not inside it.

- Run it once for each other mentee. Don't change your checks after seeing these results. If you do change them, report the numbers from before the change too.
- If you think another mentee's label is wrong, don't edit their files. Write it in your `notes.md` under "Suspected label errors": the script, the line and why. Your mentor decides.
- If a mentee's Week 1 work isn't merged yet when you reach this step, skip them and say so in your notes.

## Step 7: Write it up and submit (about 30 minutes)

Add a **Week 2** section to `notes.md` with:
1. A table with one row per benchmark (yours first, then each other mentee's), using the numbers `compare.py` printed:

   | Benchmark | Found | Missed | False alarms | Lines correct | Leaky scripts flagged | Clean scripts flagged |
   |---|---|---|---|---|---|---|
   | own | | | | | | |

2. Which types your checks caught, and which they never caught.
3. Five lines: what rules couldn't catch and why, and the biggest difference between your own benchmark and the others'.
4. The label changes you made in Step 5, and any suspected label errors from Step 6.
5. If an AI tool helped write any of your Week 1 scripts, which scripts and which tool. That is allowed. We need to know because in Week 3 an LLM will read these scripts, and code in its own style may be easier for it.

Then open a pull request from your `week2` branch into this repo's `main`, titled `Week 2: <your-github-username>`, the same way as in [Week 1, Step 6](README.md#step-6-submit-about-15-minutes). The checker in this pull request is the version Week 4 compares. If you improve it later, keep these numbers too.

## Week 2 deliverable

A pull request titled `Week 2: <your-github-username>`, opened by the end of the week, that adds:
- `checks/`, with at least the 5 checks from Step 3 in `rules.py`, the 2 from Step 4 in `stats_checks.py`, and `run_checks.py` and `compare.py` unchanged
- `findings/checks/own.json`, and a `findings/checks/<other-username>.json` for each other mentee whose benchmark was merged
- the Week 2 section of `notes.md`, and any label fixes in `labels.json`
