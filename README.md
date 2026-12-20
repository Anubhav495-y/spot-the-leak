# Spot the Leak: Building an AI Auditor for ML Evaluation Code
 
**WiDS 6.0 | Guided Project | Python only | Free tools only (Colab / Kaggle) | About 28 hours over 4 weeks**
 
A model that scores 99% in a notebook can fail in real life. Often the reason is **leakage**: a hidden mistake in the evaluation code that lets the model see information it should not have.
 
In this project you will build a leak detector for ML and time-series code, using three methods (rules, statistics and a small open LLM), and measure where each one works and where it fails.

> **New to leakage, time series or trading?** [PRIMER.md](PRIMER.md) starts with a recap of ML basics and the key ML concepts you need for this project, then covers everything else. Each week below says which part of it to read, and the reading time is included in the weekly hours.

> **Current week: [Week 2](#week-2-catch-leaks-with-rules-and-statistics).** Week 1 is kept above it for reference.
 
---
 
## Week 1: Understand leakage and build a mini benchmark
 
**Goal:** by the end of the week, you have submitted 12-14 short scripts in your own folder, `submissions/<your-github-username>/`. Each script contains one or more known leaks, or none at all. A `labels.json` file says which is which.
 
**Time:** about 9 hours.

**Why this matters:** in Week 2 you will test your checks on other mentees' scripts as well as your own. After the Week 1 deadline, everyone's scripts are in `submissions/`. Checks tested only on your own scripts learn your habits instead of the leaks. So write scripts that someone else can read, and don't give the answers away.
 
### Step 1: Learn (about 3.5 hours)
 
Read in this order:
 
1. [PRIMER.md](PRIMER.md), Parts 1-3 (about 2 hours). Run the code blocks as you go.
2. scikit-learn guide, "Common pitfalls and recommended practices" (read the data leakage section, about 20 minutes): https://scikit-learn.org/stable/common_pitfalls.html
3. Kaggle Learn, "Intermediate Machine Learning", lesson [Data Leakage](https://www.kaggle.com/code/alexisbcook/data-leakage) (about 30 minutes)
4. Kapoor & Narayanan, "Leakage and the Reproducibility Crisis in ML-based Science" (read the abstract and the taxonomy of leakage types, skip the rest; about 30 minutes): https://arxiv.org/abs/2207.07048. [PRIMER §3.6](PRIMER.md#36-how-our-types-match-the-week-1-reading) matches their types to ours.

### Step 2: Fork this repo and set up (about 30 minutes)
 
You work in your own copy of this repo (a **fork**) and hand in your work each week through a **pull request** (Step 6).

1. Create free accounts on GitHub, and on Google (for Colab) or Kaggle (for notebooks). Send your GitHub username to your mentor, so they can match your folder to you.
2. Click **Fork** at the top right of this repo's GitHub page. This makes your own copy at `github.com/<your-github-username>/spot-the-leak`.
3. In your fork, create a branch named `week1`. Put all your work in a folder named after your GitHub username:
   ```
   spot-the-leak/                  # your fork
     README.md                     # project instructions: do not edit
     PRIMER.md                     # background reading: do not edit
     starter/                      # starter code for later weeks: copy it, don't edit it
     submissions/
       <your-github-username>/     # your folder: the only place you change anything
         scripts/                  # your 12-14 scripts: script_01.py, script_02.py, ...
         labels.json               # the answer key
         notes.md                  # your before/after scores and notes
   ```
   - **On github.com:** in your fork, use **Add file → Create new file** and type `submissions/<your-github-username>/scripts/script_01.py` as the name. This creates the folders too. When you commit the first file, choose **Create a new branch** and name it `week1`. GitHub may then offer to open a pull request: you can do that now or in Step 6. Before adding each later file, pick `week1` in the branch menu.
   - **On your computer:** clone your fork, run `git checkout -b week1`, and add your files.
4. Commit and push as you work, not only at the end.

To run a script in Colab, paste it into a cell, or upload the file and run `!python script_01.py`.
 
### Step 3: Write the scripts (about 3.5 hours)
 
Write one short script (15-30 lines, Python only) for each of the 9 leak types below. Then write 3-5 clean scripts with no leak, so that about a quarter of your benchmark is clean. Use small public datasets such as scikit-learn's built-in ones, or a price series you download with `yfinance` ([PRIMER §2.8](PRIMER.md#28-getting-real-price-data)).

The tier is our guess about which method should catch each type. **Syntactic** leaks are visible in the code text, so simple rules should win. **Statistical** leaks look fine in the code, but the reported number can't be trusted, so math checks should win. **Semantic** leaks need an understanding of what the data means, and this is where the LLM has to prove itself. Part of the project is testing these guesses.
 
| # | Type ID | Tier | What it looks like |
|---|---------|------|--------------------|
| 1 | `future_info` | Syntactic | A feature built with `shift(-1)`, `rolling(..., center=True)` or `bfill()`, or a random split on time-ordered rows |
| 2 | `zero_costs` | Syntactic | A trading backtest with no transaction costs, or with costs set to 0 |
| 3 | `tiny_eval_set` | Statistical | "95% accuracy" measured on 20 rows, or a strategy judged on 12 trades. Label it below 100 test rows or below 30 trades |
| 4 | `best_of_many` | Statistical | Loop over 200 settings, seeds or strategies, and report only the best score. Label it at 20 or more tries |
| 5 | `test_used_for_selection` | Semantic | Hyperparameters, features, a threshold or the model chosen by looking at the test score |
| 6 | `preprocessing_before_split` | Semantic | A scaler, imputer, PCA or feature selection (such as `SelectKBest`) fitted on all rows, often hidden in a helper function |
| 7 | `target_leakage` | Semantic | A feature that is built from, or only known after, the answer |
| 8 | `group_leakage` | Semantic | The same user or patient appears in both train and test |
| 9 | `same_bar_trading` | Semantic | A backtest that trades on the close of the same bar that produced the signal |

[PRIMER Part 3](PRIMER.md#part-3-the-9-leak-types) explains each type with a leaky example and a fix.

**When two types seem to fit:**
- **`test_used_for_selection` or `best_of_many`?** The first means the test set influenced any choice, even a single comparison. The second means the reported number is the best of 20 or more tries, on any data. A loop over 200 settings that reports the best test score is both: label both.
- **`future_info` or `target_leakage`?** The first takes values from later rows: shifting, centred rolling windows, or a random split of time-ordered rows. The second is a column that carries the answer. A leak through `shift(-1)` is always `future_info`, even when the shifted column is the target.
- **`future_info` or `same_bar_trading`?** `same_bar_trading` is only for the backtest step that multiplies the position by the return. A future value used in a feature is `future_info`.
 
Rules for writing scripts:
- Make the leak realistic. Hide some of them inside a helper function.
- Vary the style: different variable names, different libraries (pandas, scikit-learn, PyTorch), comments or no comments.
- Include 3-4 scripts that are trading backtests. Types 2 and 9 need one each. The rest should be normal ML code.
- A script may contain more than one leak.
- Every script must run without errors in Colab.
- Don't give the answer away. Name the files `script_01.py`, `script_02.py` and so on, with the clean ones mixed in among the others. Don't use names or comments like `leaky_feature` or `# bug here`.
- At least 2 of your clean scripts should look suspicious but be correct, for example `shift(-1)` used only to build the target, or a scaler inside a `Pipeline`. They test whether a detector raises false alarms, which matters as much as catching leaks: a detector that flags everything is useless. [PRIMER §3.4](PRIMER.md#34-clean-scripts-that-look-leaky) has more ideas.

### Step 4: Label them (about 30 minutes)
 
Write `labels.json` last, after your scripts are final. Use this format:
 
```json
{
  "script_01.py": {
    "flaws": [
      {"type": "preprocessing_before_split", "lines": [9, 14], "note": "helper on line 9 fits StandardScaler on all rows; it is called on line 14, before the split"}
    ]
  },
  "script_02.py": {
    "flaws": []
  }
}
```

Labeling rules:
- `type` must be one of the 9 type IDs, spelled exactly as in the table.
- Count lines from 1, as your editor shows them.
- List every line that is part of the leak. If the leak is inside a helper function, list the line inside the helper and the line that calls it. [PRIMER Part 3](PRIMER.md#part-3-the-9-leak-types) says which lines to label for each type.
- In Week 3, a detector's finding counts as correctly placed if it names at least one of your lines. That's why you list them all.
- Any edit above a leak shifts its line number. If you change a script after labeling it, check its labels again.
- Check that the file is valid JSON: `python -c "import json; json.load(open('submissions/<your-github-username>/labels.json'))"`.
 
### Step 5: See the effect (about 30 minutes)
 
Pick two of your scripts. Run the leaky version and the fixed version. Write down both scores in `notes.md`. If the leaky version does not score higher, find out why. Some leaks change the score a lot and others barely change it ([PRIMER §1.4](PRIMER.md#14-everything-that-is-fitted-counts) shows one of each). A small change is still a leak.

### Step 6: Submit (about 15 minutes)

1. Check that every file you added or changed is inside `submissions/<your-github-username>/`.
2. Open your fork on GitHub, switch to the `week1` branch, and click **Contribute → Open pull request**.
3. Check that the pull request goes from your fork's `week1` branch into this repo's `main` branch. Title it `Week 1: <your-github-username>`.
4. Open it by the end of the week. To fix something after that, push more commits to `week1`: the pull request updates by itself. Don't open a second one.

Mentors merge all Week 1 pull requests together after the deadline. After that, everyone's benchmark is in `submissions/`.

**At the start of every later week:** open your fork on GitHub and click **Sync fork**. This brings in the new instructions and everyone's merged work. Then create that week's branch (`week2`, `week3`, ...) from your synced `main`, and submit it the same way. Because you only change your own folder, syncing won't cause conflicts.
 
### Week 1 deliverable

A pull request titled `Week 1: <your-github-username>`, opened by the end of the week, that adds:
- 12-14 scripts in `submissions/<your-github-username>/scripts/`, and a `labels.json`
- `notes.md` with the two before/after scores from Step 5, and 5 lines: which leak was hardest to write, and what surprised you. Also note any flaws you found that are not among the 9 types ([PRIMER §3.5](PRIMER.md#35-flaws-outside-our-list)).

---

## Week 2: Catch leaks with rules and statistics

**Goal:** by the end of the week, you have a leak checker built from code rules and statistical checks. It reads a folder of scripts and writes its findings in the same format as `labels.json`. You have measured it on your own benchmark and, once, on the other mentees' benchmarks.

**Time:** about 6.5 hours.

**Why this matters:** in Week 3 a small LLM will read the same scripts, and in Week 4 you will compare it with this week's checker, type by type. That comparison is only fair if both write findings in the same format, are scored by the same rule, and are tested on scripts they weren't tuned on.

### Step 1: Learn (about 1 hour)

1. [PRIMER Part 4](PRIMER.md#part-4-tools-for-week-2) (about 40 minutes). Run the code blocks, especially the tricks for writing rules in [§4.1](PRIMER.md#41-reading-code-with-ast).
2. "Green Tree Snakes", page [Meet the Nodes](https://greentreesnakes.readthedocs.io/en/latest/nodes.html). Skim only the nodes you will use: `Call`, `Attribute`, `Name`, `keyword`, `Assign`, `For` and `Constant` (about 20 minutes).

### Step 2: Sync and set up (about 30 minutes)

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

### Step 3: Write rule-based checks (about 2 hours)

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

### Step 4: Write statistical checks (about 1 hour)

A statistical check finds a number in the code (test rows, trades or tries) and compares it with the project thresholds. Put the statistics in the finding's reason, using `margin_of_error` or a luck level ([PRIMER §4.2](PRIMER.md#42-how-sure-is-a-score) and [§4.3](PRIMER.md#43-best-of-many-tries)). Add the checks to `stats_checks.py` and to the `STATS_CHECKS` list.

| Check | Type | How |
|---|---|---|
| Small test set (the starter catches `test_size=20`) | `tiny_eval_set` | Also catch `test_size` given as a fraction when the code shows how many rows there are. Examples are a small built-in dataset (keep a table of their sizes: iris has 150 rows, so `test_size=0.2` leaves 30) or `n_samples=200`. Also catch a test set cut with a slice, such as `iloc[-50:]` |
| Many tries | `best_of_many` | Count how many times the loops run (`loop_size` in PRIMER §4.1; nested loops multiply), or the size of a parameter grid. Flag 20 or more when the code keeps or reports the best: `max(`, a `best_...` variable, or `best_score_`. Add the luck level to the reason. Don't flag `GridSearchCV` on the training data followed by one test score |

If you have time: run the script and count the real number of test rows or trades. This only works for scripts that run without extra files.

### Step 5: Run it on your own benchmark and improve it (about 1 hour)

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

### Step 6: Run it once on the other mentees' benchmarks (about 30 minutes)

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

### Step 7: Write it up and submit (about 30 minutes)

Add a **Week 2** section to `notes.md` with:
1. A table with one row per benchmark (yours first, then each other mentee's), using the numbers `compare.py` printed:

   | Benchmark | Found | Missed | False alarms | Lines correct | Leaky scripts flagged | Clean scripts flagged |
   |---|---|---|---|---|---|---|
   | own | | | | | | |

2. Which types your checks caught, and which they never caught.
3. Five lines: what rules couldn't catch and why, and the biggest difference between your own benchmark and the others'.
4. The label changes you made in Step 5, and any suspected label errors from Step 6.
5. If an AI tool helped write any of your Week 1 scripts, which scripts and which tool. That is allowed. We need to know because in Week 3 an LLM will read these scripts, and code in its own style may be easier for it.

Then open a pull request from your `week2` branch into this repo's `main`, titled `Week 2: <your-github-username>`, the same way as in Week 1, Step 6. The checker in this pull request is the version Week 4 compares. If you improve it later, keep these numbers too.

### Week 2 deliverable

A pull request titled `Week 2: <your-github-username>`, opened by the end of the week, that adds:
- `checks/`, with at least the 5 checks from Step 3 in `rules.py`, the 2 from Step 4 in `stats_checks.py`, and `run_checks.py` and `compare.py` unchanged
- `findings/checks/own.json`, and a `findings/checks/<other-username>.json` for each other mentee whose benchmark was merged
- the Week 2 section of `notes.md`, and any label fixes in `labels.json`

---
 
## Roadmap
 
| Week | Focus | Read first | Time |
|------|-------|------------|------|
| 1 | Leakage types and a small labeled benchmark | PRIMER Parts 1-3 | about 9 h |
| 2 | Rule-based checks with `ast`, plus statistical checks. Measure them on your own benchmark, then once on the other mentees' | PRIMER Part 4 | about 6.5 h |
| 3 | Scoring (precision, recall, false alarms) and prompting a small open LLM | PRIMER Part 5 | about 6.5 h |
| 4 | Compare the three methods, analyze failures, write the report | PRIMER Part 6 | about 6 h |

Total: about 28 hours, including about 3 hours of primer reading.

**Tune on your own scripts, test once on everyone else's.** From Week 2 on, build and improve each method on your own scripts only. Run it on the other mentees' folders once, at the end, and report both results. If you tune on other people's scripts, they no longer show how your method does on code it has never seen.
 
Optional extra: fine-tune a small model with LoRA on a free GPU ([PRIMER §5.3](PRIMER.md#53-fine-tuning-and-lora-optional-extra)).
 
## Ground rules
 
- Python only.
- Free tools only. No paid APIs.
- Work in your fork, and submit through one pull request per week.
- Change only files inside `submissions/<your-github-username>/`. A pull request that changes anything else will be sent back.
- Do not copy results from anywhere. Report only what you measure.
