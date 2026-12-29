# Spot the Leak: Building an AI Auditor for ML Evaluation Code
 
**WiDS 6.0 | Guided Project | Python only | Free tools only (Colab / Kaggle) | About 28 hours over 4 weeks**
 
A model that scores 99% in a notebook can fail in real life. Often the reason is **leakage**: a hidden mistake in the evaluation code that lets the model see information it should not have.
 
In this project you will build a leak detector for ML and time-series code, using three methods (rules, statistics and a small open LLM), and measure where each one works and where it fails.

> **New to leakage, time series or trading?** [PRIMER.md](PRIMER.md) starts with a recap of ML basics and the key ML concepts you need for this project, then covers everything else. Each week below says which part of it to read, and the reading time is included in the weekly hours.

> **Current week: Week 3. Instructions: [WEEK3.md](WEEK3.md).** Week 1 stays below for reference, and Week 2 is in [WEEK2.md](WEEK2.md).
 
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
     WEEK2.md, ...                 # instructions for each later week: do not edit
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

## Roadmap
 
| Week | Focus | Instructions | Read first | Time |
|------|-------|--------------|------------|------|
| 1 | Leakage types and a small labeled benchmark | [Week 1](#week-1-understand-leakage-and-build-a-mini-benchmark), above | PRIMER Parts 1-3 | about 9 h |
| 2 | Rule-based checks with `ast`, plus statistical checks. Measure them on your own benchmark, then once on the other mentees' | [WEEK2.md](WEEK2.md) | PRIMER Part 4 | about 6.5 h |
| 3 | Scoring (precision, recall, false alarms) for each type and tier, and prompting a small open LLM as a second detector | [WEEK3.md](WEEK3.md) | PRIMER Part 5 | about 6.5 h |
| 4 | Compare the three methods, analyze failures, write the report | Coming soon | PRIMER Part 6 | about 6 h |

Total: about 28 hours, including about 3 hours of primer reading.

**Tune on your own scripts, test once on everyone else's.** From Week 2 on, build and improve each method on your own scripts only. Run it on the other mentees' folders once, at the end, and report both results. If you tune on other people's scripts, they no longer show how your method does on code it has never seen.
 
Optional extra: fine-tune a small model with LoRA on a free GPU ([PRIMER §5.3](PRIMER.md#53-fine-tuning-and-lora-optional-extra)).
 
## Ground rules
 
- Python only.
- Free tools only. No paid APIs.
- Work in your fork, and submit through one pull request per week.
- Change only files inside `submissions/<your-github-username>/`. A pull request that changes anything else will be sent back.
- Do not copy results from anywhere. Report only what you measure.
