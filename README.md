# Spot the Leak: Building an AI Auditor for ML Evaluation Code
 
**WiDS 6.0 | Guided Project | Python only | Free tools only (Colab / Kaggle)**
 
A model that scores 99% in a notebook can fail in real life. Often the reason is **leakage**: a hidden mistake in the evaluation code that lets the model see information it should not have.
 
In this project you will build a leak detector for ML and time-series code, using three methods (rules, statistics and a small open LLM), and measure where each one works and where it fails.
 
---
 
## Week 1: Understand leakage and build a mini benchmark
 
**Goal:** by the end of the week you have a small repo with 10-13 short scripts. Each script contains a known leak, or none at all. A `labels.json` file says which is which.
 
**Time:** about 6 hours.
 
### Step 1: Learn (about 3 hours)
 
Read in this order:
 
1. scikit-learn guide, "Common pitfalls and recommended practices" (read the data leakage section): https://scikit-learn.org/stable/common_pitfalls.html
2. Kaggle Learn, "Intermediate Machine Learning", lesson "Data Leakage": [https://www.kaggle.com/learn](https://www.kaggle.com/code/alexisbcook/data-leakage) 
3. Kapoor & Narayanan, "Leakage and the Reproducibility Crisis in ML-based Science" (read the abstract and the taxonomy of leakage types, skip the rest): https://arxiv.org/abs/2207.07048
4. Python `ast` module overview, which you will use in Week 2: https://docs.python.org/3/library/ast.html
### Step 2: Set up (about 30 minutes)
 
- Create a Kaggle or Google account for free notebooks.
- Create a repo (or a folder) with this layout:
```
spot-the-leak/
  scripts/        # your 10-13 small scripts
  labels.json     # the answer key
  notes.md        # 5 lines on what was hard
```
 
### Step 3: Write the scripts (about 3 hours)
 
Write one short script (15-30 lines, Python only) for each of the 8 leak types below. Then write 2-5 clean scripts with no leak. Use small public datasets such as scikit-learn's built-in ones, or a price series you download with `yfinance`.
 
| # | Leak type | Tier | What it looks like |
|---|-----------|------|--------------------|
| 1 | Future information | Syntactic | A feature built with `shift(-1)`, or a random split on time-ordered rows |
| 2 | Test data used in fitting or tuning | Syntactic | Hyperparameters chosen by looking at the test score |
| 3 | Tiny evaluation set | Statistical | "95% accuracy" measured on 20 rows, or a strategy judged on 12 trades |
| 4 | Best of many tries | Statistical | Loop over 200 settings or seeds, report only the best score |
| 5 | Preprocessing before the split | Semantic | Scaler, imputer or PCA fitted on all rows, often hidden in a helper function |
| 6 | Target leakage | Semantic | A feature that is built from, or only known after, the answer |
| 7 | Group leakage | Semantic | The same user or patient appears in both train and test |
| 8 | Unrealistic assumptions | Semantic | Trading with zero costs, or trading on the same bar's close that produced the signal |
 
Rules for writing scripts:
- Make the leak realistic. Hide some of them inside a helper function.
- Vary the style: different variable names, different libraries (pandas, scikit-learn, PyTorch), comments or no comments.
- Include 3-4 scripts that are trading backtests. The rest should be normal ML code.
- A script may contain more than one leak.
### Step 4: Label them (about 20 minutes)
 
Write `labels.json` in this format. Use the line numbers of the lines that cause the leak.
 
```json
{
  "leak_05_scaler.py": {
    "flaws": [
      {"type": "preprocessing_before_split", "lines": [9], "note": "StandardScaler fitted on all rows"}
    ]
  },
  "clean_01.py": {
    "flaws": []
  }
}
```
 
### Step 5: See the effect (about 30 minutes)
 
Pick two of your scripts. Run the leaky version and the fixed version. Write down both scores in `notes.md`. If the leaky version does not score higher, find out why.
 
### Week 1 deliverable
 
- 10-13 scripts and a `labels.json`
- `notes.md` with 5 lines: which leak was hardest to write, and what surprised you
---
 
## Roadmap
 
| Week | Focus |
|------|-------|
| 1 | Leakage types and a small labeled benchmark |
| 2 | Rule-based checks with `ast`, plus statistical checks |
| 3 | Scoring (precision, recall, false alarms) and prompting a small open LLM |
| 4 | Compare the three methods, analyze failures, write the report |
 
Optional extra: fine-tune a small model with LoRA on a free GPU.
 
## Ground rules
 
- Python only.
- Free tools only. No paid APIs.
- Do not copy results from anywhere. Report only what you measure.
 
