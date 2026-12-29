# Week 3: Score your detectors and prompt a small LLM

Part of [Spot the Leak](README.md). The README has the project overview, Week 1 and the ground rules.

**Goal:** by the end of the week, you have precision, recall and F1, per leak type and per tier, for your Week 2 checker. You also have a second detector: a small open LLM that reads each script and writes findings in the same format as `labels.json`. You have improved its prompt on your own benchmark and measured it, once, on the other mentees' benchmarks.

**Time:** about 6.5 hours.

**Why this matters:** in Week 4 you will compare the methods type by type. Does the method built for a tier win it, as we guessed: rules for syntactic leaks, statistics for statistical ones, the LLM for semantic ones? That comparison is only fair if both detectors are scored by the same rule, on the same labels, and are both frozen before they see the other mentees' scripts.

## Step 1: Learn (about 45 minutes)

1. [PRIMER Part 5](PRIMER.md#part-5-tools-for-week-3), §5.1 and §5.2 (about 30 minutes). §5.3 is an optional extra.
2. Hugging Face, [Chat basics](https://huggingface.co/docs/transformers/conversations) (about 5 minutes): how a chat is a list of messages with roles (`system`, `user`, `assistant`). Then skim the first part of [Chat templates](https://huggingface.co/docs/transformers/chat_templating), up to the `model.generate` example (about 10 minutes). The rest of that page is for advanced users. The starter code does these steps for you, but you should know what they do.

## Step 2: Sync and set up (about 45 minutes)

1. Open your fork on GitHub and click **Sync fork**. This brings in this week's instructions and the starter code in `starter/week3/`.
2. Create a branch named `week3` from `main`. If your Week 2 pull request hasn't been merged yet, create it from `week2` instead, so that it contains your checker and its findings.
3. Copy the three files from `starter/week3/` into a new `llm/` folder inside your own folder. By the end of the week, your folder will look like this:
   ```
   submissions/<your-github-username>/
     scripts/, labels.json         # from Week 1
     notes.md                      # you add a Week 3 section
     checks/                       # from Week 2: frozen, don't change it
     llm/
       run_llm.py                  # runs the LLM on a folder of scripts: no need to change it
       prompt.py                   # the prompt the LLM reads: you improve this
       score.py                    # precision, recall and F1: you fill in three formulas
     findings/
       checks/                     # from Week 2
       llm/
         tries/                    # one pair of files for each prompt version you try
         own.json                  # what the LLM found in your own scripts
         own_raw.json              # the LLM's exact replies
         <other-username>.json     # ... and in each other mentee's scripts
         <other-username>_raw.json
   ```
   `run_llm.py` always writes two files: the findings, in the same shape as `labels.json` with `reason` in place of `note`, and a `_raw.json` file with the model's exact reply to each script. You need the replies to see why the LLM got something wrong, here and in Week 4.

**Your checker is frozen.** The `checks/` folder in your Week 2 pull request is the version Week 4 compares, so don't change it this week. If you find a bug in it, write it in `notes.md` instead.

The LLM needs a GPU. Work in Colab, the same way as in Week 2, but first choose **Runtime → Change runtime type → T4 GPU**:
```
!git clone -b week3 https://github.com/<your-github-username>/spot-the-leak
%cd spot-the-leak
!cp -r starter/week3 submissions/<your-github-username>/llm    # first time only
%cd submissions/<your-github-username>/llm
```
The first time you run the LLM, in Step 4, it downloads the model: about 6 GB, which takes a few minutes. Each script then takes a few seconds. As in Week 2, Colab forgets everything when the session ends, so at the end of every session download the files you changed and upload them to your fork on github.com.

If Colab has no GPU free for you, use a Kaggle notebook instead. In its settings panel, turn on a GPU and Internet (Kaggle asks you to verify a phone number first), and use `/kaggle/working` wherever these instructions say `/content`.

## Step 3: Score your Week 2 checker (about 45 minutes)

1. Open `score.py` and fill in `precision`, `recall` and `f1` ([PRIMER §5.1](PRIMER.md#51-scoring-a-detector)). When a count is zero, the share is undefined, so return `None`: a checker that never flags a type has no precision for that type, not 0% or 100%. Each run of `score.py` first tests your formulas on the example in §5.1, and tells you what is wrong.
2. Score the findings your checker wrote in Week 2:
   ```
   python score.py ../labels.json ../findings/checks/own.json
   ```
   `score.py` uses the same matching rule as `compare.py`, so its totals should match what `compare.py` printed in Week 2: TP is found, FP is false alarms, FN is missed. If they don't, your labels changed since then. It then prints one row per type and per tier:
   ```
   Type                         Tier          TP  FP  FN   Precision    Recall          F1   Lines correct
   future_info                  syntactic      2   1   0   2/3 (67%)    2/2 (100%)    0.80   2/2
   ...
   Tier: syntactic                             3   1   1   3/4 (75%)    3/4 (75%)     0.75   3/3
   ...
   All types                                   7   2   3   7/9 (78%)    7/10 (70%)    0.74   6/7

   Leaky scripts flagged: 9/10. Miss rate: 1/10 (10%)
   Clean scripts flagged: 1/4. False-alarm rate: 1/4 (25%)
   ```
3. Score the checker on the other mentees' benchmarks too, using the findings from Week 2, Step 6. Clone this repo again into a separate folder, even if you did in Week 2: labels may have been fixed since. Score each mentee on their own, then all of them pooled into one score, by giving `score.py` more pairs of files, labels first:
   ```
   !git clone https://github.com/Anubhav495-y/spot-the-leak /content/everyone
   !python score.py /content/everyone/submissions/<other-username>/labels.json ../findings/checks/<other-username>.json
   !python score.py /content/everyone/submissions/<a>/labels.json ../findings/checks/<a>.json /content/everyone/submissions/<b>/labels.json ../findings/checks/<b>.json
   ```
   If a mentee's benchmark was merged after your Week 2 run, run your frozen checker on it now, with the commands from [Week 2, Step 6](WEEK2.md#step-6-run-it-once-on-the-other-mentees-benchmarks-about-30-minutes), so that both detectors are scored on the same scripts.

## Step 4: Run the LLM with the starter prompt (about 1 hour)

The starter prompt in `prompt.py` is the one from [PRIMER §5.2](PRIMER.md#52-small-open-llms): one line for each type, and a request for JSON. Run it with two model sizes, and score both:
```
python run_llm.py ../scripts ../findings/llm/tries/v1-3b.json
python score.py ../labels.json ../findings/llm/tries/v1-3b.json
python run_llm.py ../scripts ../findings/llm/tries/v1-1.5b.json --model Qwen/Qwen2.5-Coder-1.5B-Instruct
python score.py ../labels.json ../findings/llm/tries/v1-1.5b.json
```
The default model is `Qwen/Qwen2.5-Coder-3B-Instruct`. `run_llm.py` prints what it found in each script, then counts the problems with the replies: replies without valid JSON, types not in the list, and line numbers that don't exist. Those counts are results too.

1. Open the `_raw.json` files and read the replies, at least for every false alarm and every miss. [PRIMER §5.2](PRIMER.md#52-small-open-llms) lists the usual failures. Small models tend to flag something in almost every script, so expect false alarms on your clean scripts. Fixing those is your first job in Step 5.
2. **Check your labels first**, as in Week 2. The LLM may find a real leak that you didn't label. If it is right, fix `labels.json`, list the change in `notes.md`, and score your checker again (Step 3), so that both detectors are scored on the same labels. Never change a label just to improve a score.

## Step 5: Improve the prompt on your own scripts (about 2 hours)

Keep the model size that did better in Step 4. Then improve `prompt.py` one change at a time. After each change:
1. Give the prompt a new `PROMPT_VERSION` (`"v2"`, `"v3"`, ...).
2. Run it and score it: `python run_llm.py ../scripts ../findings/llm/tries/v2-3b.json`, then `score.py`.
3. Add a row to your prompt log in `notes.md`:

   | Version | Model | What changed | TP | FP | FN | Precision | Recall | F1 | Reply problems |
   |---|---|---|---|---|---|---|---|---|---|
   | v1 | 3B | starter prompt | | | | | | | |

Ideas to try, roughly in this order:
- **Fuller definitions.** Give each type two or three lines from the table in the [README](README.md#step-3-write-the-scripts-about-35-hours) and from [PRIMER Part 3](PRIMER.md#part-3-the-9-leak-types), including the project thresholds: fewer than 100 test rows or 30 trades, and 20 or more tries.
- **The rules for close calls**, from "When two types seem to fit" in the README.
- **What is not a leak.** The clean patterns from [PRIMER §3.4](PRIMER.md#34-clean-scripts-that-look-leaky): `shift(-1)` used only to build the target, a scaler inside a `Pipeline`, `GridSearchCV` on the training data followed by one test score, and `signal.shift(1) * ret`.
- **Which lines to report**, from PRIMER Part 3: for a leak inside a helper function, the line inside the helper and the line that calls it.
- **Solved examples** (few-shot prompting). Add one or two to `EXAMPLES` in `prompt.py`, including one clean script that looks leaky. Write new ones: never copy a benchmark script, yours included, because the model would then be scored on code it was shown the answer for.
- **Explain first, then answer.** Ask for a short explanation, then the JSON at the end. `run_llm.py` finds the JSON anywhere in the reply. Add `--max-new-tokens 1024` so that long replies aren't cut off.

Rules for your prompt:
- Every change must be a general rule about a leak type, something that would help on scripts you have never seen. Don't mention your scripts' variable names, columns or datasets, and don't write rules based on what you saw in the other mentees' scripts in Week 2.
- Try at most 6 versions, v1 included. With about 13 scripts, one script moves F1 by several points, so chasing small gains only fits the prompt to your own scripts.
- Fix false alarms before misses. A detector that flags everything is useless.

**Trying prompts faster.** Each run of `run_llm.py` loads the model again, which takes a minute. In Colab you can load it once and rerun only the prompt:
```python
import importlib, prompt, run_llm
MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
tokenizer, model = run_llm.load_model(MODEL)       # once per session
importlib.reload(prompt)                           # after every change to prompt.py
run_llm.run_folder(tokenizer, model, "../scripts", "../findings/llm/tries/v2-3b.json", MODEL)
```

If you have time, try a 7B model in 4-bit: run `!pip install bitsandbytes`, then add `--model Qwen/Qwen2.5-Coder-7B-Instruct --4bit`. It downloads about 15 GB and runs more slowly. Log it like any other version.

**Choose your final version.** Usually that is the one with the best F1 on your own benchmark. If two are close, choose the one with fewer false alarms, and say why in `notes.md`. Run it once more into `own.json`:
```
python run_llm.py ../scripts ../findings/llm/own.json --model <your final model>
```
Sampling is off, so the findings should be the same as that version's file in `tries/`. If they differ, write that down.

## Step 6: Run it once on the other mentees' benchmarks (about 30 minutes)

Do this at the end, after your prompt is final, with the copy of this repo from Step 3:
```
!python run_llm.py /content/everyone/submissions/<other-username>/scripts ../findings/llm/<other-username>.json --model <your final model>
!python score.py /content/everyone/submissions/<other-username>/labels.json ../findings/llm/<other-username>.json
```
- Run it once for each other mentee, then score them all pooled, as in Step 3. Don't change your prompt after seeing these results. If you do change it, report the numbers from before the change too.
- If you think another mentee's label is wrong, don't edit their files. Add it to "Suspected label errors" in your `notes.md`: the script, the line and why. Your mentor decides.
- If a mentee's Week 1 work isn't merged yet when you reach this step, skip them and say so in your notes.

## Step 7: Write it up and submit (about 45 minutes)

Add a **Week 3** section to `notes.md` with:
1. Your prompt log from Step 5, including v1 with both model sizes.
2. The final scores, one row per detector and benchmark, from `score.py`:

   | Detector | Benchmark | TP | FP | FN | Precision | Recall | F1 | Lines correct | Clean scripts flagged |
   |---|---|---|---|---|---|---|---|---|---|
   | checker | own | | | | | | | | |
   | checker | others, pooled | | | | | | | | |
   | LLM (version, model) | own | | | | | | | | |
   | LLM (version, model) | others, pooled | | | | | | | | |

3. F1 per tier for both detectors. Write each F1 with its TP, FP and FN, such as `0.67 (2, 1, 1)`, because with so few scripts the counts matter more than the decimals:

   | Tier | Checker, own | LLM, own | Checker, others | LLM, others |
   |---|---|---|---|---|
   | syntactic | | | | |
   | statistical | | | | |
   | semantic | | | | |

4. The LLM's reply problems on each benchmark, from `run_llm.py`'s last lines: replies without valid JSON, unknown types and line numbers that don't exist.
5. Five lines: which prompt change helped most and which made things worse, the LLM's most common mistake in the raw replies, one type where the LLM beat the checker and one where it lost, and whether the bigger model was worth it.
6. Any label changes from Step 4, and any suspected label errors from Step 6.

Then open a pull request from your `week3` branch into this repo's `main`, titled `Week 3: <your-github-username>`, the same way as in [Week 1, Step 6](README.md#step-6-submit-about-15-minutes). The prompt and model in this pull request are the version Week 4 compares. After it, both of your detectors are frozen.

## Week 3 deliverable

A pull request titled `Week 3: <your-github-username>`, opened by the end of the week, that adds:
- `llm/`, with your final `prompt.py`, `score.py` with the three formulas filled in, and `run_llm.py` unchanged
- `findings/llm/tries/`, with both files for every version in your prompt log
- `findings/llm/own.json`, and a `findings/llm/<other-username>.json` for each other mentee whose benchmark was merged, each with its `_raw.json`
- the Week 3 section of `notes.md`, and any label fixes in `labels.json`

and leaves `checks/` unchanged.
