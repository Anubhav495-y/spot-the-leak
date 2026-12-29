# Primer: the background for Spot the Leak

This primer starts with a recap of ML basics and the key ML concepts you need for this project. Then it explains the other ideas the project uses: leakage, time series, trading backtests, reading code with Python, scoring a detector and prompting an LLM.

Every code block marked **Run this** works as-is in Google Colab or a Kaggle notebook. Run them. Watching a leak inflate a score teaches more than reading about it.

## How to use this file

You don't need to read it all at once. Read each part in the week that needs it. The weekly hours in the README already include this reading.

| Part | Topic | Read in | Time |
|------|-------|---------|------|
| [1](#part-1-ml-basics-recap-and-key-concepts) | ML basics recap and key concepts | Week 1 | 30 min |
| [2](#part-2-time-series-and-trading-backtests) | Time series and trading backtests | Week 1 | 40 min |
| [3](#part-3-the-9-leak-types) | The 9 leak types | Week 1 | 50 min |
| [4](#part-4-tools-for-week-2) | Reading code with `ast`, and statistical checks | Week 2 | 40 min |
| [5](#part-5-tools-for-week-3) | Scoring a detector, and prompting an LLM | Week 3 | 30 min |
| [6](#part-6-tools-for-week-4) | Failure analysis and the report | Week 4 | 10 min |
| [Glossary](#glossary) | Short definitions of every term | Any time | |

The times include running the code.

---

## Part 1: ML basics recap and key concepts

### 1.1 Key ML concepts and how this project uses them

| ML concept | In this project |
|---|---|
| Split data into train and test | The test set must stay untouched until the final score. Leakage is any way it gets touched. |
| Overfitting: a great train score and a poor test score | Leakage is worse: the test score itself is wrong, so there is no gap to warn you. |
| `fit`, `transform` and `predict` in scikit-learn | Every step that calls `fit` learns from data. It must learn from training rows only. |
| Cross-validation | Every fitted step must run inside each fold, not before the folds are made. |
| Feature engineering | A feature is only fair if you would have it at the moment you make the prediction. |
| Accuracy, precision and recall | You will use them to score your leak detector, not only models. |
| LLMs and prompting | You will prompt a small open LLM to read code and point at leaks. |

### 1.2 The one rule

The test set stands in for the future: data the model has never seen. Its score answers one question: how well will this model do on new data?

That answer is only honest if nothing about the test set reached the model, or you, before the final score. **Leakage** is any path by which information from the test set, or from the future, reaches training. Each leak type in this project is a different path.

### 1.3 Leakage is not overfitting

| | Overfitting | Leakage |
|---|---|---|
| What goes wrong | The model memorises noise in the training data | Information from the test set or the future gets into training |
| What you see | A high train score and a lower test score | A high train score and a high test score |
| How you notice | The gap between the two scores | Usually you don't, until the model fails on real new data |

This is why leakage is dangerous. Overfitting warns you with a gap. Leakage looks like success.

### 1.4 Everything that is fitted counts

In scikit-learn, `fit` means "learn numbers from this data". A model's `fit` learns its weights. Other steps learn numbers too:

- `StandardScaler` learns each column's mean and standard deviation.
- `SimpleImputer` learns the value it fills gaps with, for example the column mean.
- `PCA` learns directions from the data.
- `SelectKBest` learns which columns are linked to the label. It looks at the labels.
- Choosing hyperparameters is also learning from data. You do it instead of the code.

If any of these steps sees the test rows, the test score is no longer honest. The fix is always the same: **split first, then fit on the training part only.** A scikit-learn `Pipeline` does this for you, because `cross_val_score` and `GridSearchCV` refit the whole pipeline inside each fold.

**Run this.** The data is pure noise with random labels, so the honest accuracy is about 50%.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))   # 5,000 columns of pure noise
y = rng.integers(0, 2, size=100)   # random labels: nothing to learn

# Leaky: pick the 20 "best" columns using ALL rows, then cross-validate
X_top = SelectKBest(f_classif, k=20).fit_transform(X, y)
leaky = cross_val_score(LogisticRegression(), X_top, y, cv=5).mean()

# Fixed: feature selection happens inside each fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
fixed = cross_val_score(pipe, X, y, cv=5).mean()

print(f"leaky: {leaky:.2f}   fixed: {fixed:.2f}")
```

The leaky version scores far above 50% on data with nothing to learn. Choosing the columns with all the labels let the test rows' answers decide which columns the model gets.

Not every leak is this dramatic. A `StandardScaler` fitted on all rows often changes accuracy very little. It is still a bug: you can't know how big a leak is until you fix it and compare.

### 1.5 Train, validation and test

- **Training set:** the model learns from it.
- **Validation set**, or cross-validation on the training set: you use it to make choices, such as which model, which hyperparameters, which features or which threshold.
- **Test set:** used once, at the very end, to report the final score. If you look at the test score and then change anything, it has become a validation set, and the score is no longer a fair test.

### 1.6 Why this matters

Kapoor and Narayanan (in the Week 1 reading) surveyed research that used ML and found leakage in hundreds of published papers across many fields. In trading, a leaky backtest is worse still: people risk real money on results that were never real. A tool that catches these mistakes before anyone trusts the number is useful. That is what you will build.

### Check yourself

<details>
<summary>1. A model scores 99% on train and 98% on test. Can you tell from these numbers whether it leaked?</summary>

No. A good model and a leaky model both look like this. You have to read the code.
</details>

<details>
<summary>2. You fill missing values with the column mean, computed over the whole dataset, and then split. Is that a leak?</summary>

Yes. The mean includes the test rows. Compute it on the training rows only, for example by putting `SimpleImputer` in a pipeline.
</details>

<details>
<summary>3. You try 5 models, check each one's test score and report the best. What went wrong?</summary>

You used the test set to make a choice, so it acted as a validation set and the reported score is too optimistic. Choose with validation data or cross-validation, then score the chosen model on the test set once.
</details>

---

## Part 2: Time series and trading backtests

Many of the scripts you write will use prices over time. This kind of data needs extra care, so here is what you need.

### 2.1 Time-ordered data

In time-ordered data each row has a date, and the order matters. The rule is:

> A prediction for day *t* may only use information that was known when the prediction was made.

This changes how you split. `train_test_split` shuffles rows by default, so the training set gets rows from later dates than the test set. The model learns from the future to predict the past. For time-ordered data, split by time instead:

```python
# The last 20% of rows (the most recent dates) become the test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# For cross-validation: each fold trains on the past and tests on the period right after it
from sklearn.model_selection import TimeSeriesSplit
cv = TimeSeriesSplit(n_splits=5)
```

Sort the rows by date, oldest first, before you split.

### 2.2 `shift`, `rolling` and filling gaps in pandas

`shift` moves a column down or up by some rows. **Run this:**

```python
import pandas as pd

price = pd.Series([100, 102, 101, 105], index=pd.date_range("2024-01-01", periods=4))
print(pd.DataFrame({"price": price,
                    "shift(1)": price.shift(1),
                    "shift(-1)": price.shift(-1)}))
```

```
            price  shift(1)  shift(-1)
2024-01-01    100       NaN      102.0
2024-01-02    102     100.0      101.0
2024-01-03    101     102.0      105.0
2024-01-04    105     101.0        NaN
```

- `shift(1)` puts **yesterday's** value on today's row. It is safe as a feature.
- `shift(-1)` puts **tomorrow's** value on today's row. As a feature it is a leak, because on the day of the prediction you would not know it.
- `shift(-1)` is correct, and normal, when you build the **target**. "Will tomorrow's price be higher than today's?" is `price.shift(-1) > price`. The target is supposed to be about the future.

Two more ways the future sneaks in:

- `rolling(5).mean()` averages today and the 4 days before. That is safe. `rolling(5, center=True).mean()` averages 2 days before, today and 2 days **after**. That is a leak.
- `ffill()` fills a gap with the last known value, from the past. That is safe. `bfill()` fills it with the next known value, from the future. That is a leak.

### 2.3 The random-walk test

A **random walk** is a price that moves up or down by chance each day. On a random walk tomorrow is a coin flip, so no honest model can predict it better than about 50%. That makes it a good leak test: if a model or strategy clearly beats chance on a random walk, something leaked.

**Run this.** Both features are 5-day average returns. One uses only past days, the other uses `center=True`.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000))))  # random walk
ret = close.pct_change() * 100                                          # daily return in %

df = pd.DataFrame({
    "momentum_ok":   ret.rolling(5).mean(),               # last 5 days only
    "momentum_leak": ret.rolling(5, center=True).mean(),  # also uses the next 2 days
    "target":        (ret.shift(-1) > 0).astype(int),     # is tomorrow up? (correct use of shift(-1))
}).dropna()

split = int(len(df) * 0.7)   # time-ordered split: the past trains, the future tests
train, test = df.iloc[:split], df.iloc[split:]
for col in ["momentum_ok", "momentum_leak"]:
    model = LogisticRegression().fit(train[[col]], train["target"])
    print(col, round(model.score(test[[col]], test["target"]), 3))
```

The honest feature scores about 50%. The leaky one scores clearly higher, on data where nothing can be predicted.

### 2.4 Price data words

| Word | Meaning |
|---|---|
| Bar | One time step of price data, such as one day |
| Open, high, low, close (OHLC) | The first, highest, lowest and last price in a bar |
| Return | The % change in price. `close.pct_change()` gives, on each row, the change from the previous row's close to this row's close |
| Signal | A rule's output on each bar, for example "1 if the price is above its 20-day average, else 0" |
| Position | How much you hold: 1 means invested, 0 means out, and -1 means betting on a fall (a "short") |
| Trade | A change in position: buying or selling |
| Backtest | Running a strategy on past prices to see what it would have earned |

### 2.5 How a backtest works

A simple backtest has three steps:

1. Compute a **signal** from prices.
2. Turn the signal into a **position**.
3. Multiply the position by the **return** to get the strategy's return each day.

The timing in step 3 is where most backtest bugs hide. On row *t*, `ret = close.pct_change()` is the change from yesterday's close to today's close. A signal that uses today's close is only known at the end of today, after that change has happened. So today's signal can only earn **tomorrow's** return:

```python
strategy_ret = signal.shift(1) * ret      # correct: yesterday's signal earns today's return
strategy_ret = signal * ret.shift(-1)     # also correct: the same thing, written the other way
strategy_ret = signal * ret               # leak: earns the very return that produced the signal
```

The second line is correct even though it contains `shift(-1)`. A checker that flags every `shift(-1)` raises a false alarm here.

### 2.6 Transaction costs

Every trade costs money: broker fees, taxes, and the gap between the buying and selling price (the spread). A strategy that trades often can look profitable before costs and lose money after. Costs are often given in **basis points**: 1 basis point is 0.01%. In this project, if you are unsure, use **0.1% (10 basis points) each time the position changes**:

```python
cost = 0.001 * signal.diff().abs()             # 0.1% whenever the position changes
strategy_ret = signal.shift(1) * ret - cost
```

### 2.7 The Sharpe ratio

The Sharpe ratio is the most common single score for a strategy. It is the average daily return divided by the standard deviation of daily returns, scaled to a year:

```python
sharpe = np.sqrt(252) * strategy_ret.mean() / strategy_ret.std()   # about 252 trading days a year
```

Higher is better. This simple version ignores the interest you could earn on cash, which is fine for this project. As a rough guide, a simple daily strategy with a Sharpe above 2 is rare enough that you should look for a bug before you believe it.

**Run this.** It is a random walk, so no strategy can truly make money here.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000))))  # random walk
ret = close.pct_change()

signal = (close > close.rolling(20).mean()).astype(int)  # 1 = hold, 0 = stay out

def sharpe(r):
    r = r.dropna()
    return np.sqrt(252) * r.mean() / r.std()

leaky = signal * ret            # earns the same bar's return that made the signal
fixed = signal.shift(1) * ret   # decide at today's close, earn tomorrow's return
cost = 0.001 * signal.diff().abs()   # 0.1% each time the position changes

print("same-bar (leaky):  ", round(sharpe(leaky), 2))
print("next-bar, no costs:", round(sharpe(fixed), 2))
print("next-bar, costs:   ", round(sharpe(fixed - cost), 2))
```

The same-bar version shows a large positive Sharpe on a random walk. That is the leak. The honest version is near zero, and costs push it below zero.

### 2.8 Getting real price data

For real prices, use `yfinance` (run `pip install yfinance` if your notebook doesn't have it):

```python
import yfinance as yf
close = yf.Ticker("^NSEI").history(start="2015-01-01", end="2024-12-31")["Close"]   # Nifty 50 index
close.to_csv("nifty.csv")
```

Yahoo sometimes blocks repeated downloads, so download once and load the CSV after that.

### Check yourself

<details>
<summary>1. Is <code>df["feature"] = df["close"].pct_change().shift(-1)</code> safe?</summary>

No. It puts tomorrow's return on today's row as a feature. That is `future_info`.
</details>

<details>
<summary>2. Is <code>df["target"] = (df["close"].shift(-1) &gt; df["close"]).astype(int)</code> safe?</summary>

Yes. It is the target, and the target is supposed to be about the future.
</details>

<details>
<summary>3. Your strategy has a Sharpe of 4 on a random walk. What do you check first?</summary>

The timing of the return step. Is the signal lagged with `shift(1)` before it is multiplied by the return?
</details>

---

## Part 3: The 9 leak types

### 3.1 Tiers: which method should catch each type

The 9 types are grouped into three tiers. A tier is our guess about which of the three methods will catch that type best. Testing that guess is part of the project.

| Tier | What it means | Method we expect to win |
|---|---|---|
| Syntactic | The leak is visible in the code text, as a pattern | Rules written with `ast` |
| Statistical | The code looks fine, but the reported number can't be trusted (too little data, or too many tries) | Math checks |
| Semantic | You have to understand what the data and the variables mean | The LLM |

### 3.2 Summary

| # | Type ID | Tier | In one line |
|---|---|---|---|
| 1 | `future_info` | Syntactic | Uses values from later in time |
| 2 | `zero_costs` | Syntactic | A backtest ignores trading costs |
| 3 | `tiny_eval_set` | Statistical | The score is measured on too little data |
| 4 | `best_of_many` | Statistical | Many tries, and only the best is reported |
| 5 | `test_used_for_selection` | Semantic | The test score is used to make a choice |
| 6 | `preprocessing_before_split` | Semantic | A fitted step sees the test rows |
| 7 | `target_leakage` | Semantic | A feature carries the answer |
| 8 | `group_leakage` | Semantic | The same person or group is in train and test |
| 9 | `same_bar_trading` | Semantic | A backtest trades on the bar that made the signal |

Use these IDs exactly in `labels.json`.

### 3.3 The types, one by one

Each type has: what it is, a leaky example, the fix, which lines to label, and how to tell it from similar types. The examples are short fragments. Your own scripts must be complete and runnable.

**The general rule for lines:** count lines from 1, as your editor shows them. List every line that is part of the leak. If the leak is inside a helper function, list the line inside the helper and the line that calls it.

#### 1. `future_info` (Syntactic)

**What it is.** A feature, or the split, lets a row see values from later in time.

**Why the score goes up.** The model is partly reading tomorrow.

```python
# Leaky
df["avg_ret"] = df["ret"].rolling(5, center=True).mean()   # includes the next 2 days
df["vol_next"] = df["volume"].shift(-1)                    # tomorrow's volume as a feature
X_train, X_test, y_train, y_test = train_test_split(X, y)  # shuffles time-ordered rows

# Fixed
df["avg_ret"] = df["ret"].rolling(5).mean()
df["vol_prev"] = df["volume"].shift(1)
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)
```

**Lines to label.** The line that pulls the future value in, or the split line.

**Don't confuse with.** `shift(-1)` used to build the target is fine. `same_bar_trading` (type 9) covers the return step of a backtest, not features.

#### 2. `zero_costs` (Syntactic)

**What it is.** A backtest with no transaction costs, or with costs set to 0.

**Why the result looks better.** Every trade is free, so a strategy that trades often keeps money it would really pay away. Strictly this is an unrealistic assumption rather than leakage, but it inflates results the same way, so we include it.

```python
# Leaky
strategy_ret = signal.shift(1) * ret
# or: run_backtest(prices, signal, commission=0)

# Fixed
cost = 0.001 * signal.diff().abs()
strategy_ret = signal.shift(1) * ret - cost
```

**Lines to label.** The line that sets the cost to 0. If costs are missing altogether, the line that computes the strategy return.

#### 3. `tiny_eval_set` (Statistical)

**What it is.** The final score comes from so little data that it could easily be luck.

**Why it misleads.** Scores from small samples swing widely, and people tend to report the runs that swung up.

```python
# Leaky
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=20)   # 20 test rows
# or: a backtest over 6 months that makes 12 trades

# Fixed
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)  # hundreds of rows
```

**Project rule.** Label it when the test set has fewer than 100 rows, or a backtest makes fewer than 30 trades. [Part 4](#42-how-sure-is-a-score) shows why. With cross-validation, every row is scored once, so count all the rows.

**Watch out for small built-in datasets.** Iris has 150 rows, wine 178 and diabetes 442. With `test_size=0.2` they leave 30, 36 and 89 test rows, so all three are `tiny_eval_set`, even when nothing else is wrong.

**Lines to label.** The line that makes the evaluation small (`test_size=20`, or a short date range), and the line that reports the score.

#### 4. `best_of_many` (Statistical)

**What it is.** Many settings, seeds or strategies are tried, and only the best result is reported, as if it were the only one.

**Why the score goes up.** Try enough things and one will look good by luck. [Part 4](#43-best-of-many-tries) shows 200 strategies with no edge at all, where the best one still looks like a winner.

```python
# Leaky
best = 0
for window in range(5, 205):                          # 200 tries
    best = max(best, backtest(prices, window))
print("Sharpe:", best)

# Fixed: choose on one period, then report on a later period you never searched on
best_window = max(range(5, 205), key=lambda w: backtest(prices_2015_2020, w))
print("Sharpe:", backtest(prices_2021_2024, best_window))
```

**Project rule.** Label it when the reported number is the best of 20 or more tries.

**Lines to label.** The loop or search line, and the line that picks or reports the best.

**Don't confuse with.** `test_used_for_selection`. See type 5.

#### 5. `test_used_for_selection` (Semantic)

**What it is.** The test set is used to make any choice: a hyperparameter, a feature set, a threshold, a model, or when to stop training.

**Why the score goes up.** The choice was tuned to the test rows, so the test score is no longer a fair surprise.

```python
# Leaky: only 4 tries, but the test set picks the winner
best_C, best_score = None, 0
for C in [0.01, 0.1, 1, 10]:
    model = LogisticRegression(C=C).fit(X_train, y_train)
    score = model.score(X_test, y_test)
    if score > best_score:
        best_C, best_score = C, score
print("test accuracy:", best_score)

# Fixed: choose with cross-validation on the training data, then test once
search = GridSearchCV(LogisticRegression(), {"C": [0.01, 0.1, 1, 10]}, cv=5).fit(X_train, y_train)
print("test accuracy:", search.score(X_test, y_test))
```

**Why it is semantic.** A rule could look for `X_test` inside a loop, but test data often has other names (`holdout`, `df_2023`), and the choice can be spread over many lines. To see that a score feeds a decision, you have to follow the data through the code.

**Lines to label.** The line where the test data feeds the choice (the score inside the loop), and the line that keeps the best.

**Don't confuse with `best_of_many`.** `test_used_for_selection` means the test set influenced a choice, even a single comparison of two models. `best_of_many` means the reported number is the best of many tries, on any data, even validation or training data. A loop over 200 settings that reports the best test score is both: label both.

#### 6. `preprocessing_before_split` (Semantic)

**What it is.** A step that learns from data (a scaler, imputer, PCA, encoder or feature selection) is fitted on all rows before the split, so it has seen the test rows.

```python
# Leaky
def prepare(df):
    return StandardScaler().fit_transform(df)        # fitted on every row
X = prepare(df[features])
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Fixed
X_train, X_test, y_train, y_test = train_test_split(df[features], y)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
```

**How big is the effect?** Feature selection on all rows can be huge ([Part 1](#14-everything-that-is-fitted-counts)). Scaling on all rows is often small. Both count.

**Why it is semantic.** The fit is often hidden in a helper, and the split can come many lines later.

**Lines to label.** The fit line. If it is inside a helper, also the line that calls the helper. In the example: the `fit_transform` line and the `X = prepare(...)` line.

**Don't confuse with.** Choosing the number of features by test score is `test_used_for_selection`.

#### 7. `target_leakage` (Semantic)

**What it is.** A feature is built from the label, or is only known after the label is known.

```python
# Leaky: predicting whether a loan will default
features = ["income", "loan_amount", "late_payment_fees"]   # fees only exist once the borrower stops paying
# Leaky: predicting whether a customer will cancel
features = ["age", "plan", "days_since_cancellation"]       # only known after they cancel

# Fixed: keep only what is known at the time of the prediction
features = ["income", "loan_amount"]
```

**Why it is semantic.** The code looks normal. Only knowing what `late_payment_fees` means, and when it is recorded, reveals the leak.

**Lines to label.** The line that creates or selects the leaky feature.

**Don't confuse with `future_info`.** `future_info` takes values from later rows by shifting, rolling or splitting. `target_leakage` is a column that carries the answer on the same row. If the leak comes from a `shift(-1)`, even of the target column, label it `future_info`.

#### 8. `group_leakage` (Semantic)

**What it is.** Several rows belong to the same person, patient, user or device, and the split puts some of them in train and some in test. The model can score well by recognising the person instead of learning the pattern.

```python
# Leaky: 10 visits per patient, split by row
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Fixed: all of a patient's visits go to the same side
from sklearn.model_selection import GroupShuffleSplit
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_idx, test_idx = next(splitter.split(X, y, groups=df["patient_id"]))
# For cross-validation, use GroupKFold with groups=df["patient_id"]
```

<details>
<summary><b>Run this:</b> group leakage on data with nothing to learn</summary>

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(0)
patients = np.repeat(np.arange(50), 10)            # 50 patients, 10 visits each
centre = rng.normal(size=(50, 5))                  # each patient has their own "signature"
X = centre[patients] + 0.1 * rng.normal(size=(500, 5))
y = rng.integers(0, 2, size=50)[patients]          # label is random per patient: nothing real to learn

model = RandomForestClassifier(random_state=0)
leaky = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
fixed = cross_val_score(model, X, y, cv=GroupKFold(5), groups=patients).mean()
print(f"leaky: {leaky:.2f}   fixed: {fixed:.2f}")
```

The leaky split scores near-perfect by recognising patients. The group split scores about 50%, which is the truth.
</details>

**Why it is semantic.** The code is a plain split. You have to notice that a `patient_id` or `user_id` column exists and that rows repeat.

**Lines to label.** The split line, or the line that sets up cross-validation.

#### 9. `same_bar_trading` (Semantic)

**What it is.** A backtest earns the return of the same bar whose close produced the signal. In real life you can't trade at a price you only learn at the end of the bar.

```python
# Leaky
signal = (close > close.rolling(20).mean()).astype(int)
strategy_ret = signal * close.pct_change()

# Fixed
strategy_ret = signal.shift(1) * close.pct_change()
```

**Why it is semantic.** The leaky line has no telltale pattern. The leak is a *missing* `shift(1)`. You have to know which variable is the signal, which is the return, and how they line up in time.

**Lines to label.** The line that multiplies the position by the return.

**Don't confuse with `future_info`.** `same_bar_trading` is only for the return step of a backtest. A future value used to build a feature or a model input is `future_info`.

### 3.4 Clean scripts that look leaky

Your clean scripts measure **false alarms**: how often a detector shouts "leak!" at correct code. A detector that flags everything catches every leak and is still useless. To make this test meaningful, at least 2 of your clean scripts should contain code that looks suspicious but is correct. These are called **hard negatives**. Ideas:

- `shift(-1)` used only to build the target.
- `signal * ret.shift(-1)` in a backtest: correct timing, written the other way round.
- Features built with `shift(1)` and `rolling(n)`, which only look at the past.
- A scaler or feature selection inside a `Pipeline`, evaluated with `cross_val_score`.
- `GridSearchCV` on the training data, then one final test score.
- A backtest with costs and `signal.shift(1)`.
- `TimeSeriesSplit` or `GroupKFold`, used correctly.

### 3.5 Flaws outside our list

You may notice other problems. **Survivorship bias** means testing a stock strategy only on companies that still exist today, so the ones that went bust are missing. A **cherry-picked date range** starts a backtest right after a crash, for example. **Duplicate rows** can land in both train and test. These are real flaws, but they are not among our 9 types. Don't label them. Write them in `notes.md` instead.

### 3.6 How our types match the Week 1 reading

Kapoor and Narayanan use different names. Roughly:

| Their type | Our type |
|---|---|
| Pre-processing on training and test set | `preprocessing_before_split` |
| Feature selection on training and test set | `preprocessing_before_split` |
| Illegitimate features | `target_leakage` |
| Temporal leakage | `future_info` (and `same_bar_trading` is a trading version of it) |
| Non-independence between train and test samples | `group_leakage` |
| No test set | Closest is `test_used_for_selection` |
| Duplicates in datasets | Not in our list (see 3.5) |
| Sampling bias in the test distribution | Not in our list. Survivorship bias is an example |

Our `zero_costs`, `tiny_eval_set` and `best_of_many` come from statistics and trading rather than from their survey.

### Check yourself

<details>
<summary>1. A script tries 50 random seeds, scores each on the test set and prints the best test score. Which types?</summary>

Both `best_of_many` (the best of 20 or more tries is reported) and `test_used_for_selection` (the test score picks the seed). Label both.
</details>

<details>
<summary>2. <code>df["next_ret"] = df["ret"].shift(-1)</code>, then <code>X = df[["ret", "next_ret"]]</code>. Which type?</summary>

`future_info`. A `shift(-1)` value is used as a feature.
</details>

<details>
<summary>3. A churn model uses <code>days_since_cancellation</code> as a feature. Which type?</summary>

`target_leakage`. The value only exists after the customer has churned.
</details>

<details>
<summary>4. A backtest computes <code>position.shift(1) * ret</code>, has no costs, and makes 400 trades. Which types?</summary>

Only `zero_costs`. The timing is correct and 400 trades is plenty.
</details>

---

## Part 4: Tools for Week 2

### 4.1 Reading code with `ast`

Python can turn source code into a tree of objects called an **abstract syntax tree** (AST). Each node is a piece of the code, such as a function call, a number or an assignment, and each node knows its line number. That is what you need to write rules that point at lines.

```python
import ast
print(ast.dump(ast.parse("y = df['close'].shift(-1)").body[0], indent=2))
```

```
Assign(
  targets=[
    Name(id='y', ctx=Store())],
  value=Call(
    func=Attribute(
      value=Subscript(
        value=Name(id='df', ctx=Load()),
        slice=Constant(value='close'),
        ctx=Load()),
      attr='shift',
      ctx=Load()),
    args=[
      UnaryOp(
        op=USub(),
        operand=Constant(value=1))]))
```

Read it from the outside in: an assignment (`Assign`) whose value is a call (`Call`) of an attribute named `shift`, with one argument, minus (`USub`) the number 1.

**Run this.** It is a first rule: find every `.shift(...)` with a negative number and report its line.

```python
import ast

def find_negative_shifts(source):
    """Return the line numbers of every .shift(...) call with a negative number."""
    hits = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "shift"):
            args = list(node.args) + [kw.value for kw in node.keywords if kw.arg == "periods"]
            for arg in args:
                try:
                    value = ast.literal_eval(arg)
                except ValueError:
                    continue          # not a plain number, e.g. shift(n)
                if isinstance(value, (int, float)) and value < 0:
                    hits.append(node.lineno)
    return sorted(hits)

code = '''import pandas as pd
df = pd.read_csv("prices.csv")
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df["lag_1"] = df["close"].shift(1)
df["peek"] = df["close"].shift(periods=-2)
'''
print(find_negative_shifts(code))
```

It prints `[3, 5]`. Line 5 is a real leak. Line 3 is a **false alarm**: it builds the target, which is correct. Improving rules like this is your Week 2 work. (A hint for this one: look at what the result is assigned to.)

**Tricks for writing rules.** Five things you will need in Week 2. **Run this:**

```python
import ast

code = '''import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv("prices.csv")
df["target"] = (df["close"].shift(-1) > df["close"]).astype(int)
df["avg"] = df["close"].rolling(5, center=True).mean()
X = StandardScaler().fit_transform(df[["avg"]])
X_train, X_test, y_train, y_test = train_test_split(X, df["target"])
for C in [0.01, 0.1, 1, 10]:
    for seed in range(5, 15):
        pass
'''
tree = ast.parse(code)

# 1. ast.unparse turns any node back into code text
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        print(node.lineno, ast.unparse(node.targets[0]))

# 2. What is a call's result assigned to? Start from each assignment and look inside it
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        target = ast.unparse(node.targets[0])
        for inner in ast.walk(node.value):
            if (isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "shift"):
                print("shift on line", inner.lineno, "is assigned to", target)

# 3. Keyword arguments, such as center=True
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        for kw in node.keywords:
            if kw.arg == "center" and ast.unparse(kw.value) == "True":
                print("center=True on line", node.lineno)

# 4. Line order: is anything fitted before the split?
def call_lines(tree, name):
    """Lines of every call to a function or method with this name."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if called == name:
                lines.append(node.lineno)
    return sorted(lines)

split_lines = call_lines(tree, "train_test_split")
fit_lines = call_lines(tree, "fit") + call_lines(tree, "fit_transform")
print("split:", split_lines, " fits:", fit_lines)

# 5. Loops: how many times does each one run?
def loop_size(for_node):
    """How many times a for loop runs, if the code shows it plainly. Otherwise None."""
    it = for_node.iter
    if isinstance(it, (ast.List, ast.Tuple)):
        return len(it.elts)
    if isinstance(it, ast.Call) and getattr(it.func, "id", None) == "range":
        try:
            return len(range(*[ast.literal_eval(a) for a in it.args]))
        except (ValueError, TypeError):
            return None
    return None

for node in ast.walk(tree):
    if isinstance(node, ast.For):
        print("loop on line", node.lineno, "runs", loop_size(node), "times")
```

```
4 df
5 df['target']
6 df['avg']
7 X
8 (X_train, X_test, y_train, y_test)
shift on line 5 is assigned to df['target']
center=True on line 6
split: [8]  fits: [7]
loop on line 9 runs 4 times
loop on line 10 runs 10 times
```

- `ast.unparse` is the easiest way to check a name or a value, as in `ast.unparse(kw.value) == "True"`.
- A node doesn't know its parent, so `ast.walk` alone can't tell you what a result is assigned to. Start from the assignment instead (trick 2).
- A call can span several lines. `node.lineno` is its first line and `node.end_lineno` its last. The Week 2 starter code has a helper, `node_lines(node)`, that returns all of them.
- Line order (trick 4) is only a rough guide. A helper function defined at the top, but called after the split, fools it.
- `loop_size` (trick 5) only understands a list or a `range` written in the loop line itself. For `for C in Cs:`, you would have to find where `Cs` was defined.

When a rule fails for reasons like these, write it down. It is a result for Week 4.

To see how any line looks as a tree, run `print(ast.dump(ast.parse("your line here"), indent=2))`. When you get stuck on a rule, dump the line you want to catch.

**What rules can't do.** A rule can't follow `n = -1` and then `shift(n)`, and it struggles with leaks hidden in helper functions or with renamed variables. It can't know what a column means. Those cases are the semantic tier, where the LLM has to prove itself in Week 3.

**Further reading:**
- The official reference, https://docs.python.org/3/library/ast.html. Read the overview of node classes, `ast.walk` and `ast.NodeVisitor`.
- "Green Tree Snakes", a friendlier guide to the same module: https://greentreesnakes.readthedocs.io/

### 4.2 How sure is a score?

A score measured on a few rows is uncertain. A rough 95% margin of error for an accuracy *p* measured on *n* rows is `2 × sqrt(p × (1 − p) / n)`. **Run this:**

```python
import math

def margin_of_error(accuracy, n):
    """Rough 95% margin of error for an accuracy measured on n rows."""
    return 2 * math.sqrt(accuracy * (1 - accuracy) / n)

for n in [20, 100, 1000]:
    print(n, f"80% +/- {100 * margin_of_error(0.8, n):.1f} points")
```

```
20 80% +/- 17.9 points
100 80% +/- 8.0 points
1000 80% +/- 2.5 points
```

80% on 20 rows could plausibly be anything from about 60% to nearly 100%. That is why the project rule for `tiny_eval_set` is 100 rows. Below that, the margin is too wide to tell a good model from a mediocre one. For backtests, the rule of at least 30 trades is a common rule of thumb for the smallest sample where an average starts to mean something. It is a convention, not a law.

A checker can find the test size by reading the code (`test_size=20`) or by running the script and counting the test rows or trades.

### 4.3 Best of many tries

**Run this.** It makes 200 strategies with no edge at all (their true average return is exactly zero) and reports the best one.

```python
import numpy as np

rng = np.random.default_rng(0)
days = 252 * 3                                     # three years of daily returns

def sharpe(r):
    return np.sqrt(252) * r.mean() / r.std()

sharpes = []
for trial in range(200):                           # 200 strategies with NO real edge
    daily_returns = rng.normal(0, 0.01, days)      # true average return is exactly 0
    sharpes.append(sharpe(daily_returns))

print("typical Sharpe:", round(np.median(sharpes), 2))
print("best of 200:   ", round(max(sharpes), 2))
```

The typical strategy has a Sharpe near 0, as it should. The best of 200 looks like a real strategy, but none of them is. This is what happens when someone tries 200 settings and reports only the winner.

A checker can count the tries from the code (`range(200)`, or the size of a parameter grid). The project rule is simple: flag `best_of_many` when the reported number is the best of 20 or more tries. The simulation explains why. Put the luck level in the finding's reason, for example "best of 200 tries: 200 strategies with no edge already reach a Sharpe of about 1.6". A reported score near the luck level means nothing. One far above it may be real, but it still has to be tested on data that wasn't searched.

The same idea works for accuracy. If every try has the same true accuracy on the same number of test rows, the best of many tries looks like this:

```python
import numpy as np

def luck_level_accuracy(n_tries, n_rows, true_accuracy=0.5, repeats=2000):
    """Typical best accuracy out of n_tries tries that are all, truly, equally good."""
    rng = np.random.default_rng(0)
    best = [rng.binomial(n_rows, true_accuracy, size=n_tries).max() / n_rows for _ in range(repeats)]
    return np.median(best)

print(luck_level_accuracy(20, 100))    # about 0.59: the best of 20 coin-flip models on 100 rows
print(luck_level_accuracy(200, 100))   # about 0.63
```

This treats the tries as unrelated, so it overstates luck a little. Tries scored on the same test rows tend to agree with each other.

When the tries are a `GridSearchCV` on the training data, followed by one score on the test set, the reported number is not the best of many: that is the correct way to search (see [3.4](#34-clean-scripts-that-look-leaky)). Flag it only if the code reports `best_score_`, or picks the best by its test score.

**Going further (optional):** the *Deflated Sharpe Ratio* (Bailey and López de Prado, 2014) makes this correction with a formula instead of a simulation.

### Check yourself

<details>
<summary>1. A model scores 70% on 50 test rows. What is the rough margin of error?</summary>

2 × sqrt(0.7 × 0.3 / 50) ≈ 0.13, so about ±13 points. The true accuracy could be anywhere from about 57% to 83%.
</details>

<details>
<summary>2. Why does the best of 200 random strategies look good?</summary>

Each Sharpe is a noisy estimate. Out of 200 noisy values, the largest is far above the average by chance alone.
</details>

---

## Part 5: Tools for Week 3

### 5.1 Scoring a detector

A detector reads a script and returns **findings**, each with a type and some lines. You score it by comparing its findings with your `labels.json`. There are two levels.

**Script level:** does the detector call the script leaky or clean?
- **False-alarm rate** = clean scripts flagged as leaky ÷ all clean scripts. Lower is better.
- **Miss rate** = leaky scripts called clean ÷ all leaky scripts. Lower is better.

**Flaw level:** in each script, compare the finding types with the labeled types.
- **True positive (TP):** a finding whose type matches a labeled flaw in that script.
- **False positive (FP):** a finding whose type is not labeled in that script.
- **False negative (FN):** a labeled flaw that no finding matches.
- **Precision** = TP ÷ (TP + FP). When the detector says "leak", how often is it right?
- **Recall** = TP ÷ (TP + FN). Of all the leaks, how many did it find?
- **F1** = 2 × precision × recall ÷ (precision + recall). One number that balances the two.

*Example:* the benchmark has 10 labeled flaws. A detector makes 9 findings, and 7 of them match a labeled flaw. TP = 7, FP = 2, FN = 3. Precision = 7/9 ≈ 0.78, recall = 7/10 = 0.70, F1 ≈ 0.74.

**When a count is zero.** If a detector never flags a type, its precision for that type is 0 ÷ 0, which is undefined. Show it as "-", not as 0% or 100%. The same goes for recall on a type that no script has.

**Line accuracy:** among the true positives, the share where the detector names at least one of your labeled lines. This is why you list every line that is part of a leak.

**Per tier:** compute precision, recall and F1 separately for the types in each tier. This shows whether rules really win the syntactic tier and the LLM the semantic one.

**Small numbers:** with 13 scripts, one mistake moves a score by several points. Always report counts next to percentages ("7/10, 70%"). After Week 1, every mentee's benchmark is in `submissions/`, and pooling them gives you far more scripts to score on.

### 5.2 Small open LLMs

- **Open** means the weights can be downloaded and run by anyone, for free. Code-trained models work best here, for example the Qwen2.5-Coder Instruct models (1.5B, 3B and 7B parameters). Newer small coder models work the same way.
- **Size:** the free Colab GPU (a T4) has 16 GB of memory. A 1.5B or 3B model runs comfortably. A 7B model fits if you load it in 4-bit.
- **Tokens and context window:** a model reads text as tokens, which are pieces of words. Its context window is how many tokens it can read at once. A 30-line script is small enough for any of these models.
- **Repeatable answers:** turn sampling off (`do_sample=False` in Hugging Face `transformers`) so the same script always gets the same answer. Otherwise your scores change from run to run.

The Week 3 starter code in `starter/week3/` loads the model, numbers the lines, turns sampling off and reads the JSON for you. Your job is the prompt.

**Prompting.** Describe the task, list the 9 types with a one-line definition each (from [3.2](#32-summary)), and ask for JSON only. Number the lines, because models are bad at counting them:

```python
def number_lines(source):
    return "\n".join(f"{i:>3}: {line}" for i, line in enumerate(source.splitlines(), start=1))
```

A prompt can look like this:

```text
You are reviewing Python code for evaluation mistakes.
The possible types are:
- future_info: uses values from later in time
- ... (one line for each of the 9 types)

Reply with JSON only, in this format:
{"flaws": [{"type": "<one of the types>", "lines": [<line numbers>], "reason": "<one sentence>"}]}
If the code has no flaw, reply {"flaws": []}.

Code (each line starts with its number):
  1: import pandas as pd
  2: ...
```

You can add one or two solved examples to the prompt (**few-shot prompting**). Never score the model on scripts that appear in its prompt.

**Read the output with care.** Parse it with `json.loads` inside a `try` block, and count how often parsing fails. That count is a result too. Common LLM failures are: inventing a leak in clean code, the right type on the wrong line, line numbers that don't exist, a type name not in the list, and describing a flaw in words but leaving it out of the JSON.

### 5.3 Fine-tuning and LoRA (optional extra)

**Fine-tuning** means training a pretrained model further on your own examples. Updating all of a model's weights needs more memory than a free GPU has. **LoRA** freezes the original weights and trains small extra matrices added alongside them, so it fits on a free GPU. **QLoRA** does the same on a model loaded in 4-bit.

The danger is that, with a few hundred examples written by a few people, the model learns your writing style instead of leaks (for example, "a variable named `holdout` means a leak"). Test a fine-tuned model on another mentee's scripts, and on a leak type you left out of training. If it gets worse on unseen types, that is a valid result. Measure it and report it.

---

## Part 6: Tools for Week 4

### 6.1 Failure analysis

For every miss and every false alarm, write one row:

| Script | Method | Expected | Got | Why it failed |
|---|---|---|---|---|
| `script_07.py` | rules | `preprocessing_before_split`, lines 9 and 14 | nothing | The fit is inside a helper, and the rule only checks top-level code |

Common reasons: the pattern was hidden in a helper or a renamed variable, a threshold was too strict or too loose, the type was right but the line was wrong, the LLM invented a flaw, or the LLM's output wasn't valid JSON. Group the rows by reason. The biggest group tells you what to fix next, or what a method can't do.

### 6.2 Reporting honestly

- Report what you measured, on which scripts, with counts.
- Report failures as well as wins. "The LLM did worse than rules on syntactic leaks" is a useful result.
- Don't copy numbers from papers, blogs or this primer. Your data is different.

---

## Glossary

| Term | Meaning |
|---|---|
| AST (abstract syntax tree) | Python's tree view of source code, where each node knows its line number ([4.1](#41-reading-code-with-ast)) |
| Backtest | Running a trading strategy on past prices to see what it would have earned |
| Bar | One time step of price data, such as one day |
| Basis point | 0.01%. Costs of 10 basis points means 0.1% |
| Cross-validation | Splitting the training data into folds and training and validating several times |
| F1 | One score that balances precision and recall |
| False alarm (false positive) | The detector says "leak" where there is none |
| Few-shot prompt | A prompt that includes a few solved examples |
| Fit | Learn numbers from data: model weights, a scaler's mean, chosen columns |
| Hard negative | Clean code that looks leaky ([3.4](#34-clean-scripts-that-look-leaky)) |
| Leakage | Any path by which information from the test set or the future reaches training |
| LoRA / QLoRA | Cheap fine-tuning that trains small extra matrices; QLoRA does it on a 4-bit model |
| OHLC | Open, high, low and close: the four prices of a bar |
| Pipeline | A scikit-learn object that chains steps, so each is fitted on training data only |
| Position | How much of an asset you hold: 1 in, 0 out, -1 short |
| Precision | Of everything flagged, the share that was really a leak |
| Random walk | A price that moves by pure chance. No honest model can predict it |
| Recall | Of all real leaks, the share that was found |
| Return | The % change in price from one bar to the next |
| Sharpe ratio | Average return ÷ its standard deviation, scaled to a year ([2.7](#27-the-sharpe-ratio)) |
| Signal | A rule's output on each bar that decides the position |
| Survivorship bias | Testing only on things that still exist today, such as current index members |
| Test set | Data kept aside and used once, at the end, for the final score |
| Tier | Our guess about which method should catch a leak type: syntactic, statistical or semantic |
| Transaction cost | What each trade costs: fees, taxes and the spread |
| Validation set | Data used to make choices (model, hyperparameters, threshold) before the final test |
