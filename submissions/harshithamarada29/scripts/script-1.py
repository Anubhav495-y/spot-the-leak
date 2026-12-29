import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)

close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 1000)))
returns = pd.Series(close).pct_change()

data = pd.DataFrame({
    "feature": returns.shift(-1),
    "target": (returns.shift(-1) > 0).astype(int)
})

data = data.dropna()

X = data[["feature"]]
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LogisticRegression()
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
