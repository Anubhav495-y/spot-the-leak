import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(42)

prices = 100 + np.cumsum(rng.normal(0, 1, 1000))
data = pd.DataFrame({"price": prices})

data["target"] = data["price"].shift(-1)
data["feature"] = data["price"]

data = data.dropna()

X = data[["feature"]]
y = data["target"]

split = TimeSeriesSplit(n_splits=5)

for train_idx, test_idx in split.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("MSE:", mean_squared_error(y_test, predictions))