import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

prices = 100 + np.cumsum(rng.normal(0, 1, 500))

data = pd.DataFrame({"price": prices})
data["return"] = data["price"].pct_change()

data["signal"] = np.where(data["return"] > 0, 1, -1)

# Uses today's signal to capture today's return
data["strategy_return"] = data["signal"] * data["return"]

data["strategy_return"] = data["strategy_return"].fillna(0)

equity = (1 + data["strategy_return"]).cumprod()

print("Final portfolio value:", equity.iloc[-1])
print("Total return:", equity.iloc[-1] - 1)