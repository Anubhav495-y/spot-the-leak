import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

prices = 100 + np.cumsum(rng.normal(0, 1, 500))
data = pd.DataFrame({"price": prices})

data["return"] = data["price"].pct_change()
data["signal"] = np.where(data["return"] > 0, 1, -1)

# Use previous day's signal
data["strategy_return"] = data["signal"].shift(1) * data["return"]

# Deduct transaction costs when position changes
data["trades"] = data["signal"].diff().abs().fillna(0)
data["strategy_return"] -= data["trades"] * 0.001

data["strategy_return"] = data["strategy_return"].fillna(0)

equity = (1 + data["strategy_return"]).cumprod()

print("Final portfolio value:", equity.iloc[-1])
print("Total return:", equity.iloc[-1] - 1)