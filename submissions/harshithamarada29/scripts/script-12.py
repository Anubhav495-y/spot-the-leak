import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(42)

groups = np.repeat(np.arange(100), 10)

X = np.column_stack((
    groups,
    rng.normal(size=1000)
))

y = (groups % 2).astype(int)

split = GroupShuffleSplit(
    n_splits=1, test_size=0.2, random_state=42
)

train_idx, test_idx = next(split.split(X, y, groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Train groups:", len(set(groups[train_idx])))
print("Test groups:", len(set(groups[test_idx])))
print("Accuracy:", model.score(X_test, y_test))