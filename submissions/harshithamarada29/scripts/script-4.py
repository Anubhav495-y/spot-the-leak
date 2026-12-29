from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

X, y = make_classification(
    n_samples=1000, n_features=10, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

best_score = 0

for i in range(20):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=i + 1,
        random_state=42
    )
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))

    if score > best_score:
        best_score = score

print("Best accuracy:", best_score)