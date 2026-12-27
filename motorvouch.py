"""Predict whether a used car is acceptable from six ordered ratings, and check it beats guessing."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# The order matters: sorted by the alphabet, "high" would come before "low".
ORDER = {
    "buying": ["low", "med", "high", "vhigh"], "maint": ["low", "med", "high", "vhigh"],
    "doors": ["2", "3", "4", "5more"], "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"], "safety": ["low", "med", "high"],
}
NAMES = {"buying": "Price", "maint": "Running costs", "doors": "Doors", "persons": "Seats",
         "lug_boot": "Boot size", "safety": "Safety"}

cars = pd.read_csv("cars.csv", dtype=str, header=None)
cars.columns = [*ORDER, "rating"]
x, y = cars[list(ORDER)], cars["rating"] != "unacc"
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)


def encoder():
    return OrdinalEncoder(categories=list(ORDER.values()))


models = {
    "Logistic regression": make_pipeline(encoder(), StandardScaler(), LogisticRegression()),
    "Decision tree": make_pipeline(encoder(), DecisionTreeClassifier(random_state=42)),
}


if __name__ == "__main__":
    print(f"{len(cars)} cars, {y.mean():.1%} acceptable; always saying no scores {1 - y_test.mean():.1%}")
    for name, model in models.items():
        folds = cross_val_score(model, x_train, y_train, cv=5)
        model.fit(x_train, y_train)
        tn, fp, fn, tp = confusion_matrix(y_test, model.predict(x_test)).ravel()
        print(f"{name}: cross-validation {folds.mean():.1%}, test {(tn + tp) / len(y_test):.1%}, "
              f"wrongly accepted {fp}, wrongly rejected {fn}, of {len(y_test)}")

    drop = permutation_importance(models["Decision tree"], x_test, y_test, n_repeats=30, random_state=42)
    drop = pd.Series(drop.importances_mean * 100, index=[NAMES[c] for c in x]).sort_values()
    print(drop.round(1).to_string())
    ax = drop.plot.barh(color="#0e7490", figsize=(7, 3.6))
    ax.bar_label(ax.containers[0], fmt="%.1f", padding=3)
    ax.set(xlabel="Accuracy lost when this is scrambled (percentage points)", title="What the decision tree relies on")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("importance.png", dpi=150)
