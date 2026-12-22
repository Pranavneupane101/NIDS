"""Train the KNN classifier used by detector.py.

Script version of notebooks/model.ipynb. Reads the output of preprocessing.py,
picks k with 5-fold cross-validation, evaluates on a 30% hold-out split and
saves the model.

    python model.py                       # search k in 1..20
    python model.py --k 1                 # skip the search
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from preprocessing import FEATURE_COLUMNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def choose_k(X, y, k_max: int) -> int:
    scores = []
    for k in range(1, k_max + 1):
        s = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=5, scoring="accuracy", n_jobs=-1).mean()
        scores.append(s)
        print(f"k={k:2d}  cv accuracy={s:.4f}")
    return int(np.argmax(scores)) + 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/preprocessed_dataframe.csv"))
    p.add_argument("--model", type=Path, default=Path("models/knn_model_v7y.joblib"))
    p.add_argument("--k", type=int, default=None, help="number of neighbours; searched if omitted")
    p.add_argument("--k-max", type=int, default=20)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.data).dropna(subset=["Label"])
    X, y = df[FEATURE_COLUMNS], df["Label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    k = args.k or choose_k(X_train, y_train, args.k_max)
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    print(f"\nk={k}  test accuracy={accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, digits=4))

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(knn, args.model)
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.title("KNN confusion matrix")
    plt.savefig(args.model.with_suffix(".confusion.png"), dpi=150, bbox_inches="tight")
    print(f"saved model to {args.model}")


if __name__ == "__main__":
    main()
