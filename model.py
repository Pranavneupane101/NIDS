"""Stage 3: split the PCA data, train KNN and save it only if it is good enough.

    python model.py

k is chosen by 5-fold cross-validation on the training part. The model is
written to models/knn.joblib only when the held-out macro F1 reaches --min-f1,
so detector.py never picks up a poor model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def run(data: Path, model_path: Path, reports: Path, min_f1: float = 0.95,
        ks: tuple[int, ...] = (1, 3, 5, 7, 9, 15), seed: int = 42) -> bool:
    df = pd.read_csv(data)
    X, y = df.drop(columns="Label").to_numpy(), df["Label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    print(f"[3/3] split: {len(X_train)} train / {len(X_test)} test")

    search = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": list(ks)}, cv=5, scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    for k, s in zip(ks, search.cv_results_["mean_test_score"]):
        print(f"      k={k:<2d} cv macro F1={s:.4f}")

    knn = search.best_estimator_
    pred = knn.predict(X_test)
    acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
    print(f"[3/3] best k={knn.n_neighbors}  test accuracy={acc:.4f}  macro F1={f1:.4f}")
    print(classification_report(y_test, pred, digits=4))

    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(
        {"k": knn.n_neighbors, "components": X.shape[1], "test_accuracy": round(acc, 4),
         "test_macro_f1": round(f1, 4), "train_rows": len(X_train), "test_rows": len(X_test)}, indent=2) + "\n")
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", values_format="d")
    plt.title(f"PCA + KNN (k={knn.n_neighbors}), held-out test set")
    plt.savefig(reports / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    if f1 < min_f1:
        print(f"[3/3] macro F1 is below {min_f1}; model NOT saved")
        return False
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(knn, model_path, compress=3)
    print(f"[3/3] model accepted -> {model_path}")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/pca.csv"))
    p.add_argument("--model", type=Path, default=Path("models/knn.joblib"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--min-f1", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    sys.exit(0 if run(a.data, a.model, a.reports, a.min_f1, seed=a.seed) else 1)
