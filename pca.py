"""Stage 2: reduce the scaled features with PCA.

    python pca.py

Writes data/pca.csv and models/pca.joblib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.decomposition import PCA

from features import FEATURE_COLUMNS


def run(data: Path, output: Path, pca_path: Path, variance: float = 0.999) -> None:
    df = pd.read_csv(data)
    pca = PCA(n_components=variance, svd_solver="full")
    Z = pca.fit_transform(df[FEATURE_COLUMNS].to_numpy())
    out = pd.DataFrame(Z, columns=[f"pc{i + 1}" for i in range(Z.shape[1])])
    out["Label"] = df["Label"]
    pca_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    joblib.dump(pca, pca_path)
    print(f"[2/3] PCA: {len(FEATURE_COLUMNS)} features -> {Z.shape[1]} components, "
          f"{pca.explained_variance_ratio_.sum():.2%} of variance kept -> {pca_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/preprocessed.csv"))
    p.add_argument("--output", type=Path, default=Path("data/pca.csv"))
    p.add_argument("--pca", type=Path, default=Path("models/pca.joblib"))
    p.add_argument("--variance", type=float, default=0.999, help="share of variance to keep")
    a = p.parse_args()
    run(a.data, a.output, a.pca, a.variance)
