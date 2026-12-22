"""Run every training stage in order: preprocessing -> PCA -> split + KNN.

    python run_pipeline.py --dataset-dir data/cicids2017

detector.py then loads models/scaler.joblib, models/pca.joblib and models/knn.joblib.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import model
import pca
import preprocessing

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=Path("data/cicids2017"))
    p.add_argument("--testbed-dir", type=Path, default=Path("testbed_data/train"))
    p.add_argument("--min-f1", type=float, default=0.95, help="save the model only above this macro F1")
    a = p.parse_args()

    data, models = Path("data"), Path("models")
    # Train into a staging folder so a rejected model never replaces a working one.
    staging = models / "candidate"
    preprocessing.run(a.dataset_dir, a.testbed_dir, data / "preprocessed.csv", staging / "scaler.joblib")
    pca.run(data / "preprocessed.csv", data / "pca.csv", staging / "pca.joblib")
    if not model.run(data / "pca.csv", staging / "knn.joblib", Path("reports"), a.min_f1):
        sys.exit("Model rejected. The previous model in models/ is unchanged.")
    for f in ("scaler.joblib", "pca.joblib", "knn.joblib"):
        (staging / f).replace(models / f)
    staging.rmdir()
    print("Ready: sudo python3 detector.py")
