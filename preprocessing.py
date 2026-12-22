"""Stage 1: clean, balance and scale CICIDS2017.

    python preprocessing.py --dataset-dir data/cicids2017

Labelled Mininet sessions in testbed_data/train/ (made with detector.py --collect)
are added, so the model also learns what hping3 SYN floods look like.

Writes data/preprocessed.csv and models/scaler.joblib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import MinMaxScaler

from features import CLASSES, FEATURE_COLUMNS, from_cicids

SOURCE_FILES = {
    "benign": "Benign-Monday-no-metadata.parquet",
    "dos": "DoS-Wednesday-no-metadata.parquet",
    "ddos": "DDoS-Friday-no-metadata.parquet",
}
DOS_SUBTYPES = ["DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS slowloris"]


def load_raw(dataset_dir: Path) -> pd.DataFrame:
    benign, dos, ddos = (pd.read_parquet(dataset_dir / SOURCE_FILES[k]) for k in ("benign", "dos", "ddos"))
    # Attack days also contain benign flows; benign traffic comes from Monday only.
    df = pd.concat([ddos[ddos["Label"] != "Benign"], dos[dos["Label"] != "Benign"], benign], ignore_index=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = from_cicids(df)
    out["Label"] = df["Label"].astype(str).replace(DOS_SUBTYPES, "DoS")
    out = out[out["Label"].isin(CLASSES)]  # also drops the 11 Heartbleed rows
    return out.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()


def balance(df: pd.DataFrame, per_class: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    X, y = df[FEATURE_COLUMNS], df["Label"]
    counts = y.value_counts()
    X, y = RandomUnderSampler(sampling_strategy={c: min(per_class, n) for c, n in counts.items()},
                              random_state=seed).fit_resample(X, y)
    if y.value_counts().nunique() > 1:  # only needed if a class is smaller than per_class
        X, y = SMOTE(random_state=seed).fit_resample(X, y)
    return X, y


def run(dataset_dir: Path, testbed_dir: Path, output: Path, scaler_path: Path, per_class: int = 100_000, seed: int = 42) -> None:
    df = clean(load_raw(dataset_dir))
    print("[1/3] rows after cleaning:", df["Label"].value_counts().to_dict())
    X, y = balance(df, per_class, seed)
    sessions = sorted(testbed_dir.glob("*.csv"))
    if sessions:
        extra = pd.concat([pd.read_csv(f) for f in sessions], ignore_index=True)
        print(f"[1/3] adding {len(extra)} Mininet flows from {len(sessions)} sessions:",
              extra["Label"].value_counts().to_dict())
        # A single SYN flood flow is identical in DoS and DDoS, so conflicting labels
        # would only confuse the model. detector.py separates them by source count.
        extra["Label"] = extra["Label"].replace("DDoS", "DoS")
        # The attacker picks the TCP window freely (hping3 -w). Randomise it so the model
        # learns the flood pattern instead of memorising one window value.
        attack = extra["Label"] != "Benign"
        extra["fwd_init_win_bytes"] = extra["fwd_init_win_bytes"].mask(
            attack, pd.Series(np.random.default_rng(seed).integers(0, 65536, len(extra)), index=extra.index))
        X = pd.concat([X, extra[FEATURE_COLUMNS]], ignore_index=True)
        y = pd.concat([y, extra["Label"]], ignore_index=True)
    scaler = MinMaxScaler()
    scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLUMNS)
    scaled["Label"] = y.to_numpy()
    for p in (output, scaler_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    scaled.to_csv(output, index=False)
    joblib.dump(scaler, scaler_path)
    print(f"[1/3] {len(scaled)} rows -> {output}, scaler -> {scaler_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=Path("data/cicids2017"))
    p.add_argument("--testbed-dir", type=Path, default=Path("testbed_data/train"))
    p.add_argument("--output", type=Path, default=Path("data/preprocessed.csv"))
    p.add_argument("--scaler", type=Path, default=Path("models/scaler.joblib"))
    p.add_argument("--per-class", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.dataset_dir, a.testbed_dir, a.output, a.scaler, a.per_class, a.seed)
