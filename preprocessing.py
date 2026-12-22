"""Build the training set for the NIDS model from CICIDS2017.

Script version of notebooks/preprocessing.ipynb. It produces the same two
artifacts the detector needs:

    data/preprocessed_dataframe.csv   scaled, balanced training data
    models/min_max_scaler_v2.pkl      MinMaxScaler used at inference time

Dataset: https://www.kaggle.com/datasets/dhoogla/cicids2017 (parquet files)

    kaggle datasets download -d dhoogla/cicids2017
    unzip cicids2017.zip -d data/cicids2017
    python preprocessing.py --dataset-dir data/cicids2017
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import MinMaxScaler

SOURCE_FILES = {
    "benign": "Benign-Monday-no-metadata.parquet",
    "dos": "DoS-Wednesday-no-metadata.parquet",
    "ddos": "DDoS-Friday-no-metadata.parquet",
}

# CICFlowMeter column -> NTLFlowLyzer column (the names detector.py sees live).
# These 12 were kept after random-forest importance (>= 0.01) and removing
# features correlated above 0.85.
FEATURE_MAPPING = {
    "Bwd Packet Length Mean": "bwd_payload_bytes_mean",
    "Packet Length Variance": "payload_bytes_variance",
    "Fwd IAT Std": "fwd_packets_IAT_std",
    "Fwd Packet Length Mean": "fwd_payload_bytes_mean",
    "Fwd Packet Length Max": "fwd_payload_bytes_max",
    "Bwd Header Length": "bwd_total_header_bytes",
    "Fwd Header Length": "fwd_total_header_bytes",
    "Bwd Packets/s": "bwd_packets_rate",
    "Flow Packets/s": "packets_rate",
    "Init Bwd Win Bytes": "bwd_init_win_bytes",
    "Fwd IAT Mean": "fwd_packets_IAT_mean",
    "Init Fwd Win Bytes": "fwd_init_win_bytes",
}
FEATURE_COLUMNS = list(FEATURE_MAPPING.values())

DOS_SUBTYPES = ["DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS slowloris"]
CLASSES = ["Benign", "DoS", "DDoS"]


def load_raw(dataset_dir: Path) -> pd.DataFrame:
    benign = pd.read_parquet(dataset_dir / SOURCE_FILES["benign"])
    dos = pd.read_parquet(dataset_dir / SOURCE_FILES["dos"])
    ddos = pd.read_parquet(dataset_dir / SOURCE_FILES["ddos"])
    # attack days also contain benign flows; keep benign traffic from Monday only
    dos = dos[dos["Label"] != "Benign"]
    ddos = ddos[ddos["Label"] != "Benign"]
    df = pd.concat([ddos, dos, benign], axis=0, ignore_index=True)
    return df[df["Label"] != "Heartbleed"]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[list(FEATURE_MAPPING) + ["Label"]].rename(columns=FEATURE_MAPPING)
    out.loc[out["Label"].isin(DOS_SUBTYPES), "Label"] = "DoS"
    out = out[out["Label"].isin(CLASSES)]
    # a few CICIDS2017 rows carry inf/NaN in the rate columns
    out = out.replace([float("inf"), float("-inf")], pd.NA).dropna()
    return out


def balance(X: pd.DataFrame, y: pd.Series, per_class: int, seed: int):
    strategy = {c: min(per_class, int((y == c).sum())) for c in y.unique()}
    X, y = RandomUnderSampler(sampling_strategy=strategy, random_state=seed).fit_resample(X, y)
    return SMOTE(sampling_strategy="auto", random_state=seed).fit_resample(X, y)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=Path("data/cicids2017"))
    p.add_argument("--output", type=Path, default=Path("data/preprocessed_dataframe.csv"))
    p.add_argument("--scaler", type=Path, default=Path("models/min_max_scaler_v2.pkl"))
    p.add_argument("--per-class", type=int, default=100_000, help="rows per class after balancing")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = select_features(load_raw(args.dataset_dir))
    print("class counts before balancing:\n", df["Label"].value_counts().to_string())

    X, y = balance(df[FEATURE_COLUMNS], df["Label"], args.per_class, args.seed)

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLUMNS)
    X_scaled["Label"] = y.to_numpy()

    args.scaler.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, args.scaler)
    X_scaled.to_csv(args.output, index=False)
    print(f"saved {len(X_scaled)} rows to {args.output} and scaler to {args.scaler}")


if __name__ == "__main__":
    main()
