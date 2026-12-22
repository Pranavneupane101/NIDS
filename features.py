"""Feature definitions shared by training and live detection.

Keeping them in one place guarantees that the model sees the same columns, in
the same order and the same units, in both cases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# CICFlowMeter column (CICIDS2017) -> NTLFlowLyzer column (live capture)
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
IAT_COLUMNS = ["fwd_packets_IAT_std", "fwd_packets_IAT_mean"]
WINDOW_COLUMNS = ["bwd_init_win_bytes", "fwd_init_win_bytes"]
CLASSES = ["Benign", "DDoS", "DoS"]


def from_cicids(df: pd.DataFrame) -> pd.DataFrame:
    """Rename CICIDS2017 columns and align missing-window handling."""
    out = df[list(FEATURE_MAPPING)].rename(columns=FEATURE_MAPPING).astype("float64")
    # CICFlowMeter writes -1 when no window was seen, NTLFlowLyzer writes 0.
    out[WINDOW_COLUMNS] = out[WINDOW_COLUMNS].clip(lower=0)
    return out


def from_ntlflowlyzer(df: pd.DataFrame) -> pd.DataFrame:
    """Select the live columns and convert them to CICIDS2017 units."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Feature CSV is missing columns: {missing}")
    out = df[FEATURE_COLUMNS].astype("float64")
    # NTLFlowLyzer returns the raw timestamp (about 1.7e9) as the IAT of a
    # single-packet direction. There is no gap to measure, so it means 0.
    out[IAT_COLUMNS] = out[IAT_COLUMNS].mask(out[IAT_COLUMNS] > 1e8, 0.0)
    # NTLFlowLyzer reports seconds, CICIDS2017 uses microseconds.
    out[IAT_COLUMNS] *= 1e6
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
