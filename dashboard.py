"""Live dashboard for the ML-based Network Intrusion Detection System.

Reads the predictions written by detector.py and refreshes automatically.

    streamlit run dashboard.py
    streamlit run dashboard.py -- --results results/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BENIGN_LABELS = {"benign", "normal", "0"}
PALETTE = {"Benign": "#3FA37C", "DoS": "#E4572E", "DDoS": "#F3A712"}
FALLBACK = ["#4C78A8", "#B279A2", "#9D755D", "#72B7B2"]

# Legacy text format from the original script:
# Flow 10.0.0.2:5555 -> 10.0.0.1:8123, Protocol: TCP, Timestamp: 2025-01-01 10:00:00 - Prediction: DoS
LEGACY = re.compile(
    r"Flow (?P<src>\S+):(?P<sport>\d+) -> (?P<dst>\S+):(?P<dport>\d+), "
    r"Protocol: (?P<proto>\S+), Timestamp: (?P<ts>.+?) - Prediction: (?P<pred>.+)"
)


def results_path_from_cli() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--results", default="results/predictions.jsonl")
    args, _ = parser.parse_known_args()
    return args.results


@st.cache_data(ttl=2, show_spinner=False)
def load_results(path: str, mtime: float) -> pd.DataFrame:
    """Load JSON Lines from detector.py, or the legacy plain-text format."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            rows.append(json.loads(line))
        elif m := LEGACY.match(line):
            rows.append(dict(timestamp=m["ts"], interface="", src_ip=m["src"],
                             src_port=m["sport"], dst_ip=m["dst"], dst_port=m["dport"],
                             protocol=m["proto"], packets_rate=None,
                             prediction=m["pred"].strip()))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["prediction"] = df["prediction"].astype(str)
    df["is_attack"] = ~df["prediction"].str.lower().isin(BENIGN_LABELS)
    df["source"] = df["src_ip"] + ":" + df["src_port"].astype(str)
    df["destination"] = df["dst_ip"] + ":" + df["dst_port"].astype(str)
    return df.sort_values("timestamp", ascending=False, ignore_index=True)


def color_map(labels) -> dict[str, str]:
    cmap, i = {}, 0
    for label in labels:
        if label in PALETTE:
            cmap[label] = PALETTE[label]
        else:
            cmap[label] = FALLBACK[i % len(FALLBACK)]
            i += 1
    return cmap


def style_figure(fig, height=300):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0, title=None),
        font=dict(size=13),
    )
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", title=None)
    return fig


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="NIDS Dashboard", page_icon=":material/shield:", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1400px;}
      [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
                                border-radius: 10px; padding: 14px 18px;}
      [data-testid="stMetricLabel"] p {font-size: .9rem; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    path = st.text_input("Results file", value=results_path_from_cli())
    refresh = st.select_slider("Auto-refresh", options=[0, 2, 5, 10, 30], value=5,
                               format_func=lambda s: "Off" if s == 0 else f"Every {s}s")

st.title("Network Intrusion Detection")
st.caption("KNN classifier on NTLFlowLyzer flow features, Mininet SDN testbed")


@st.fragment(run_every=refresh or None)
def live_view() -> None:
    file = Path(path)
    if not file.exists():
        st.info(f"Waiting for results at `{path}`. Start the detector with "
                "`sudo python3 detector.py` and this page will update on its own.")
        return

    df = load_results(path, file.stat().st_mtime)
    if df.empty:
        st.info("The results file is empty so far.")
        return

    labels = sorted(df["prediction"].unique())
    cmap = color_map(labels)

    f1, f2, f3 = st.columns([2, 1, 1])
    chosen = f1.multiselect("Prediction", labels, default=labels)
    protocols = sorted(df["protocol"].dropna().unique())
    chosen_proto = f2.multiselect("Protocol", protocols, default=protocols)
    ip_query = f3.text_input("Search IP", placeholder="e.g. 10.0.0.3")

    view = df[df["prediction"].isin(chosen) & df["protocol"].isin(chosen_proto)]
    if ip_query:
        view = view[view["source"].str.contains(ip_query, regex=False)
                    | view["destination"].str.contains(ip_query, regex=False)]

    attacks = view[view["is_attack"]]
    total, n_attacks = len(view), len(attacks)
    top_target = attacks["dst_ip"].mode().iat[0] if n_attacks else "None"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flows analyzed", f"{total:,}")
    c2.metric("Attacks detected", f"{n_attacks:,}")
    c3.metric("Attack share", f"{(n_attacks / total * 100 if total else 0):.1f}%")
    c4.metric("Most targeted host", top_target)

    if n_attacks:
        kinds = ", ".join(f"{k} ({v})" for k, v in attacks["prediction"].value_counts().items())
        st.error(f"Malicious traffic detected: {kinds}", icon=":material/warning:")
    else:
        st.success("No attacks in the current view", icon=":material/check_circle:")

    left, right = st.columns([2, 1], gap="large")
    with left:
        st.subheader("Flows over time")
        timeline = (view.dropna(subset=["timestamp"])
                    .groupby([pd.Grouper(key="timestamp", freq="1s"), "prediction"])
                    .size().reset_index(name="flows"))
        if timeline.empty:
            st.caption("No timestamps to plot.")
        else:
            fig = px.bar(timeline, x="timestamp", y="flows", color="prediction",
                         color_discrete_map=cmap)
            st.plotly_chart(style_figure(fig), width="stretch")
    with right:
        st.subheader("Prediction mix")
        mix = view["prediction"].value_counts().reset_index()
        fig = px.pie(mix, names="prediction", values="count", hole=0.6,
                     color="prediction", color_discrete_map=cmap)
        fig.update_traces(textinfo="percent", sort=False)
        st.plotly_chart(style_figure(fig), width="stretch")

    if n_attacks:
        st.subheader("Top attacking sources")
        top = attacks["src_ip"].value_counts().head(10).reset_index()
        fig = px.bar(top, x="count", y="src_ip", orientation="h",
                     color_discrete_sequence=[PALETTE["DoS"]])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_figure(fig, height=260), width="stretch")

    st.subheader("Flow log")
    table = view[["timestamp", "source", "destination", "protocol", "interface",
                  "packets_rate", "prediction"]]
    st.dataframe(
        table.style.apply(
            lambda col: [f"color: {cmap.get(v, '')}; font-weight: 600" for v in col],
            subset=["prediction"]),
        hide_index=True, width="stretch", height=420,
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm:ss"),
            "source": "Source",
            "destination": "Destination",
            "protocol": "Protocol",
            "interface": "Interface",
            "packets_rate": st.column_config.NumberColumn("Packets/s", format="%.1f"),
            "prediction": "Prediction",
        },
    )
    st.download_button("Download filtered log (CSV)", table.to_csv(index=False),
                       file_name="nids_predictions.csv", mime="text/csv")
    st.caption(f"Last updated {datetime.now():%H:%M:%S} from `{path}`")


live_view()
