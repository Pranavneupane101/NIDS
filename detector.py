"""Mininet testbed for the ML-based Network Intrusion Detection System.

Builds a two-switch SDN topology, launches DoS and DDoS traffic with hping3,
captures packets with tcpdump, extracts flow features with NTLFlowLyzer and
classifies every flow with the trained KNN model. Predictions are written as
JSON Lines so the Streamlit dashboard (dashboard.py) can display them live.

Run with root privileges, with a POX controller listening on 127.0.0.1:6633:

    sudo python3 detector.py
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import pandas as pd
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo

log = logging.getLogger("nids")

TARGET_PORT = 8123
WORK_DIR = Path("/tmp/nids")

# Features selected during training, in the order the scaler expects them.
FEATURE_COLUMNS = [
    "bwd_payload_bytes_mean",
    "payload_bytes_variance",
    "fwd_packets_IAT_std",
    "fwd_payload_bytes_mean",
    "fwd_payload_bytes_max",
    "bwd_total_header_bytes",
    "fwd_total_header_bytes",
    "bwd_packets_rate",
    "packets_rate",
    "bwd_init_win_bytes",
    "fwd_packets_IAT_mean",
    "fwd_init_win_bytes",
]

NTL_CONFIG_TEMPLATE = {
    "number_of_threads": 4,
    "feature_extractor_min_flows": 2500,
    "writer_min_rows": 1000,
    "read_packets_count_value_log_info": 1_000_000,
    "check_flows_ending_min_flows": 20_000,
    "capturer_updating_flows_min_value": 5000,
    "max_flow_duration": 120_000,
    "activity_timeout": 300,
    "floating_point_unit": ".4f",
    "max_rows_number": 800_000,
    "features_ignore_list": [],
}


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #
@dataclass
class FlowPrediction:
    timestamp: str
    interface: str
    src_ip: str
    src_port: str
    dst_ip: str
    dst_port: str
    protocol: str
    packets_rate: float
    prediction: str

    @classmethod
    def from_flow_id(cls, flow_id: str, interface: str, packets_rate: float,
                     prediction: str) -> "FlowPrediction":
        # NTLFlowLyzer flow ids look like: src_srcport_dst_dstport_proto_date time
        parts = flow_id.split("_")
        return cls(
            timestamp=" ".join(parts[5:]),
            interface=interface,
            src_ip=parts[0],
            src_port=parts[1],
            dst_ip=parts[2],
            dst_port=parts[3],
            protocol=parts[4],
            packets_rate=round(float(packets_rate), 4),
            prediction=prediction,
        )


# --------------------------------------------------------------------------- #
# Topology and traffic
# --------------------------------------------------------------------------- #
class IDSTopo(Topo):
    """s1 hosts h1-h2, s2 hosts h3-h7, and the two switches are linked."""

    def build(self) -> None:
        s1 = self.addSwitch("s1", cls=OVSSwitch)
        s2 = self.addSwitch("s2", cls=OVSSwitch)
        for i in range(1, 8):
            host = self.addHost(f"h{i}")
            self.addLink(s1 if i <= 2 else s2, host)
        self.addLink(s1, s2)


def prepare_hosts(net: Mininet) -> None:
    """Make sure hping3 is available and start a TCP listener on every host.

    Mininet hosts share the root filesystem, so DNS and package installs only
    need to happen once rather than once per host.
    """
    if shutil.which("hping3") is None:
        log.info("Installing hping3 (one-time)...")
        h1 = net.get("h1")
        h1.cmd("sed -i 's/nameserver 127\\.0\\.0\\.53/nameserver 8.8.8.8/' /etc/resolv.conf")
        h1.cmd("apt-get update -y && apt-get install -y hping3")
    for host in net.hosts:
        host.cmd(f"nc -lk -p {TARGET_PORT} > /dev/null 2>&1 &")


def launch_hping(host, target_ip: str, packets: int, interval_us: int) -> None:
    host.cmd(f"hping3 -c {packets} -S -p {TARGET_PORT} -i u{interval_us} {target_ip} "
             "> /dev/null 2>&1 &")


def dos_attack(net: Mininet, packets: int, interval_us: int) -> None:
    """Single-source SYN flood: h2 -> h1."""
    h1, h2 = net.get("h1", "h2")
    log.info("DoS: h2 -> h1 (%d SYN packets)", packets)
    launch_hping(h2, h1.IP(), packets, interval_us)


def ddos_attack(net: Mininet, packets: int, interval_us: int) -> None:
    """Multi-source SYN flood: h4-h7 -> h3."""
    target = net.get("h3")
    attackers = [net.get(f"h{i}") for i in range(4, 8)]
    log.info("DDoS: h4-h7 -> h3 (%d SYN packets each)", packets)
    for attacker in attackers:
        launch_hping(attacker, target.IP(), packets, interval_us)


# --------------------------------------------------------------------------- #
# Capture and feature extraction
# --------------------------------------------------------------------------- #
def switch_interfaces() -> list[str]:
    """Return the switch-side interfaces (s1-ethX, s2-ethX), excluding NAT."""
    out = subprocess.run(["ip", "-br", "link"], capture_output=True, text=True, check=True)
    names = [line.split()[0].split("@")[0] for line in out.stdout.splitlines() if line.strip()]
    return [n for n in names if n.startswith(("s1-eth", "s2-eth")) and "nat" not in n]


def start_capture(interface: str, pcap: Path, seconds: int) -> subprocess.Popen:
    pcap.unlink(missing_ok=True)
    cmd = ["timeout", str(seconds), "tcpdump", "-i", interface, "-w", str(pcap),
           "tcp", "port", str(TARGET_PORT)]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def packet_count(pcap: Path) -> int:
    if not pcap.exists() or pcap.stat().st_size == 0:
        return 0
    out = subprocess.run(["tshark", "-r", str(pcap), "-T", "fields", "-e", "frame.number"],
                         capture_output=True, text=True)
    return len(out.stdout.splitlines())


def write_ntl_config(pcap: Path, csv: Path, config: Path) -> None:
    cfg = dict(NTL_CONFIG_TEMPLATE, pcap_file_address=str(pcap), output_file_address=str(csv))
    config.write_text(json.dumps(cfg, indent=4))


def extract_features(pcap: Path, csv: Path, config: Path) -> bool:
    csv.unlink(missing_ok=True)
    write_ntl_config(pcap, csv, config)
    try:
        subprocess.run(["ntlflowlyzer", "-c", str(config)], check=True,
                       stdout=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        log.error("NTLFlowLyzer failed on %s: %s", pcap.name, exc)
        return False
    return csv.exists()


def merge_per_second(csv: Path, out: Path) -> None:
    """Optional: aggregate flows into one row per second for analysis."""
    df = pd.read_csv(csv)
    if "timestamp" not in df.columns or df.empty:
        log.warning("Skipping per-second merge for %s (no timestamp column)", csv.name)
        return
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")
    numeric = df.select_dtypes("number").resample("1s").mean()
    other = df.select_dtypes(exclude="number").resample("1s").first()
    pd.concat([numeric, other], axis=1).reset_index().to_csv(out, index=False)
    log.info("Per-second summary saved to %s", out)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
class Detector:
    def __init__(self, model_path: Path, scaler_path: Path, labels: dict[str, str]):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.labels = labels

    def classify(self, csv: Path, interface: str) -> list[FlowPrediction]:
        df = pd.read_csv(csv)
        if df.empty:
            log.warning("No flows extracted on %s", interface)
            return []
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Feature CSV is missing columns: {missing}")

        features = self.scaler.transform(df[FEATURE_COLUMNS])
        raw = self.model.predict(features)
        return [
            FlowPrediction.from_flow_id(fid, interface, rate, self.labels.get(str(p), str(p)))
            for fid, rate, p in zip(df["flow_id"], df["packets_rate"], raw)
        ]


def parse_labels(spec: str | None) -> dict[str, str]:
    """'0=Benign,1=DoS,2=DDoS' -> {'0': 'Benign', ...}. Empty means use raw labels."""
    if not spec:
        return {}
    return dict(item.split("=", 1) for item in spec.split(","))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path("models/knn_model_v7y.joblib"))
    p.add_argument("--scaler", type=Path, default=Path("models/min_max_scaler_v2.pkl"))
    p.add_argument("--output", type=Path, default=Path("results/predictions.jsonl"),
                   help="JSON Lines file read by the dashboard")
    p.add_argument("--labels", default=None,
                   help='Map model outputs to names, e.g. "0=Benign,1=DoS,2=DDoS"')
    p.add_argument("--capture-seconds", type=int, default=10)
    p.add_argument("--packets", type=int, default=1000, help="SYN packets per attacker")
    p.add_argument("--interval-us", type=int, default=10_000, help="Gap between packets (µs)")
    p.add_argument("--min-packets", type=int, default=50, help="Skip captures smaller than this")
    p.add_argument("--controller-ip", default="127.0.0.1")
    p.add_argument("--controller-port", type=int, default=6633)
    p.add_argument("--merge", action="store_true", help="Also write per-second summaries")
    p.add_argument("--cli", action="store_true", help="Open the Mininet CLI before shutdown")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    setLogLevel("warning")

    detector = Detector(args.model, args.scaler, parse_labels(args.labels))
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)

    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    net = Mininet(
        topo=IDSTopo(),
        switch=OVSSwitch,
        controller=lambda name: RemoteController(name, ip=args.controller_ip,
                                                 port=args.controller_port),
    )
    net.addNAT().configDefault()

    try:
        net.start()
        loss = net.pingAll()
        log.info("Network up (ping loss %.0f%%)", loss)
        prepare_hosts(net)

        interfaces = switch_interfaces()
        log.info("Capturing on %s", ", ".join(interfaces))
        captures = {i: start_capture(i, WORK_DIR / f"capture_{i}.pcap", args.capture_seconds)
                    for i in interfaces}
        time.sleep(1)  # let tcpdump attach before traffic starts

        dos_attack(net, args.packets, args.interval_us)
        ddos_attack(net, args.packets, args.interval_us)

        for proc in captures.values():
            proc.wait()
        log.info("Capture finished, running detection")

        total = 0
        with args.output.open("a", buffering=1) as out:
            for iface in interfaces:
                pcap = WORK_DIR / f"capture_{iface}.pcap"
                csv = WORK_DIR / f"flows_{iface}.csv"
                n = packet_count(pcap)
                if n < args.min_packets:
                    log.info("%s: %d packets, skipped", iface, n)
                    continue
                if not extract_features(pcap, csv, WORK_DIR / f"config_{iface}.json"):
                    continue
                results = detector.classify(csv, iface)
                for r in results:
                    out.write(json.dumps(asdict(r)) + "\n")
                total += len(results)
                log.info("%s: %d packets, %d flows classified", iface, n, len(results))
                if args.merge:
                    merge_per_second(csv, WORK_DIR / f"per_second_{iface}.csv")

        log.info("Done. %d predictions written to %s", total, args.output)
        if args.cli:
            from mininet.cli import CLI
            CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    main()
