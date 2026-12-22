"""Mininet testbed for the ML-based Network Intrusion Detection System.

Builds a two-switch SDN topology, launches DoS and DDoS traffic with hping3,
captures packets with tcpdump, extracts flow features with NTLFlowLyzer and
classifies every flow with the trained scaler -> PCA -> KNN model. Predictions are written as
JSON Lines so the Streamlit dashboard (dashboard.py) can display them live.

Run with root privileges, with a POX controller listening on 127.0.0.1:6633:

    sudo python3 detector.py

Without Open vSwitch or a controller, use Linux bridges instead:

    sudo python3 detector.py --switch bridge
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
from mininet.nodelib import LinuxBridge
from mininet.topo import Topo
from sklearn.metrics import classification_report

from features import from_ntlflowlyzer

log = logging.getLogger("nids")

TARGET_PORT = 8123
WORK_DIR = Path("/tmp/nids")
WEB_DIR = WORK_DIR / "www"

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
    model_class: str  # class the KNN gave this single flow
    prediction: str   # final class after counting attackers per target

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
            model_class=prediction,
            prediction=prediction,
        )


# --------------------------------------------------------------------------- #
# Topology and traffic
# --------------------------------------------------------------------------- #
class IDSTopo(Topo):
    """s1 hosts h1-h2, s2 hosts h3-h7, and the two switches are linked."""

    def build(self) -> None:
        s1 = self.addSwitch("s1")
        s2 = self.addSwitch("s2")
        for i in range(1, 8):
            host = self.addHost(f"h{i}")
            self.addLink(s1 if i <= 2 else s2, host)
        self.addLink(s1, s2)


def prepare_hosts(net: Mininet, web_kb: list[int]) -> None:
    """Make sure hping3 is available and start a small web server on every host.

    Mininet hosts share the root filesystem, so DNS and package installs only
    need to happen once rather than once per host.
    """
    if shutil.which("hping3") is None:
        log.info("Installing hping3 (one-time)...")
        h1 = net.get("h1")
        h1.cmd("sed -i 's/nameserver 127\\.0\\.0\\.53/nameserver 8.8.8.8/' /etc/resolv.conf")
        h1.cmd("apt-get update -y && apt-get install -y hping3")
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    for i, kb in enumerate(web_kb):
        (WEB_DIR / f"{i}.bin").write_bytes(b"x" * kb * 1024)
    for host in net.hosts:
        host.cmd(f"python3 -m http.server {TARGET_PORT} --directory {WEB_DIR} > /dev/null 2>&1 &")


def launch_hping(host, target_ip: str, packets: int, interval_us: int, window: int) -> None:
    host.cmd(f"hping3 -c {packets} -S -w {window} -p {TARGET_PORT} -i u{interval_us} {target_ip} "
             "> /dev/null 2>&1 &")


def normal_traffic(net: Mininet, seconds: int, files: int) -> None:
    """Ordinary web requests between hosts that are not attacking."""
    for client, server in (("h1", "h3"), ("h3", "h1")):
        target = net.get(server).IP()
        names = " ".join(str(i) for i in range(files))
        log.info("Normal: %s -> %s (web requests)", client, server)
        net.get(client).cmd(
            f"(end=$((SECONDS+{seconds})); while [ $SECONDS -lt $end ]; do for f in {names}; do "
            f"curl -s -m 3 -o /dev/null http://{target}:{TARGET_PORT}/$f.bin; sleep 0.2; done; done) > /dev/null 2>&1 &")


def dos_attack(net: Mininet, packets: int, interval_us: int, window: int) -> None:
    """Single-source SYN flood: h2 -> h1."""
    h1, h2 = net.get("h1", "h2")
    log.info("DoS: h2 -> h1 (%d SYN packets)", packets)
    launch_hping(h2, h1.IP(), packets, interval_us, window)


def ddos_attack(net: Mininet, packets: int, interval_us: int, window: int) -> None:
    """Multi-source SYN flood: h4-h7 -> h3."""
    target = net.get("h3")
    attackers = [net.get(f"h{i}") for i in range(4, 8)]
    log.info("DDoS: h4-h7 -> h3 (%d SYN packets each)", packets)
    for attacker in attackers:
        launch_hping(attacker, target.IP(), packets, interval_us, window)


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
def true_labels(flows: pd.DataFrame, net: Mininet) -> pd.Series:
    """Ground truth from the scenario we launched.

    Used only to label training sessions (--collect) and to score a run
    (--evaluate). It is never used to make a prediction.
    """
    ip = lambda *names: {net.get(n).IP() for n in names}  # noqa: E731
    pair = [frozenset(p) for p in zip(flows["src_ip"], flows["dst_ip"])]
    dos = {frozenset((a, t)) for a in ip("h2") for t in ip("h1")}
    ddos = {frozenset((a, t)) for a in ip("h4", "h5", "h6", "h7") for t in ip("h3")}
    return pd.Series(["DoS" if p in dos else "DDoS" if p in ddos else "Benign" for p in pair], index=flows.index)


def separate_dos_ddos(results: list[FlowPrediction], min_sources: int) -> None:
    """Name the attack from the number of sources hitting the same target.

    One SYN flood flow looks the same whether one or many hosts are attacking,
    so DoS vs DDoS cannot be read from a single flow. Whether a flow is an
    attack at all is still decided by the model.
    """
    sources: dict[str, set[str]] = {}
    for r in results:
        if r.model_class != "Benign":
            sources.setdefault(r.dst_ip, set()).add(r.src_ip)
    for r in results:
        if r.model_class != "Benign":
            r.prediction = "DDoS" if len(sources[r.dst_ip]) >= min_sources else "DoS"


class Detector:
    """Applies the exact training pipeline to live flows: scale -> PCA -> KNN."""

    def __init__(self, scaler_path: Path, pca_path: Path, model_path: Path):
        self.scaler = joblib.load(scaler_path)
        self.pca = joblib.load(pca_path)
        self.model = joblib.load(model_path)

    def predict(self, flows: pd.DataFrame):
        # transform only: refitting on live data would erase the signal
        return self.model.predict(self.pca.transform(self.scaler.transform(from_ntlflowlyzer(flows))))

    def classify(self, csv: Path, interface: str) -> list[FlowPrediction]:
        df = pd.read_csv(csv)
        if df.empty:
            log.warning("No flows extracted on %s", interface)
            return []
        return [
            FlowPrediction.from_flow_id(fid, interface, rate, str(p))
            for fid, rate, p in zip(df["flow_id"], df["packets_rate"], self.predict(df))
        ]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scaler", type=Path, default=Path("models/scaler.joblib"))
    p.add_argument("--pca", type=Path, default=Path("models/pca.joblib"))
    p.add_argument("--model", type=Path, default=Path("models/knn.joblib"))
    p.add_argument("--switch", choices=["ovs", "bridge"], default="ovs",
                   help="ovs needs a controller; bridge uses plain Linux bridges")
    p.add_argument("--output", type=Path, default=Path("results/predictions.jsonl"),
                   help="JSON Lines file read by the dashboard")
    p.add_argument("--capture-seconds", type=int, default=10)
    p.add_argument("--packets", type=int, default=1000, help="SYN packets per attacker")
    p.add_argument("--interval-us", type=int, default=10_000, help="Gap between packets (µs)")
    p.add_argument("--window", type=int, default=512, help="TCP window set by the attack packets")
    p.add_argument("--web-kb", type=int, nargs="+", default=[1, 20, 200], help="page sizes for normal traffic")
    p.add_argument("--interfaces", nargs="+", help="capture only these (default: all switch ports)")
    p.add_argument("--ddos-sources", type=int, default=3, help="attackers on one target that make it a DDoS")
    p.add_argument("--collect", type=Path, help="save labelled flows to this CSV for training, do not predict")
    p.add_argument("--evaluate", action="store_true", help="score predictions against the launched scenario")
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
    log.setLevel(logging.INFO)  # Mininet lowers verbosity globally

    detector = None if args.collect else Detector(args.scaler, args.pca, args.model)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.collect:
        args.output.unlink(missing_ok=True)

    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if args.switch == "ovs":
        net = Mininet(topo=IDSTopo(), switch=OVSSwitch,
                      controller=lambda name: RemoteController(name, ip=args.controller_ip,
                                                               port=args.controller_port))
    else:
        net = Mininet(topo=IDSTopo(), switch=LinuxBridge, controller=None)
    net.addNAT().configDefault()

    try:
        net.start()
        loss = net.pingAll()
        log.info("Network up (ping loss %.0f%%)", loss)
        prepare_hosts(net, args.web_kb)

        interfaces = args.interfaces or switch_interfaces()
        log.info("Capturing on %s", ", ".join(interfaces))
        captures = {i: start_capture(i, WORK_DIR / f"capture_{i}.pcap", args.capture_seconds)
                    for i in interfaces}
        time.sleep(1)  # let tcpdump attach before traffic starts

        normal_traffic(net, max(1, args.capture_seconds - 2), len(args.web_kb))
        dos_attack(net, args.packets, args.interval_us, args.window)
        ddos_attack(net, args.packets, args.interval_us, args.window)

        for proc in captures.values():
            proc.wait()
        log.info("Capture finished, running detection")

        results: list[FlowPrediction] = []
        truth: list[str] = []
        collected: list[pd.DataFrame] = []
        for iface in interfaces:
            pcap = WORK_DIR / f"capture_{iface}.pcap"
            csv = WORK_DIR / f"flows_{iface}.csv"
            n = packet_count(pcap)
            if n < args.min_packets:
                log.info("%s: %d packets, skipped", iface, n)
                continue
            if not extract_features(pcap, csv, WORK_DIR / f"config_{iface}.json"):
                continue
            flows = pd.read_csv(csv)
            if args.collect:
                collected.append(from_ntlflowlyzer(flows).assign(Label=true_labels(flows, net)))
                continue
            found = detector.classify(csv, iface)
            results += found
            if args.evaluate and found:
                truth += true_labels(flows, net).tolist()
            log.info("%s: %d packets, %d flows classified", iface, n, len(found))
            if args.merge:
                merge_per_second(csv, WORK_DIR / f"per_second_{iface}.csv")

        if args.collect:
            args.collect.parent.mkdir(parents=True, exist_ok=True)
            data = pd.concat(collected, ignore_index=True)
            data.to_csv(args.collect, index=False)
            log.info("Saved %d labelled flows to %s: %s", len(data), args.collect,
                     data["Label"].value_counts().to_dict())
        else:
            separate_dos_ddos(results, args.ddos_sources)
            args.output.write_text("".join(json.dumps(asdict(r)) + "\n" for r in results))
            log.info("Done. %d predictions written to %s", len(results), args.output)
            if args.evaluate and results:
                pred = [r.prediction for r in results]
                print(pd.crosstab(pd.Series(truth, name="actual"), pd.Series(pred, name="predicted")))
                print(classification_report(truth, pred, digits=4, zero_division=0))
        if args.cli:
            from mininet.cli import CLI
            CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    main()
