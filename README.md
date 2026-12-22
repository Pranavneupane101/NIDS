# Network Intrusion Detection System (ML)

Detects DoS and DDoS traffic in a Mininet SDN testbed. A KNN model is trained on CICIDS2017 flow features, and live traffic is turned into the same features with NTLFlowLyzer and classified as Benign, DoS or DDoS.

![Dashboard](docs/dashboard_preview.png)

## Project layout

```
preprocessing.py     CICIDS2017 -> 12 features, balancing, MinMax scaling
model.py             KNN training (k picked by 5-fold CV), evaluation, export
detector.py          Mininet topology, hping3 attacks, capture, feature extraction, prediction
dashboard.py         Streamlit + Plotly live dashboard
notebooks/           original Colab notebooks (preprocessing.ipynb, model.ipynb)
models/              trained model and scaler (not committed, see below)
data/                dataset and preprocessed CSV (not committed)
sample_predictions.jsonl   example output for previewing the dashboard
```

## Pipeline

1. Load Benign (Monday), DoS (Wednesday) and DDoS (Friday) flows from CICIDS2017. Drop benign rows from the attack days and the 11 Heartbleed rows.
2. Keep 12 features chosen by random-forest importance (>= 0.01) after removing features correlated above 0.85. Rename them to NTLFlowLyzer names so the training and live columns match.
3. Merge DoS Hulk, GoldenEye, slowloris and Slowhttptest into one DoS class.
4. Undersample each class to 100,000 rows (SMOTE fills any class that is smaller) and scale with MinMaxScaler.
5. Train KNN. In the notebook run, cross-validation picked k = 1, with about 99.8% accuracy on a 30% hold-out set.

Features: `bwd_payload_bytes_mean, payload_bytes_variance, fwd_packets_IAT_std, fwd_payload_bytes_mean, fwd_payload_bytes_max, bwd_total_header_bytes, fwd_total_header_bytes, bwd_packets_rate, packets_rate, bwd_init_win_bytes, fwd_packets_IAT_mean, fwd_init_win_bytes`

## Setup

```bash
pip install -r requirements.txt
```

Get the dataset (needs a Kaggle API token):

```bash
kaggle datasets download -d dhoogla/cicids2017
unzip cicids2017.zip -d data/cicids2017
```

## Train

```bash
python preprocessing.py --dataset-dir data/cicids2017   # writes models/min_max_scaler_v2.pkl
python model.py                                         # writes models/knn_model_v7y.joblib
```

The trained KNN file is around 100 MB, which is over GitHub's file limit, so it is not committed. Either train it with the commands above or copy your existing `knn_model_v7y.joblib` and `min_max_scaler_v2.pkl` into `models/`.

## Run detection

```bash
# terminal 1: POX controller on 127.0.0.1:6633
# terminal 2: detector (needs root for Mininet and tcpdump)
sudo python3 detector.py

# terminal 3: dashboard
streamlit run dashboard.py
```

The model predicts the class names directly. If you use an older model trained on numeric labels, add `--labels "0=Benign,1=DoS,2=DDoS"`.

Preview the dashboard without Mininet:

```bash
streamlit run dashboard.py -- --results sample_predictions.jsonl
```

Useful options: `--capture-seconds`, `--packets`, `--interval-us`, `--merge` (per-second CSV summaries), `--cli` (open the Mininet CLI before shutdown). Run `python3 detector.py --help` for all options.

## Topology

`s1` connects h1 and h2, `s2` connects h3 to h7, and the two switches are linked. DoS: h2 attacks h1. DDoS: h4 to h7 attack h3. All traffic targets TCP port 8123.

## Notes

The scaler is fit after balancing, and SMOTE runs before the train/test split, so the hold-out accuracy is optimistic. For a stricter evaluation, split first and fit the sampler and scaler on the training part only.
