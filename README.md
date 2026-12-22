# Network Intrusion Detection System (ML)

Detects DoS and DDoS traffic in a Mininet testbed. A PCA + KNN model is trained on CICIDS2017 plus labelled Mininet traffic, then classifies flows captured live from the network.

**Authors:** [Shyama Mainali](https://github.com/Shyama81) and [Pranav Neupane](https://github.com/Pranavneupane101)

![Dashboard](docs/dashboard_preview.png)

## Flow

```
preprocessing.py  ->  pca.py  ->  model.py                      ->  detector.py          ->  dashboard.py
clean, balance,       12 features  70/30 split, KNN with            Mininet traffic,         live view
scale                 -> 8 comps   5-fold CV, saved only if         capture, features,
                                   macro F1 >= 0.95                 scale -> PCA -> KNN
```

| Path | Purpose |
|---|---|
| `features.py` | The 12 features and unit conversion, shared by training and detection |
| `run_pipeline.py` | Runs all training stages; a rejected model never replaces the working one |
| `detector.py` | Mininet detector (polished version of the original `test999.py`) |
| `models/` | Trained scaler, PCA and KNN |
| `testbed_data/train/` | Labelled flows from four Mininet sessions |
| `reports/` | Metrics and confusion matrix |
| `notebooks/` | Original Colab notebooks |

## Results

| Test | Result |
|---|---|
| Held-out 30% split (95,008 flows) | macro F1 0.9977 |
| Live Mininet, TCP window 29200 (not in training) | 2,788 of 2,788 flows correct |
| Live Mininet, TCP window 5840 (not in training) | 2,787 of 2,788 flows correct |
| Live Mininet, default attack | 2,288 of 2,288 flows correct |

The live tests use one attack type (hping3 SYN flood) and one kind of normal traffic (web requests), so they do not show how the model handles other attacks or busy real networks. They were run with `--switch bridge`; the Open vSwitch + POX mode uses the same detection code but was not tested in that run.

## Install

```bash
sudo apt install mininet openvswitch-switch tcpdump tshark hping3 curl bridge-utils
pip install -r requirements.txt
pip install git+https://github.com/ahlashkari/NTLFlowLyzer
```

`detector.py` runs as root, so these packages must be visible to root's Python.

## Detect

The trained model is included, so this works without retraining:

```bash
sudo python3 detector.py                    # Open vSwitch, POX controller on 127.0.0.1:6633
sudo python3 detector.py --switch bridge    # no controller needed
streamlit run dashboard.py                  # in another terminal
```

Add `--evaluate` to score the run against the attacks that were launched. Feature extraction is slow (minutes for all ports); `--interfaces s1-eth1 s2-eth1` covers both attack targets and is much faster.

Preview the dashboard only: `streamlit run dashboard.py -- --results sample_predictions.jsonl`

## Train

```bash
kaggle datasets download -d dhoogla/cicids2017
unzip cicids2017.zip -d data/cicids2017
python run_pipeline.py
```

Record more labelled traffic for training: `sudo python3 detector.py --switch bridge --collect testbed_data/train/s5.csv --window 2048`

## Design notes

- **Units.** CICIDS2017 stores packet gaps in microseconds, NTLFlowLyzer in seconds. `features.py` converts live values.
- **Why Mininet data is needed.** Trained on CICIDS2017 alone, the model scored about 99.6% on the dataset but labelled every live SYN flood flow Benign, because the dataset's DoS traffic is mostly HTTP floods.
- **TCP window.** The attacker chooses it, so it is randomised for the Mininet attack flows during training. Without this the model memorised the window value and missed attacks using another one.
- **DoS or DDoS.** The model decides whether a flow is an attack. One SYN flood flow looks the same in both cases, so the final name depends on how many sources attack the same target (`--ddos-sources`, default 3). `model_class` in the output keeps the raw model answer.
- **Stage order.** The scaler and PCA are fitted before the split, so the held-out score is slightly optimistic. The live tests do not have this issue.

## Data licence

CICIDS2017 (Kaggle `dhoogla/cicids2017`) is CC BY-NC-SA 4.0. The KNN file stores transformed training rows, so treat `models/` as non-commercial.

## Publication

This project is based on the work published in:

> S. Mainali, P. Neupane, U. Regmi, S. Chaudhari and S. Shrestha (2025). Network Intrusion Detection System using Machine Learning. *International Journal on Engineering Technology*, 2(2), 230-237. https://doi.org/10.3126/injet.v2i2.78621

The results in this README come from the current code and may differ from those in the paper.
