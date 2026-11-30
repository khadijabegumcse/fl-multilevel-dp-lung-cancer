# Federated learning with multilevel differential privacy for lung cancer detection

[![tests](https://github.com/khadijabegumcse/fl-multilevel-dp-lung-cancer/actions/workflows/tests.yml/badge.svg)](https://github.com/khadijabegumcse/fl-multilevel-dp-lung-cancer/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Hospitals want to train one lung cancer classifier together, but they can't pool patient images. This repository trains a shared model with **federated learning** and protects it with **differential privacy (DP) at two levels**:

| Level | Where | What it protects | Mechanism |
|---|---|---|---|
| 1. Patient level | Inside each hospital | Any single patient's image | DP-SGD: per-example gradient clipping plus Gaussian noise ([Opacus](https://opacus.ai)) |
| 2. Hospital level | At the aggregation server | Whether a hospital took part, and how far one hospital can move the model | Each hospital's update is clipped, then Gaussian noise is added to the average (DP-FedAvg) |

Both levels are tracked with a Rényi DP accountant and reported as (ε, δ) after every round.

> This is a clean reference implementation of the approach in the paper below, written to be readable and reusable. It is not the code used for the published experiments, so your numbers will differ from the paper's. See the paper for the reported results.

```mermaid
flowchart LR
  subgraph H1[Hospital 1]
    D1[(Scans)] --> T1[DP-SGD training<br/>clip + noise per example]
  end
  subgraph H2[Hospital 2]
    D2[(Scans)] --> T2[DP-SGD training]
  end
  subgraph H3[Hospital N]
    D3[(Scans)] --> T3[DP-SGD training]
  end
  T1 -- model update --> S
  T2 -- model update --> S
  T3 -- model update --> S
  S[Server<br/>clip each update<br/>average + Gaussian noise] -- new global model --> H1 & H2 & H3
```

## What's included

- `mldp_fl/train.py`: federated training loop with both privacy levels, a non-private FedAvg baseline and a centralised baseline
- `mldp_fl/privacy.py`: update clipping, server-side Gaussian mechanism, RDP accounting, noise calibration from a target ε
- `mldp_fl/client.py`: a hospital that trains locally with Opacus DP-SGD
- `mldp_fl/data.py`: ImageFolder loading, stratified splits, IID and Dirichlet (label-skewed) hospital partitions
- `mldp_fl/models.py`: a compact GroupNorm CNN, and ResNet-18 converted for per-example gradients
- `mldp_fl/evaluate.py`: accuracy, macro-F1, one-vs-rest AUC, classification report, confusion matrix
- `mldp_fl/plot.py`: compare runs round by round
- `tests/`: unit tests for partitioning and privacy, plus end-to-end runs on synthetic images

## Install

```bash
git clone https://github.com/khadijabegumcse/fl-multilevel-dp-lung-cancer.git
cd fl-multilevel-dp-lung-cancer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a CPU-only machine, install the smaller PyTorch build first:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## Quick check (no data needed)

```bash
python -m mldp_fl.train --synthetic --rounds 3 --image-size 32
pytest -q
```

The synthetic images are coloured stripe patterns for testing the pipeline. They are not medical data.

## Data

Any folder with one sub-folder per class works. If it contains `train/` and `test/` sub-folders they are used as given; otherwise the code makes a stratified 80/20 split.

**LC25000, lung subset** (histopathology, three classes: adenocarcinoma, benign tissue, squamous cell carcinoma). Download from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) and point `--data-dir` at `lung_colon_image_set/lung_image_sets`.

**IQ-OTH/NCCD** (chest CT, three classes: normal, benign, malignant). Available on Kaggle and Mendeley Data. Point `--data-dir` at the folder that holds the three class folders.

```
data/lc25000_lung/
├── lung_aca/   *.jpeg
├── lung_n/     *.jpeg
└── lung_scc/   *.jpeg
```

## Run experiments

```bash
# Both privacy levels, five hospitals with label skew
python -m mldp_fl.train --data-dir data/lc25000_lung --num-clients 5 --rounds 30 \
    --partition dirichlet --alpha 0.5 --local-target-epsilon 8 --run-name two_level

# Patient-level DP only
python -m mldp_fl.train --data-dir data/lc25000_lung --num-clients 5 --rounds 30 \
    --partition dirichlet --alpha 0.5 --local-target-epsilon 8 --no-server-dp --run-name local_only

# Non-private federated baseline, and a centralised upper bound
python -m mldp_fl.train --data-dir data/lc25000_lung --rounds 30 --no-local-dp --no-server-dp --run-name fedavg
python -m mldp_fl.train --data-dir data/lc25000_lung --rounds 30 --mode centralized --run-name central

# Compare
python -m mldp_fl.plot results/two_level results/local_only results/fedavg results/central
```

`scripts/run_experiments.sh` runs this whole set. A GPU is used automatically when available; on a CPU, use `--image-size 64` and the default `cnn` model. For higher accuracy, try `--arch resnet18 --pretrained --image-size 128`.

Each run writes to `results/<run-name>/`:

| File | Contents |
|---|---|
| `metrics.jsonl` | One line per round: accuracy, macro-F1, AUC, loss, mean update norm, both ε values |
| `summary.json` | Final metrics, noise multipliers, ε per hospital, server ε |
| `classification_report.txt`, `confusion_matrix.png` | Per-class results on the test set |
| `global_model.pt`, `config.json` | Trained weights and the exact settings used |

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--num-clients` / `--clients-per-round` | 5 / all | Hospitals, and how many train each round |
| `--partition`, `--alpha` | iid, 0.5 | `dirichlet` gives each hospital a different class mix; smaller α means more skew |
| `--local-noise`, `--local-clip` | 1.0, 1.0 | DP-SGD noise multiplier and per-example gradient bound |
| `--local-target-epsilon` | none | Choose the DP-SGD noise automatically to meet this ε |
| `--server-noise`, `--server-clip` | 0.05, 2.0 | Server noise multiplier and per-hospital update bound |
| `--server-target-epsilon` | none | Choose the server noise automatically to meet this ε |
| `--no-local-dp`, `--no-server-dp` | | Turn either level off |
| `--delta` | 1e-5 | δ for both levels |

## Reading the two epsilons

**Patient-level ε (level 1)** bounds what the shared model can reveal about any one patient's image. Values around 1 to 10 are common in the medical DP literature, and this level works well with a handful of hospitals.

**Hospital-level ε (level 2)** bounds what the model reveals about a whole hospital's contribution. The server noise is scaled to `server_clip / number of hospitals`, so with only a few hospitals, noise strong enough for a small ε also swamps the model update. That's a property of DP itself, not of this code. With the defaults (5 hospitals, noise 0.05), level 2 acts mainly as a bound on any one hospital's influence, and its ε is large. A small hospital-level ε needs hundreds to thousands of participating sites, as in cross-device federated learning. To see the trade-off, compare `--num-clients 50 --clients-per-round 10` runs with `--server-noise 0.05` and with `--server-target-epsilon 10`: the second gives a much smaller ε and a much less accurate model.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{begum2026multilevel,
  title   = {A Privacy-Preserving Federated Learning Approach with Multilevel Differential Privacy for Lung Cancer Detection},
  author  = {Begum, Khadija and Rashid, Md Mamunur and Mozumder, Md Ariful Islam and Joo, Moon-Il and Kim, Hee-Cheol},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.1038/s41598-026-57992-3}
}
```

## References

- Abadi et al., *Deep Learning with Differential Privacy*, CCS 2016 (DP-SGD)
- McMahan et al., *Learning Differentially Private Recurrent Language Models*, ICLR 2018 (DP-FedAvg)
- Mironov, *Rényi Differential Privacy*, CSF 2017
- Borkowski et al., *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*, arXiv:1912.12142

## License

MIT. See [LICENSE](LICENSE).
