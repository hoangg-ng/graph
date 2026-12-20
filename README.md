# Network-Relative Sensor Identity: Forecasting New Traffic Sensors Without Per-Sensor Fitting

**KAIST DS535 — Recommender Systems and Graph Machine Learning (Fall 2026), Team 1 final project**

Hoang Minh Nguyen (KAIST), Paul Deufel (TU Munich), Jiwon Kim (KAIST), Pamela Anna Joya (KAIST), Moritz Grammer (TU Munich)

## Overview

Traffic forecasters such as MAGE learn one embedding per sensor, so a sensor installed after training has no usable
identity. **NRSI (Network-Relative Sensor Identity)** computes a sensor's identity instead of learning it: its hourly
flow profile relative to the network mean over the same days, from however many days of data the sensor has. A new
sensor is forecast from installation onward with one trained model, without retraining and without fitting any
parameter for it.

```
live readings (12 steps) ──► flatten + shared linear ─┐
calendar (time of day, weekday) ─► embeddings ───────┼─(+)─► H0 ─► SlimMAGE ×3 ─► 2 linear decoders ─► next hour
stored k days ─► NRSI (24 values) ─► shared linear ──┘
```

- **SlimMAGE**: MAGE with its routed graph experts replaced by the network mean (one learned scalar per block), so the
  backbone has no per-sensor parameters. The original MAGE backbone is also supported (`--backbone full`).
- **NRSI**: per hour, the mean log ratio of the sensor's flow to the seen sensors' mean flow over its k stored days,
  standardised with the seen sensors' statistics and mapped to the model width by one shared linear layer.
- **Window training**: in each batch a sensor's identity is recomputed from 0 days (10 %), 1–7 random days (63 %) or
  its full history (27 %). With 0 days the identity is the network-mean prior; with k days it is shrunk toward the
  prior with weight k / (k + τ).

## Setup

```bash
git clone --recursive <repository-url>
cd <repository>/nrsi
pip install -r requirements.txt        # PyTorch >= 2.1 (CUDA recommended), numpy, pandas, scikit-learn
```

`--recursive` fetches the official MAGE code into `nrsi/official/` (git submodule), which the model builds on.

## Data

PEMS03, PEMS04, PEMS07 and PEMS08 (traffic flow, 5-minute steps) from the
[ASTGNN release](https://github.com/guoshnBJTU/ASTGNN) (`data/PEMS0X/PEMS0X.npz`;
Song et al., 2020, https://doi.org/10.1609/aaai.v34i01.5438). Place the files as
```
nrsi/raw/ASTGNN/data/PEMS0X/PEMS0X.npz
```

and prepare them (chronological 60 / 20 / 20 % split by target time; no normalisation is stored):

```bash
python prep.py --datasets 03,04,07,08  # writes data/PEMS0X/
```

## Usage

**Train** one model with 20 % of the sensors held out as new sensors (draw seed 123):

```bash
python train.py --dataset PEMS04 --backbone slim --identity nrsi --id_window 1 --id_p0 0.1 --id_shrink 1 \
    --hold_seed 123 --out results/demo/PEMS04_nrsi.json
```

**Evaluate** the held-out sensors with 0, 1, 3, 7 days or the full history, averaged over 7 history end days:

```bash
python train.py --dataset PEMS04 --backbone slim --identity nrsi --id_window 1 --id_p0 0.1 --id_shrink 1 \
    --hold_seed 123 --eval_ckpt results/demo/ckpt/PEMS04_nrsi.pt --hist_ends 0,1,2,3,4,5,6 \
    --out results/demo/PEMS04_nrsi_eval.json
```

Main options:

| Option | Values |
|---|---|
| `--backbone` | `slim` (SlimMAGE), `full` (original MAGE) |
| `--identity` | `nrsi` (ours), `pca`, `scpt`, `learned`, `cini`, `eac`, `scsamg`, `none` |
| `--id_window 1 --id_p0 0.1 --id_shrink 1` | window training, 0-day windows, shrinkage to the prior (NRSI as in the report) |
| `--hold_seed` | held-out draw (the report uses 123, 124, 125) |
| `--eval_finetune 30` | per-sensor fitting at evaluation, for `cini` and `eac` |

## Reproducing all experiments

```bash
python run.py make --backbone slim --groups main,ablation   # list the runs (backbone × dataset × draw × method)
python run.py run  --backbone slim --gpus 0,1 --per_gpu 2   # resumable, one process per run
python run.py make --backbone full --groups main,ablation
python run.py run  --backbone full --gpus 0,1 --per_gpu 2
python aggregate.py                                         # results/tables.md, results/per_draw.csv
```

The result files of the report are in `nrsi/results/slim/` and `nrsi/results/full/`, and `python aggregate.py`
rebuilds the report's tables from them. Protocol and leakage tests: `python -m unittest test_protocol`.

## Repository structure

```
nrsi/
  train.py            training and evaluation of one model (any method)
  model.py            MAGE / SlimMAGE forecaster with the identity slot
  identity.py         NRSI identity (window sampling, network-mean prior)
  protocol.py         split, normalisation, held-out draws, shared history windows, checkpoint checks
  prep.py             raw PeMS -> data/
  run.py              experiment runner
  aggregate.py        result tables
  test_protocol.py    protocol and leakage tests
  baselines/          code of the compared methods
    pca.py            PCA embedding (Wang et al., 2024)
    scpt.py           SCPT (Prabowo et al., 2024)
    cini.py           Cini et al. (2023)
    eac.py            EAC (Chen & Liang, 2025)
    scsamg.py         SC-SAMG (Wang et al., 2026)
  official/           official MAGE code (submodule; also MAGE's learned embedding)
  results/            result files of the report
```

## Baselines

All baselines run in the same backbone, with the same live readings and the same stored history of the new sensor,
and are selected with `train.py --identity {learned, pca, scpt, cini, eac, scsamg}`: learned embedding (MAGE), PCA
embedding, SCPT, Cini et al. and EAC (new sensor's row fitted on its k days, `--eval_finetune 30`) and SC-SAMG
(meta-learned adaptation). Each file in `nrsi/baselines/` describes the method and its deviations from the paper.

## References

- Chen, W., & Liang, Y. (2025). Expand and compress: Exploring tuning principles for continual spatio-temporal graph forecasting. ICLR.
- Cini, A., Marisca, I., Zambon, D., & Alippi, C. (2023). Taming local effects in graph-based spatiotemporal forecasting. NeurIPS 36.
- Ma, J., Wang, B., Wang, G., Yang, K., Zhou, Z., Wang, P., Wang, X., & Wang, Y. (2025). Less but more: Linear adaptive graph learning empowering spatiotemporal forecasting. NeurIPS 38.
- Prabowo, A., Xue, H., Shao, W., Koniusz, P., & Salim, F. D. (2024). Traffic forecasting on new roads using spatial contrastive pre-training (SCPT). Data Mining and Knowledge Discovery 38(3), 913–937.
- Song, C., Lin, Y., Guo, S., & Wan, H. (2020). Spatial-temporal synchronous graph convolutional networks. AAAI 34(1). (PeMS data)
- Wang et al. (2024). Unveiling the inflexibility of adaptive embedding in traffic forecasting. arXiv:2411.11448.
- Wang et al. (2026). Cold-start traffic state forecasting at unseen sensor locations via support-conditioned meta-graph learning. Sensors 26(15), 4995.
- Zhang et al. (2026). Do we really need transformers for global spatial information extraction in traffic forecasting? arXiv:2607.12462.
