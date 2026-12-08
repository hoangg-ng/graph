# Forecasting new traffic sensors relative to the network mean

> **2026-12-03:** the numbers in this README were produced with evaluation protocol v1, which has the spatial / temporal leakage and window issues listed in [`PROTOCOL_V2.md`](PROTOCOL_V2.md). Corrected (v2) runs are pending; v1 and v2 numbers are not comparable.

When a sensor is added to a road network, a traffic forecaster has to predict it with little or no history. Most recent forecasters tell sensors apart with a learned embedding per sensor, and that embedding is untrained for a new sensor. We model every sensor relative to the network mean. The network mean is the shared state of the network at each time step. A sensor's identity is its hourly profile divided by the network mean over the same days. The model is trained on identities estimated from random short windows, so it learns to use the noisy identity that a new sensor with a few days of data actually has.

Setting in short: a sensor is added to a network whose forecaster is already trained. The new sensor reports live readings from the moment it is installed, and it may also have 0, 1, 3 or 7 days (or more) of stored past data. We forecast it without retraining the model. Datasets, protocol and baselines are defined in section 3. Per-run tables and the full research history: [`experiment_log.md`](experiment_log.md), [`research_design.md`](research_design.md).

---

## 1. Problem

A new sensor arrives with 0, 1, 3 or 7 days of data. The forecaster must predict it without retraining. Three facts from our experiments set up the problem.

1. A learned per-sensor embedding fails on new sensors. In slim MAGE the unseen-sensor MAE is 32.40 (PEMS04) and 22.73 (PEMS08), against 21.81 and 16.95 for the same model with no identity at all. The new sensor's embedding row never receives a training signal, and the model reads it as information.
2. Without identity the model is safe but blunt. It predicts every sensor as a typical sensor, which costs 1.6 (PEMS04) and 0.55 (PEMS08) MAE on the known sensors compared with having an identity.
3. Identity computed from data, such as the published PCA embedding, transfers only with a long history. With 1 day of data it is worse than no identity (31.25 vs 21.81 on PEMS04).

Earlier work in this repository explains why identity matters so much. In six published adaptive-graph models, the learned graph beats a plain network-wide average only when the model has no sensor identity. MAGE's 16 learned graph experts collapse to the network average within one epoch. So in these benchmarks the spatial part of a forecaster reduces to a network-wide common signal plus a per-sensor identity (details in the log, entries of 2026-11-06 to 2026-11-08).

## 2. Method

The forecast for sensor *i* at time *t* follows a factor model, *y*_it = *λ*_i · *f*_t + *e*_it, where *f*_t is the common state of the network and *λ*_i describes how sensor *i* relates to it.

| Part | What it does | Estimates |
|---|---|---|
| Network mean | each layer adds tanh(*c*_b) · mean over sensors of the hidden states, shared by every sensor | *f*_t |
| Relative profile (identity) | 24 hourly values of log(sensor flow + 1) − log(network-mean flow of the known sensors + 1), averaged over the days of data the sensor has, on the same days and hours | *λ*_i |
| Window training | every batch, each sensor's identity is recomputed from a random window of its training data: 1–7 days at a random position, or the whole span (drawn with probability `--id_pfull 0.3`), then replaced by no days at all with probability `--id_p0 0.1`; the resulting shares are whole span 27 %, 0 days 10 %, 1–7 days 63 % (`WindowIdentity.sample_probs()`) | trains the model on the noisy *λ*_i a new sensor has |
| Network-mean prior | with no days of data a sensor's identity is the prior "behaves like the network mean" (all 24 log ratios = 0); a k-day identity is shrunk toward it with weight k / (k + *τ*) per hour, *τ* = day-to-day variance / between-sensor variance of the known sensors' identities | *λ*_i when data are scarce |

Dividing by the network mean cancels day effects such as weekends, holidays and weather, because the sensor and the mean see the same day. A 1-day relative profile identifies the right sensor among all sensors 66 % of the time on PEMS04, against 39 % for the raw profile (PEMS08: 54 % vs 34 %). Window training removes the gap between how identity is seen in training (exact, whole span) and at test time (noisy, a few days).

**How a new sensor is forecast.** Nothing is fitted at test time: the identity is computed from whatever stored days the sensor has, and the trained model is applied as it is.
- *0 days*: the identity is the prior. The model forecasts the sensor from its last 12 live readings (1 hour, which every method receives) and the network's current state. Training prepared it for this: in 10 % of the windows a sensor has no days and gets the same prior. No stored history of the sensor is used.
- *k days*: the identity is the k-day relative profile, shrunk toward the prior; with more days it moves to the sensor's own profile.

Implemented in slim MAGE (`MAGE_MS/streams.py`, arm `lite`): `--identity hrel --id_window 1 --id_p0 0.1 --id_shrink 1`.

## 3. Main results (12 → 12 steps, seed 0)

### 3.1 Setup

- **Data.** PEMS04 (307 sensors, 59 days) and PEMS08 (170 sensors, 62 days), traffic flow every 5 minutes, chronological 6 : 2 : 2 split into training, validation and test periods.
- **Task.** From the last 12 readings (1 hour) of every sensor, forecast the next 12 (1 hour).
- **New (unseen) sensors.** 20 % of the sensors, drawn at random (3 draws: seeds 123, 124, 125). They are removed from training: not in the loss, not in model selection (validation uses known sensors only), and not in the network mean during training.
- **Stored history k.** The days of the new sensor's own past data a method may use: 0, 1, 3, 7 days, or the whole training span (about 5 weeks). The k days come from the end of the training period. To keep one particular day (e.g. a Sunday) from deciding a column, each k-day result is averaged over 7 positions: the k days end 0, 1, …, 6 days before the end of training. 0 d and full do not depend on the position.
- **Live readings.** At test time every method receives the last 12 readings of every sensor, new ones included, as forecast input. "0 d" therefore means no stored history, not no data: only the live last hour.
- **Two backbones, same for every method.** (a) **Full MAGE**: the published model with all its parts (16 graph experts with hub size 32, top-4 router, model width 128, 3 blocks, original initialisation; 2.68 M weights on PEMS04). (b) **Slim MAGE**: the same model with the graph experts replaced by one network-mean term per block (0.69 M weights; section 1 explains why). Within a backbone every method has the same training (Adam, lr 0.02, weight decay 1e-4, batch 64, up to 300 epochs, early stopping with patience 30 on the known sensors' validation MAE, seed 0); only the identity a sensor gets at the input differs. Each method trains one model per draw; a new sensor is then added to that trained model without retraining.
- **Unseen sensors in full MAGE.** They are excluded from every state shared across sensors (expert hubs, router load balancing) in training, validation and test. Each expert also holds one row per sensor; a new sensor's rows were never trained and are set to the mean of the known sensors' rows at test, for every method.
- **Methods that fit a new sensor** (Cini et al., EAC). The new sensor's rows start from the mean of the known sensors' rows (at 0 d they stay there). With the model frozen, only these rows are fitted on the k days with Adam. Learning rate (3e-3, 1e-2, 3e-2, or no fitting) and early stopping (checked every 25 steps, patience 4, at most 1000 steps) are chosen on the last 20 % of the k days, so no test data is used.
- **Metric.** Masked MAE (missing readings skipped) of the 12-step forecast against the measured flow of the new sensors over the test period. RMSE and MAPE: `MAGE_MS/results/samebb/samebb_table.md`.

### 3.2 Baselines

Published methods that represent a new sensor from its own short history, each placed in our backbone. Location-only kriging methods (IGNNK, INCREASE, KITS, Frigate, STSM, ST-FiT) never use the sensor's own history and are not compared.

| Method | Representation of a sensor | New sensor with k days | 0 days |
|---|---|---|---|
| PCA embedding (Wang et al., arXiv 2411.11448, 2024) | projection of the sensor's daily 288-step flow curves on 8 principal components (fitted on the known sensors), averaged over its days | PCA projection of its k days | mean of the known sensors' embeddings |
| SCPT (Prabowo et al., DMKD 2024) | contrastive encoder (NT-Xent on noisy, masked 2-day crops), pre-trained on the known sensors; embedding = mean over the sensor's 2-day windows | encoder applied to its k days (1 day repeated to 2 days) | mean of the known sensors' embeddings |
| Cini et al., "Taming local effects" (NeurIPS 2023) | learned embedding per sensor with their clustering regulariser (10 learned centroids, weight 0.5 after a 5-epoch warm-up) | new embedding row fitted on the k days (fitting protocol above; regulariser weight 10, centroids fixed) | mean of the known sensors' rows |
| EAC (ICLR 2025) | low-rank prompt U V (rank 6) added to the input, one row of U per sensor | new row of U fitted on the k days, backbone frozen | mean of the known sensors' rows |
| SC-SAMG (Sensors 2026) | support-set encoder (summary statistics and a GRU over the sensor's support series → 16-d representation), trained episodically with first-order MAML (support sets of 1 / 3 / 7 days, 30 % of known sensors as pseudo-new sensors, 3 inner SGD steps) | representation from its k days, then 3 adaptation steps on them | not defined: the method needs a support set |

Deviations from the papers are listed in the code (`MAGE_MS/train.py`, `MAGE_MS/samg_bb.py`): SC-SAMG drops its meta-graph learner (the backbone's own spatial module is kept), computes its inner loss on normalised flow (raw flow diverged), and is capped at 20 epochs; Cini et al. use a 128-d embedding (our backbone's width).

### 3.3 Results

Unseen-sensor MAE, lower is better. Each cell: mean ± std over the 3 draws of unseen sensors; each k-day result is first averaged over the 7 history end days. Bold = best mean; "–" = not defined for the method. RMSE and MAPE: `MAGE_MS/results/samebb/samebb_table_mage.md` (full) and `samebb_table.md` (slim).

#### Full MAGE (main)

**PEMS04**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 36.26 ± 2.88 | 24.76 ± 1.84 | 22.29 ± 1.60 | 20.16 ± 1.59 | 19.55 ± 1.41 |
| SCPT | DMKD 2024 | 42.58 ± 3.51 | 27.71 ± 2.10 | 25.94 ± 1.69 | 24.91 ± 1.66 | 20.59 ± 1.46 |
| Cini et al. | NeurIPS 2023 | 44.69 ± 1.59 | 22.18 ± 2.06 | 19.92 ± 1.74 | **18.86** ± 1.68 | **18.81** ± 1.66 |
| EAC | ICLR 2025 | 35.70 ± 1.17 | 21.60 ± 1.55 | 19.96 ± 1.40 | 19.38 ± 1.37 | 19.24 ± 1.42 |
| SC-SAMG | Sensors 2026 | – | 20.57 ± 1.27 | 20.18 ± 1.24 | 20.01 ± 1.21 | 20.04 ± 1.19 |
| **Ours** | | **21.21** ± 1.20 | **19.81** ± 1.24 | **19.23** ± 1.17 | 18.95 ± 1.16 | 18.87 ± 1.14 |

**PEMS08**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 22.45 ± 0.89 | 20.18 ± 0.85 | 18.35 ± 0.69 | 16.12 ± 0.76 | 15.88 ± 0.79 |
| SCPT | DMKD 2024 | 26.86 ± 0.63 | 22.74 ± 2.26 | 21.15 ± 1.69 | 20.97 ± 1.74 | 16.96 ± 0.50 |
| Cini et al. | NeurIPS 2023 | 27.46 ± 1.46 | 16.52 ± 0.42 | 15.77 ± 0.37 | 15.44 ± 0.36 | **15.05** ± 0.45 |
| EAC | ICLR 2025 | 26.53 ± 0.95 | 16.22 ± 0.27 | 15.52 ± 0.37 | 15.32 ± 0.36 | 15.08 ± 0.52 |
| SC-SAMG | Sensors 2026 | – | 16.63 ± 0.63 | 16.51 ± 0.62 | 16.43 ± 0.62 | 16.45 ± 0.65 |
| **Ours** | | **16.56** ± 0.53 | **15.60** ± 0.45 | **15.37** ± 0.45 | **15.22** ± 0.44 | 15.19 ± 0.50 |

#### Slim MAGE

**PEMS04**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 34.38 ± 3.34 | 24.42 ± 1.85 | 21.72 ± 1.41 | 19.77 ± 1.36 | 19.27 ± 1.34 |
| SCPT | DMKD 2024 | 36.21 ± 3.40 | 28.65 ± 0.83 | 27.04 ± 0.63 | 26.40 ± 0.63 | 20.36 ± 1.44 |
| Cini et al. | NeurIPS 2023 | 37.17 ± 2.60 | 22.18 ± 1.67 | 19.63 ± 1.68 | **18.57** ± 1.54 | **18.62** ± 1.60 |
| EAC | ICLR 2025 | 34.85 ± 3.90 | 21.24 ± 1.65 | 19.63 ± 1.43 | 19.14 ± 1.39 | 19.11 ± 1.46 |
| SC-SAMG | Sensors 2026 | – | 21.08 ± 1.13 | 20.80 ± 1.08 | 20.68 ± 1.04 | 20.70 ± 1.06 |
| **Ours** | | **21.29** ± 1.18 | **19.84** ± 1.24 | **19.25** ± 1.19 | 18.95 ± 1.16 | 18.90 ± 1.14 |

**PEMS08**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 23.40 ± 1.60 | 20.57 ± 0.77 | 18.39 ± 0.63 | 16.21 ± 0.72 | 15.90 ± 0.80 |
| SCPT | DMKD 2024 | 23.45 ± 0.32 | 23.04 ± 1.30 | 21.54 ± 1.52 | 20.21 ± 1.43 | 16.89 ± 0.75 |
| Cini et al. | NeurIPS 2023 | 27.24 ± 1.39 | 16.64 ± 0.49 | 15.75 ± 0.31 | 15.34 ± 0.30 | **15.11** ± 0.28 |
| EAC | ICLR 2025 | 25.57 ± 0.91 | 16.30 ± 0.34 | 15.65 ± 0.39 | 15.37 ± 0.39 | 15.13 ± 0.55 |
| SC-SAMG | Sensors 2026 | – | 16.86 ± 0.75 | 16.78 ± 0.74 | 16.74 ± 0.75 | 16.75 ± 0.77 |
| **Ours** | | **16.57** ± 0.51 | **15.62** ± 0.41 | **15.41** ± 0.41 | **15.26** ± 0.41 | 15.23 ± 0.46 |

Ours gives the same accuracy in both backbones (e.g. PEMS04 full history 18.87 vs 18.90): it uses only the network-mean state that MAGE's experts collapse to. The slim-MAGE runs were made before the validation fix of 2026-12-07: unseen sensors were excluded from training, but their validation-period readings entered the network mean used for model selection (same for every method; the full-MAGE runs exclude them everywhere, checked by replacing their data with noise, which leaves training and validation identical).

## 4. Ablation (12 → 12 steps, seed 0)

Each row changes one part of the full model. "Known" = MAE on the training sensors. Bold = best in column.

**PEMS04**

| Variant | 0 d | 1 d | 3 d | 7 d | Full | Known |
|---|---|---|---|---|---|---|
| Full model | 22.20 | 22.55 | **20.86** | 20.21 | 20.01 | **18.19** |
| A. no prior | 26.16 | 22.56 | **20.85** | **20.16** | **20.00** | 18.23 |
| A. 0-day windows only | 22.25 | 22.57 | 20.94 | 20.31 | 20.16 | 18.30 |
| A. shrinkage only | 25.33 | 22.62 | 20.98 | 20.25 | 20.04 | 18.20 |
| B. shrink toward known-sensor mean | 22.21 | 22.45 | 21.00 | 20.36 | 20.09 | 18.25 |
| C. fixed *τ* = 0.5 day | 22.21 | 22.43 | 20.91 | 20.36 | 20.11 | 18.35 |
| C. fixed *τ* = 2 days | 22.28 | 22.32 | 21.25 | 20.89 | 20.70 | 18.51 |
| D. 0-day share 5 % | 22.57 | 22.79 | 21.06 | 20.37 | 20.14 | 18.38 |
| D. 0-day share 20 % | **22.10** | 22.37 | **20.86** | 20.26 | 20.06 | 18.29 |
| E. no network mean in backbone | 22.41 | 22.81 | 21.03 | 20.40 | 20.23 | 18.80 |
| E. no identity | 22.29 | **22.29** | 22.29 | 22.29 | 22.29 | 20.40 |
| E. no identity, no network mean | 22.12 | 22.12 | 22.12 | 22.12 | 22.12 | 20.90 |

**PEMS08**

| Variant | 0 d | 1 d | 3 d | 7 d | Full | Known |
|---|---|---|---|---|---|---|
| Full model | 17.20 | 16.66 | 15.79 | 15.71 | 15.71 | 13.41 |
| A. no prior | 19.58 | 16.48 | **15.65** | **15.59** | **15.56** | **13.34** |
| A. 0-day windows only | 17.20 | 16.63 | 15.80 | 15.77 | 15.75 | 13.41 |
| A. shrinkage only | 19.45 | 16.65 | 15.75 | 15.65 | 15.62 | **13.34** |
| B. shrink toward known-sensor mean | **17.09** | 16.61 | 15.68 | 15.63 | 15.63 | 13.37 |
| C. fixed *τ* = 0.5 day | 17.19 | **16.60** | 15.81 | 15.80 | 15.79 | 13.41 |
| C. fixed *τ* = 2 days | 17.13 | 16.71 | 15.95 | 15.94 | 16.05 | 13.51 |
| D. 0-day share 5 % | 17.45 | 16.67 | 15.75 | 15.68 | 15.68 | 13.39 |
| D. 0-day share 20 % | 17.16 | 16.72 | 15.90 | 15.84 | 15.83 | 13.47 |
| E. no network mean in backbone | 17.42 | 16.87 | 16.09 | 15.98 | 16.00 | 13.59 |
| E. no identity | 17.33 | 17.33 | 17.33 | 17.33 | 17.33 | 14.13 |
| E. no identity, no network mean | 17.30 | 17.30 | 17.30 | 17.30 | 17.30 | 14.56 |

Conclusions:
1. **Identity is the main source of accuracy once a sensor has history.** Without it the model is flat at 22.29 / 17.33; with it, 3 days give 20.86 / 15.79 and the full span 20.01 / 15.71. Known-sensor MAE also drops from 20.40 to 18.19 (PEMS04) and from 14.13 to 13.41 (PEMS08).
2. **The network-mean prior makes the 0-day case safe, and the 0-day training windows do almost all of the work.** 0-day MAE falls from 26.16 / 19.58 to 22.20 / 17.20, about the no-identity level. The 0-day windows alone reach 22.25 / 17.20; shrinkage alone only 25.33 / 19.45. The cost with longer history is at most 0.15.
3. **The network mean helps together with identity.** Removing it from the full model raises every column by 0.2–0.6; without identity it makes almost no difference. This matches the factor model *λ*_i · *f*_t.
4. **No tuning needed.** The shrink target barely matters, the estimated *τ* matches a fixed 0.5 day, and a 0-day share of 10–20 % works. Only *τ* = 2 days (over-shrinking) and a 5 % share are clearly worse.
5. **Limit.** At 0–1 days on PEMS04 the model is not better than no identity (22.20–22.55 vs 22.12–22.29). The gain starts at about 3 days.

Not in this ablation, from earlier runs with a different setup (section 5): window training (1-day PEMS04 26.65 → 22.52) and relative vs raw profile. Both should be added as rows here.

Table: `MAGE_MS/results/ablation12/ablation_table.md`.

## 5. Earlier results (identity study)

Every saved checkpoint is re-tested on the same unseen sensors with 0 days (identity set to the mean identity of the known sensors), the last 1, 3 or 7 days, or the full training span (`MAGE_MS/eval_history.py`). Values are means over 3–4 identically trained checkpoints; their spread is at most 0.15 for window-trained models.

PEMS04, unseen-sensor MAE:

| Method | 0 d | 1 d | 3 d | 7 d | full |
|---|---|---|---|---|---|
| learned embedding (MAGE default) | 32.40 | 32.40 | 32.40 | 32.40 | 32.40 |
| no identity | **21.81** | **21.81** | 21.81 | 21.81 | 21.81 |
| SCPT-style encoder | – | – | – | – | 21.21 |
| PCA embedding, as published | 29.72 | 31.25 | 23.20 | 20.81 | 20.09 |
| relative profile, normal training | 28.86 | 26.65 | 22.29 | 20.93 | 20.21 |
| PCA + window training | 25.24 | 22.53 | 20.91 | **20.22** | 20.12 |
| relative profile + window training (ours) | 24.61 | 22.52 | **20.82** | 20.26 | **20.05** |
| ours + occupancy and speed | 25.76 | 22.40 | **20.82** | 20.30 | 20.12 |

PEMS08, unseen-sensor MAE:

| Method | 0 d | 1 d | 3 d | 7 d | full |
|---|---|---|---|---|---|
| learned embedding (MAGE default) | 22.73 | 22.73 | 22.73 | 22.73 | 22.73 |
| no identity | **16.95** | 16.95 | 16.95 | 16.95 | 16.95 |
| SCPT-style encoder | – | – | – | – | 17.10 |
| PCA embedding, as published | 21.20 | 21.46 | 16.90 | 16.58 | 16.55 |
| relative profile, normal training | 20.51 | 18.12 | 16.19 | 16.18 | 16.11 |
| PCA + window training | 18.69 | 16.87 | 16.15 | 16.07 | 16.05 |
| relative profile + window training (ours) | 18.59 | 16.70 | **16.03** | **15.98** | 15.99 |
| ours + occupancy and speed | 19.48 | **16.62** | 16.07 | 16.01 | **15.97** |

What the tables show:
- From 3 days on, our model beats no identity by 1.0–1.5 MAE on PEMS04 and about 0.9 on PEMS08, and beats the published PCA protocol at every history length (by 2.4 at 3 days on PEMS04).
- Window training is the main lever. It lowers the 1-day error of PCA from 31.25 to 22.53 and of the relative profile from 26.65 to 22.52. Once both use window training, PCA and the relative profile are within about 0.1 of each other.
- The relative profile helps most when the identity is noisy and the model was not trained for it (1 day, normal training: 26.65 vs 30.13 for the raw profile on PEMS04).
- With 0 days every identity model is worse than no identity, and with 1 day PEMS04 still is (22.40 vs 21.81; that single day is a Sunday). A fallback for very short histories is missing.

Same idea in a second backbone (U-Trans-style STAEformer with the network mean, 12 → 12 steps). A history encoder trained with cold-start episodes (each sensor gets no history 5 % of the time, the full span 15 %, and 1–7 days otherwise) covers the 0-day case:

| Unseen-sensor MAE | 0 d | 1 d | 3 d | 7 d | full |
|---|---|---|---|---|---|
| PEMS08 no identity | 16.91 | 16.91 | 16.91 | 16.91 | 16.91 |
| PEMS08 encoder + episodes | 17.77 | **16.26** | **15.79** | **15.67** | **15.67** |
| PEMS08 same encoder, full histories only | 23.57 | 20.45 | 18.76 | 17.67 | 16.92 |
| PEMS04 no identity | **22.37** | 22.37 | 22.37 | 22.37 | 22.37 |
| PEMS04 encoder + episodes | 22.73 | **22.19** | **20.97** | **20.57** | **20.50** |
| PEMS04 same encoder, full histories only | 33.87 | 31.14 | 25.97 | 23.22 | 21.27 |

In this backbone computed identity also memorises the training sensors: plain PCA is worse than no identity on PEMS08 (17.87 vs 16.91). Gaussian noise on the identity during training fixes it (16.40), while smaller identity capacity does not.

## 6. Related work

| Work | What it does | Relation to ours |
|---|---|---|
| U-Trans, Zhang et al., arXiv 2607.12462 (2026) | replaces spatial attention with a uniform network average plus a learned adaptive embedding | same network mean; learned embedding only, one backbone, no unseen sensors |
| PCA embedding, Wang et al., arXiv 2411.11448 (2024) | node embedding = PCA of each sensor's daily curves; zero-shot across cities | our main computed-identity baseline; collapses with 1–3 days unless trained with windows |
| SCPT, Prabowo et al., arXiv 2305.05237 | contrastive pre-trained encoder gives embeddings for new roads from 2 days of data | baseline; needs pre-training; below no identity on PEMS08 in our runs |
| VaryST, arXiv 2610.19813 (2026) | node representation from about 7 days of observations, no node ID, global mean token, masks the patches the model relies on most | closest in spirit (observation-based identity plus global mean); does not test 1–3 days or compare with PCA, SCPT or no identity |
| SC-SAMG, Sensors 26(15):4995 (2026) | cold-start forecasting at unseen sensors from a short support set via meta-graph learning | closest problem setting (1 / 3 / 7 days of the new sensor, PEMS04/08); no 0-day case, no released code; ported into our backbone in section 3 |
| EvoXXLTraffic, arXiv 2605.29768 (2026) | benchmark with growing sensor networks | reports that node-indexed embeddings collapse on new sensors, as in our learned-embedding row |
| A2TTA, arXiv 2607.25875 (2026) | test-time adaptation with new embedding rows for new sensors | needs adaptation at test time; we use none |
| ST-FiT (AAAI 2025), MoGERNN (2025) | inductive forecasting with limited data; MoGERNN uses 2 days on new roads | related settings, neighbour-based |
| IGNNK, KITS, INCREASE | kriging: estimate unobserved locations from neighbours, 0 days of own data | different task (no own history); road neighbours carried no identity information in our check (R² 0.04) |
| ST-GFSL (KDD 2022), TransGTR | few-shot transfer across cities | city-level transfer, not single new sensors |
| STID (CIKM 2022), STAEformer (CIKM 2023) | identity embeddings make simple models strong | the learned identity that fails on new sensors |
| DropoutNet, Volkovs et al., NeurIPS 2017 | trains recommenders for cold start by dropping preference inputs | same principle as window training, in recommendation |
| Common Correlated Effects, Pesaran 2006; DeepGLO, NeurIPS 2019 | cross-sectional averages as proxies for common factors; global factors plus local models | theory behind the network mean as *f*_t |

### What is new and what is not

- Not new: the network mean (U-Trans, VaryST), identity computed from data (PCA, SCPT, VaryST), and training under simulated cold start as a principle (DropoutNet, meta-learning).
- Not found in the papers above:
  - an evaluation of unseen sensors at 0 / 1 / 3 / 7 days / full against a no-identity baseline, which shows the published PCA protocol failing with short histories;
  - window training applied to computed identities in traffic forecasting;
  - identity defined relative to the network mean;
  - the memorisation diagnosis for computed identity in an attention backbone;
  - the finding that learned graphs stand in for missing sensor identity.
- Open weakness: PCA with window training ties our relative profile. The method contribution is mostly the training procedure. Making the network mean also act as the prior for a new sensor (shrink a k-day identity toward "behaves like the network mean", with weight k / (k + *τ*)) was run (sections 3–4): it fixes the 0-day column, but the gain comes from the 0-day training windows, not from the shrinkage.

## 7. Limitations and next steps

One training seed (3 draws of unseen sensors). Two datasets for the unseen-sensor study; PEMS03 and PEMS07 exist only for the full-history profile. With 7 days or more, the methods that fit each new sensor (Cini et al., EAC) tie with ours, and slightly beat it at full history on PEMS08. Slim MAGE should be retrained with the validation fix (section 3.3). Next: ablation rows for window training and raw vs relative profile; unseen ratio 10 / 30 / 50 %; PEMS03/07.

## Code

| What | Where |
|---|---|
| Slim MAGE with network mean and identity options | `MAGE_MS/streams.py`, `MAGE_MS/train.py` (`--identity`, `--holdout`, `--unseen_days`, `--id_window`, `--id_os`, `--eval_ckpt`) |
| Identity features: PCA, SCPT-style, raw / relative profile, window sampler | `MAGE_MS/id_features.py` |
| Fair evaluation by history length | `MAGE_MS/eval_history.py` → `MAGE_MS/results/history/` |
| Launchers | `MAGE_MS/run_relative.py`, `run_coldstart.py`, `run_pca_coldstart.py`, `run_inductive.py`; several jobs per process: `batch_run.py` |
| U-Trans-style backbone, identity transfer, history encoder | `MAGE_MS/others/reimpl2.py`, `train_other2.py`, `run_idtransfer.py`, `run_newsensor.py`, `newsensor_eval.py` |
| Main table and ablation launchers (12 → 12) | `MAGE_MS/run_main_table.py`, `MAGE_MS/run_ablation12.py`; tables: `make_paper_table.py`, `make_ablation_table.py` |
| Section 3 (same backbone, 3 unseen-sensor draws × 7 history end days) | `MAGE_MS/run_robust.py` (queue, one process per GPU), `--identity pca/wpca/scpt/cini/eac/scsamg/hrel`, `--hold_seed`, `--hist_ends`; SC-SAMG port `MAGE_MS/samg_bb.py`; table `MAGE_MS/make_samebb_table.py` |
| Published baselines in their own models (archived, not in the paper) | `MAGE_MS/others/bench_unseen.py` (shared data, split, training loop and metrics) + one plug-in per method in `MAGE_MS/others/unseen/` (interface: `others/unseen/README.md`; each file's docstring lists its deviations from the paper) |

## Reproducing section 3

Data: `data_w288/` (built by `prep.py`). Environment: `setup_env.sh` (creates `MAGE_MS/.venv`). All commands from `MAGE_MS/`, seed 0, 20 % unseen sensors.

One method, one draw: train, then evaluate at 0 / 1 / 3 / 7 / full with the history ending 0–6 days early (identity arguments per method in `METHODS` of `run_robust.py`; ours shown):

```bash
B="--dataset PEMS04 --seq_len 12 --arm lite --seed 0 --tf32 1 --data_dir data_w288 --holdout 0.2 --hold_seed 123 \
   --identity hrel --id_window 1 --id_p0 0.1 --id_shrink 1"
.venv/bin/python train.py $B --out results/robust/PEMS04_ours_h123.json
.venv/bin/python train.py $B --eval_ckpt results/robust/ckpt/PEMS04_ours_h123.pt --hist_ends 0,1,2,3,4,5,6 \
   --out results/robust/PEMS04_ours_h123_eval.json
```

Fitting methods (Cini et al., EAC) add `--eval_finetune 1000 --ft_lrs 0.003,0.01,0.03` to the evaluation; SC-SAMG trains with `--epochs 20` and evaluates with `--eval_days 1,3,7,full`. Everything: `python run_robust.py make` then `python run_robust.py runp <gpu> <workers>` per GPU (one process per job); `python make_samebb_table.py` builds the table (`results/samebb/samebb_table.md`, mean ± std over draws 123 / 124 / 125). Full MAGE: the same commands with `RB=mage` in the environment (adds `--arm mage --mask_unseen_all 1`; results in `results/robust_mage/`, table `results/samebb/samebb_table_mage.md`).
