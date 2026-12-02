# Forecasting new traffic sensors relative to the network mean

When a sensor is added to a road network, a traffic forecaster has to predict it with little or no history. Most recent forecasters tell sensors apart with a learned embedding per sensor, and that embedding is untrained for a new sensor. We model every sensor relative to the network mean. The network mean is the shared state of the network at each time step. A sensor's identity is its hourly profile divided by the network mean over the same days. The model is trained on identities estimated from random short windows, so it learns to use the noisy identity that a new sensor with a few days of data actually has.

Setting: PEMS04 (307 sensors, 59 days) and PEMS08 (170 sensors, 62 days), traffic flow every 5 minutes, chronological 6:2:2 split. 20 % of the sensors (fixed random draw, rng 123) are excluded from training and used only at test time ("unseen sensors"). Metric: test MAE on the unseen sensors, lower is better. One seed per configuration unless stated. Per-run tables and the full research history: [`experiment_log.md`](experiment_log.md), [`research_design.md`](research_design.md).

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
| Relative profile | 24 hourly values of log(sensor flow / network mean flow of the known sensors), on the same days and hours | *λ*_i |
| Window training | every batch, each sensor's identity is recomputed from a random 1–7 day window (whole span with probability 0.3) | trains the model on noisy *λ*_i |

Dividing by the network mean cancels day effects such as weekends, holidays and weather, because the sensor and the mean see the same day. A 1-day relative profile identifies the right sensor among all sensors 66 % of the time on PEMS04, against 39 % for the raw profile (PEMS08: 54 % vs 34 %). Window training removes the gap between how identity is seen in training (exact, whole span) and at test time (noisy, a few days). Implemented in slim MAGE (`MAGE_MS/streams.py`, arm `lite`) with `--identity hrel --id_window 1`; `--id_os 1` adds occupancy and speed profiles.

## 3. Main results (12 → 12 steps, seed 0)

Full method: relative profile + window training + network-mean prior (10 % of training windows give a sensor 0 days of history, so its identity is "behaves like the network mean"; a k-day identity is shrunk toward that prior with weight k / (k + *τ*), *τ* estimated from the known sensors). Every method is scored the same way: its final 12-step forecast of each unseen sensor against the measured flow (masked MAE, lower is better). Columns give the new sensor 0, 1, 3 or 7 days or the full training span of its own data; every method also sees the sensor's last 12 readings as forecast input. Baselines are published methods built for sensors or locations without training data; all are run in our pipeline on the same split (code and deviations from each paper: `MAGE_MS/others/unseen/`). Bold = best in column; "…" = run not finished; "–" = not applicable.

**PEMS04, unseen-sensor MAE**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | … | … | … | … | … |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 27.10 | 27.10 | 27.10 | 27.10 | 27.10 |
| ST-FiT | AAAI 2025 | 22.98 | 22.98 | 22.98 | 22.98 | 22.98 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | 29.28 | 27.53 | 25.10 | – |
| PCA embedding | arXiv 2024 | 37.73 | 35.71 | 24.33 | 21.39 | 20.85 |
| **Ours** | | **22.20** | **22.55** | **20.86** | **20.21** | **20.01** |

**PEMS08, unseen-sensor MAE**

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | 24.66 | 24.66 | 24.66 | 24.66 | 24.66 |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 24.04 | 24.04 | 24.04 | 24.04 | 24.04 |
| ST-FiT | AAAI 2025 | 19.97 | 19.97 | 19.97 | 19.97 | 19.97 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | 29.28 | 22.62 | 21.12 | – |
| PCA embedding | arXiv 2024 | 22.26 | 22.22 | 17.29 | 16.91 | 16.91 |
| **Ours** | | **17.20** | **16.66** | **15.79** | **15.71** | **15.71** |

Notes:
- IGNNK, STSM and ST-FiT never read the new sensor's own history, so their row is constant. SCPT is trained once per history length (1, 3, 7 days), so it has no 0-day or full column. SCPT and PCA run inside our backbone.
- INCREASE is hidden: our port gives 83–106 MAE on the PEMS08 unseen sensors against 31 on known-sensor validation, which is a bug in the port, not a result.
- KITS (self-loop variant), SC-SAMG (capped at 15 epochs, about 15 min per epoch), Frigate and IGNNK on PEMS04 were stopped before finishing and must be rerun. Frigate on PEMS04 diverged to NaN in the first epoch and needs a fix first.
- SC-SAMG's own paper reports MAE 25.85 / 26.22 / 26.45 (PEMS04) and 21.32 / 21.35 / 21.12 (PEMS08) at 1 / 3 / 7 days, under its own protocol (30 % unseen, 10 random splits), so those numbers are not in the table.
- RMSE and MAPE: `MAGE_MS/results/main12/paper_table.md`; LaTeX: `paper_table.tex`.

So far ours is best in every column on both datasets. One seed; the remaining baselines are still to be filled in.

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
| SC-SAMG, Sensors 26(15):4995 (2026) | cold-start forecasting at unseen sensors from a short support set via meta-graph learning | closest problem setting (1 / 3 / 7 days of the new sensor, PEMS04/08); no 0-day case, no released code; baseline in section 3 |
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

One seed for the slim-MAGE comparison (spread over identically trained checkpoints ≤ 0.15; across seeds, no identity varied by 0.06). Two datasets for the unseen-sensor study; PEMS03 and PEMS07 exist only for the full-history profile. The unseen sensors' last days are weekend-heavy (PEMS04 1 day = Sunday). Next: finish the stopped baselines (KITS, SC-SAMG, Frigate, IGNNK PEMS04) and fix the INCREASE and Frigate-PEMS04 ports; 3 seeds for ours and the strongest baselines; ablation rows for window training and raw vs relative profile; unseen ratio 10 / 30 / 50 %; PEMS03/07.

## Code

| What | Where |
|---|---|
| Slim MAGE with network mean and identity options | `MAGE_MS/streams.py`, `MAGE_MS/train.py` (`--identity`, `--holdout`, `--unseen_days`, `--id_window`, `--id_os`, `--eval_ckpt`) |
| Identity features: PCA, SCPT-style, raw / relative profile, window sampler | `MAGE_MS/id_features.py` |
| Fair evaluation by history length | `MAGE_MS/eval_history.py` → `MAGE_MS/results/history/` |
| Launchers | `MAGE_MS/run_relative.py`, `run_coldstart.py`, `run_pca_coldstart.py`, `run_inductive.py`; several jobs per process: `batch_run.py` |
| U-Trans-style backbone, identity transfer, history encoder | `MAGE_MS/others/reimpl2.py`, `train_other2.py`, `run_idtransfer.py`, `run_newsensor.py`, `newsensor_eval.py` |
| Main table and ablation launchers (12 → 12) | `MAGE_MS/run_main_table.py`, `MAGE_MS/run_ablation12.py`; tables: `make_paper_table.py`, `make_ablation_table.py` |
| Published unseen-sensor baselines | `MAGE_MS/others/bench_unseen.py` (shared data, split, training loop and metrics) + one plug-in per method in `MAGE_MS/others/unseen/` (interface: `others/unseen/README.md`; each file's docstring lists its deviations from the paper) |

## Reproducing sections 3–4

Data: `data_w288/` (built by `prep.py`) and the road graphs in `raw/ASTGNN/data/{PEMS04,PEMS08}/`. Environment: `setup_env.sh` (creates `MAGE_MS/.venv`). All commands from `MAGE_MS/`, seed 0, 20 % unseen sensors (rng 123).

Ours (full model) for one dataset, train and then evaluate at 0 / 1 / 3 / 7 / full:

```bash
B="--dataset PEMS04 --seq_len 12 --arm lite --seed 0 --tf32 1 --data_dir data_w288 --holdout 0.2 \
   --identity hrel --id_window 1 --id_p0 0.1 --id_shrink 1"
.venv/bin/python train.py $B --out results/main12/PEMS04_ours_prior.json
.venv/bin/python train.py $B --eval_ckpt results/main12/ckpt/PEMS04_ours_prior.pt --out results/main12/PEMS04_ours_prior_eval.json
```

`run_main_table.py` runs all slim-MAGE rows (no identity, learned, PCA, SCPT k = 1/3/7, ours, ours + prior) on both datasets; `run_ablation12.py` runs the ablation rows. They use GPUs 1 and 6; change `(1, 6)` in the scripts for other GPUs.

A published baseline (`<name>` = `ignnk`, `increase`, `kits`, `frigate`, `stsm`, `stfit`, `scsamg`):

```bash
cd others
CUDA_VISIBLE_DEVICES=0 ../.venv/bin/python bench_unseen.py --model ext:<name> --dataset PEMS04
# -> others/results/bench/<name>_PEMS04.json (unseen MAE/RMSE/MAPE per history length, plus 'krig' = unseen inputs also missing)
```

SC-SAMG was run with `--epochs 15`. Then `.venv/bin/python make_paper_table.py` and `.venv/bin/python make_ablation_table.py` rebuild the tables in `results/main12/` and `results/ablation12/`. Files in `others/results/bench/stale/` are earlier or broken runs and are not used.
