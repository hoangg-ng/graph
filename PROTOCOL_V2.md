# Evaluation protocol v2 (2026-12-03)

Branch `jiwon-leakfix-20261203`, based on `main` @ `f6056e3`. This document records what changed after the
2026-12-03 review, how it was checked, and how to rerun the experiments. **No v2 numbers are reported here yet.** The v1
tables in `README.md` were produced with the old protocol. Do not compare them with v2 numbers or mix them into the same
table: v2 changes the normalisation, the temporal split (and therefore the test samples), model selection and the
history windows.

v1 stays reproducible: `train.py` uses v1 when `--data_dir` points to a v1 directory (`data_w288`), unless
`--protocol v2` is given. v1 inputs and results are never overwritten. v2 data goes to `MAGE_MS/data_v2/` and v2 results
to `MAGE_MS/results/v2/` (smoke tests: `results/v2_smoke/`).

## 1. Issue resolution summary

| # | Issue | v1 behaviour (verified in code) | v2 behaviour | Files | Verification | Status |
|---|---|---|---|---|---|---|
| 1 | Validation spatial leakage | `streams.py`: the mean was restricted to seen nodes only when `self.training`. Validation runs in `eval()`, so held-out nodes entered the mean for every seen node's forecast. SC-SAMG's validation adaptation also ran in eval mode. | `MAGEStream.mean_scope` is set explicitly per phase: training = seen, validation = seen (including the SC-SAMG validation deployment), test = all. `train()`/`eval()` now control dropout only. | `streams.py`, `train.py`, `samg_bb.py` | `TestMeanScope`; end-to-end `test_training_and_validation_invariant` (9 identities: per-epoch training loss and validation MAE are identical when every held-out observation is changed); `test_legacy_validation_leaks` (the legacy rule changes the validation MAE); `test_test_phase_uses_all_nodes` | Fixed in code. Retraining needed. |
| 2 | Normalisation spatial leakage | `prep.py`: mean and std over all nodes in the training span. | `prep.py --v2` stores raw data. `protocol.load_v2` computes per-channel mean and std from the **seen nodes × training period [0, b1)** for each held-out draw (holdout 0 = all nodes, v1-compatible) and applies them to every node and time step. Labels are raw flow. Calendar channels are not normalised. | `prep.py`, `protocol.py`, `train.py` | `TestNormalisation` (seen-node statistics and normalised values unchanged under held-out changes; val/test values never enter the statistics; inverse transform; std floor); end-to-end invariance | Fixed in code. Retraining needed. |
| 3 | SCPT standardisation leakage | `scpt_embedding`: `mu, sd` over all nodes. With `--unseen_days 7`, held-out nodes' 7-day embeddings entered the statistics, so they also affected the 0-day condition. At evaluation, SCPT pre-training (2000 steps) ran again before the checkpoint was loaded. | `scpt_embedding_v2`: pre-training uses seen nodes only. The identity uses the common full window. `mu, sd` come from seen nodes only. Held-out rows hold the default (seen-mean) embedding until test. Encoder and statistics are saved in the checkpoint. Evaluation reuses them (no pre-training). Test embeds held-out nodes from exactly [lo, hi). At 0 days, the default embedding is used and no stored data is read. | `id_features.py`, `train.py` | `TestSCPT` (statistics invariant; 0-day ignores the stored history; reload gives the same embedding; data outside [lo, hi) ignored); end-to-end 0-day test | Fixed in code. Retraining needed. |
| 4 | Stored-history windows differ across methods | PCA/Hrel used whole days ending at midnight, i.e. the anchor (PEMS04: index 10080 = 2018-02-05 00:00). SCPT/Cini/EAC/SC-SAMG ended at the last training origin + 1 (PEMS04: 10303 = 18:35 the same day; PEMS08: 13 h 45 min later than PCA/Hrel). | One function, `protocol.history_window(k, e)` = [anchor − (e+k)·spd, anchor − e·spd). Anchor = end of the last complete day of the training period. 0 days = empty window. Full = [s0, anchor). Every method reads exactly this window. Each evaluation JSON logs `history_windows` with timestamps. | `protocol.py`, `id_features.py`, `samg_bb.py`, `train.py`, `aggregate_v2.py` | `TestHistoryWindow` (WindowIdentity, SC-SAMG supports and protocol give identical windows; inside the training period; whole days); end-to-end check across 6 methods; `aggregate_v2.py` consistency check (smoke: PASS, 17 methods × 2 datasets) | Fixed. Evaluation-only for the windows, but final runs retrain anyway because of 1, 2, 3 and 7. |
| 5 | Missing baselines / ablations | No Identity was not in the main table. No PCA + Window or PCA + Window + Prior run. | `run_v2.py` groups `main` and `ablation` (section 5). | `run_v2.py`, `aggregate_v2.py`, `train.py` | Smoke runs of all 17 configurations | Implemented. Results pending. |
| 6 | SC-SAMG budget / convergence | Capped at 20 epochs. v1 curves: best epoch 16, 20, 16 and 18 (PEMS04 h123/h124, PEMS08 h123/h124). h124 PEMS04 was best at the last epoch and training loss was still falling, so patience 30 could never trigger. In 46 % (PEMS04) and 63 % (PEMS08) of training tasks, the support period overlapped the query windows' time span (smoke count). | `scsamg` runs with ≤ 100 epochs and patience 30 (section 6: about 80 s per epoch; the 300-epoch cap of the other methods would take up to ~7 h per run). `scsamg_e20` reruns the v1 budget for comparison. `scsamg_disjoint` (`--sc_disjoint 1`) keeps support and query periods disjoint. The overlap rate is logged (`sc_tasks`). | `run_v2.py`, `samg_bb.py`, `train.py` | v1 curves (section 6); smoke | Partially resolved: convergence can only be judged after the runs. |
| 7 | Temporal leakage between splits | Split by forecast origin: 11 shared targets at each boundary (12 → 12). Cini/EAC fitting split 80:20 by origin, so fitting and held-out targets overlapped. | Split by **target** time: train targets in [0, b1), val in [b1, b2), test in [b2, T), with b1 = ⌊0.6T⌋ and b2 = ⌊0.8T⌋. Inputs may reach back into earlier splits. All samples need `max_seq` = 288 inputs, so every input length ≤ 288 sees the same targets. Fitting inside the k-day window: fitting targets in [lo, c), held-out targets in [c, hi), c = lo + ⌊0.8(hi − lo)⌋. | `protocol.py`, `prep.py`, `train.py` | `TestSplit` (disjoint target sets; boundaries; inputs precede targets; v1 overlap reproduced = 11; adaptation split disjoint and inside the window) | Fixed. Retraining needed. |
| 8 | Robustness / reproducibility | `run_robust.py` ran jobs as threads of one process (shared RNG and cuDNN state). Results were skipped based on the existence of a JSON file, which could be half-written. No split record. Checkpoints were not checked at evaluation. `np.std` used ddof 0. | `run_v2.py` runs one process per step. Outputs are written atomically and the result JSON is written last. Claims are taken over when their process is gone, and failures are logged. Every result and checkpoint stores split (node IDs and sha256), normalisation statistics, git commit, protocol and data hash. `--eval_ckpt` raises an error on mismatch (`--allow_ckpt_mismatch 1` only warns). `aggregate_v2.py` averages history ends within a draw, uses ddof 1, reports paired t intervals, and checks consistency. `--deterministic 1` is available. `--seed` gives extra training seeds. | `protocol.py`, `run_v2.py`, `aggregate_v2.py`, `train.py` | `TestHoldout`, `test_reproducible`, `test_ckpt_mismatch`, smoke aggregation | Implemented. |
| 12.1 | Metric edge case | `masked_metrics` divided 0 by 0 when no target was valid. | Returns NaN explicitly. | `train.py` | `TestMetrics` | Fixed. Values are unchanged otherwise. |
| – | `_end_summary` KeyError for e-independent identities (`none`) with several history ends | — | Fixed. | `train.py` | smoke | Fixed. |

Checked and **not** leaking (slim MAGE, arm `lite`): the network-mean term is the only operation that mixes nodes.
RMSNorm, SwiGLU and dropout act per node, and the temporal prompt is per time step. The following use only the seen
nodes: the PCA basis and Hrel network mean (`WindowIdentity`), the shrinkage τ, the prior, and the Cini K-means centroids
and regulariser. EAC's U rows and Cini's rows for held-out nodes receive no gradient (they are excluded from the loss and
the mean). Arms with graph experts or structure (`mage`, `lite_cof`, `lite_road`, `lite_r*`) do mix nodes, so
`train.py` prints a warning when they are combined with `--holdout`. They are not part of this study.

### Pilot (2026-12-03, `results/v2/PEMS0x_ours_h123_s0*.json`, part of the final run set)

Ours, draw 123, seed 0, v2 protocol with `--log_val_legacy 1`. This checks how much the validation leak (issue 1)
changed model selection for one model. It is not a result table.

| Dataset | epochs (stop) | best epoch, seen-only val | best epoch, legacy (leaky) val | legacy − seen val MAE over epochs (mean / min / max) |
|---|---|---|---|---|
| PEMS04 | 226 (patience) | 196 (18.422) | 196 | −0.017 / −0.105 / +0.100 |
| PEMS08 | 300 (max epochs) | 299 (13.498) | 296 | +0.020 / −0.066 / +0.059 |

For this model the leak moved the validation MAE by at most about 0.1 and changed the selected epoch by 0 (PEMS04) and 3
(PEMS08). Other methods and draws can differ, so all runs log this. PEMS08 reached the 300-epoch cap, so the common
budget also binds for Ours there. Time per epoch when alone on a GPU: 1.8–2.3 s (v1 logged 16–17 s with thread workers
sharing a GPU).

## 2. Protocol rules

* **Indices.** Origin t uses inputs [t−L+1, t] and targets [t+1, t+H]. All windows are half-open.
* **PEMS04**: T = 16992, N = 307. b1 = 10195 (2018-02-05 09:35), b2 = 13593 (2018-02-17 04:45). Origins
  9896 / 3387 / 3388. History anchor 10080 (2018-02-05 00:00), 35 complete training days.
* **PEMS08**: T = 17856, N = 170. b1 = 10713 (2016-08-07 04:45), b2 = 14284 (2016-08-19 14:20). Origins
  10414 / 3560 / 3561. Anchor 10656 (2016-08-07 00:00), 37 days.
* **Network mean.** Training = seen nodes. Validation = seen nodes. Test = all nodes (new sensors are live).
* **Held-out draw.** `protocol.holdout_mask(N, 0.2, seed)` is the same draw as v1 (`default_rng(seed)`). Every result
  file and checkpoint carries `split.unseen_ids`, `seen_ids` and `split_sha256`.
* **Missing values.** In flow, 0 means missing (PEMS: 1.6 % / 0.35 % of readings, no NaN, no all-zero sensor). Zero targets
  are masked in the loss and in MAE / RMSE / MAPE. As in v1, zeros are included in the normalisation statistics. NaN
  would be skipped, and NaN inputs become 0 after normalisation. Whether 0 means missing must be checked separately for
  KnowAir and CCAQ before the same masked metric is applied to them (not done here).
* **Stored history vs live input.** These are unchanged. The 12 live readings of a new node are always given. k days of
  stored history are what identity or adaptation methods may read. 0 days means an empty window.
* **History end offsets.** e = 0..6 for k = 1, 3, 7. 0 days and full history are evaluated once.

### Method-internal use of the common window [lo, hi)

All methods read the same [lo, hi). How each method uses the observations inside it is part of the method:

| Method | Use of [lo, hi) |
|---|---|
| PCA (`wpca`), Hrel, Ours | Per-day features, averaged over the window's days. PCA basis, standardisation and prior come from the seen nodes. |
| SCPT | 1 day is repeated to the 2-day input. k ≥ 2: 2-day crops with a 1-day stride. Full: non-overlapping 2-day tiles (as for seen nodes). |
| Cini et al., EAC | Fitting origins whose inputs and targets lie in [lo, hi). Split by target time at c = lo + 0.8 (hi − lo). Learning rate and stopping are chosen on the held-out part (never on test). If either part is empty, the rows are not fitted (they keep the seen-node mean). This is logged as `reason`. With 12 → 12 even 1 day gives 207 / 47 origins. |
| SC-SAMG | Support features and 3 adaptation steps on origins inside [lo, hi). Validation deployment: the 7 days before the anchor, seen nodes only. No 0-day case. |

## 3. Window training probabilities

`WindowIdentity.sample()` draws full history with probability `p_full`. A 0-day window then replaces any draw with
probability `p0`. With `--id_pfull 0.3 --id_p0 0.1` the actual shares are: **full 27 %, 0 days 10 %, 1–7 days 63 %**
(`sample_probs()`, recorded in every result as `window_probs`). README section "Window training" previously gave 0.3 /
0.1, which are the parameters, not the resulting shares. PCA and Hrel use the same sampler.

## 4. SCPT, PCA and Hrel standardisation and priors

* SCPT and PCA columns are standardised with seen-node statistics.
* PCA prior = seen-node mean PCA embedding, which is 0 after standardisation. Hrel `prior net` = log ratio 0, i.e. a node
  that behaves like the network mean. Hrel `prior known` = seen-node mean, the same rule as PCA. `ours_prior_known`
  therefore separates "Hrel vs PCA" from "network-mean prior vs seen-mean prior".
* In v2, plain `--identity hrel` (no window) also goes through `WindowIdentity` (fixed full-history identity). Hrel,
  Hrel + Window and Ours therefore compute features with identical code.

## 5. Experiment configurations (`run_v2.py`)

Common arguments: `--seq_len 12 --arm lite --tf32 1 --data_dir data_v2 --holdout 0.2 --seed 0 --hold_seed {123,124,125}`.
Defaults: Adam 0.02, wd 1e-4, batch 64, ≤ 300 epochs, patience 30. Evaluation: `--hist_ends 0,...,6`.

| Name | Group | Identity args | Eval extra |
|---|---|---|---|
| none | main | `--identity none` | |
| pca | main | `--identity wpca` (fixed full-history PCA) | |
| scpt | main | `--identity scpt` | |
| cini | main | `--identity cini` | `--eval_finetune 1000 --ft_lrs 0.003,0.01,0.03` |
| eac | main | `--identity eac` | same as Cini |
| scsamg | main | `--identity scsamg --epochs 100` | `--eval_days 1,3,7,full` |
| ours | main | `--identity hrel --id_window 1 --id_p0 0.1 --id_shrink 1` | |
| pca_win | ablation | `--identity wpca --id_window 1` | |
| pca_win_prior | ablation | `--identity wpca --id_window 1 --id_p0 0.1 --id_shrink 1` | |
| hrel | ablation | `--identity hrel` | |
| hrel_win | ablation | `--identity hrel --id_window 1` | |
| ours_noshrink | ablation | Ours without `--id_shrink` | |
| ours_no0day | ablation | Ours without `--id_p0` | |
| ours_nomean | ablation | Ours + `--no_mean 1` | |
| ours_prior_known | ablation | Ours + `--id_prior known` | |
| scsamg_e20 | scsamg_budget | `--identity scsamg --epochs 20` (v1 budget) | |
| scsamg_disjoint | scsamg_budget | `--identity scsamg --sc_disjoint 1 --epochs 100` | |

"Ours without identity" is `none`. All non-SC-SAMG training runs add `--log_val_legacy 1`. This logs, every epoch, the
validation MAE that the leaky v1 rule would have produced and the epoch it would have selected. It is diagnostic only
and never used for selection.

Comparisons (in `aggregate_v2.py`): A ours − none · B pca_win − pca · C hrel_win − hrel · D hrel_win − pca_win ·
E ours − pca_win_prior · F ours − ours_noshrink · G ours − ours_no0day · prior: ours − ours_prior_known · Ours vs each
main baseline.

**Comparison basis.** The main table compares accuracy of models trained to convergence under the same selection rule
(≤ 300 epochs, patience 30 on seen-node validation MAE), except SC-SAMG, which is capped at 100 epochs (section 6).
Training cost (seconds per epoch, epochs, GPU memory) is
reported separately in each training JSON. `scsamg_e20` shows the effect of the earlier, smaller budget. It is not
an equal-compute comparison.

## 6. SC-SAMG notes

* v1 learning curves (val MAE on seen nodes, eval-mode validation that included held-out nodes in the mean):
  PEMS04 h123 best 21.21 @ 16/20; h124 best 22.05 @ 20/20; PEMS08 h123 16.17 @ 16/20; h124 16.01 @ 18/20.
  Training loss was still decreasing. With a 20-epoch cap, patience 30 cannot stop training, so convergence was not
  established.
* Time per epoch, v2, one job alone on an RTX 3090 (measured 2026-12-03): PEMS04 80 s, PEMS08 74 s, about 35-45×
  Ours (1.8-2.3 s). v1's 180-314 s were measured with thread workers sharing a GPU.
* **Budget: ≤ 100 epochs, patience 30** (about 2.2 h per run if it runs to the cap; 300 epochs would be ~6-7 h per run,
  ~75 GPU-h for the 12 capped runs). Why 100: the learning-rate schedule (halving at epochs 1, 30, 50, 70, 90) has
  passed all milestones up to 90, so lr is 1/64 of its start (3e-4) by epoch 90. With patience 30, a run that has
  stopped improving by epoch 70 stops early. This is still a smaller budget than the other methods' 300 epochs. Each
  run records `best_epoch` and `stopped_by`. If a run stops at `max_epochs` with its best epoch in the last ~10
  epochs, it has not converged: report it as a limited-budget result, or rerun it with `--epochs 300` (this is not
  automatic).
* This is a port: SC-SAMG's support encoder and FO-MAML run inside slim MAGE, without its meta-graph learner (see the
  docstring of `samg_bb.py`, deviations 1–7). It is **not** the performance of the original SC-SAMG model.
* Support and query: the paper builds each task from independent support and query sets. Here a task's support period
  is a random K-day span of the training period, and the query is the outer mini-batch. They overlapped in time in
  about half of the tasks (smoke counts above). `scsamg_disjoint` removes the overlap. Which one matches the paper must
  be checked against the paper's text. Both are reported.

## 7. Baselines vs their papers (summary; details in `README.md` §baselines and the module docstrings)

Every row is the identity or adaptation mechanism of a method, transplanted into the same slim MAGE backbone (same
optimiser, schedule, selection and evaluation). It is not each paper's full model.

| Method | Kept | Removed / changed | New-node adaptation |
|---|---|---|---|
| PCA (arXiv 2411.11448) | PCA of daily curves (k = 8), fitted on seen nodes | backbone (paper: STAEformer etc.) | Projection of the k-day window |
| SCPT (DMKD 2024) | Contrastive encoder (NT-Xent, 2-day crops) | DCT decoupling, gated adapter | Encoder applied to the window |
| Cini et al. (NeurIPS 2023) | Clustering regulariser (K = 10, λ 0.5, Gumbel), fit λ 10 | 128-d embedding (paper 32-d), our optimiser | Rows fitted on the window (lr grid, early stop on the held-out part) |
| EAC (ICLR 2025) | Low-rank prompt U V (rank 6) | Backbone | Rows of U fitted as for Cini |
| SC-SAMG (Sensors 2026) | Support encoder, FO-MAML (3 inner steps, α 1e-3) | Meta-graph learner, AGCRN weight pools, inner loss in standardised units | 3 adaptation steps on the window |

## 8. Reproducibility

* One process per run. Python, NumPy, torch CPU and CUDA are seeded (`protocol.set_seed`). Shuffling, dropout, window
  sampling (own generator), SCPT crops (own generator, plus global noise), Cini Gumbel noise and SC-SAMG tasks (own
  generator) all follow from the seed.
* `--tf32 1` is used for all main runs, as in v1. It is recorded. `--deterministic 1` turns on deterministic cuDNN and
  torch algorithms (`warn_only`: a few CUDA scatter / index kernels have no deterministic version) and is slower. GPU
  runs are therefore not guaranteed bit-identical across hardware or library versions. CPU runs are (tested).
* Extra training seeds: `run_v2.py make --seeds 0,1,2` (extension; analysed separately from the held-out draws).

## 9. Running

```bash
cd MAGE_MS
PY=/home/user/yes/envs/jiwon-mage/bin/python     # conda env jiwon-mage (python 3.10, torch 2.5.1+cu121)
$PY prep.py --v2 --datasets 04,08                 # -> data_v2/PEMS0x/{raw.npz, idx_*.npy, meta.json}
$PY -m unittest test_protocol_v2 -v               # 21 tests, CPU, ~45 s
$PY test_streams.py                               # existing backbone tests
# smoke (1 epoch, 3 batches; not results)
$PY run_v2.py make --tag v2_smoke --groups main,ablation,scsamg_budget --draws 123 --smoke
$PY run_v2.py run  --tag v2_smoke --gpus 0,1,2,3 --per_gpu 3
$PY aggregate_v2.py --tag v2_smoke
# full
$PY run_v2.py make --tag v2 --groups main,ablation,scsamg_budget
$PY run_v2.py run  --tag v2 --gpus 0,1,2,3 --per_gpu 3      # one runner; resumable; see logs/v2/
$PY aggregate_v2.py --tag v2                      # results/v2/summary.md, per_draw.csv, checks.json
```

A failed step leaves `logs/<tag>/claim/<chain>` marked `failed` and a line in `logs/<tag>/failed.txt`. Delete the claim
to retry. Other datasets: `prep.py --v2 --raw_npz PATH --name NAME --start YYYY-MM-DD --freq_min M` (horizon and input
lengths per experiment). Experiments with other input lengths, horizons or components (e.g. the earlier PEMS03 / 07,
KnowAir and CCAQ runs) must use their own tag.

## 10. Remaining limitations

* Three held-out draws and one training seed. Draws share nodes and the dataset, so t intervals are indicative.
  A non-significant difference is not evidence of equivalence.
* The method, its hyperparameters (window length, p0, shrinkage, prior) and the baselines' settings were developed
  while v1 test numbers were visible. Rerunning on more seeds does not remove this selection effect. A clean
  confirmation would need data not used during development (e.g. another dataset or a later time period) with the
  method frozen beforehand.
* Baselines are ports into one backbone (section 7). SC-SAMG's budget and support/query design remain open points
  (section 6).
* Zero-as-missing is the PEMS convention. It is not checked for KnowAir / CCAQ.
* GPU runs with TF32 are not bit-reproducible. CPU tests are.
* v1 and v2 results are not comparable (different test samples, normalisation, selection).
