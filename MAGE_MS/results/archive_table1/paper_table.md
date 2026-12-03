# Forecasting unseen sensors: published methods vs ours (12 → 12 steps, seed 0)

20 % of sensors absent in training (rng 123). Column = days of the new sensor's own data available (0 = none). Every method is scored on its final 12-step forecast of the unseen sensors against their measured flow. Bold = best in column; "…" = still running; "–" = not applicable.

| Method | Venue | New sensor handled by |
|---|---|---|
| SCPT | DMKD 2024 | contrastive encoder of k days |
| PCA embedding | arXiv 2024 | PCA of k days of daily curves |
| SC-SAMG | Sensors 2026 | meta-graph learning from a k-day support set |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | new embedding rows fitted on k days, clustering regulariser |
| EAC | ICLR 2025 | new low-rank prompt rows fitted on k days, backbone frozen |
| Chronos-Bolt (zero-shot) | TMLR 2024 | pretrained time-series model on the sensor's own k days + 12 readings |
| Ours |  | relative profile of k days, window training, network-mean prior |

### PEMS04 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | 29.28 | 27.53 | 25.10 | – |
| PCA embedding | arXiv 2024 | 37.73 | 35.71 | 24.33 | 21.39 | 20.85 |
| SC-SAMG | Sensors 2026 | – | 23.29 | 23.17 | 22.47 | 22.43 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 41.97 | 24.70 | 24.91 | 21.18 | 21.28 |
| EAC | ICLR 2025 | 28.79 | 25.57 | 25.54 | 24.15 | 24.11 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 33.53 | 26.87 | 24.87 | 22.42 | 23.28 |
| **Ours** |  | **22.20** | **22.55** | **20.86** | **20.21** | **20.01** |

### PEMS04 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 58.30 | 56.28 | 38.37 | 34.02 | 33.50 |
| SC-SAMG | Sensors 2026 | – | 36.11 | 36.27 | 34.97 | 34.99 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 64.09 | 38.57 | 39.62 | 33.61 | 33.87 |
| EAC | ICLR 2025 | 43.11 | 39.12 | 39.93 | 37.18 | 37.18 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 51.54 | 41.56 | 38.95 | 34.72 | 36.10 |
| **Ours** |  | **35.38** | **35.83** | **33.29** | **32.31** | **32.23** |

### PEMS04 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 31.88 | 22.22 | 16.72 | 16.32 | 15.68 |
| SC-SAMG | Sensors 2026 | – | 19.01 | 18.35 | 17.99 | 18.13 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 34.19 | 18.23 | 18.94 | 17.12 | 17.04 |
| EAC | ICLR 2025 | 27.12 | 18.68 | 18.48 | 17.88 | 17.97 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 25.63 | 19.77 | 17.47 | 16.40 | 16.96 |
| **Ours** |  | **16.34** | **16.63** | **15.55** | **15.30** | **14.89** |

### PEMS08 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | 29.28 | 22.62 | 21.12 | – |
| PCA embedding | arXiv 2024 | 22.26 | 22.22 | 17.29 | 16.91 | 16.91 |
| SC-SAMG | Sensors 2026 | – | 20.32 | 19.44 | 18.89 | 18.95 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 33.73 | 20.80 | 17.55 | 17.40 | 17.41 |
| EAC | ICLR 2025 | 23.85 | 21.46 | 20.78 | 20.65 | 20.33 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 30.22 | 24.00 | 22.68 | 21.00 | 21.45 |
| **Ours** |  | **17.20** | **16.66** | **15.79** | **15.71** | **15.71** |

### PEMS08 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 33.82 | 32.77 | 26.16 | 25.91 | 26.16 |
| SC-SAMG | Sensors 2026 | – | 30.37 | 28.85 | 27.91 | 28.07 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 48.55 | 31.37 | 26.28 | 26.00 | 26.04 |
| EAC | ICLR 2025 | 34.81 | 32.02 | 30.76 | 30.55 | 30.12 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 45.14 | 36.58 | 34.33 | 31.23 | 32.12 |
| **Ours** |  | **26.88** | **25.93** | **24.62** | **24.49** | **24.49** |

### PEMS08 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 25.78 | 14.62 | 10.46 | 10.28 | 10.13 |
| SC-SAMG | Sensors 2026 | – | 12.68 | 11.60 | 11.36 | 11.29 |
| Embedding fine-tuning (Cini et al.) | NeurIPS 2023 | 35.67 | 14.10 | 11.69 | 11.77 | 11.75 |
| EAC | ICLR 2025 | 19.87 | 12.83 | 13.25 | 13.25 | 12.41 |
| Chronos-Bolt (zero-shot) | TMLR 2024 | 18.06 | 13.73 | 13.18 | 12.49 | 12.69 |
| **Ours** |  | **10.68** | **10.31** | **9.75** | **9.72** | **9.70** |

