# Table 2: same backbone (slim MAGE), unseen sensors, 12 → 12 steps, seed 0, mean ± std over 3 unseen-sensor draws

Every mechanism runs inside the same model, trained and evaluated identically; only the representation of a new sensor differs. Fitting methods: new rows start from the mean of the known rows (0 d stops there), then are fitted on the k days with the model frozen; learning rate from {3e-3, 1e-2, 3e-2} and early stopping on the last 20 % of the k days. SC-SAMG has no 0-day case. Chronos-Bolt has no backbone to share and is only in Table 1. Each cell: mean ± std over 3 random draws of the 20 % unseen sensors (123 / 124 / 125); within a draw, the k-day history ends 0, 1, ..., 6 days before the end of training and the 7 results are averaged. Bold = best mean in column; "–" = not run yet or not applicable. Table 1 (each published method in its own model) is archived in results/archive_table1/.

| Method | Venue | Mechanism in our backbone |
|---|---|---|
| PCA embedding | arXiv 2024 | PCA of the k-day daily curves as identity |
| SCPT | DMKD 2024 | contrastive encoder (pretrained on known sensors) embeds the k days |
| Cini et al. | NeurIPS 2023 | learned embedding with clustering regulariser; new rows fitted on k days |
| EAC | ICLR 2025 | low-rank input prompt U V; new rows of U fitted on k days |
| SC-SAMG | Sensors 2026 | support-set encoder + meta-learned adaptation on the k days |
| Ours |  | relative profile of k days, window training, network-mean prior |

### PEMS04 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 36.26 ± 2.88 | 24.76 ± 1.84 | 22.29 ± 1.60 | 20.16 ± 1.59 | 19.55 ± 1.41 |
| SCPT | DMKD 2024 | 42.58 ± 3.51 | 27.71 ± 2.10 | 25.94 ± 1.69 | 24.91 ± 1.66 | 20.59 ± 1.46 |
| Cini et al. | NeurIPS 2023 | 44.69 ± 1.59 | 22.18 ± 2.06 | 19.92 ± 1.74 | **18.86** ± 1.68 | **18.81** ± 1.66 |
| EAC | ICLR 2025 | 35.70 ± 1.17 | 21.60 ± 1.55 | 19.96 ± 1.40 | 19.38 ± 1.37 | 19.24 ± 1.42 |
| SC-SAMG | Sensors 2026 | – | 20.57 ± 1.27 | 20.18 ± 1.24 | 20.01 ± 1.21 | 20.04 ± 1.19 |
| **Ours** |  | **21.21** ± 1.20 | **19.81** ± 1.24 | **19.23** ± 1.17 | 18.95 ± 1.16 | 18.87 ± 1.14 |

### PEMS04 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 56.02 ± 3.97 | 38.95 ± 2.61 | 35.22 ± 2.26 | 32.57 ± 2.46 | 31.55 ± 2.20 |
| SCPT | DMKD 2024 | 62.60 ± 4.32 | 42.87 ± 2.81 | 39.86 ± 2.57 | 38.69 ± 2.64 | 33.11 ± 2.26 |
| Cini et al. | NeurIPS 2023 | 65.32 ± 2.58 | 35.69 ± 2.83 | 32.65 ± 3.26 | 31.30 ± 3.74 | 31.13 ± 3.59 |
| EAC | ICLR 2025 | 54.79 ± 2.04 | 34.94 ± 2.25 | 32.31 ± 2.24 | 31.40 ± 2.31 | 31.24 ± 2.31 |
| SC-SAMG | Sensors 2026 | – | 32.40 ± 1.60 | 31.82 ± 1.58 | 31.59 ± 1.56 | 31.64 ± 1.55 |
| **Ours** |  | **34.10** ± 1.47 | **31.93** ± 1.52 | **31.14** ± 1.44 | **30.78** ± 1.47 | **30.69** ± 1.46 |

### PEMS04 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 29.18 ± 6.22 | 17.64 ± 1.74 | 15.89 ± 1.59 | 14.48 ± 1.58 | 13.86 ± 1.37 |
| SCPT | DMKD 2024 | 35.04 ± 6.60 | 20.90 ± 2.87 | 20.65 ± 2.63 | 19.17 ± 2.63 | 14.84 ± 1.52 |
| Cini et al. | NeurIPS 2023 | 37.23 ± 3.80 | 15.68 ± 1.99 | 14.34 ± 1.86 | 13.76 ± 1.69 | 13.63 ± 1.63 |
| EAC | ICLR 2025 | 27.83 ± 3.14 | 15.18 ± 1.53 | 14.39 ± 1.61 | 14.13 ± 1.56 | 13.89 ± 1.58 |
| SC-SAMG | Sensors 2026 | – | 15.10 ± 1.16 | 14.78 ± 1.17 | 14.70 ± 1.16 | 14.74 ± 1.09 |
| **Ours** |  | **14.85** ± 1.00 | **14.33** ± 1.47 | **13.77** ± 1.44 | **13.47** ± 1.39 | **13.36** ± 1.34 |

### PEMS08 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 22.45 ± 0.89 | 20.18 ± 0.85 | 18.35 ± 0.69 | 16.12 ± 0.76 | 15.88 ± 0.79 |
| SCPT | DMKD 2024 | 26.86 ± 0.63 | 22.74 ± 2.26 | 21.15 ± 1.69 | 20.97 ± 1.74 | 16.96 ± 0.50 |
| Cini et al. | NeurIPS 2023 | 27.46 ± 1.46 | 16.52 ± 0.42 | 15.77 ± 0.37 | 15.44 ± 0.36 | **15.05** ± 0.45 |
| EAC | ICLR 2025 | 26.53 ± 0.95 | 16.22 ± 0.27 | 15.52 ± 0.37 | 15.32 ± 0.36 | 15.08 ± 0.52 |
| SC-SAMG | Sensors 2026 | – | 16.63 ± 0.63 | 16.51 ± 0.62 | 16.43 ± 0.62 | 16.45 ± 0.65 |
| **Ours** |  | **16.56** ± 0.53 | **15.60** ± 0.45 | **15.37** ± 0.45 | **15.22** ± 0.44 | 15.19 ± 0.50 |

### PEMS08 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 34.05 ± 1.04 | 30.63 ± 0.78 | 28.44 ± 0.53 | 25.67 ± 0.65 | 25.10 ± 1.03 |
| SCPT | DMKD 2024 | 39.14 ± 0.83 | 34.28 ± 2.06 | 32.28 ± 1.24 | 32.15 ± 1.12 | 26.82 ± 0.83 |
| Cini et al. | NeurIPS 2023 | 38.76 ± 1.83 | 26.34 ± 0.07 | 25.09 ± 0.06 | **24.56** ± 0.03 | **23.87** ± 0.78 |
| EAC | ICLR 2025 | 38.13 ± 0.76 | 25.99 ± 0.53 | 24.93 ± 0.57 | 24.58 ± 0.57 | 24.14 ± 0.98 |
| SC-SAMG | Sensors 2026 | – | 25.93 ± 0.90 | 25.74 ± 0.86 | 25.61 ± 0.86 | 25.60 ± 1.02 |
| **Ours** |  | **26.84** ± 0.99 | **25.15** ± 0.90 | **24.83** ± 0.89 | 24.58 ± 0.88 | 24.49 ± 1.01 |

### PEMS08 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 37.28 ± 11.65 | 14.71 ± 1.42 | 13.23 ± 1.23 | 11.55 ± 0.80 | 11.35 ± 0.83 |
| SCPT | DMKD 2024 | 46.13 ± 12.81 | 20.41 ± 4.41 | 19.61 ± 4.53 | 19.55 ± 4.61 | 12.17 ± 1.13 |
| Cini et al. | NeurIPS 2023 | 49.97 ± 13.73 | 13.61 ± 2.29 | 13.22 ± 2.05 | 12.83 ± 1.90 | 12.42 ± 1.79 |
| EAC | ICLR 2025 | 46.21 ± 10.65 | 13.27 ± 2.34 | **11.67** ± 1.24 | **11.23** ± 0.99 | **11.03** ± 0.88 |
| SC-SAMG | Sensors 2026 | – | 13.94 ± 1.60 | 13.71 ± 1.62 | 13.64 ± 1.59 | 13.65 ± 1.59 |
| **Ours** |  | **12.42** ± 1.33 | **12.01** ± 1.48 | 11.68 ± 1.40 | 11.53 ± 1.34 | 11.45 ± 1.31 |

