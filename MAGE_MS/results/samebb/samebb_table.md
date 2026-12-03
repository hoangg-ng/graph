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
| PCA embedding | arXiv 2024 | 34.38 ± 3.34 | 24.42 ± 1.85 | 21.72 ± 1.41 | 19.77 ± 1.36 | 19.27 ± 1.34 |
| SCPT | DMKD 2024 | 36.21 ± 3.40 | 28.65 ± 0.83 | 27.04 ± 0.63 | 26.40 ± 0.63 | 20.36 ± 1.44 |
| Cini et al. | NeurIPS 2023 | 37.17 ± 2.60 | 22.18 ± 1.67 | 19.63 ± 1.68 | **18.57** ± 1.54 | **18.62** ± 1.60 |
| EAC | ICLR 2025 | 34.85 ± 3.90 | 21.24 ± 1.65 | 19.63 ± 1.43 | 19.14 ± 1.39 | 19.11 ± 1.46 |
| SC-SAMG | Sensors 2026 | – | 21.08 ± 1.13 | 20.80 ± 1.08 | 20.68 ± 1.04 | 20.70 ± 1.06 |
| **Ours** |  | **21.29** ± 1.18 | **19.84** ± 1.24 | **19.25** ± 1.19 | 18.95 ± 1.16 | 18.90 ± 1.14 |

### PEMS04 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 53.89 ± 5.65 | 38.31 ± 2.56 | 34.43 ± 1.91 | 31.79 ± 1.96 | 31.00 ± 1.97 |
| SCPT | DMKD 2024 | 55.00 ± 5.42 | 43.88 ± 1.25 | 41.37 ± 1.56 | 40.79 ± 1.72 | 32.68 ± 2.17 |
| Cini et al. | NeurIPS 2023 | 55.69 ± 4.42 | 35.59 ± 2.25 | 31.95 ± 2.81 | **30.39** ± 2.76 | **30.43** ± 2.79 |
| EAC | ICLR 2025 | 53.15 ± 6.04 | 34.42 ± 2.23 | 31.81 ± 2.20 | 31.11 ± 2.31 | 31.09 ± 2.37 |
| SC-SAMG | Sensors 2026 | – | 33.15 ± 1.39 | 32.72 ± 1.33 | 32.57 ± 1.28 | 32.62 ± 1.32 |
| **Ours** |  | **34.18** ± 1.44 | **31.96** ± 1.55 | **31.13** ± 1.48 | 30.73 ± 1.48 | 30.71 ± 1.47 |

### PEMS04 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 25.75 ± 4.63 | 17.36 ± 1.66 | 15.43 ± 1.46 | 14.20 ± 1.48 | 13.68 ± 1.42 |
| SCPT | DMKD 2024 | 27.73 ± 4.29 | 22.34 ± 2.03 | 21.56 ± 2.25 | 19.85 ± 1.86 | 14.46 ± 1.44 |
| Cini et al. | NeurIPS 2023 | 29.77 ± 3.27 | 15.68 ± 1.63 | 14.28 ± 1.79 | 13.65 ± 1.60 | 13.53 ± 1.65 |
| EAC | ICLR 2025 | 27.32 ± 3.21 | 14.91 ± 1.53 | 14.08 ± 1.44 | 13.85 ± 1.41 | 13.67 ± 1.46 |
| SC-SAMG | Sensors 2026 | – | 15.76 ± 1.03 | 15.54 ± 1.01 | 15.46 ± 1.02 | 15.46 ± 1.02 |
| **Ours** |  | **15.04** ± 0.93 | **14.17** ± 1.34 | **13.67** ± 1.36 | **13.37** ± 1.26 | **13.22** ± 1.19 |

### PEMS08 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 23.40 ± 1.60 | 20.57 ± 0.77 | 18.39 ± 0.63 | 16.21 ± 0.72 | 15.90 ± 0.80 |
| SCPT | DMKD 2024 | 23.45 ± 0.32 | 23.04 ± 1.30 | 21.54 ± 1.52 | 20.21 ± 1.43 | 16.89 ± 0.75 |
| Cini et al. | NeurIPS 2023 | 27.24 ± 1.39 | 16.64 ± 0.49 | 15.75 ± 0.31 | 15.34 ± 0.30 | **15.11** ± 0.28 |
| EAC | ICLR 2025 | 25.57 ± 0.91 | 16.30 ± 0.34 | 15.65 ± 0.39 | 15.37 ± 0.39 | 15.13 ± 0.55 |
| SC-SAMG | Sensors 2026 | – | 16.86 ± 0.75 | 16.78 ± 0.74 | 16.74 ± 0.75 | 16.75 ± 0.77 |
| **Ours** |  | **16.57** ± 0.51 | **15.62** ± 0.41 | **15.41** ± 0.41 | **15.26** ± 0.41 | 15.23 ± 0.46 |

### PEMS08 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 36.33 ± 2.81 | 31.63 ± 1.73 | 28.82 ± 1.18 | 25.95 ± 0.98 | 25.35 ± 1.17 |
| SCPT | DMKD 2024 | 35.13 ± 1.13 | 34.34 ± 1.42 | 32.61 ± 1.94 | 30.85 ± 1.88 | 26.64 ± 1.31 |
| Cini et al. | NeurIPS 2023 | 40.50 ± 2.87 | 26.51 ± 0.18 | 25.04 ± 0.20 | **24.43** ± 0.25 | **23.99** ± 0.60 |
| EAC | ICLR 2025 | 37.90 ± 0.34 | 26.23 ± 0.37 | 25.23 ± 0.41 | 24.73 ± 0.55 | 24.27 ± 0.99 |
| SC-SAMG | Sensors 2026 | – | 26.16 ± 1.11 | 26.05 ± 1.10 | 25.98 ± 1.12 | 25.96 ± 1.20 |
| **Ours** |  | **26.77** ± 0.99 | **25.14** ± 0.91 | **24.84** ± 0.93 | 24.60 ± 0.94 | 24.53 ± 1.07 |

### PEMS08 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | 44.54 ± 15.71 | 14.98 ± 1.39 | 13.20 ± 1.24 | 11.54 ± 0.95 | **11.31** ± 0.95 |
| SCPT | DMKD 2024 | 37.56 ± 7.22 | 19.40 ± 1.45 | 18.76 ± 1.52 | 17.83 ± 1.23 | 12.22 ± 1.13 |
| Cini et al. | NeurIPS 2023 | 48.30 ± 14.67 | 14.00 ± 1.98 | 14.28 ± 2.31 | 13.30 ± 1.94 | 12.67 ± 1.79 |
| EAC | ICLR 2025 | 44.65 ± 11.42 | 13.26 ± 1.50 | 12.34 ± 1.13 | 11.74 ± 0.94 | 11.45 ± 0.95 |
| SC-SAMG | Sensors 2026 | – | 15.70 ± 2.12 | 15.53 ± 2.07 | 15.47 ± 2.06 | 15.55 ± 2.12 |
| **Ours** |  | **12.68** ± 1.70 | **12.24** ± 1.72 | **11.83** ± 1.55 | **11.53** ± 1.39 | 11.46 ± 1.34 |

