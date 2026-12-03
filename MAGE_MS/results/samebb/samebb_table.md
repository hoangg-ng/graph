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
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

### PEMS04 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

### PEMS04 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

### PEMS08 — MAE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

### PEMS08 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

### PEMS08 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PCA embedding | arXiv 2024 | – | – | – | – | – |
| SCPT | DMKD 2024 | – | – | – | – | – |
| Cini et al. | NeurIPS 2023 | – | – | – | – | – |
| EAC | ICLR 2025 | – | – | – | – | – |
| SC-SAMG | Sensors 2026 | – | – | – | – | – |
| **Ours** |  | – | – | – | – | – |

