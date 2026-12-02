# Forecasting unseen sensors: published methods vs ours (12 → 12 steps, seed 0)

20 % of sensors absent in training (rng 123). Column = days of the new sensor's own data available (0 = none). Every method is scored on its final 12-step forecast of the unseen sensors against their measured flow. Bold = best in column; "…" = still running; "–" = not applicable.

| Method | Venue | New sensor handled by |
|---|---|---|
| IGNNK | AAAI 2021 | kriging from road neighbours, random node masking |
| INCREASE | WWW 2023 | kriging from top-K neighbours under several relations |
| KITS | AAAI 2025 | kriging with virtual nodes in training |
| Frigate | KDD 2023 | road-graph position embedding, gated GNN |
| STSM | IJCAI 2024 | selective masking + contrastive learning |
| ST-FiT | AAAI 2025 | temporal augmentation + graph topology learning |
| SC-SAMG | Sensors 2026 | meta-graph learning from a short support set |
| SCPT | DMKD 2024 | contrastive encoder of k days |
| PCA embedding | arXiv 2024 | PCA of k days of daily curves |
| Ours |  | relative profile of k days, window training, network-mean prior |

### PEMS04 — MAE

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
| **Ours** |  | **22.20** | **22.55** | **20.86** | **20.21** | **20.01** |

### PEMS04 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | … | … | … | … | … |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 40.82 | 40.82 | 40.82 | 40.82 | 40.82 |
| ST-FiT | AAAI 2025 | 36.53 | 36.53 | 36.53 | 36.53 | 36.53 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 58.30 | 56.28 | 38.37 | 34.02 | 33.50 |
| **Ours** |  | **35.38** | **35.83** | **33.29** | **32.31** | **32.23** |

### PEMS04 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | … | … | … | … | … |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 25.23 | 25.23 | 25.23 | 25.23 | 25.23 |
| ST-FiT | AAAI 2025 | 18.33 | 18.33 | 18.33 | 18.33 | 18.33 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 31.88 | 22.22 | 16.72 | 16.32 | 15.68 |
| **Ours** |  | **16.34** | **16.63** | **15.55** | **15.30** | **14.89** |

### PEMS08 — MAE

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
| **Ours** |  | **17.20** | **16.66** | **15.79** | **15.71** | **15.71** |

### PEMS08 — RMSE

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | 36.28 | 36.28 | 36.28 | 36.28 | 36.28 |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 35.14 | 35.14 | 35.14 | 35.14 | 35.14 |
| ST-FiT | AAAI 2025 | 29.68 | 29.68 | 29.68 | 29.68 | 29.68 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 33.82 | 32.77 | 26.16 | 25.91 | 26.16 |
| **Ours** |  | **26.88** | **25.93** | **24.62** | **24.49** | **24.49** |

### PEMS08 — MAPE (%)

| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| IGNNK | AAAI 2021 | 36.31 | 36.31 | 36.31 | 36.31 | 36.31 |
| INCREASE | WWW 2023 | – | – | – | – | – |
| KITS | AAAI 2025 | … | … | … | … | … |
| Frigate | KDD 2023 | … | … | … | … | … |
| STSM | IJCAI 2024 | 16.62 | 16.62 | 16.62 | 16.62 | 16.62 |
| ST-FiT | AAAI 2025 | 14.95 | 14.95 | 14.95 | 14.95 | 14.95 |
| SC-SAMG | Sensors 2026 | … | … | … | … | … |
| SCPT | DMKD 2024 | – | – | – | – | – |
| PCA embedding | arXiv 2024 | 25.78 | 14.62 | 10.46 | 10.28 | 10.13 |
| **Ours** |  | **10.68** | **10.31** | **9.75** | **9.72** | **9.70** |

