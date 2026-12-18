# Results

Held-out (new) sensor MAE, 12 → 12 steps. Cell: mean ± sample sd over 3 draws of held-out sensors (20 %); k-day columns are first averaged over the 7 history end days. Bold: lowest mean in the column. "–": the method has no such setting (SC-SAMG needs at least one stored day).

## SlimMAGE backbone (main) — MAE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **15.99** ± 0.47 | 15.99 ± 0.47 | 15.99 ± 0.47 | 15.99 ± 0.47 | 15.99 ± 0.47 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 31.88 ± 4.45 | 31.88 ± 4.45 | 31.88 ± 4.45 | 31.88 ± 4.45 | 31.88 ± 4.45 |
| PCA embedding | arXiv 2024 | no | 20.89 ± 0.42 | 18.79 ± 0.52 | 16.75 ± 0.49 | 14.79 ± 0.44 | 14.70 ± 0.50 |
| SCPT | DMKD 2024 | no | 24.88 ± 1.13 | 20.90 ± 1.68 | 18.54 ± 1.02 | 15.66 ± 0.69 | 15.26 ± 0.67 |
| Cini et al. | NeurIPS 2023 | yes | 28.33 ± 0.58 | 16.79 ± 0.65 | 15.14 ± 0.48 | 14.82 ± 0.46 | 14.83 ± 0.48 |
| EAC | ICLR 2025 | yes | 23.22 ± 1.37 | 15.94 ± 0.26 | 14.95 ± 0.34 | 14.78 ± 0.37 | 14.87 ± 0.50 |
| SC-SAMG | Sensors 2026 | yes | – | 15.19 ± 0.34 | 15.04 ± 0.37 | 14.99 ± 0.42 | 15.06 ± 0.43 |
| **NRSI (ours)** |  | no | 16.24 ± 0.45 | **14.72** ± 0.49 | **14.43** ± 0.50 | **14.28** ± 0.51 | **14.32** ± 0.52 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **21.19** ± 1.55 | 21.19 ± 1.55 | 21.19 ± 1.55 | 21.19 ± 1.55 | 21.19 ± 1.55 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 39.72 ± 3.20 | 39.72 ± 3.20 | 39.72 ± 3.20 | 39.72 ± 3.20 | 39.72 ± 3.20 |
| PCA embedding | arXiv 2024 | no | 34.27 ± 3.64 | 24.42 ± 1.74 | 21.77 ± 1.45 | 19.84 ± 1.55 | 19.27 ± 1.57 |
| SCPT | DMKD 2024 | no | 34.67 ± 3.00 | 25.14 ± 2.87 | 23.00 ± 1.81 | 21.06 ± 1.98 | 20.46 ± 1.71 |
| Cini et al. | NeurIPS 2023 | yes | 36.21 ± 2.44 | 22.00 ± 1.34 | **19.13** ± 1.53 | **18.40** ± 1.62 | **18.50** ± 1.69 |
| EAC | ICLR 2025 | yes | 33.62 ± 4.15 | 21.15 ± 1.89 | 19.28 ± 1.62 | 18.92 ± 1.59 | 18.92 ± 1.54 |
| SC-SAMG | Sensors 2026 | yes | – | **19.51** ± 1.37 | 19.18 ± 1.31 | 19.04 ± 1.28 | 19.07 ± 1.30 |
| **NRSI (ours)** |  | no | 21.20 ± 1.52 | 19.76 ± 1.58 | 19.19 ± 1.50 | 18.89 ± 1.44 | 18.87 ± 1.42 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **22.88** ± 1.19 | 22.88 ± 1.19 | 22.88 ± 1.19 | 22.88 ± 1.19 | 22.88 ± 1.19 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 34.19 ± 0.99 | 34.19 ± 0.99 | 34.19 ± 0.99 | 34.19 ± 0.99 | 34.19 ± 0.99 |
| PCA embedding | arXiv 2024 | no | 26.56 ± 1.20 | 26.10 ± 0.72 | 23.87 ± 0.82 | 20.87 ± 0.92 | 20.43 ± 0.86 |
| SCPT | DMKD 2024 | no | 28.17 ± 1.11 | 29.02 ± 2.09 | 25.46 ± 1.56 | 22.04 ± 1.28 | 21.16 ± 1.10 |
| Cini et al. | NeurIPS 2023 | yes | 31.39 ± 1.28 | 24.04 ± 1.21 | 21.53 ± 0.75 | 20.72 ± 0.82 | 20.21 ± 0.77 |
| EAC | ICLR 2025 | yes | 28.22 ± 1.93 | 23.07 ± 1.15 | 21.28 ± 1.00 | 21.06 ± 1.08 | 21.06 ± 1.09 |
| SC-SAMG | Sensors 2026 | yes | – | **20.67** ± 0.99 | **20.26** ± 0.99 | 20.09 ± 0.97 | 20.18 ± 0.93 |
| **NRSI (ours)** |  | no | 23.59 ± 1.20 | 20.95 ± 1.03 | 20.38 ± 1.03 | **20.05** ± 1.01 | **20.05** ± 0.98 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **16.54** ± 0.65 | 16.54 ± 0.65 | 16.54 ± 0.65 | 16.54 ± 0.65 | 16.54 ± 0.65 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 30.89 ± 4.60 | 30.89 ± 4.60 | 30.89 ± 4.60 | 30.89 ± 4.60 | 30.89 ± 4.60 |
| PCA embedding | arXiv 2024 | no | 21.91 ± 0.87 | 20.80 ± 0.82 | 18.52 ± 0.83 | 16.17 ± 0.84 | 15.91 ± 0.95 |
| SCPT | DMKD 2024 | no | 25.22 ± 0.50 | 20.54 ± 0.41 | 18.90 ± 0.33 | 17.30 ± 0.46 | 16.93 ± 0.47 |
| Cini et al. | NeurIPS 2023 | yes | 26.69 ± 1.73 | 17.01 ± 0.21 | 15.67 ± 0.32 | 15.39 ± 0.28 | **15.18** ± 0.48 |
| EAC | ICLR 2025 | yes | 24.48 ± 1.27 | 16.87 ± 0.52 | 15.70 ± 0.39 | 15.44 ± 0.45 | 15.23 ± 0.66 |
| SC-SAMG | Sensors 2026 | yes | – | 15.77 ± 0.68 | 15.60 ± 0.67 | 15.52 ± 0.67 | 15.49 ± 0.69 |
| **NRSI (ours)** |  | no | 16.57 ± 0.68 | **15.62** ± 0.54 | **15.39** ± 0.55 | **15.23** ± 0.54 | 15.20 ± 0.61 |

## SlimMAGE backbone (main) — RMSE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **26.66** ± 0.09 | 26.66 ± 0.09 | 26.66 ± 0.09 | 26.66 ± 0.09 | 26.66 ± 0.09 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 50.84 ± 6.72 | 50.84 ± 6.72 | 50.84 ± 6.72 | 50.84 ± 6.72 | 50.84 ± 6.72 |
| PCA embedding | arXiv 2024 | no | 35.84 ± 0.40 | 32.10 ± 0.81 | 29.55 ± 0.61 | 27.09 ± 0.28 | 27.03 ± 0.43 |
| SCPT | DMKD 2024 | no | 41.99 ± 1.82 | 33.98 ± 1.08 | 31.15 ± 0.65 | 27.69 ± 0.40 | 27.31 ± 0.52 |
| Cini et al. | NeurIPS 2023 | yes | 43.93 ± 2.48 | 27.86 ± 0.68 | 25.69 ± 0.29 | 25.24 ± 0.28 | 25.20 ± 0.12 |
| EAC | ICLR 2025 | yes | 38.09 ± 3.73 | 26.89 ± 0.99 | 25.55 ± 1.27 | 25.36 ± 1.32 | 25.56 ± 1.39 |
| SC-SAMG | Sensors 2026 | yes | – | 41.42 ± 24.67 | 42.55 ± 27.12 | 43.54 ± 29.05 | 43.74 ± 29.01 |
| **NRSI (ours)** |  | no | 27.43 ± 0.08 | **25.43** ± 0.24 | **25.03** ± 0.25 | **24.83** ± 0.27 | **24.90** ± 0.26 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 34.26 ± 1.91 | 34.26 ± 1.91 | 34.26 ± 1.91 | 34.26 ± 1.91 | 34.26 ± 1.91 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 58.87 ± 4.79 | 58.87 ± 4.79 | 58.87 ± 4.79 | 58.87 ± 4.79 | 58.87 ± 4.79 |
| PCA embedding | arXiv 2024 | no | 53.16 ± 6.49 | 38.27 ± 2.47 | 34.45 ± 1.94 | 31.97 ± 2.19 | 31.02 ± 2.25 |
| SCPT | DMKD 2024 | no | 52.83 ± 4.85 | 39.87 ± 4.27 | 36.40 ± 2.88 | 33.88 ± 3.34 | 32.74 ± 2.73 |
| Cini et al. | NeurIPS 2023 | yes | 54.85 ± 4.40 | 35.06 ± 2.00 | **30.83** ± 2.38 | **29.77** ± 2.59 | **29.87** ± 2.58 |
| EAC | ICLR 2025 | yes | 51.99 ± 6.21 | 33.80 ± 2.61 | 31.08 ± 2.31 | 30.60 ± 2.37 | 30.58 ± 2.31 |
| SC-SAMG | Sensors 2026 | yes | – | **31.49** ± 1.61 | 31.00 ± 1.54 | 30.82 ± 1.55 | 30.90 ± 1.61 |
| **NRSI (ours)** |  | no | **34.00** ± 1.87 | 31.84 ± 2.02 | 31.01 ± 1.94 | 30.61 ± 1.92 | 30.62 ± 1.93 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **37.72** ± 1.47 | 37.72 ± 1.47 | 37.72 ± 1.47 | 37.72 ± 1.47 | 37.72 ± 1.47 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 51.87 ± 1.34 | 51.87 ± 1.34 | 51.87 ± 1.34 | 51.87 ± 1.34 | 51.87 ± 1.34 |
| PCA embedding | arXiv 2024 | no | 42.53 ± 1.49 | 40.36 ± 0.49 | 37.67 ± 0.77 | 34.13 ± 1.17 | 33.53 ± 1.11 |
| SCPT | DMKD 2024 | no | 44.06 ± 1.22 | 43.78 ± 2.59 | 39.49 ± 2.04 | 35.70 ± 1.60 | 34.51 ± 1.24 |
| Cini et al. | NeurIPS 2023 | yes | 47.86 ± 0.98 | 38.68 ± 1.29 | 35.75 ± 1.13 | 34.59 ± 1.22 | 33.39 ± 1.08 |
| EAC | ICLR 2025 | yes | 44.08 ± 1.94 | 37.36 ± 1.25 | 34.79 ± 1.20 | 34.51 ± 1.23 | 34.51 ± 1.24 |
| SC-SAMG | Sensors 2026 | yes | – | **34.11** ± 1.36 | **33.53** ± 1.36 | 33.31 ± 1.36 | 33.38 ± 1.35 |
| **NRSI (ours)** |  | no | 38.48 ± 1.41 | 34.41 ± 1.39 | 33.62 ± 1.42 | **33.18** ± 1.41 | **33.17** ± 1.35 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 27.00 ± 1.12 | 27.00 ± 1.12 | 27.00 ± 1.12 | 27.00 ± 1.12 | 27.00 ± 1.12 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 45.03 ± 7.10 | 45.03 ± 7.10 | 45.03 ± 7.10 | 45.03 ± 7.10 | 45.03 ± 7.10 |
| PCA embedding | arXiv 2024 | no | 33.83 ± 0.94 | 31.53 ± 1.60 | 28.79 ± 1.23 | 25.82 ± 1.11 | 25.31 ± 1.42 |
| SCPT | DMKD 2024 | no | 38.22 ± 0.71 | 31.89 ± 0.87 | 29.80 ± 0.65 | 27.67 ± 0.63 | 26.92 ± 1.02 |
| Cini et al. | NeurIPS 2023 | yes | 38.70 ± 2.18 | 27.03 ± 0.69 | 24.99 ± 0.48 | **24.57** ± 0.66 | **24.05** ± 1.11 |
| EAC | ICLR 2025 | yes | 36.04 ± 1.41 | 27.03 ± 0.48 | 25.28 ± 0.43 | 24.85 ± 0.61 | 24.37 ± 1.18 |
| SC-SAMG | Sensors 2026 | yes | – | 25.38 ± 1.24 | 25.14 ± 1.28 | 25.01 ± 1.28 | 24.91 ± 1.40 |
| **NRSI (ours)** |  | no | **26.77** ± 1.23 | **25.18** ± 1.16 | **24.85** ± 1.20 | 24.59 ± 1.19 | 24.50 ± 1.35 |

## SlimMAGE backbone (main) — MAPE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **17.76** ± 0.94 | 17.76 ± 0.94 | 17.76 ± 0.94 | 17.76 ± 0.94 | 17.76 ± 0.94 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 59.74 ± 11.61 | 59.74 ± 11.61 | 59.74 ± 11.61 | 59.74 ± 11.61 | 59.74 ± 11.61 |
| PCA embedding | arXiv 2024 | no | 38.99 ± 2.50 | 20.91 ± 1.68 | 18.50 ± 1.25 | 16.35 ± 0.49 | 16.33 ± 0.42 |
| SCPT | DMKD 2024 | no | 43.84 ± 6.28 | 24.44 ± 1.94 | 21.89 ± 0.65 | 17.40 ± 1.09 | 16.75 ± 0.90 |
| Cini et al. | NeurIPS 2023 | yes | 54.60 ± 4.36 | 21.38 ± 3.10 | 18.17 ± 1.81 | 17.83 ± 2.04 | 18.04 ± 1.72 |
| EAC | ICLR 2025 | yes | 40.01 ± 4.25 | 20.35 ± 1.65 | 18.12 ± 0.45 | 17.62 ± 0.59 | 17.55 ± 0.46 |
| SC-SAMG | Sensors 2026 | yes | – | 16.82 ± 0.80 | 16.59 ± 0.73 | 16.45 ± 0.63 | 16.47 ± 0.64 |
| **NRSI (ours)** |  | no | 18.36 ± 0.74 | **16.60** ± 0.74 | **16.16** ± 0.63 | **16.00** ± 0.61 | **16.04** ± 0.60 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **14.92** ± 1.45 | 14.92 ± 1.45 | 14.92 ± 1.45 | 14.92 ± 1.45 | 14.92 ± 1.45 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 34.58 ± 4.52 | 34.58 ± 4.52 | 34.58 ± 4.52 | 34.58 ± 4.52 | 34.58 ± 4.52 |
| PCA embedding | arXiv 2024 | no | 26.66 ± 2.94 | 17.79 ± 1.54 | 15.70 ± 1.40 | 14.29 ± 1.69 | 13.72 ± 1.66 |
| SCPT | DMKD 2024 | no | 25.99 ± 1.04 | 18.02 ± 1.97 | 17.50 ± 1.97 | 15.26 ± 1.78 | 14.66 ± 1.54 |
| Cini et al. | NeurIPS 2023 | yes | 28.59 ± 2.81 | 15.93 ± 1.49 | 13.91 ± 1.72 | 13.54 ± 1.72 | 13.58 ± 1.78 |
| EAC | ICLR 2025 | yes | 24.93 ± 1.24 | 15.35 ± 1.70 | 13.94 ± 1.51 | 13.67 ± 1.56 | 13.56 ± 1.55 |
| SC-SAMG | Sensors 2026 | yes | – | **13.75** ± 1.43 | **13.51** ± 1.41 | **13.42** ± 1.38 | 13.41 ± 1.39 |
| **NRSI (ours)** |  | no | 15.06 ± 1.49 | 14.22 ± 1.89 | 13.71 ± 1.81 | 13.45 ± 1.67 | **13.35** ± 1.60 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **9.70** ± 0.68 | 9.70 ± 0.68 | 9.70 ± 0.68 | 9.70 ± 0.68 | 9.70 ± 0.68 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 21.68 ± 6.05 | 21.68 ± 6.05 | 21.68 ± 6.05 | 21.68 ± 6.05 | 21.68 ± 6.05 |
| PCA embedding | arXiv 2024 | no | 13.31 ± 2.12 | 11.57 ± 0.71 | 10.31 ± 0.61 | 9.12 ± 0.79 | 8.89 ± 0.72 |
| SCPT | DMKD 2024 | no | 14.52 ± 2.63 | 13.57 ± 1.71 | 11.66 ± 1.21 | 9.57 ± 0.77 | 9.12 ± 0.60 |
| Cini et al. | NeurIPS 2023 | yes | 18.40 ± 3.20 | 10.95 ± 0.79 | 9.69 ± 0.90 | 9.49 ± 0.91 | 9.06 ± 0.76 |
| EAC | ICLR 2025 | yes | 14.90 ± 2.04 | 10.72 ± 1.12 | 9.82 ± 1.12 | 9.84 ± 1.29 | 9.71 ± 1.28 |
| SC-SAMG | Sensors 2026 | yes | – | **8.81** ± 0.64 | **8.64** ± 0.64 | **8.56** ± 0.64 | **8.59** ± 0.64 |
| **NRSI (ours)** |  | no | 10.22 ± 0.89 | 9.08 ± 0.76 | 8.83 ± 0.75 | 8.71 ± 0.75 | 8.69 ± 0.75 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **11.70** ± 1.21 | 11.70 ± 1.21 | 11.70 ± 1.21 | 11.70 ± 1.21 | 11.70 ± 1.21 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 63.01 ± 31.28 | 63.01 ± 31.28 | 63.01 ± 31.28 | 63.01 ± 31.28 | 63.01 ± 31.28 |
| PCA embedding | arXiv 2024 | no | 37.49 ± 8.23 | 14.93 ± 1.93 | 13.24 ± 1.68 | 11.51 ± 1.38 | 11.27 ± 1.36 |
| SCPT | DMKD 2024 | no | 40.48 ± 16.03 | 15.47 ± 2.44 | 13.68 ± 1.72 | 12.41 ± 1.31 | 11.94 ± 1.23 |
| Cini et al. | NeurIPS 2023 | yes | 47.17 ± 17.23 | 14.56 ± 2.83 | 12.96 ± 2.25 | 12.76 ± 2.02 | 12.34 ± 1.73 |
| EAC | ICLR 2025 | yes | 40.88 ± 13.84 | 14.99 ± 3.23 | 11.89 ± 1.84 | 11.40 ± 1.51 | 11.21 ± 1.26 |
| SC-SAMG | Sensors 2026 | yes | – | **11.41** ± 1.08 | **11.11** ± 1.16 | **11.04** ± 1.14 | **11.01** ± 1.16 |
| **NRSI (ours)** |  | no | 12.46 ± 1.96 | 12.12 ± 1.95 | 11.84 ± 1.87 | 11.68 ± 1.80 | 11.58 ± 1.73 |

## Full MAGE backbone — MAE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 17.15 ± 2.29 | 17.15 ± 2.29 | 17.15 ± 2.29 | 17.15 ± 2.29 | 17.15 ± 2.29 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 38.96 ± 3.55 | 38.96 ± 3.55 | 38.96 ± 3.55 | 38.96 ± 3.55 | 38.96 ± 3.55 |
| PCA embedding | arXiv 2024 | no | 21.10 ± 1.18 | 18.56 ± 0.48 | 16.72 ± 0.45 | 14.97 ± 0.48 | 14.87 ± 0.53 |
| SCPT | DMKD 2024 | no | 25.40 ± 1.64 | 18.98 ± 0.66 | 17.58 ± 0.82 | 15.55 ± 0.81 | 15.22 ± 0.72 |
| Cini et al. | NeurIPS 2023 | yes | 31.14 ± 1.20 | 16.03 ± 0.48 | 14.98 ± 0.44 | 14.73 ± 0.46 | 14.79 ± 0.45 |
| EAC | ICLR 2025 | yes | 21.04 ± 0.86 | 15.87 ± 0.49 | 14.98 ± 0.66 | 14.80 ± 0.58 | 14.89 ± 0.75 |
| SC-SAMG | Sensors 2026 | yes | – | **14.64** ± 0.51 | 14.46 ± 0.51 | 14.38 ± 0.51 | 14.44 ± 0.56 |
| **NRSI (ours)** |  | no | **16.23** ± 0.59 | 14.69 ± 0.51 | **14.39** ± 0.52 | **14.24** ± 0.52 | **14.27** ± 0.51 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 21.36 ± 1.44 | 21.36 ± 1.44 | 21.36 ± 1.44 | 21.36 ± 1.44 | 21.36 ± 1.44 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 45.42 ± 2.06 | 45.42 ± 2.06 | 45.42 ± 2.06 | 45.42 ± 2.06 | 45.42 ± 2.06 |
| PCA embedding | arXiv 2024 | no | 33.63 ± 3.06 | 24.80 ± 2.33 | 22.21 ± 2.04 | 20.17 ± 1.90 | 19.46 ± 1.66 |
| SCPT | DMKD 2024 | no | 35.99 ± 1.64 | 25.06 ± 2.07 | 23.09 ± 1.82 | 21.20 ± 1.92 | 20.73 ± 2.12 |
| Cini et al. | NeurIPS 2023 | yes | 42.80 ± 0.86 | 21.88 ± 1.94 | 19.35 ± 1.84 | **18.64** ± 1.89 | **18.71** ± 2.02 |
| EAC | ICLR 2025 | yes | 37.05 ± 3.10 | 21.37 ± 2.08 | 19.61 ± 1.61 | 19.18 ± 1.57 | 19.11 ± 1.64 |
| SC-SAMG | Sensors 2026 | yes | – | **19.57** ± 1.54 | **19.25** ± 1.50 | 19.12 ± 1.49 | 19.13 ± 1.46 |
| **NRSI (ours)** |  | no | **21.26** ± 1.49 | 19.83 ± 1.48 | 19.27 ± 1.43 | 18.99 ± 1.43 | 18.92 ± 1.39 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **22.95** ± 1.16 | 22.95 ± 1.16 | 22.95 ± 1.16 | 22.95 ± 1.16 | 22.95 ± 1.16 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 37.72 ± 0.93 | 37.72 ± 0.93 | 37.72 ± 0.93 | 37.72 ± 0.93 | 37.72 ± 0.93 |
| PCA embedding | arXiv 2024 | no | 26.66 ± 0.94 | 26.11 ± 0.88 | 24.02 ± 0.92 | 20.88 ± 0.98 | 20.44 ± 0.89 |
| SCPT | DMKD 2024 | no | 27.92 ± 0.25 | 27.16 ± 0.96 | 24.52 ± 1.19 | 21.90 ± 0.99 | 21.13 ± 0.95 |
| Cini et al. | NeurIPS 2023 | yes | 34.86 ± 1.20 | 24.32 ± 1.21 | 21.24 ± 1.01 | 20.49 ± 0.87 | 20.19 ± 0.80 |
| EAC | ICLR 2025 | yes | 30.79 ± 0.83 | 23.33 ± 1.27 | 21.57 ± 0.99 | 21.24 ± 0.98 | 21.27 ± 1.03 |
| SC-SAMG | Sensors 2026 | yes | – | 20.97 ± 1.21 | 20.57 ± 1.17 | 20.40 ± 1.16 | 20.45 ± 1.14 |
| **NRSI (ours)** |  | no | 23.59 ± 1.14 | **20.96** ± 0.96 | **20.38** ± 0.95 | **20.06** ± 0.93 | **20.06** ± 0.90 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 16.70 ± 0.67 | 16.70 ± 0.67 | 16.70 ± 0.67 | 16.70 ± 0.67 | 16.70 ± 0.67 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 29.65 ± 1.63 | 29.65 ± 1.63 | 29.65 ± 1.63 | 29.65 ± 1.63 | 29.65 ± 1.63 |
| PCA embedding | arXiv 2024 | no | 22.65 ± 0.56 | 20.24 ± 0.82 | 18.38 ± 0.74 | 16.29 ± 0.69 | 15.97 ± 0.82 |
| SCPT | DMKD 2024 | no | 26.46 ± 0.14 | 20.57 ± 1.58 | 18.82 ± 0.71 | 17.54 ± 0.64 | 17.12 ± 0.68 |
| Cini et al. | NeurIPS 2023 | yes | 26.21 ± 1.19 | 17.05 ± 0.55 | 15.70 ± 0.52 | **15.33** ± 0.35 | **15.09** ± 0.51 |
| EAC | ICLR 2025 | yes | 25.13 ± 0.83 | 16.79 ± 0.40 | 15.64 ± 0.41 | 15.43 ± 0.49 | 15.28 ± 0.68 |
| SC-SAMG | Sensors 2026 | yes | – | **15.72** ± 0.55 | 15.56 ± 0.56 | 15.48 ± 0.56 | 15.42 ± 0.63 |
| **NRSI (ours)** |  | no | **16.68** ± 0.65 | 15.73 ± 0.55 | **15.51** ± 0.53 | 15.36 ± 0.52 | 15.31 ± 0.58 |

## Full MAGE backbone — RMSE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 28.12 ± 3.59 | 28.12 ± 3.59 | 28.12 ± 3.59 | 28.12 ± 3.59 | 28.12 ± 3.59 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 59.52 ± 3.66 | 59.52 ± 3.66 | 59.52 ± 3.66 | 59.52 ± 3.66 | 59.52 ± 3.66 |
| PCA embedding | arXiv 2024 | no | 35.21 ± 1.98 | 30.79 ± 0.70 | 28.29 ± 0.22 | 25.98 ± 0.21 | 25.88 ± 0.33 |
| SCPT | DMKD 2024 | no | 40.19 ± 1.96 | 31.02 ± 0.43 | 29.00 ± 0.40 | 26.51 ± 0.63 | 26.16 ± 0.64 |
| Cini et al. | NeurIPS 2023 | yes | 47.33 ± 2.43 | 27.55 ± 0.20 | 26.07 ± 0.15 | 25.76 ± 0.11 | 25.76 ± 0.26 |
| EAC | ICLR 2025 | yes | 34.71 ± 2.39 | 27.24 ± 0.29 | 26.07 ± 0.29 | 25.90 ± 0.24 | 25.99 ± 0.38 |
| SC-SAMG | Sensors 2026 | yes | – | 24.87 ± 0.26 | 24.62 ± 0.27 | 24.53 ± 0.28 | 24.62 ± 0.36 |
| **NRSI (ours)** |  | no | **26.68** ± 0.40 | **24.44** ± 0.29 | **24.02** ± 0.32 | **23.82** ± 0.33 | **23.89** ± 0.34 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 34.55 ± 1.70 | 34.55 ± 1.70 | 34.55 ± 1.70 | 34.55 ± 1.70 | 34.55 ± 1.70 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 65.40 ± 2.74 | 65.40 ± 2.74 | 65.40 ± 2.74 | 65.40 ± 2.74 | 65.40 ± 2.74 |
| PCA embedding | arXiv 2024 | no | 52.35 ± 5.23 | 38.79 ± 3.35 | 35.00 ± 2.88 | 32.37 ± 2.88 | 31.27 ± 2.50 |
| SCPT | DMKD 2024 | no | 53.09 ± 2.54 | 39.63 ± 2.47 | 36.12 ± 2.43 | 33.81 ± 3.05 | 33.22 ± 3.63 |
| Cini et al. | NeurIPS 2023 | yes | 61.99 ± 1.90 | 35.04 ± 2.90 | 31.43 ± 3.09 | **30.40** ± 3.34 | **30.45** ± 3.35 |
| EAC | ICLR 2025 | yes | 55.54 ± 5.19 | 34.08 ± 2.83 | 31.54 ± 2.20 | 30.88 ± 2.19 | 30.89 ± 2.27 |
| SC-SAMG | Sensors 2026 | yes | – | **31.63** ± 1.93 | 31.17 ± 1.92 | 31.00 ± 1.95 | 31.00 ± 1.93 |
| **NRSI (ours)** |  | no | **34.10** ± 1.87 | 31.89 ± 1.83 | **31.11** ± 1.76 | 30.73 ± 1.79 | 30.67 ± 1.79 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **37.81** ± 1.47 | 37.81 ± 1.47 | 37.81 ± 1.47 | 37.81 ± 1.47 | 37.81 ± 1.47 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 57.38 ± 1.03 | 57.38 ± 1.03 | 57.38 ± 1.03 | 57.38 ± 1.03 | 57.38 ± 1.03 |
| PCA embedding | arXiv 2024 | no | 42.40 ± 1.08 | 40.33 ± 0.79 | 37.73 ± 1.00 | 34.25 ± 1.18 | 33.66 ± 1.16 |
| SCPT | DMKD 2024 | no | 43.35 ± 0.64 | 41.28 ± 1.44 | 38.26 ± 1.74 | 35.43 ± 1.32 | 34.55 ± 1.31 |
| Cini et al. | NeurIPS 2023 | yes | 52.87 ± 2.39 | 38.87 ± 1.57 | 34.96 ± 1.49 | 33.95 ± 1.06 | 33.41 ± 1.10 |
| EAC | ICLR 2025 | yes | 46.87 ± 1.74 | 37.86 ± 1.22 | 35.41 ± 1.14 | 34.97 ± 1.19 | 34.87 ± 1.17 |
| SC-SAMG | Sensors 2026 | yes | – | **34.41** ± 1.35 | 33.82 ± 1.31 | 33.58 ± 1.28 | 33.62 ± 1.26 |
| **NRSI (ours)** |  | no | 38.45 ± 1.29 | 34.43 ± 1.32 | **33.61** ± 1.32 | **33.18** ± 1.29 | **33.16** ± 1.25 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 27.21 ± 1.44 | 27.21 ± 1.44 | 27.21 ± 1.44 | 27.21 ± 1.44 | 27.21 ± 1.44 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 41.55 ± 1.36 | 41.55 ± 1.36 | 41.55 ± 1.36 | 41.55 ± 1.36 | 41.55 ± 1.36 |
| PCA embedding | arXiv 2024 | no | 33.96 ± 0.05 | 30.89 ± 0.40 | 28.55 ± 0.41 | 25.87 ± 0.57 | 25.25 ± 1.06 |
| SCPT | DMKD 2024 | no | 37.79 ± 1.13 | 31.82 ± 1.23 | 29.53 ± 0.59 | 27.94 ± 0.96 | 27.25 ± 1.18 |
| Cini et al. | NeurIPS 2023 | yes | 37.23 ± 1.10 | 26.82 ± 0.09 | **24.87** ± 0.09 | **24.36** ± 0.30 | **23.90** ± 0.87 |
| EAC | ICLR 2025 | yes | 36.21 ± 0.98 | 26.78 ± 0.43 | 24.99 ± 0.71 | 24.68 ± 0.79 | 24.42 ± 1.34 |
| SC-SAMG | Sensors 2026 | yes | – | 25.35 ± 1.23 | 25.11 ± 1.26 | 24.97 ± 1.28 | 24.80 ± 1.45 |
| **NRSI (ours)** |  | no | **26.91** ± 1.23 | **25.27** ± 1.15 | 24.98 ± 1.12 | 24.75 ± 1.12 | 24.64 ± 1.27 |

## Full MAGE backbone — MAPE

**PEMS03**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | 21.65 ± 7.94 | 21.65 ± 7.94 | 21.65 ± 7.94 | 21.65 ± 7.94 | 21.65 ± 7.94 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 67.82 ± 9.82 | 67.82 ± 9.82 | 67.82 ± 9.82 | 67.82 ± 9.82 | 67.82 ± 9.82 |
| PCA embedding | arXiv 2024 | no | 36.64 ± 3.72 | 21.13 ± 0.57 | 18.95 ± 0.38 | 16.87 ± 0.37 | 16.91 ± 0.42 |
| SCPT | DMKD 2024 | no | 50.94 ± 6.43 | 21.98 ± 1.39 | 21.27 ± 1.61 | 17.71 ± 0.98 | 17.18 ± 0.79 |
| Cini et al. | NeurIPS 2023 | yes | 58.12 ± 7.45 | 19.12 ± 1.79 | 17.60 ± 1.27 | 17.16 ± 1.16 | 17.21 ± 0.84 |
| EAC | ICLR 2025 | yes | 34.49 ± 6.40 | 19.82 ± 0.80 | 17.58 ± 0.87 | 17.20 ± 0.62 | 17.23 ± 0.57 |
| SC-SAMG | Sensors 2026 | yes | – | **16.57** ± 0.49 | **16.31** ± 0.49 | **16.14** ± 0.44 | **16.16** ± 0.42 |
| **NRSI (ours)** |  | no | **18.73** ± 0.91 | 17.01 ± 0.96 | 16.60 ± 1.00 | 16.42 ± 0.93 | 16.40 ± 0.80 |

**PEMS04**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **15.30** ± 1.37 | 15.30 ± 1.37 | 15.30 ± 1.37 | 15.30 ± 1.37 | 15.30 ± 1.37 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 39.88 ± 6.01 | 39.88 ± 6.01 | 39.88 ± 6.01 | 39.88 ± 6.01 | 39.88 ± 6.01 |
| PCA embedding | arXiv 2024 | no | 26.51 ± 3.31 | 18.19 ± 2.25 | 16.23 ± 2.05 | 14.74 ± 1.95 | 13.99 ± 1.61 |
| SCPT | DMKD 2024 | no | 30.48 ± 4.81 | 17.67 ± 2.42 | 17.40 ± 2.32 | 15.56 ± 2.03 | 15.10 ± 2.03 |
| Cini et al. | NeurIPS 2023 | yes | 35.72 ± 4.49 | 15.92 ± 1.97 | 14.12 ± 1.88 | 13.77 ± 1.86 | 13.76 ± 1.96 |
| EAC | ICLR 2025 | yes | 30.20 ± 5.56 | 15.79 ± 2.33 | 14.37 ± 1.89 | 14.11 ± 1.89 | 13.87 ± 1.83 |
| SC-SAMG | Sensors 2026 | yes | – | **14.00** ± 1.65 | 13.80 ± 1.63 | 13.69 ± 1.62 | 13.67 ± 1.57 |
| **NRSI (ours)** |  | no | 15.45 ± 1.51 | 14.34 ± 1.82 | **13.78** ± 1.77 | **13.50** ± 1.68 | **13.38** ± 1.57 |

**PEMS07**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **9.75** ± 0.67 | 9.75 ± 0.67 | 9.75 ± 0.67 | 9.75 ± 0.67 | 9.75 ± 0.67 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 27.38 ± 4.44 | 27.38 ± 4.44 | 27.38 ± 4.44 | 27.38 ± 4.44 | 27.38 ± 4.44 |
| PCA embedding | arXiv 2024 | no | 13.65 ± 1.83 | 11.40 ± 0.66 | 10.34 ± 0.66 | 9.01 ± 0.70 | 8.82 ± 0.69 |
| SCPT | DMKD 2024 | no | 15.65 ± 2.64 | 13.09 ± 1.56 | 11.28 ± 1.26 | 9.64 ± 0.87 | 9.20 ± 0.78 |
| Cini et al. | NeurIPS 2023 | yes | 24.01 ± 5.95 | 11.45 ± 1.18 | 9.53 ± 0.86 | 9.31 ± 0.88 | 9.04 ± 0.79 |
| EAC | ICLR 2025 | yes | 19.13 ± 5.52 | 11.23 ± 1.47 | 9.66 ± 0.79 | 9.54 ± 0.77 | 9.16 ± 0.47 |
| SC-SAMG | Sensors 2026 | yes | – | **9.03** ± 0.49 | **8.86** ± 0.51 | **8.79** ± 0.52 | **8.81** ± 0.52 |
| **NRSI (ours)** |  | no | 10.23 ± 0.71 | 9.18 ± 0.77 | 8.94 ± 0.77 | 8.81 ± 0.78 | **8.80** ± 0.78 |

**PEMS08**

| Method | Venue | Fits per sensor | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|---|
| *No identity (reference)* | – | no | **11.92** ± 1.33 | 11.92 ± 1.33 | 11.92 ± 1.33 | 11.92 ± 1.33 | 11.92 ± 1.33 |
| Learned embedding (MAGE) | NeurIPS 2025 | no | 52.25 ± 17.26 | 52.25 ± 17.26 | 52.25 ± 17.26 | 52.25 ± 17.26 | 52.25 ± 17.26 |
| PCA embedding | arXiv 2024 | no | 39.37 ± 16.02 | 14.74 ± 2.04 | 13.28 ± 1.88 | 11.87 ± 1.65 | 11.57 ± 1.54 |
| SCPT | DMKD 2024 | no | 48.07 ± 16.94 | 14.63 ± 1.44 | 13.64 ± 1.76 | 12.62 ± 1.61 | 12.28 ± 1.50 |
| Cini et al. | NeurIPS 2023 | yes | 46.07 ± 16.01 | 15.02 ± 3.23 | 12.92 ± 2.34 | 12.58 ± 2.20 | 12.36 ± 1.86 |
| EAC | ICLR 2025 | yes | 42.00 ± 14.90 | 13.39 ± 2.17 | 11.93 ± 1.73 | 11.37 ± 1.44 | 11.23 ± 1.30 |
| SC-SAMG | Sensors 2026 | yes | – | **11.57** ± 1.39 | **11.16** ± 1.46 | **11.09** ± 1.45 | **11.09** ± 1.46 |
| **NRSI (ours)** |  | no | 12.70 ± 2.09 | 12.18 ± 2.05 | 11.77 ± 1.86 | 11.56 ± 1.73 | 11.45 ± 1.68 |

## Ablation (SlimMAGE) — MAE at 0 and 1 stored days

| Identity | Window training | 0-day windows | Shrinkage | PEMS03 0 d | PEMS03 1 d | PEMS04 0 d | PEMS04 1 d | PEMS07 0 d | PEMS07 1 d | PEMS08 0 d | PEMS08 1 d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| relative profile | no | no | no | 21.89 | 22.34 | 32.66 | 22.87 | 26.38 | 24.29 | 24.75 | 18.94 |
| relative profile | yes | no | no | 19.05 | 14.73 | 25.73 | 19.77 | 25.78 | 21.00 | 19.19 | 15.63 |
| relative profile | yes | yes | no | 16.19 | 14.70 | 21.19 | 19.63 | 23.59 | 20.93 | 16.56 | 15.65 |
| relative profile | yes | no | yes | 18.66 | 14.75 | 24.56 | 19.77 | 26.01 | 21.04 | 19.61 | 15.67 |
| relative profile (NRSI) | yes | yes | yes | 16.24 | 14.72 | 21.20 | 19.76 | 23.59 | 20.95 | 16.57 | 15.62 |
| NRSI, prior = average seen sensor | yes | yes | yes | 16.26 | 14.76 | 21.31 | 19.85 | 23.58 | 20.93 | 16.54 | 15.59 |
| NRSI, backbone without network mean | yes | yes | yes | 16.49 | 15.12 | 21.45 | 19.97 | 23.99 | 21.35 | 16.89 | 15.91 |
| PCA embedding | no | no | no | 20.89 | 18.79 | 34.27 | 24.42 | 26.56 | 26.10 | 21.91 | 20.80 |
| PCA embedding | yes | no | no | 19.48 | 14.88 | 26.94 | 19.96 | 25.73 | 21.25 | 19.17 | 15.79 |
| PCA embedding | yes | yes | yes | 16.12 | 14.87 | 21.10 | 19.85 | 23.44 | 21.38 | 16.53 | 15.72 |
| none | – | – | – | 15.99 | 15.99 | 21.19 | 21.19 | 22.88 | 22.88 | 16.54 | 16.54 |

## Ablation (MAGE) — MAE at 0 and 1 stored days

| Identity | Window training | 0-day windows | Shrinkage | PEMS03 0 d | PEMS03 1 d | PEMS04 0 d | PEMS04 1 d | PEMS07 0 d | PEMS07 1 d | PEMS08 0 d | PEMS08 1 d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| relative profile | no | no | no | 21.56 | 16.65 | 34.83 | 22.94 | 26.48 | 25.58 | 23.49 | 18.29 |
| relative profile | yes | no | no | 19.06 | 14.80 | 25.78 | 19.75 | 25.76 | 21.04 | 19.33 | 15.84 |
| relative profile | yes | yes | no | 16.22 | 14.72 | 21.29 | 19.63 | 23.55 | 20.86 | 16.70 | 15.77 |
| relative profile | yes | no | yes | 18.95 | 14.72 | 24.60 | 19.82 | 25.59 | 21.03 | 19.45 | 15.80 |
| relative profile (NRSI) | yes | yes | yes | 16.23 | 14.69 | 21.26 | 19.83 | 23.59 | 20.96 | 16.68 | 15.73 |
| NRSI, prior = average seen sensor | yes | yes | yes | 16.23 | 14.69 | 21.27 | 19.84 | 23.66 | 20.96 | 16.65 | 15.72 |
| PCA embedding | no | no | no | 21.10 | 18.56 | 33.63 | 24.80 | 26.66 | 26.11 | 22.65 | 20.24 |
| PCA embedding | yes | no | no | 18.93 | 14.97 | 26.60 | 20.08 | 25.90 | 21.22 | 19.27 | 15.85 |
| PCA embedding | yes | yes | yes | 16.10 | 14.88 | 21.15 | 19.99 | 23.37 | 21.39 | 16.61 | 15.83 |
| none | – | – | – | 17.15 | 17.15 | 21.36 | 21.36 | 22.95 | 22.95 | 16.70 | 16.70 |


## NRSI in both backbones — MAE

| Dataset | Backbone | 0 d | 1 d | 3 d | 7 d | Full |
|---|---|---|---|---|---|---|
| PEMS03 | MAGE | 16.23 ± 0.59 | 14.69 ± 0.51 | 14.39 ± 0.52 | 14.24 ± 0.52 | 14.27 ± 0.51 |
| PEMS03 | SlimMAGE | 16.24 ± 0.45 | 14.72 ± 0.49 | 14.43 ± 0.50 | 14.28 ± 0.51 | 14.32 ± 0.52 |
| PEMS04 | MAGE | 21.26 ± 1.49 | 19.83 ± 1.48 | 19.27 ± 1.43 | 18.99 ± 1.43 | 18.92 ± 1.39 |
| PEMS04 | SlimMAGE | 21.20 ± 1.52 | 19.76 ± 1.58 | 19.19 ± 1.50 | 18.89 ± 1.44 | 18.87 ± 1.42 |
| PEMS07 | MAGE | 23.59 ± 1.14 | 20.96 ± 0.96 | 20.38 ± 0.95 | 20.06 ± 0.93 | 20.06 ± 0.90 |
| PEMS07 | SlimMAGE | 23.59 ± 1.20 | 20.95 ± 1.03 | 20.38 ± 1.03 | 20.05 ± 1.01 | 20.05 ± 0.98 |
| PEMS08 | MAGE | 16.68 ± 0.65 | 15.73 ± 0.55 | 15.51 ± 0.53 | 15.36 ± 0.52 | 15.31 ± 0.58 |
| PEMS08 | SlimMAGE | 16.57 ± 0.68 | 15.62 ± 0.54 | 15.39 ± 0.55 | 15.23 ± 0.54 | 15.20 ± 0.61 |

## NRSI against the best published method per setting (SlimMAGE, MAE, mean over draws)

| Dataset | vs best of PCA / SCPT (0 d … Full) | vs best of Cini / EAC / SC-SAMG (1 d … Full) |
|---|---|---|
| PEMS03 | 0 d: +22.2 % vs pca; 1 d: +21.7 % vs pca; 3 d: +13.9 % vs pca; 7 d: +3.4 % vs pca; Full: +2.6 % vs pca | 1 d: +3.1 % vs scsamg; 3 d: +3.5 % vs eac; 7 d: +3.4 % vs eac; Full: +3.4 % vs cini |
| PEMS04 | 0 d: +38.1 % vs pca; 1 d: +19.1 % vs pca; 3 d: +11.9 % vs pca; 7 d: +4.8 % vs pca; Full: +2.1 % vs pca | 1 d: -1.3 % vs scsamg; 3 d: -0.3 % vs cini; 7 d: -2.7 % vs cini; Full: -2.0 % vs cini |
| PEMS07 | 0 d: +11.2 % vs pca; 1 d: +19.7 % vs pca; 3 d: +14.6 % vs pca; 7 d: +3.9 % vs pca; Full: +1.8 % vs pca | 1 d: -1.4 % vs scsamg; 3 d: -0.6 % vs scsamg; 7 d: +0.2 % vs scsamg; Full: +0.6 % vs scsamg |
| PEMS08 | 0 d: +24.4 % vs pca; 1 d: +24.0 % vs scpt; 3 d: +16.9 % vs pca; 7 d: +5.8 % vs pca; Full: +4.4 % vs pca | 1 d: +1.0 % vs scsamg; 3 d: +1.4 % vs scsamg; 7 d: +1.0 % vs cini; Full: -0.1 % vs cini |

Positive = NRSI has lower MAE. NRSI is lower in 20 of 20 settings against PCA / SCPT and in 9 of 16 against the fitting methods.

## Consistency checks

- slim PEMS03 draw 123: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS03 draw 124: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS03 draw 125: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS04 draw 123: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS04 draw 124: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS04 draw 125: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS07 draw 123: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS07 draw 124: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS07 draw 125: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS08 draw 123: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS08 draw 124: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- slim PEMS08 draw 125: PASS (16 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS03 draw 123: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS03 draw 124: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS03 draw 125: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS04 draw 123: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS04 draw 124: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS04 draw 125: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS07 draw 123: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS07 draw 124: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS07 draw 125: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS08 draw 123: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS08 draw 124: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
- full PEMS08 draw 125: PASS (15 methods, split hashes 1, normalisation variants 1, window mismatches 0)
