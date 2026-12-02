# Main comparison: forecasting unseen sensors (12 → 12 steps, seed 0)

Unseen = 20 % of sensors (rng 123), never seen in training. Each column gives the new sensor k days of its own data before the test period (0 = none). "gradient" = the new sensor's embedding row is fitted on those k days with the trained model frozen (Adam, lr 1e-2, early stopping on the last 20 %). Bold = best in column. Known MAE = test MAE on the 80 % training sensors.

## MAE

| Method | Test-time fit | PEMS04 0 d | PEMS04 1 d | PEMS04 3 d | PEMS04 7 d | PEMS04 full | PEMS08 0 d | PEMS08 1 d | PEMS08 3 d | PEMS08 7 d | PEMS08 full | PEMS04 known | PEMS08 known |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Persistence (last value)* | none | 31.34 | 31.34 | 31.34 | 31.34 | 31.34 | 27.35 | 27.35 | 27.35 | 27.35 | 27.35 | – | – |
| *Historical average of own k days* | none | – | 77.26 | 47.22 | 39.90 | 39.45 | – | 48.20 | 38.12 | 36.60 | 36.06 | – | – |
| **No identity** | | | | | | | | | | | | | |
| Slim MAGE, no identity | none | 22.29 | **22.29** | 22.29 | 22.29 | 22.29 | 17.33 | 17.33 | 17.33 | 17.33 | 17.33 | 20.40 | 14.13 |
| Graph WaveNet, road graph only | none | 28.65 | 28.65 | 28.65 | 28.65 | 28.65 | 23.06 | 23.06 | 23.06 | 23.06 | 23.06 | 23.40 | 18.96 |
| IGNNK-style kriging (road graph) | none | 32.24 | 32.24 | 32.24 | 32.24 | 32.24 | 33.06 | 33.06 | 33.06 | 33.06 | 33.06 | 20.11 | 15.50 |
| **Learned identity, fitted on own k days** | | | | | | | | | | | | | |
| STID | gradient | 35.99 | 23.37 | 23.39 | 20.16 | 20.03 | 29.33 | 18.41 | 16.11 | 15.77 | 15.55 | 18.31 | 13.80 |
| Graph WaveNet (adaptive graph) | gradient | 32.45 | 25.91 | 24.76 | 22.98 | 23.20 | 22.70 | 22.70 | 21.58 | 21.32 | 21.00 | 27.20 | 20.81 |
| AGCRN | gradient | 100.06 | 29.70 | 28.27 | 24.03 | 24.24 | 57.91 | 26.74 | 27.25 | 26.60 | 26.45 | 23.25 | 22.91 |
| Slim MAGE, learned | gradient | 43.04 | 25.00 | 22.09 | **20.13** | **19.76** | 26.80 | 22.17 | 16.42 | **15.49** | **15.19** | 18.19 | 13.72 |
| **Computed identity** | | | | | | | | | | | | | |
| SCPT encoder (trained per k) | none | – | 29.28 | 27.53 | 25.10 | – | – | 29.28 | 22.62 | 21.12 | – | 18.40 | 13.81 |
| PCA embedding (as published) | none | 37.73 | 35.71 | 24.33 | 21.39 | 20.85 | 22.26 | 22.22 | 17.29 | 16.91 | 16.91 | 18.07 | 13.48 |
| **Ours** | | | | | | | | | | | | | |
| Relative profile + window training | none | 26.16 | 22.56 | **20.85** | 20.16 | 20.00 | 19.58 | **16.48** | **15.65** | 15.59 | 15.56 | 18.23 | 13.34 |
| + network-mean prior (0-day windows, shrinkage) | none | **22.20** | 22.55 | 20.86 | 20.21 | 20.01 | **17.20** | 16.66 | 15.79 | 15.71 | 15.71 | 18.19 | 13.41 |

## RMSE

| Method | Test-time fit | PEMS04 0 d | PEMS04 1 d | PEMS04 3 d | PEMS04 7 d | PEMS04 full | PEMS08 0 d | PEMS08 1 d | PEMS08 3 d | PEMS08 7 d | PEMS08 full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **No identity** | | | | | | | | | | | |
| Slim MAGE, no identity | none | 35.59 | **35.59** | 35.59 | 35.59 | 35.59 | 27.32 | 27.32 | 27.32 | 27.32 | 27.32 |
| Graph WaveNet, road graph only | none | 44.54 | 44.54 | 44.54 | 44.54 | 44.54 | 33.72 | 33.72 | 33.72 | 33.72 | 33.72 |
| IGNNK-style kriging (road graph) | none | 49.37 | 49.37 | 49.37 | 49.37 | 49.37 | 50.98 | 50.98 | 50.98 | 50.98 | 50.98 |
| **Learned identity, fitted on own k days** | | | | | | | | | | | |
| STID | gradient | 56.49 | 37.24 | 38.03 | 32.75 | 32.64 | 43.10 | 28.45 | 24.79 | 24.13 | 23.86 |
| Graph WaveNet (adaptive graph) | gradient | 50.68 | 41.11 | 39.24 | 35.84 | 36.60 | 33.54 | 33.54 | 32.27 | 31.78 | 31.37 |
| AGCRN | gradient | 119.13 | 45.82 | 45.15 | 37.33 | 38.92 | 70.31 | 37.06 | 36.96 | 36.13 | 36.01 |
| Slim MAGE, learned | gradient | 65.45 | 40.69 | 36.20 | 33.44 | 32.91 | 38.30 | 35.36 | 25.44 | **23.96** | **23.49** |
| **Computed identity** | | | | | | | | | | | |
| SCPT encoder (trained per k) | none | – | – | – | – | – | – | – | – | – | – |
| PCA embedding (as published) | none | 58.30 | 56.28 | 38.37 | 34.02 | 33.50 | 33.82 | 32.77 | 26.16 | 25.91 | 26.16 |
| **Ours** | | | | | | | | | | | |
| Relative profile + window training | none | 40.79 | 35.64 | **33.22** | **32.22** | **32.21** | 30.44 | **25.58** | **24.38** | 24.26 | 24.24 |
| + network-mean prior (0-day windows, shrinkage) | none | **35.38** | 35.83 | 33.29 | 32.31 | 32.23 | **26.88** | 25.93 | 24.62 | 24.49 | 24.49 |

## MAPE (%)

| Method | Test-time fit | PEMS04 0 d | PEMS04 1 d | PEMS04 3 d | PEMS04 7 d | PEMS04 full | PEMS08 0 d | PEMS08 1 d | PEMS08 3 d | PEMS08 7 d | PEMS08 full |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **No identity** | | | | | | | | | | | |
| Slim MAGE, no identity | none | 16.35 | **16.35** | 16.35 | 16.35 | 16.35 | **10.54** | 10.54 | 10.54 | 10.54 | 10.54 |
| Graph WaveNet, road graph only | none | 21.98 | 21.98 | 21.98 | 21.98 | 21.98 | 17.06 | 17.06 | 17.06 | 17.06 | 17.06 |
| IGNNK-style kriging (road graph) | none | 44.27 | 44.27 | 44.27 | 44.27 | 44.27 | 94.91 | 94.91 | 94.91 | 94.91 | 94.91 |
| **Learned identity, fitted on own k days** | | | | | | | | | | | |
| STID | gradient | 30.24 | 17.12 | 17.35 | 15.33 | 15.05 | 29.38 | 12.08 | 10.22 | 10.44 | 10.10 |
| Graph WaveNet (adaptive graph) | gradient | 19.52 | 18.53 | 18.68 | 18.20 | 17.70 | 15.92 | 15.92 | 13.00 | 12.94 | 12.57 |
| AGCRN | gradient | 201.67 | 20.38 | 21.73 | 19.05 | 19.07 | 98.96 | 26.70 | 28.75 | 28.42 | 28.13 |
| Slim MAGE, learned | gradient | 37.13 | 18.67 | 16.97 | 15.96 | 15.38 | 36.04 | 14.04 | 10.51 | 10.03 | 9.86 |
| **Computed identity** | | | | | | | | | | | |
| SCPT encoder (trained per k) | none | – | – | – | – | – | – | – | – | – | – |
| PCA embedding (as published) | none | 31.88 | 22.22 | 16.72 | 16.32 | 15.68 | 25.78 | 14.62 | 10.46 | 10.28 | 10.13 |
| **Ours** | | | | | | | | | | | |
| Relative profile + window training | none | 21.04 | 16.80 | 15.63 | 15.30 | 15.02 | 19.65 | **10.20** | **9.64** | **9.64** | **9.60** |
| + network-mean prior (0-day windows, shrinkage) | none | **16.34** | 16.63 | **15.55** | **15.30** | **14.89** | 10.68 | 10.31 | 9.75 | 9.72 | 9.70 |

