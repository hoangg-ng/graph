# Step 2: Full MAGE v2 Ours (protocol v2, draws 123/124/125, seed 0)

unseen-sensor MAE, average over history ends 0..6 (unseen_all_avg); mean ± std (ddof 1) over 3 draws.
Slim MAGE v2 Ours (graph-leakfix results/v2, commit da15bde) for reference: same protocol, only the backbone differs.

| dataset | model | 0 d | 1 d | 3 d | 7 d | full |
|---|---|---|---|---|---|---|
| PEMS03 | Full MAGE v2 | 16.23 ± 0.59 | 14.69 ± 0.51 | 14.39 ± 0.52 | 14.24 ± 0.52 | 14.27 ± 0.51 |
| PEMS03 | Slim MAGE v2 | 16.24 ± 0.45 | 14.72 ± 0.49 | 14.43 ± 0.50 | 14.28 ± 0.51 | 14.32 ± 0.52 |
| PEMS04 | Full MAGE v2 | 21.26 ± 1.49 | 19.83 ± 1.48 | 19.27 ± 1.43 | 18.99 ± 1.43 | 18.92 ± 1.39 |
| PEMS04 | Slim MAGE v2 | 21.20 ± 1.52 | 19.76 ± 1.58 | 19.19 ± 1.50 | 18.89 ± 1.44 | 18.87 ± 1.42 |
| PEMS07 | Full MAGE v2 | 23.59 ± 1.14 | 20.96 ± 0.96 | 20.38 ± 0.95 | 20.06 ± 0.93 | 20.06 ± 0.90 |
| PEMS07 | Slim MAGE v2 | 23.59 ± 1.20 | 20.95 ± 1.03 | 20.38 ± 1.03 | 20.05 ± 1.01 | 20.05 ± 0.98 |
| PEMS08 | Full MAGE v2 | 16.68 ± 0.65 | 15.73 ± 0.55 | 15.51 ± 0.53 | 15.36 ± 0.52 | 15.31 ± 0.58 |
| PEMS08 | Slim MAGE v2 | 16.57 ± 0.68 | 15.62 ± 0.54 | 15.39 ± 0.55 | 15.23 ± 0.54 | 15.20 ± 0.61 |
