# Step 3: STAEformer v2 (main: mean mixing; none / enc (history encoder + cold-start episodes) / enc_full (encoder, full histories only); protocol v2, draws 123/124/125, seed 0)

unseen-sensor MAE, average over history ends 0..6 (unseen_all_avg); mean ± std (ddof 1) over 3 draws. 80 epochs, patience 30.
PEMS07: evaluation batch reduced from 64 on CUDA OOM (eval mode, predictions unchanged); recorded as eval_batch in each JSON.

| dataset | config | 0 d | 1 d | 3 d | 7 d | full | epochs run |
|---|---|---|---|---|---|---|---|
| PEMS03 | none | 16.37 ± 0.60 | 16.37 ± 0.60 | 16.37 ± 0.60 | 16.37 ± 0.60 | 16.37 ± 0.60 | 76/80/80 |
| PEMS03 | enc | 16.79 ± 0.48 | 14.99 ± 0.50 | 14.78 ± 0.49 | 14.71 ± 0.47 | 14.77 ± 0.46 | 80/80/80 |
| PEMS03 | enc_full | 23.02 ± 1.24 | 18.37 ± 0.80 | 16.93 ± 0.68 | 15.74 ± 0.62 | 15.29 ± 0.52 | 72/72/72 |
| PEMS04 | none | 21.28 ± 1.46 | 21.28 ± 1.46 | 21.28 ± 1.46 | 21.28 ± 1.46 | 21.28 ± 1.46 | 80/80/80 |
| PEMS04 | enc | 21.83 ± 1.36 | 20.14 ± 1.46 | 19.65 ± 1.42 | 19.44 ± 1.38 | 19.36 ± 1.42 | 80/80/80 |
| PEMS04 | enc_full | 35.10 ± 5.31 | 25.19 ± 1.80 | 22.68 ± 1.72 | 20.95 ± 1.54 | 20.00 ± 1.44 | 80/80/80 |
| PEMS07 | none | 22.82 ± 1.18 | 22.82 ± 1.18 | 22.82 ± 1.18 | 22.82 ± 1.18 | 22.82 ± 1.18 | 80/80/80 |
| PEMS07 | enc | 23.58 ± 1.17 | 20.37 ± 0.94 | 19.82 ± 0.95 | 19.64 ± 0.96 | 19.71 ± 0.94 | 80/80/80 |
| PEMS07 | enc_full | 26.91 ± 1.38 | 26.03 ± 0.91 | 23.33 ± 0.81 | 21.33 ± 0.92 | 20.22 ± 0.89 | 80/80/80 |
| PEMS08 | none | 16.35 ± 0.60 | 16.35 ± 0.60 | 16.35 ± 0.60 | 16.35 ± 0.60 | 16.35 ± 0.60 | 80/80/80 |
| PEMS08 | enc | 17.34 ± 0.60 | 15.77 ± 0.55 | 15.53 ± 0.51 | 15.40 ± 0.48 | 15.37 ± 0.58 | 80/80/80 |
| PEMS08 | enc_full | 27.41 ± 1.86 | 23.89 ± 1.72 | 21.37 ± 1.64 | 19.20 ± 1.33 | 16.28 ± 0.85 | 59/59/58 |
