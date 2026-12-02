"""2026-12-01: non-learned references on the unseen sensors (20 %, rng 123), same test origins, 12-step horizon and
masked MAE as train.py. No training, no other sensors used.
  persistence     : last observed value of the 96-step input, repeated
  seasonal naive  : the value 24 h before each target time (live data; a deployed sensor keeps recording)
  HA k days       : mean of the sensor's flow at the same 5-min slot over its last k training days (k = 1, 3, 7, full)
Results -> results/history/simple_<ds>.json."""
import json
import os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
from train import masked_metrics

out_all = {}
for ds in ('PEMS04', 'PEMS08'):
    z = np.load(f'data_w288/{ds}/his.npz'); data = z['data']; mean, std = float(z['mean']), float(z['std'])
    flow = data[..., 0] * std + mean; flow[np.abs(flow) < 1e-3] = 0
    N = flow.shape[1]; rng = np.random.default_rng(123); hold = np.zeros(N, bool); hold[rng.choice(N, int(round(0.2 * N)), replace=False)] = True
    tr = np.load(f'data_w288/{ds}/idx_train.npy'); te = np.load(f'data_w288/{ds}/idx_test.npy'); t_end = int(tr[-1]) + 1
    slot = np.rint(data[:, 0, -2] * 288).astype(int) % 288
    yo = np.arange(1, 13); tgt = te[:, None] + yo                                  # (S, 12)
    Y = torch.tensor(flow[tgt][..., hold])                                         # (S, 12, n)
    res = {}
    res['persistence'] = masked_metrics(torch.tensor(np.repeat(flow[te][:, None, hold], 12, 1)), Y)[0].item()
    res['seasonal naive (24 h before)'] = masked_metrics(torch.tensor(flow[tgt - 288][..., hold]), Y)[0].item()
    s0 = int(np.argmax(slot[:t_end] == 0)); D = (t_end - s0) // 288
    days = flow[s0:s0 + D * 288].reshape(D, 288, N)
    for k in (1, 3, 7, 'full'):
        prof = days[-k:].mean(0) if k != 'full' else days.mean(0)                 # (288, N)
        res[f'HA {k} d'] = masked_metrics(torch.tensor(prof[slot[tgt]][..., hold]), Y)[0].item()
    out_all[ds] = res
    print(ds, {k: round(v, 2) for k, v in res.items()}, flush=True)
os.makedirs('results/history', exist_ok=True)
json.dump(out_all, open('results/history/simple.json', 'w'), indent=1)
