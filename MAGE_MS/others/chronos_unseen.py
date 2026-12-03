"""Chronos-Bolt (Ansari et al., "Chronos: Learning the Language of Time Series", TMLR 2024; Bolt models
amazon/chronos-bolt-*) zero-shot on the unseen sensors. No training: each unseen sensor is forecast from its own
readings only (no graph, no other sensors).

Same split, unseen sensors (20 %, rng 123), test origins, 12-step horizon and masked metrics as bench_unseen.py.
Context per history length k (the information our method gets):
  0      : the last 12 live readings only.
  1/3/7  : the sensor's last k days of the training span (the same days our method reads), rotated by whole steps so
           the block ends at the time of day just before the 12 live readings, then the 12 live readings.
  full   : as k, with the longest block that fits the model context (2048 - 12 steps, about 7 days).
Variant --recent 1 (more information than our method gets): the k days right before each forecast origin instead,
i.e. the sensor has been recording continuously since k days before the forecast. Missing readings (0) -> NaN.
Results -> results/bench/chronos[_recent]_<model>_<ds>.json (same format as bench_unseen.py)."""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from train import masked_metrics  # noqa: E402
from chronos import BaseChronosPipeline  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--dataset', default='PEMS08')
p.add_argument('--model', default='amazon/chronos-bolt-base')
p.add_argument('--recent', type=int, default=0)
p.add_argument('--bs', type=int, default=1024)
a = p.parse_args()
dev = torch.device('cuda:0')
z = np.load(f'{ROOT}/data_w288/{a.dataset}/his.npz')
data = torch.from_numpy(z['data']); mean, std = float(z['mean']), float(z['std'])
flow = data[..., 0] * std + mean; flow = torch.where(flow.abs() < 1e-3, torch.zeros_like(flow), flow)   # (T, N)
idx = {k: torch.from_numpy(np.load(f'{ROOT}/data_w288/{a.dataset}/idx_{k}.npy')) for k in ('train', 'test')}
T, N = flow.shape
rng = np.random.default_rng(123); hold = np.zeros(N, bool); hold[rng.choice(N, int(round(0.2 * N)), replace=False)] = True
hc = np.where(hold)[0]; t_end = int(idx['train'][-1]) + 1
pipe = BaseChronosPipeline.from_pretrained(a.model, device_map='cuda', torch_dtype=torch.float32)
CTX = 2048
fl = flow.clone(); fl[fl == 0] = float('nan')                                     # missing -> NaN for Chronos
origins = idx['test']
Y = torch.stack([flow[o + 1:o + 13] for o in origins.tolist()])                    # (S, 12, N)


def contexts(k, o):
    """(len(hc), L) context of every unseen sensor for forecast origin o (last live reading at o)."""
    live = fl[o - 11:o + 1, hc].T                                                  # (H, 12)
    if k == '0':
        return live
    L = (CTX - 12) if k == 'full' else min(int(k) * 288, CTX - 12)
    if a.recent:
        blk = fl[o - 11 - L:o - 11, hc].T
    else:
        blk = fl[t_end - L:t_end, hc].T                                            # same days as our method reads
        shift = ((o - 11) - t_end) % 288                                          # align time of day with the live part
        blk = torch.roll(blk, shifts=-shift, dims=1) if shift else blk
    return torch.cat([blk, live], 1)


res, t0 = {}, time.time()
for k in ('0', '1', '3', '7', 'full'):
    P = torch.zeros(len(origins), 12, len(hc))
    jobs = [(i, o) for i, o in enumerate(origins.tolist())]
    per = max(1, a.bs // len(hc))
    for s in range(0, len(jobs), per):
        chunk = jobs[s:s + per]
        ctx = torch.cat([contexts(k, o) for _, o in chunk])                       # (len(chunk) * H, L)
        with torch.no_grad():
            q, m = pipe.predict_quantiles(ctx, prediction_length=12, quantile_levels=[0.5])
        m = m.reshape(len(chunk), len(hc), 12).permute(0, 2, 1)                   # median forecast
        for j, (i, _) in enumerate(chunk):
            P[i] = m[j]
    r = [v.item() for v in masked_metrics(P, Y[..., hc])]
    res[k] = r
    print(f'days {k}: unseen MAE {r[0]:.3f} RMSE {r[1]:.3f} MAPE {r[2]:.2f}  ({time.time() - t0:.0f}s)', flush=True)
name = f'chronos{"_recent" if a.recent else ""}_{a.model.split("/")[-1]}'
os.makedirs(f'{HERE}/results/bench', exist_ok=True)
json.dump(dict(model=name, dataset=a.dataset, unseen=res, metrics=['mae', 'rmse', 'mape'], recent=a.recent),
          open(f'{HERE}/results/bench/{name}_{a.dataset}.json', 'w'))
print('unseen', {d: round(v[0], 3) for d, v in res.items()}, flush=True)
