"""2026-12-09 (Jiwon): KnowAir / CCAQ in the format of prep.py (v1, the format of Hoang's full-MAGE runs on PeMS).

Same rules as prep.py, only the sampling interval differs:
  * values: every raw channel z-scored with one scalar mean / std per channel over all sensors and the training span
    (as prep.py; the forecast target is channel 0 = PM2.5), then time of day (fraction of a day) and day of week (/7);
  * forecast origins idx = arange(MAX_SEQ - 1, T - HORIZON), chronological 6:2:2 split, MAX_SEQ = the fewest whole days that hold
    the 12-step input (PeMS data_w288: 288 = one day; CCAQ 24; KnowAir 16 = two days), statistics from raw[:idx_val[0] - MAX_SEQ + 1] as prep.py;
  * his.npz also stores spd (steps per day), read by train.py.
Time channels are copied from the earlier air-quality preparation (both_20261130_122834/<ds>/data_all, built from the
original timestamps; KnowAir 2015-01-01 00:00 every 3 h, CCAQ hourly). Raw arrays: <ds>/raw/ASTGNN/data/<ds>/<ds>.npz
(channel 0 = PM2.5, checked equal to the earlier target). Nothing is written outside --out.

usage: python prep_air.py --src <both_dir> [--out data_air] [--datasets KnowAir,CCAQ] [--horizon 12]
"""
import argparse
import json
import os

import numpy as np

SPD = {'KnowAir': 8, 'CCAQ': 24}
ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', default='data_air')
    ap.add_argument('--datasets', default='KnowAir,CCAQ')
    ap.add_argument('--horizon', type=int, default=12)
    a = ap.parse_args()
    for ds in a.datasets.split(','):
        spd = SPD[ds]
        raw = np.load(f'{a.src}/{ds}/raw/ASTGNN/data/{ds}/{ds}.npz')['data'].astype(np.float32)
        old = np.load(f'{a.src}/{ds}/data_all/{ds}/his.npz')
        assert np.allclose(raw[..., 0], old['target']), 'channel 0 is not the PM2.5 target'
        tod, dow = old['data'][:, 0, -2].astype(np.float32), old['data'][:, 0, -1].astype(np.float32)
        slot = np.rint(tod * spd).astype(int)
        assert np.all(np.diff(slot) % spd == 1), 'irregular time steps'
        T, N, F = raw.shape
        max_seq = -(-12 // spd) * spd            # whole days, >= the 12-step input (KnowAir 16, CCAQ 24)
        idx = np.arange(max_seq - 1, T - a.horizon)
        n_tr, n_va = round(len(idx) * 0.6), round(len(idx) * 0.2)
        idx_tr, idx_va, idx_te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
        train_span = raw[:idx_va[0] - max_seq + 1]
        mean, std = train_span.mean((0, 1)), train_span.std((0, 1))
        std = np.where(std < 1e-6, 1.0, std)
        vals = (raw - mean) / std
        data = np.concatenate([vals, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                               np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
        out = f'{ROOT}/{a.out}/{ds}'
        os.makedirs(out, exist_ok=True)
        np.savez(f'{out}/his.npz', data=data, mean=mean[0], std=std[0], spd=np.int64(spd))
        for name, ix in [('train', idx_tr), ('val', idx_va), ('test', idx_te)]:
            np.save(f'{out}/idx_{name}.npy', ix)
        info = dict(dataset=ds, T=T, N=N, channels=F, steps_per_day=spd, step_minutes=24 * 60 // spd, max_seq=max_seq,
                    horizon=a.horizon, horizon_hours=a.horizon * 24 / spd, input_hours=12 * 24 / spd,
                    n_train=len(idx_tr), n_val=len(idx_va), n_test=len(idx_te), target='PM2.5 (raw channel 0)',
                    target_zero_share=float((raw[..., 0] == 0).mean()), nan=int(np.isnan(raw).sum()),
                    mean=mean.tolist(), std=std.tolist(), norm='per channel, all sensors, training span (prep.py v1)')
        with open(f'{out}/meta_air.json', 'w') as f:
            json.dump(info, f, indent=1)
        print(json.dumps({k: v for k, v in info.items() if k not in ('mean', 'std')}))


if __name__ == '__main__':
    main()
