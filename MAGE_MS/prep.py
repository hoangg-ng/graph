"""Convert ASTGNN's PEMS0X.npz into MAGE/LargeST format.

Two formats (the legacy one is kept so results produced with it stay reproducible):

legacy (v1, `python prep.py [max_seq] [out_dir] [datasets e.g. 03,07] [horizon]`, e.g. 288 data_w288):
  Mirrors official/data/generate_data_for_training.py: values + time-of-day (fraction of day) + day-of-week (/7),
  chronological 6:2:2 split over forecast ORIGINS, z-score from the training span. Differences from LargeST: we
  z-score every value channel. Known problems (2026-12-03 review, PROTOCOL_V2.md): the statistics use every node,
  held-out (unseen) ones included, and the origin split lets train / val / test share up to horizon - 1 targets.

v2 (`python prep.py --v2 [--max_seq 288] [--horizon 12] [--out data_v2] [--datasets 04,08]`):
  Stores RAW observations + calendar features, the target-based split (protocol.split_indices) and meta.json. No
  normalisation here: the statistics depend on the held-out draw, so train.py computes them per run from the seen
  nodes' training period (protocol.load_v2). Other datasets: --raw_npz PATH --name NAME --start 2017-01-01
  --freq_min 60 (array key 'data', shape (T, N, F); channel 0 = forecast target).
Splits are built for the largest window we use (max_seq) so every input length is evaluated on exactly the same
target timestamps.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import protocol

START = {'03': '2018-09-01', '04': '2018-01-01', '07': '2017-05-01', '08': '2016-07-01'}
ROOT = os.path.dirname(os.path.abspath(__file__))
split_indices = protocol.split_indices          # target-based split (also the Jiwon-work prep.split_indices API)


def calendar(start, T, freq_min):
    ts = pd.date_range(start, periods=T, freq=f'{freq_min}min')
    tod = ((ts - ts.normalize()) / pd.Timedelta('1D')).values.astype(np.float32)
    dow = (ts.dayofweek.values / 7).astype(np.float32)
    return ts, tod, dow


def prepare_v2(name, raw, start, freq_min, out_root, max_seq=288, horizon=12, train_ratio=0.6, val_ratio=0.2,
               channels=None, source=None):
    raw = raw.astype(np.float32)
    T, N, F = raw.shape
    channels = list(channels)[:F] if channels else None
    spd = 24 * 60 // freq_min
    ts, tod, dow = calendar(start, T, freq_min)
    idx_tr, idx_va, idx_te = protocol.split_indices(T, max_seq, horizon, train_ratio, val_ratio)
    b1, b2 = protocol.split_bounds(T, train_ratio, val_ratio)
    protocol.check_split(idx_tr, idx_va, idx_te, max_seq, horizon, T, b1, b2)
    s0, D, anchor = protocol.day_grid(tod, b1, spd)
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'raw.npz'), raw=raw, tod=tod, dow=dow)
    for k, ix in [('train', idx_tr), ('val', idx_va), ('test', idx_te)]:
        np.save(os.path.join(out, f'idx_{k}.npy'), ix)
    ts_ = lambda i: str(ts[i]) if 0 <= i < T else None
    meta = dict(protocol=protocol.PROTOCOL_VERSION, dataset=name, T=T, N=N, F=F, start=start, freq_min=freq_min,
                steps_per_day=spd, max_seq=max_seq, horizon=horizon, train_ratio=train_ratio, val_ratio=val_ratio,
                b1=b1, b2=b2, b1_time=ts_(b1), b2_time=ts_(b2), s0=s0, n_train_days=D, history_anchor=anchor,
                history_anchor_time=ts_(anchor),
                n_train=len(idx_tr), n_val=len(idx_va), n_test=len(idx_te),
                channels=channels or [f'c{i}' for i in range(F)], target_channel=0,
                null_value=0.0, null_policy='targets equal to 0 or NaN are missing: masked in loss and metrics; '
                'normalisation statistics include zeros (v1 policy) and skip NaN; NaN inputs become 0 after '
                'normalisation (= training mean)',
                raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), source=source)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print(f'{name}: T={T} N={N} F={F} | b1={b1} ({meta["b1_time"]}) b2={b2} ({meta["b2_time"]}) | '
          f'train/val/test {len(idx_tr)}/{len(idx_va)}/{len(idx_te)} | {D} complete training days, '
          f'history anchor {anchor} ({meta["history_anchor_time"]})')
    return meta


def legacy(argv):
    start = START
    if len(argv) > 2:
        start = {k: START[k] for k in argv[2].split(',')}
    max_seq = int(argv[0]) if len(argv) > 0 else 48
    out_dir = argv[1] if len(argv) > 1 else 'data'
    horizon = int(argv[3]) if len(argv) > 3 else 12
    for k, st in start.items():
        raw = np.load(f'{ROOT}/raw/ASTGNN/data/PEMS{k}/PEMS{k}.npz')['data'].astype(np.float32)
        T, N, F = raw.shape
        _, tod, dow = calendar(st, T, 5)
        idx = np.arange(max_seq - 1, T - horizon)
        n_tr, n_va = round(len(idx) * 0.6), round(len(idx) * 0.2)
        idx_tr, idx_va, idx_te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
        train_span = raw[:idx_va[0] - max_seq + 1]  # no val/test timestep leaks into the stats (all nodes: see above)
        mean, std = train_span.mean((0, 1)), train_span.std((0, 1))
        vals = (raw - mean) / std
        data = np.concatenate([vals, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                               np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
        out = f'{ROOT}/{out_dir}/PEMS{k}'
        os.makedirs(out, exist_ok=True)
        np.savez(f'{out}/his.npz', data=data, mean=mean[0], std=std[0])
        for name, ix in [('train', idx_tr), ('val', idx_va), ('test', idx_te)]:
            np.save(f'{out}/idx_{name}.npy', ix)
        print(f'PEMS{k}: T={T} N={N} F={F}+2 | train/val/test {len(idx_tr)}/{len(idx_va)}/{len(idx_te)}'
              f' | flow mean {mean[0]:.1f} std {std[0]:.1f}')


def main_v2(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--v2', action='store_true')
    p.add_argument('--max_seq', type=int, default=288)
    p.add_argument('--horizon', type=int, default=12)
    p.add_argument('--out', default='data_v2')
    p.add_argument('--datasets', default='04,08', help='PEMS codes, e.g. 03,04,07,08')
    p.add_argument('--raw_npz', default='', help='other dataset: npz with key data (T, N, F)')
    p.add_argument('--name', default='')
    p.add_argument('--start', default='')
    p.add_argument('--freq_min', type=int, default=5)
    a = p.parse_args(argv)
    out_root = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if a.raw_npz:
        prepare_v2(a.name, np.load(a.raw_npz)['data'], a.start, a.freq_min, out_root, a.max_seq, a.horizon,
                   source=os.path.abspath(a.raw_npz))
        return
    for k in a.datasets.split(','):
        path = f'{ROOT}/raw/ASTGNN/data/PEMS{k}/PEMS{k}.npz'
        prepare_v2(f'PEMS{k}', np.load(path)['data'], START[k], 5, out_root, a.max_seq, a.horizon,
                   channels=['flow', 'occupancy', 'speed'], source=f'raw/ASTGNN/data/PEMS{k}/PEMS{k}.npz')


if __name__ == '__main__':
    if '--v2' in sys.argv:
        main_v2(sys.argv[1:])
    else:
        legacy(sys.argv[1:])
