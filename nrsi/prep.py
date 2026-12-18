"""Prepare a dataset: raw observations + calendar features + the target-based split.

PeMS (ASTGNN release, raw/ASTGNN/data/PEMS0X/PEMS0X.npz):   python prep.py --datasets 03,04,07,08
Other data (npz with key 'data', shape (T, N, F), channel 0 = forecast target):
    python prep.py --raw_npz PATH --name NAME --start 2017-01-01 --freq_min 60

Writes data/<NAME>/{raw.npz, idx_train.npy, idx_val.npy, idx_test.npy, meta.json}. No normalisation here: the
statistics depend on the held-out draw, so train.py computes them per run from the seen sensors' training period
(protocol.load_dataset). Splits are built for the longest input (max_seq) so every input length <= max_seq is evaluated on
the same target timestamps.
"""
import argparse
import hashlib
import os

import numpy as np
import pandas as pd

import protocol

START = {'03': '2018-09-01', '04': '2018-01-01', '07': '2017-05-01', '08': '2016-07-01'}
ROOT = os.path.dirname(os.path.abspath(__file__))


def calendar(start, T, freq_min):
    ts = pd.date_range(start, periods=T, freq=f'{freq_min}min')
    tod = ((ts - ts.normalize()) / pd.Timedelta('1D')).values.astype(np.float32)
    dow = (ts.dayofweek.values / 7).astype(np.float32)
    return ts, tod, dow


def prepare(name, raw, start, freq_min, out_root, max_seq=288, horizon=12, train_ratio=0.6, val_ratio=0.2,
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
                'normalisation statistics include zeros (PEMS convention) and skip NaN; NaN inputs become 0 after '
                'normalisation (= training mean)',
                raw_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), source=source)
    protocol.dump_json(meta, os.path.join(out, 'meta.json'), indent=1)
    print(f'{name}: T={T} N={N} F={F} | b1={b1} ({meta["b1_time"]}) b2={b2} ({meta["b2_time"]}) | '
          f'train/val/test {len(idx_tr)}/{len(idx_va)}/{len(idx_te)} | {D} complete training days, '
          f'history anchor {anchor} ({meta["history_anchor_time"]})')
    return meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--max_seq', type=int, default=288)
    p.add_argument('--horizon', type=int, default=12)
    p.add_argument('--out', default='data')
    p.add_argument('--datasets', default='03,04,07,08', help='PeMS codes')
    p.add_argument('--raw_npz', default='', help='other dataset: npz with key data (T, N, F)')
    p.add_argument('--name', default='')
    p.add_argument('--start', default='')
    p.add_argument('--freq_min', type=int, default=5)
    a = p.parse_args(argv)
    out_root = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if a.raw_npz:
        prepare(a.name, np.load(a.raw_npz)['data'], a.start, a.freq_min, out_root, a.max_seq, a.horizon,
                   source=os.path.abspath(a.raw_npz))
        return
    for k in a.datasets.split(','):
        path = f'{ROOT}/raw/ASTGNN/data/PEMS{k}/PEMS{k}.npz'
        prepare(f'PEMS{k}', np.load(path)['data'], START[k], 5, out_root, a.max_seq, a.horizon,
                   channels=['flow', 'occupancy', 'speed'], source=f'raw/ASTGNN/data/PEMS{k}/PEMS{k}.npz')


if __name__ == '__main__':
    main()
