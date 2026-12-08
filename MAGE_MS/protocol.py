"""Evaluation protocol v2 (2026-12-03): one place for every rule that decides which observations a run may touch.

Why this file exists (review of f6056e3, see PROTOCOL_V2.md):
  * temporal split by TARGET timestamp, so train / val / test never share a forecast target (v1 split by forecast
    origin: 11 shared targets at each boundary for 12 -> 12);
  * normalisation statistics from the training period AND the seen (non-held-out) nodes only (v1: all nodes);
  * one stored-history window [start, end) per (k days, end offset e) shared by every method (v1: day-aligned for
    PCA / Hrel, end of the training sequence for SCPT / Cini / EAC / SC-SAMG);
  * held-out node draw, its hash, seeds, atomic JSON writes and run metadata.

Index conventions. Time index t = 0 .. T-1. A sample with forecast origin t uses inputs [t-L+1, t] and targets
[t+1, t+H]. Windows are half-open [start, end). The temporal boundaries b1 < b2 split the TARGET axis:
    train targets in [0, b1), validation targets in [b1, b2), test targets in [b2, T).
Inputs may reach back into an earlier split (already observed data); targets never cross a boundary.
"""
import hashlib
import json
import os
import random
import subprocess
import tempfile

import numpy as np

PROTOCOL_VERSION = 'v2'
ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- temporal split
def split_indices(T, max_seq, horizon, train_ratio=0.6, val_ratio=0.2):
    """Forecast origins of the train / val / test samples, split by target timestamp.

    b1 = int(T * train_ratio), b2 = int(T * (train_ratio + val_ratio)) on the time axis (same definition as the
    Jiwon-work branch). Every sample needs a full `max_seq` input history (t >= max_seq - 1), so all input lengths
    <= max_seq are evaluated on exactly the same target timestamps."""
    b1, b2 = split_bounds(T, train_ratio, val_ratio)
    idx = np.arange(max_seq - 1, T - horizon)
    idx_tr = idx[idx + horizon < b1]
    idx_va = idx[(idx + 1 >= b1) & (idx + horizon < b2)]
    idx_te = idx[(idx + 1 >= b2) & (idx + horizon < T)]
    return idx_tr, idx_va, idx_te


def split_bounds(T, train_ratio=0.6, val_ratio=0.2):
    return int(T * train_ratio), int(T * (train_ratio + val_ratio))


def target_set(origins, horizon):
    """All target timestamps of a set of forecast origins (for the disjointness checks)."""
    o = np.asarray(origins, dtype=np.int64)
    if o.size == 0:
        return set()
    return set(np.unique((o[:, None] + np.arange(1, horizon + 1)[None]).ravel()).tolist())


def check_split(idx_tr, idx_va, idx_te, seq_len, horizon, T, b1=None, b2=None):
    """Raise AssertionError if targets are shared across splits, out of range, or inputs start before 0."""
    sets = [target_set(i, horizon) for i in (idx_tr, idx_va, idx_te)]
    assert sets[0].isdisjoint(sets[1]), 'train / val targets overlap'
    assert sets[0].isdisjoint(sets[2]), 'train / test targets overlap'
    assert sets[1].isdisjoint(sets[2]), 'val / test targets overlap'
    for i in (idx_tr, idx_va, idx_te):
        i = np.asarray(i)
        if i.size:
            assert (np.diff(i) > 0).all(), 'origins not increasing'
            assert i.min() - seq_len + 1 >= 0, 'input starts before t = 0'
            assert i.max() + horizon < T, 'target after the end of the series'
    if len(idx_tr) and len(idx_va):
        assert max(sets[0]) < min(sets[1]), 'validation targets do not follow training targets'
    if len(idx_va) and len(idx_te):
        assert max(sets[1]) < min(sets[2]), 'test targets do not follow validation targets'
    if b1 is not None and len(idx_tr):
        assert max(sets[0]) < b1 <= min(sets[1]) if len(idx_va) else max(sets[0]) < b1
    if b2 is not None and len(idx_te):
        assert (max(sets[1]) < b2 if len(idx_va) else True) and min(sets[2]) >= b2
    return True


def adapt_split(lo, hi, seq_len, horizon, frac=0.8, min_val=1):
    """Forecast origins for fitting a new node inside its stored history [lo, hi) (Cini et al., EAC):
    inputs and targets inside [lo, hi); fitting targets in [lo, c), held-out targets in [c, hi), c = lo + int(frac *
    (hi - lo)). Returns (fit_origins, val_origins, c) as numpy arrays; val_origins is empty if fewer than `min_val`
    origins fit (caller then falls back to 'no fitting', see train.py)."""
    c = lo + int(frac * (hi - lo))
    t = np.arange(lo + seq_len - 1, hi - horizon)
    fit = t[t + horizon < c]
    val = t[(t + 1 >= c) & (t + horizon < hi)]
    if len(val) < min_val:
        val = val[:0]
    return fit, val, c


# ---------------------------------------------------------------- stored history
def day_grid(tod, train_end, steps_per_day):
    """First midnight s0 (from the time-of-day channel, fraction of a day) and the number D of complete days in
    [s0, train_end). anchor = s0 + D * steps_per_day = end of the last complete day of the training period."""
    slot = np.rint(np.asarray(tod[:train_end]) * steps_per_day).astype(int) % steps_per_day
    s0 = int(np.argmax(slot == 0))
    D = (train_end - s0) // steps_per_day
    return s0, D, s0 + D * steps_per_day


def history_window(k, e, s0, D, steps_per_day):
    """Common stored-history window of a new node, half-open [start, end) in time steps.
    k: number of days (int), 0 (no stored history: empty window) or 'full' (all complete training days);
    e: end offset in days, the window ends e days before the anchor (ignored for 0 and 'full').
    Day-aligned for every method; inside the training period by construction."""
    anchor = s0 + D * steps_per_day
    if k == 'full' or k == -2:
        return s0, anchor
    k, e = int(k), int(e)
    end = anchor - e * steps_per_day
    if k == 0:
        return end, end
    start = end - k * steps_per_day
    if start < s0:
        raise ValueError(f'history window k={k} e={e} starts before the first complete day')
    return start, end


def history_days(k, e, D):
    """Same window in day indices [d0, d1) of the day grid (for per-day identity features)."""
    if k == 'full' or k == -2:
        return 0, D
    k, e = int(k), int(e)
    return D - e - k, D - e


# ---------------------------------------------------------------- held-out nodes
def holdout_mask(N, ratio, seed):
    """Boolean (N,) mask of held-out (unseen) nodes; same draw as train.py v1 (np.random.default_rng(seed))."""
    hold = np.zeros(N, bool)
    if ratio > 0:
        rng = np.random.default_rng(seed)
        hold[rng.choice(N, int(round(ratio * N)), replace=False)] = True
    return hold


def split_record(hold, ratio, seed):
    """Node split description written into every result / checkpoint (11.3)."""
    unseen = np.where(hold)[0].tolist()
    seen = np.where(~hold)[0].tolist()
    h = hashlib.sha256(json.dumps(dict(N=len(hold), unseen=unseen)).encode()).hexdigest()
    return dict(hold_seed=int(seed), holdout=float(ratio), n_nodes=int(len(hold)), n_unseen=len(unseen),
                n_seen=len(seen), unseen_ids=unseen, seen_ids=seen, split_sha256=h)


# ---------------------------------------------------------------- normalisation
def norm_stats(raw, train_end, seen=None, eps=1e-6):
    """Per-channel mean / std of the observed variables over the training period [0, train_end) and the seen nodes
    only. Zeros are kept (v1 policy: PEMS zeros are included in the statistics and masked in the metrics); NaN are
    skipped. Returns float64 arrays (F,), std floored: a channel with std < eps gets std = 1."""
    x = raw[:train_end] if seen is None else raw[:train_end][:, seen]
    x = x.reshape(-1, raw.shape[-1]).astype(np.float64)
    mean, std = np.nanmean(x, 0), np.nanstd(x, 0)
    std = np.where(std < eps, 1.0, std)
    return mean, std


def load_v2(data_dir, dataset, holdout=0.0, hold_seed=123):
    """Load a protocol-v2 dataset (prep.py --v2): raw observations + calendar + target-based split. Normalises with
    statistics of the seen nodes in the training period. Returns a dict with
      data   (T, N, F+2) float32: normalised observed channels, then time of day and day of week (not normalised)
      flow   (T, N) float32: raw target channel 0 (labels; zeros = missing, NaN kept as NaN)
      raw    (T, N, F) float32: raw observed channels (identity features that need physical units)
      mean, std (F,): normalisation statistics; idx_train / idx_val / idx_test; hold (N,) bool; meta."""
    d = os.path.join(data_dir if os.path.isabs(data_dir) else os.path.join(ROOT, data_dir), dataset)
    with open(os.path.join(d, 'meta.json')) as f:
        meta = json.load(f)
    if meta.get('protocol') != PROTOCOL_VERSION:
        raise ValueError(f'{d} is not a protocol-{PROTOCOL_VERSION} dataset')
    z = np.load(os.path.join(d, 'raw.npz'))
    raw, tod, dow = z['raw'].astype(np.float32), z['tod'].astype(np.float32), z['dow'].astype(np.float32)
    T, N, F = raw.shape
    hold = holdout_mask(N, holdout, hold_seed)
    b1 = int(meta['b1'])
    mean, std = norm_stats(raw, b1, None if holdout <= 0 else ~hold)
    vals = (raw - mean) / std
    vals = np.nan_to_num(vals, nan=0.0)                       # missing inputs -> the training mean
    data = np.concatenate([vals, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                           np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
    idx = {k: np.load(os.path.join(d, f'idx_{k}.npy')) for k in ('train', 'val', 'test')}
    return dict(data=data, flow=raw[..., 0].copy(), raw=raw, mean=mean, std=std, hold=hold, meta=meta,
                idx_train=idx['train'], idx_val=idx['val'], idx_test=idx['test'])


def is_v2(data_dir, dataset):
    d = data_dir if os.path.isabs(data_dir) else os.path.join(ROOT, data_dir)
    return os.path.exists(os.path.join(d, dataset, 'meta.json'))


# ---------------------------------------------------------------- reproducibility
def set_seed(seed, deterministic=False):
    """Seed Python, NumPy, torch CPU and CUDA. deterministic: cuDNN deterministic + torch deterministic algorithms
    (warn_only, some scatter / index kernels have no deterministic CUDA version); needs CUBLAS_WORKSPACE_CONFIG set
    before CUDA is initialised (train.py sets it)."""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_commit():
    try:
        h = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, capture_output=True,
                               text=True, timeout=10).stdout.strip()
        return h + ('-dirty' if dirty else '')
    except Exception:
        return None


def dump_json(obj, path, **kw):
    """Atomic JSON write: temp file in the same directory, then os.replace (no half-written result files)."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.' + os.path.basename(path) + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, **kw)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_torch(obj, path):
    """Atomic torch.save (same pattern as dump_json)."""
    import torch
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.' + os.path.basename(path) + '.', suffix='.tmp')
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# settings that must match between the training run stored in a checkpoint and an --eval_ckpt run (11.7)
CKPT_KEYS = ('dataset', 'seq_len', 'horizon', 'arm', 'identity', 'holdout', 'hold_seed', 'protocol', 'data_dir',
             'id_window', 'id_os', 'id_p0', 'id_shrink', 'id_tau', 'id_prior', 'id_kmax', 'id_pfull', 'no_mean',
             'lam', 'graph_fix', 'hier_rank', 'profile_days', 'seed', 'encoder')


def check_ckpt_args(ck_args, args, keys=CKPT_KEYS):
    """List of (key, checkpoint value, current value) that differ. Keys missing in an old checkpoint are skipped."""
    bad = []
    for k in keys:
        if k in ck_args and k in args and ck_args[k] != args[k]:
            bad.append((k, ck_args[k], args[k]))
    return bad
