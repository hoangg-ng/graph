"""Train/evaluate MAGE with a chosen temporal encoder on PEMS0X; write one JSON per run.

Protocol follows the MAGE paper (Sec. 5 / LargeST platform) and official main.py:
Adam lr 0.02 wd 1e-4, MultiStepLR(0.5) at the official milestones, grad-clip 5, masked L1 on
raw flow, bs 64, <=300 epochs, patience 30 on val MAE, d=128, dG=32, 16 experts, top-4,
load-balancing bias updated by sign rule with lr 1e-3 (paper Eq. on beta_k; the line is
commented out in the release, we enable it as the paper describes).
The official engine is not usable as released (MAGE_enine.evaluate saves to /data/mjm1/... and
calls sys.exit(0)), so this is a re-implementation of the same loop with data kept on GPU.

Protocol v2 (2026-12-03, PROTOCOL_V2.md; selected automatically for a --data_dir written by `prep.py --v2`):
target-based temporal split, normalisation from the seen nodes' training period, network mean over the seen nodes
in training AND validation (all nodes at test), one stored-history window per (k, e) for every method, checkpoint /
evaluation consistency checks, atomic result files. --protocol v1 (data_w288 etc.) reproduces the earlier runs.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

import id_features
import models
import protocol
import streams

ROOT = os.path.dirname(os.path.abspath(__file__))


def masked_metrics(pred, y):
    m = (y != 0).float()
    if m.sum() == 0:                           # 2026-12-03: no valid target -> NaN (was 0 / 0 hidden in m / m.mean())
        nan = torch.tensor(float('nan'), device=pred.device)
        return nan, nan, nan
    m = m / m.mean()
    err = (pred - y).abs() * m
    mae = err.mean()
    rmse = (((pred - y) ** 2) * m).mean().sqrt()
    mape = torch.where(y != 0, err / y.abs().clamp_min(1e-6), torch.zeros_like(err)).mean() * 100
    return mae, rmse, mape


def _end_summary(ends, first, rest):
    """2026-12-02: per history-end results and their average (0 d / full do not depend on the end)."""
    if len(ends) == 1:
        return {}
    by = {str(ends[0]): first, **{str(e): v for e, v in rest.items()}}
    avg = {}
    for d, v in first.items():
        vs = [by[str(e)][d] for e in ends if d in by.get(str(e), {})]   # history-free identities: e-independent
        avg[d] = [float(np.mean([x[i] for x in vs])) for i in range(len(v))]
    return dict(unseen_all_ends=by, unseen_all_avg=avg)


def main(argv=None):   # argv: list of arguments (batch_run.py runs several jobs in one process)
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='PEMS08')
    p.add_argument('--encoder', default='linear')
    p.add_argument('--arm', default=None, help='step 8: build streams.MAGEStream with this arm')
    p.add_argument('--lam', default='mage', choices=['mage', 'sigmoid'],
                   help="step 8 only: MAGE's unconstrained lambda, or a sigmoid-bounded lambda per expert")
    p.add_argument('--seq_len', type=int, default=12)
    p.add_argument('--horizon', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lb', type=int, default=1)
    p.add_argument('--data_dir', default='data')
    p.add_argument('--out', required=True)
    p.add_argument('--graph_fix', type=int, default=0, help='step 8 only: spread-out E1/E2 init and no weight decay on them')
    p.add_argument('--hier_rank', type=int, default=0, help='step 8 only: rank of the time and sensor levels (0 = off)')
    p.add_argument('--switch_at', type=int, default=0,
                   help='method B (arm mage): after this epoch, if every block\'s graph entropy > 0.99, replace the '
                        'graph experts by the slim mean term (keep all other weights) and continue')
    p.add_argument('--identity', default='learned', choices=['learned', 'profile', 'none', 'pca', 'scpt', 'hraw', 'hrel', 'wpca', 'wpcarel', 'whraw', 'eac', 'cini', 'scsamg'],
                   help='step 8 only: sensor identity = learned embedding, computed profile, none, or the PCA / SCPT baselines (id_features.py); '
                        'cini = learned + Cini et al. clustering regulariser; scsamg = SC-SAMG support encoder + FO-MAML (samg_bb.py)')
    p.add_argument('--profile_days', type=int, default=0,
                   help='computed profile from only the last N days of the training span (0 = whole span)')
    p.add_argument('--unseen_days', type=int, default=0,
                   help='identity hraw / hrel: unseen sensors get identity from only their last N days (0 = whole span)')
    p.add_argument('--id_window', type=int, default=0,
                   help='identity hrel: 1 = resample each sensor\'s identity from a random 1-7 day window every batch (cold-start training)')
    p.add_argument('--id_os', type=int, default=0, help='identity hrel: 1 = add occupancy and speed (relative to the network mean)')
    p.add_argument('--id_p0', type=float, default=0.0, help='window training: share of 0-day windows (identity = network-mean prior)')
    p.add_argument('--id_shrink', type=int, default=0, help='window identities: 1 = shrink a k-day identity toward the prior, w = k / (k + tau)')
    p.add_argument('--id_tau', type=float, default=0.0, help='shrinkage: fixed tau in days (0 = estimated from the known sensors)')
    p.add_argument('--id_prior', default='net', choices=['net', 'known'],
                   help='prior / shrinkage target: net = behaves like the network mean; known = average known sensor')
    p.add_argument('--no_mean', type=int, default=0, help='ablation: switch off the network-mean term (c_b fixed at 0)')
    p.add_argument('--id_kmax', type=int, default=7, help='window training: longest short window (days)')
    p.add_argument('--id_pfull', type=float, default=0.3, help='window training: probability of the whole training span')
    p.add_argument('--eval_finetune', type=int, default=0,
                   help='--eval_ckpt with identity learned / eac: fit only the unseen sensors\' rows (learned: embedding; eac: '
                        'prompt factor U) on their last k days, rest frozen, at most this many steps; rows start from the known '
                        'sensors\' mean')
    p.add_argument('--ft_lrs', default='0.003,0.01,0.03',
                   help='2026-12-02 fine-tune: learning rates tried; each fit early-stops on the last 20 %% of the k-day windows '
                        '(checked every 25 steps, patience 4) and the lr with the lowest held-out MAE is kept')
    p.add_argument('--holdout', type=float, default=0.0,
                   help='unseen-sensor test: fraction of sensors excluded from training (loss and network average)')
    p.add_argument('--log_graph', type=int, default=0, help='step 8 only: print graph entropy after every epoch')
    p.add_argument('--tf32', type=int, default=0, help='1: TF32 matmuls (Ampere+; faster, ~1e-3 relative precision)')
    p.add_argument('--mask_unseen_all', type=int, default=0, help='2026-12-07 leak fix: unseen sensors excluded from the '
                   'network mean / expert hubs / routing counts in validation and test too (not only training); SCPT '
                   'standardised on known sensors; full MAGE: new sensors\' expert rows = mean of the known rows')
    p.add_argument('--leak_test', type=int, default=0, help='2026-12-07 check: replace the unseen sensors\' readings before '
                   'the test period by noise; a leak-free run gives the same known-sensor losses as without it')
    p.add_argument('--hold_seed', type=int, default=123, help='2026-12-02: random draw of the held-out (unseen) sensors')
    p.add_argument('--hist_ends', default='0', help='2026-12-02 eval: comma list e; the k-day history ends e days before the '
                   'end of training (each e evaluated; results per e and averaged)')
    p.add_argument('--eval_ckpt', default='', help='2026-11-18: skip training; load this checkpoint and test unseen sensors at each --eval_days')
    p.add_argument('--eval_days', default='0,1,3,7,full',
                   help='unseen-sensor history for --eval_ckpt: 0 = no data (identity = mean of known sensors), k days, full')
    # ---- 2026-12-03 protocol v2 (PROTOCOL_V2.md)
    p.add_argument('--protocol', default='auto', choices=['auto', 'v1', 'v2'],
                   help='auto: v2 if --data_dir holds a prep.py --v2 dataset (meta.json), else v1 (legacy, reproduces old runs)')
    p.add_argument('--val_mean', default='auto', choices=['auto', 'legacy', 'seen'],
                   help='network-mean nodes in VALIDATION: seen = seen nodes only (v2 default); legacy = all nodes in eval '
                        'mode (v1 default, leaks held-out nodes into model selection). Training: seen; test: all.')
    p.add_argument('--log_val_legacy', type=int, default=0,
                   help='diagnostic: also log the validation MAE with the legacy (all-node) mean every epoch')
    p.add_argument('--deterministic', type=int, default=0,
                   help='1: cuDNN deterministic + torch deterministic algorithms (warn_only); slower')
    p.add_argument('--sc_disjoint', type=int, default=0,
                   help='SC-SAMG: 1 = training support periods may not overlap the query windows (rejection sampling)')
    p.add_argument('--allow_ckpt_mismatch', type=int, default=0,
                   help='--eval_ckpt: 1 = only warn (default: error) when checkpoint and evaluation settings differ')
    p.add_argument('--max_batches', type=int, default=0, help='smoke tests: at most this many training batches per epoch')
    p.add_argument('--scpt_steps', type=int, default=2000, help='SCPT contrastive pre-training steps (2000 = all runs so far)')
    a = p.parse_args(argv)

    data_root = a.data_dir if os.path.isabs(a.data_dir) else f'{ROOT}/{a.data_dir}'
    if a.protocol == 'auto':
        a.protocol = 'v2' if protocol.is_v2(a.data_dir, a.dataset) else 'v1'
    v2 = a.protocol == 'v2'
    if a.val_mean == 'auto':
        a.val_mean = 'seen' if v2 else 'legacy'
    if a.deterministic:                         # must be set before cuBLAS is initialised
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    protocol.set_seed(a.seed, bool(a.deterministic))   # python, numpy, torch CPU + CUDA (v1: torch + numpy; same streams)
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32); torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    dev = torch.device(a.device)
    meta, raw_src, norm = None, f'{ROOT}/raw/ASTGNN/data/{a.dataset}/{a.dataset}.npz', None
    if v2:                                      # raw data, normalised here with the seen nodes' training statistics
        Lz = protocol.load_v2(a.data_dir, a.dataset, a.holdout, a.hold_seed)
        meta, zdata, raw_src = Lz['meta'], Lz['data'], Lz['raw']
        assert a.horizon == meta['horizon'] and a.seq_len <= meta['max_seq'], \
            f'{a.data_dir} was prepared for horizon {meta["horizon"]}, inputs <= {meta["max_seq"]}'
        data = torch.from_numpy(zdata).to(dev)
        mean, std = float(Lz['mean'][0]), float(Lz['std'][0])
        flow = torch.from_numpy(np.nan_to_num(Lz['flow'], nan=0.0)).to(dev)   # raw target channel; 0 / NaN = missing
        idx = {k: torch.from_numpy(Lz[f'idx_{k}']).to(dev) for k in ['train', 'val', 'test']}
        protocol.check_split(Lz['idx_train'], Lz['idx_val'], Lz['idx_test'], a.seq_len, a.horizon, len(zdata),
                             meta['b1'], meta['b2'])
        train_end, spd = int(meta['b1']), int(meta['steps_per_day'])       # training period = [0, b1)
        norm = dict(mean=Lz['mean'].tolist(), std=Lz['std'].tolist(), nodes='seen' if a.holdout > 0 else 'all',
                    period=[0, train_end], channels=meta['channels'])
    else:
        z = np.load(f'{data_root}/{a.dataset}/his.npz')
        zdata = z['data']
        data = torch.from_numpy(zdata).to(dev)              # (T, N, C) normalised values + tod + dow
        mean, std = float(z['mean']), float(z['std'])
        flow = data[..., 0] * std + mean                         # raw flow for labels
        flow = torch.where(flow.abs() < 1e-3, torch.zeros_like(flow), flow)
        idx = {k: torch.from_numpy(np.load(f'{data_root}/{a.dataset}/idx_{k}.npy')).to(dev) for k in ['train', 'val', 'test']}
        train_end, spd = int(idx['train'][-1]) + 1, 288
        norm = dict(mean=[mean], std=[std], nodes='all (v1)', period='v1 prep.py')
    N, C = data.shape[1], data.shape[2]
    s0, D_days, anchor = protocol.day_grid(zdata[:, 0, -2], train_end, spd)   # common stored-history grid
    if v2:
        assert (s0, D_days, anchor) == (meta['s0'], meta['n_train_days'], meta['history_anchor'])
    xo = torch.arange(-(a.seq_len - 1), 1, device=dev)
    yo = torch.arange(1, a.horizon + 1, device=dev)

    def batch(ix):
        return data[ix[:, None] + xo], flow[ix[:, None] + yo]  # (b,T,N,C), (b,H,N)

    margs = SimpleNamespace(model_dim=128, recur_num=16, topk=4, node_num=N, feature_dim=C - 2,
                            second=0, minute=288, hour=0, day=7, week=0, weekday=0, month=0,
                            quarter=0, year=0, bs=a.bs)
    models.use_linear_contraction(True)
    G = None
    if a.arm in ('lite_cof', 'lite_road'):
        import pandas as pd
        e = pd.read_csv(f'{ROOT}/raw/ASTGNN/data/{a.dataset}/{a.dataset}.csv')
        G = streams.fixed_graph('cof' if a.arm == 'lite_cof' else 'road', zdata, train_end,
                                (e.iloc[:, 0].values, e.iloc[:, 1].values))
        if a.holdout > 0:
            print('WARNING: fixed_graph uses every node (held-out ones included); not leakage-free', flush=True)
    hold = protocol.holdout_mask(N, a.holdout, a.hold_seed) if a.holdout > 0 else None   # same draw as v1
    if v2 and hold is not None:
        assert (hold == Lz['hold']).all()
    seen = np.ones(N, bool) if hold is None else ~hold
    if a.leak_test and hold is not None:     # 2026-12-07 (Hoang) check, merged 2026-12-09: unseen readings before the
        te0 = int(idx['test'][0]) - (a.seq_len - 1)            # test inputs are replaced by noise (test inputs untouched)
        hcn = np.where(hold)[0]; hc_ = torch.from_numpy(hcn).to(dev)
        nz = torch.randn(te0, len(hc_), generator=torch.Generator().manual_seed(999))
        zdata = zdata.copy(); zdata[:te0, hcn, 0] = nz.numpy()  # numpy copy used by the identity features as well
        if v2:
            raw_src = raw_src.copy(); raw_src[:te0, hcn, 0] = (nz.numpy() * std + mean)
        nz = nz.to(dev)
        data[:te0, hc_, 0] = nz; flow[:te0, hc_] = nz * std + mean
        print(f'leak_test: unseen readings before t={te0} replaced by noise', flush=True)
    split = protocol.split_record(np.zeros(N, bool) if hold is None else hold, a.holdout, a.hold_seed)
    ck = None
    if a.eval_ckpt:                            # loaded early: SCPT re-uses the saved encoder instead of pre-training again
        ck = torch.load(a.eval_ckpt, map_location=dev)
    std_ref = seen if v2 else None             # v2: identity columns standardised with the seen nodes only
    prof = streams.sensor_profile(zdata, train_end, None if hold is None else ~hold, days=a.profile_days,
                                  std_ref=std_ref) if a.identity == 'profile' else None
    scpt_state = None
    if a.identity == 'scpt':                   # 2026-12-02: keep the SCPT encoder so test histories can be re-embedded
        if ck is not None and ck.get('scpt'):  # evaluation: encoder + statistics from the checkpoint, no pre-training
            scpt_state = ck['scpt']
            prof = torch.zeros(N, 32)          # placeholder; the trained identity buffer comes with the state dict
        elif v2:
            if a.unseen_days:
                print('note: --unseen_days is ignored for SCPT in protocol v2 (held-out rows use the default embedding '
                      'until test)', flush=True)
            prof, scpt_state = id_features.scpt_embedding_v2(zdata, train_end, seen, (s0, anchor), dev=dev, spd=spd,
                                                             seed=a.seed, steps=a.scpt_steps)
        else:
            prof, scpt_state = id_features.scpt_embedding(zdata, train_end, None if hold is None else ~hold, dev=dev,
                                                          seed=a.seed, unseen_days=a.unseen_days, return_state=True,
                                                          std_known=bool(a.mask_unseen_all))
    win = None
    # v2: plain 'hrel' also goes through WindowIdentity (fixed full-history identity when --id_window 0), so Hrel,
    # Hrel + Window and Ours compute their features with exactly the same code
    use_win = (a.identity == 'hrel' and (a.id_window or a.id_os or v2)) or a.identity in ('wpca', 'wpcarel', 'whraw')
    if a.identity in ('pca', 'hraw', 'hrel') and not use_win:  # baselines / 2026-11-18 raw vs network-relative from published inductive methods, same slot as the profile
        prof = id_features.build(a.identity, zdata, train_end, None if hold is None else ~hold, dev=dev, seed=a.seed,
                                 unseen_days=a.unseen_days, scale=(mean, std), std_ref=std_ref)
    if use_win:                                # 2026-11-18 cold start (wpca*: PCA, short-window aware)
        win = id_features.WindowIdentity(raw_src, zdata, train_end, seen, use_os=bool(a.id_os), dev=dev, seed=a.seed,
                                         kind={'wpca': 'pca', 'wpcarel': 'pcarel', 'whraw': 'hraw'}.get(a.identity, 'hrel'),
                                         p0=a.id_p0, shrink=bool(a.id_shrink), kmax=a.id_kmax, p_full=a.id_pfull,
                                         tau=a.id_tau, prior=a.id_prior, spd=spd)
        assert (win.s0, win.D) == (s0, D_days)
        # v2: until test, held-out rows hold the prior (no stored history of a held-out node is read before testing;
        # with the seen-only network mean these rows cannot reach a seen node anyway)
        eval_prof = win.eval_identity(-1 if (v2 and hold is not None) else a.unseen_days)
        prof = eval_prof.clone()
    if a.arm:
        model = streams.MAGEStream(margs, arm=a.arm, lam=a.lam, graph_fix=a.graph_fix, hier_rank=a.hier_rank, fixed_graph=G,
                                   identity='profile' if a.identity in ('pca', 'scpt', 'hraw', 'hrel', 'wpca', 'wpcarel', 'whraw') else a.identity, profile=prof, node_num=N, input_dim=C, output_dim=1,
                                   seq_len=a.seq_len, horizon=a.horizon).to(dev)
        n_enc = model.encoder_params()
    else:
        model = models.MAGEX(margs, encoder=a.encoder, node_num=N, input_dim=C, output_dim=1,
                             seq_len=a.seq_len, horizon=a.horizon).to(dev)
        n_enc = models.n_params(model.encoder)
    if a.no_mean:                              # 2026-12-01 ablation: no network-mean term in any block
        with torch.no_grad():
            model.c_logit.zero_()
        model.c_logit.requires_grad_(False)
    train_cols = slice(None)
    explicit_scope = False                     # v2 / --val_mean seen: network-mean nodes set per phase (scope())
    if hold is not None:
        model.mean_mask = torch.from_numpy(~hold).to(dev)
        model.mask_all = bool(a.mask_unseen_all)
        train_cols = torch.from_numpy(np.where(~hold)[0]).to(dev)
        if hasattr(model, 'mean_scope') and a.val_mean == 'seen':
            explicit_scope = True
            model.mean_scope = 'seen'
        full_v2 = a.arm == 'mage' and explicit_scope   # 2026-12-10: graph-expert hubs follow the phase scope (streams.py)
        if not full_v2 and (not (a.arm and streams.ARMS[a.arm][1] == 'lite') or a.arm in ('lite_cof', 'lite_road') or a.arm.startswith('lite_r')):
            print('WARNING: this model mixes nodes outside the network-mean term (graph experts / structure); '
                  'held-out nodes are not isolated from the seen nodes', flush=True)

    def scope(phase):
        """Nodes in the network mean: training and validation -> seen nodes; test -> every node (explicit_scope only)."""
        if explicit_scope:
            model.mean_scope = 'all' if phase == 'test' else 'seen'
    n_total = models.n_params(model)
    print(f'{a.dataset} {a.arm or a.encoder} T={a.seq_len} seed={a.seed} params={n_total} enc={n_enc}', flush=True)

    if a.arm and a.graph_fix:
        graph = [p_ for n_, p_ in model.named_parameters() if n_.endswith('.E1') or n_.endswith('.E2')]
        ids = {id(p_) for p_ in graph}
        opt = torch.optim.Adam([{'params': [p_ for p_ in model.parameters() if id(p_) not in ids]},
                                {'params': graph, 'weight_decay': 0.0}], lr=a.lr, weight_decay=a.wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1, 30, 50, 70, 90, 130, 170, 210, 250, 290, 300], gamma=0.5)
    bias = torch.zeros(3, margs.recur_num, device=dev)

    sct = None
    if a.identity == 'scsamg':                 # 2026-12-02 SC-SAMG port: support-set tasks, FO-MAML (samg_bb.py)
        import samg_bb
        sct = samg_bb.SupportTasks(data, flow, train_end, hold, a.seq_len, a.horizon, mean, std, a.seed, dev,
                                   grid=(s0, D_days, spd) if v2 else None, disjoint=bool(a.sc_disjoint))
    cini_rows = None
    if a.identity == 'cini':                   # 2026-12-02 Cini et al. (NeurIPS 2023): regulariser on the known sensors' rows
        # Same as others/unseen/cini.py (K = 10, lambda 0.5 after 5 warm-up epochs, K-means centroids + S = cdist(V, C) at
        # epoch 5, Gumbel 'gt' estimator, tau x0.97 per epoch from 1, fit: centroids fixed, lambda 10 on the new rows,
        # new V and S rows fitted). Deviations: V = our 128-d learned prompt (paper 32-d); backbone optimiser for all
        # parameters (Adam 0.02, wd 1e-4 incl. C and S; official wd 0, lr 3e-3); fitting uses this file's fine-tune
        # protocol (lr grid, early stopping, rows start at the known mean) like every fitting row; uniform noise
        # clamped to [1e-10, 1 - 1e-7] before the double log.
        cini_rows = torch.arange(N, device=dev) if hold is None else torch.from_numpy(np.where(~hold)[0]).to(dev)
        CINI_WARM, CINI_LAM, CINI_LAM_FIT, CINI_DECAY = 5, 0.5, 10.0, 0.97   # official warm-up / lambda / fit lambda / tau decay

    def predict(split, sc_k='val', sc_end=0):
        if sct is not None:                    # SC-SAMG: adapt on the support (val: known sensors' last 7 days), forecast
            with sct.deployed(model, sc_k, bias, sc_end):
                return predict_(split)
        return predict_(split)

    def predict_(split, mean_override=None):
        if win is not None:
            model.profile.copy_(eval_prof)             # evaluation: fixed identities (unseen sensors: last k days only)
        prev = getattr(model, 'mean_scope', None)
        scope('val' if split == 'val' else 'test')    # v2: validation never averages the held-out nodes
        if mean_override is not None:
            model.mean_scope = mean_override
        model.eval(); P, Y = [], []
        try:
            with torch.no_grad():
                for ix in idx[split].split(a.bs):
                    x, y = batch(ix)
                    P.append(model(x, bias=bias)[..., 0] * std + mean); Y.append(y)
        finally:
            if prev is not None:
                model.mean_scope = prev
        return torch.cat(P), torch.cat(Y)

    def hist_window(d, e):
        """Common stored-history window [lo, hi) (protocol.history_window) of d in {'0', k, 'full'}, end offset e days."""
        return protocol.history_window('full' if d == 'full' else int(d), 0 if d in ('0', 'full') else int(e),
                                       s0, D_days, spd)

    def ts(i):                                 # timestamp of time index i (for the logged history windows)
        if not v2:
            return None
        import pandas as pd
        return str(pd.Timestamp(meta['start']) + pd.Timedelta(minutes=int(meta['freq_min']) * int(i)))

    def run_info():
        """Settings written into every result file and checkpoint (11.3, 11.7)."""
        info = dict(protocol=a.protocol, val_mean=a.val_mean, split=split, norm=norm, git=protocol.git_commit(),
                    history_grid=dict(s0=s0, n_train_days=D_days, anchor=anchor, steps_per_day=spd,
                                      anchor_time=ts(anchor), train_end=train_end),
                    data_meta=None if meta is None else {k: meta[k] for k in ('raw_sha256', 'b1', 'b2', 'T', 'N', 'max_seq', 'horizon')},
                    torch=torch.__version__, deterministic=a.deterministic, tf32=a.tf32)
        if win is not None:
            info['window_probs'] = win.sample_probs()
        return info

    if a.eval_ckpt:                            # 2026-11-18: same trained model, unseen sensors given 0 / k / all days
        if v2 or ck.get('protocol') == 'v2':   # 11.7: the checkpoint must match this evaluation
            if ck.get('protocol') != a.protocol:
                raise ValueError(f'checkpoint protocol {ck.get("protocol")} != {a.protocol}')
            bad = protocol.check_ckpt_args(ck.get('args', {}), vars(a))
            if (ck.get('split') or {}).get('split_sha256') != split['split_sha256']:
                bad.append(('split_sha256', (ck.get('split') or {}).get('split_sha256'), split['split_sha256']))
            cn = ck.get('norm')
            if cn is None or not (np.allclose(cn['mean'], norm['mean']) and np.allclose(cn['std'], norm['std'])):
                bad.append(('norm', cn, norm))
            if ck.get('data_meta') and meta and ck['data_meta'].get('raw_sha256') != meta['raw_sha256']:
                bad.append(('raw_sha256', ck['data_meta'].get('raw_sha256'), meta['raw_sha256']))
            if bad:
                msg = 'checkpoint / evaluation mismatch: ' + '; '.join(f'{k}: ckpt {u!r} vs now {v!r}' for k, u, v in bad)
                if not a.allow_ckpt_mismatch:
                    raise ValueError(msg)
                print('WARNING ' + msg, flush=True)
        else:                                  # v1 checkpoint: report differences, keep the old behaviour
            for k_, u_, v_ in protocol.check_ckpt_args(ck.get('args', {}), vars(a)):
                print(f'WARNING checkpoint {k_}={u_!r}, evaluation {k_}={v_!r}', flush=True)
        model.load_state_dict(ck['state']); bias = ck['bias']
        scope('test')                          # test: new sensors are live, the network mean covers every node
        hc = torch.from_numpy(np.where(hold)[0]).to(dev)
        if (a.mask_unseen_all or explicit_scope) and hasattr(model, 'fill_unseen_experts'):
            # full MAGE: untrained expert rows of new sensors -> mean of known rows; v2 (test scope 'all', no
            # mask_all): also their hub-read logits, so new sensors enter the hubs like an average known sensor
            model.fill_unseen_experts(hc, hub_read=explicit_scope and not a.mask_unseen_all)
        kmask = torch.from_numpy(~hold).to(dev)
        ends = [int(v) for v in a.hist_ends.split(',')]
        prof0 = model.profile.clone() if hasattr(model, 'profile') and model.profile is not None else None
        windows = {}                           # (d@e) -> [lo, hi, start time, end time] actually given to the method

        def log_window(d, e, lo, hi):
            windows[f'{d}@{e}'] = [int(lo), int(hi), ts(lo), ts(hi)]

        def ident(k, e=0):                     # identity with unseen sensors from their last k days (0 = all days)
            if v2:                             # common window; every branch below reads exactly [lo, hi)
                d_ = 'full' if k == 0 else str(k)
                lo, hi = hist_window(d_, e) if k >= 0 else hist_window('0', 0)
                if win is not None:
                    assert k < 0 or win.window_steps(k, e) == (lo, hi), (win.window_steps(k, e), lo, hi)
                    return win.eval_identity(k, e)
                if a.identity in ('hraw', 'hrel'):
                    return None if k < 0 else id_features.build(a.identity, zdata, train_end, ~hold, dev=dev, seed=a.seed,
                                                                unseen_days=k, scale=(mean, std), hist_end=e,
                                                                std_ref=std_ref).to(dev)
                if a.identity == 'scpt':
                    return id_features.scpt_identity_v2(scpt_state, zdata, ~hold, prof0, lo, hi, dev=dev, full=(k == 0))
                return None if k else prof0.clone()
            if win is not None:                # e: the k days end e days before the end of training
                return win.eval_identity(k, e)
            if a.identity in ('hraw', 'hrel') and k < 0:
                return None
            if a.identity in ('hraw', 'hrel'):
                return id_features.build(a.identity, zdata, train_end, ~hold, dev=dev, seed=a.seed,
                                         unseen_days=k, scale=(mean, std), hist_end=e).to(dev)
            if a.identity == 'scpt' and ck.get('scpt'):
                return id_features.scpt_identity(ck['scpt'], zdata, train_end, ~hold, prof0, k, e, dev=dev)
            return None if k else prof0.clone()   # pca / scpt (old checkpoints) / profile: whole span only

        def dump_eval(**kw):
            res_ = dict(ckpt=a.eval_ckpt, identity=a.identity, dataset=a.dataset, hold_seed=a.hold_seed,
                        eval_args=vars(a), train_args=ck.get('args'), history_windows=windows, **run_info(), **kw)
            protocol.dump_json(res_, a.out)

        out, out_all = {}, {}                  # unseen MAE; unseen [MAE, RMSE, MAPE]
        if a.identity == 'scsamg':             # adapt on each k-day support ending e days early (no 0-day case in SC-SAMG)
            ends_out = {}
            for e, d in [(e, d) for e in ends for d in a.eval_days.split(',') if d != '0' and not (e and d == 'full')]:
                P, Y = predict('test', sc_k=d, sc_end=e)
                lo, hi = sct.windows[(str(d), int(e))]
                if v2:
                    assert (lo, hi) == hist_window(d, e), ((lo, hi), hist_window(d, e))
                log_window(d, e, lo, hi)
                mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
                if e == ends[0]:
                    out[d] = mm[0]; out_all[d] = mm
                else:
                    ends_out.setdefault(e, {})[d] = mm
                print(f'scsamg days {d} end {e}: unseen MAE {mm[0]:.3f}', flush=True)
            dump_eval(unseen_mae=out, unseen_all=out_all, **_end_summary(ends, out_all, ends_out))
            return
        if a.identity in ('learned', 'eac', 'cini') and a.eval_finetune:   # baseline: fit the new sensors' rows on their k days
            rows_p = model.prompt.spatial_prompt if a.identity in ('learned', 'cini') else model.eac_U
            rows = [rows_p] + ([model.cini_S] if a.identity == 'cini' else [])   # cini: embedding V and assignment S rows
            st0 = {k_: v.clone() for k_, v in model.state_dict().items()}
            t_end = int(idx['train'][-1]) + 1
            ft_log = {}

            def heldout(ix_):
                with torch.no_grad():
                    E_, n_ = 0.0, 0
                    for ch in ix_.split(64):
                        x_, y_ = batch(ch)
                        o_ = model(x_, bias=bias); o_ = o_[0] if isinstance(o_, tuple) else o_
                        E_ += masked_metrics((o_[..., 0] * std + mean)[..., hc], y_[..., hc])[0].item() * len(ch); n_ += len(ch)
                return E_ / n_

            ends_out = {}
            for e, d in [(e, d) for e in ends for d in a.eval_days.split(',') if not (e and d in ('0', 'full'))]:
                if e != ends[0] and e not in ends_out:
                    ends_out[e] = {}
                model.load_state_dict(st0)
                with torch.no_grad():
                    for r_ in rows:
                        r_[hc] = r_[kmask].mean(0)
                fit_ok = d != '0'
                if fit_ok and v2:
                    # common window; fitting / held-out split by TARGET time inside it (protocol.adapt_split): fitting
                    # targets in [lo, c), held-out targets in [c, hi), c = lo + 0.8 (hi - lo); inputs and targets in [lo, hi)
                    lo, hi = hist_window(d, e)
                    log_window(d, e, lo, hi)
                    f_, v_, c_ = protocol.adapt_split(lo, hi, a.seq_len, a.horizon)
                    tr_ix, va_ix = torch.from_numpy(f_).to(dev), torch.from_numpy(v_).to(dev)
                    if len(tr_ix) == 0 or len(va_ix) == 0:   # pre-defined fallback: no fitting (rows = known mean)
                        fit_ok = False
                        ft_log[d if e == ends[0] else f'{d}@{e}'] = dict(heldout_mae=None, lr='none',
                                                                         reason='no fitting / held-out origins')
                elif fit_ok:
                    hi = t_end - e * 288                   # 2026-12-02: k days ending e days before the end of training
                    lo = 0 if d == 'full' else hi - int(d) * 288
                    log_window(d, e, lo, hi)
                    ixs = idx['train'][(idx['train'] - (a.seq_len - 1) >= lo) & (idx['train'] + a.horizon < hi)]
                    ntr = max(1, int(0.8 * len(ixs))); tr_ix, va_ix = ixs[:ntr], ixs[ntr:] if len(ixs) > ntr else ixs[-1:]
                if fit_ok:
                    for p_ in model.parameters():
                        p_.requires_grad_(False)
                    for r_ in rows:
                        r_.requires_grad_(True)
                    rowmasks = [torch.zeros_like(r_) for r_ in rows]
                    for m_ in rowmasks:
                        m_[hc] = 1
                    model.eval()
                    best = (heldout(va_ix), [r_.detach().clone() for r_ in rows], 'none')     # not fitting at all is a candidate too
                    for lr_ in [float(v) for v in a.ft_lrs.split(',')]:
                        with torch.no_grad():
                            for r_ in rows:
                                r_[hc] = r_[kmask].mean(0)            # every lr starts from the same rows
                        o2 = torch.optim.Adam(rows, lr=lr_)
                        g2 = torch.Generator(device='cpu').manual_seed(a.seed)
                        bv, bw, wait = heldout(va_ix), [r_.detach().clone() for r_ in rows], 0
                        for step in range(a.eval_finetune):
                            ix = tr_ix[torch.randint(0, len(tr_ix), (min(a.bs, len(tr_ix)),), generator=g2).to(dev)]
                            x, y = batch(ix)
                            o = model(x, bias=bias)
                            o = o[0] if isinstance(o, tuple) else o
                            l2 = masked_metrics((o[..., 0] * std + mean)[..., hc], y[..., hc])[0]
                            if a.identity == 'cini':   # Cini App. A: regulariser kept on the new rows, centroids fixed, lambda 10
                                l2 = l2 + CINI_LAM_FIT * model.cini_loss(hc)
                            o2.zero_grad(set_to_none=True); l2.backward()
                            for r_, m_ in zip(rows, rowmasks):
                                r_.grad.mul_(m_)
                            o2.step()
                            if step % 25 == 24:
                                v_ = heldout(va_ix)
                                if v_ < bv:
                                    bv, bw, wait = v_, [r_.detach().clone() for r_ in rows], 0
                                else:
                                    wait += 1
                                    if wait >= 4:
                                        break
                        if bv < best[0]:
                            best = (bv, bw, lr_)
                    with torch.no_grad():
                        for r_, b_ in zip(rows, best[1]):
                            r_.copy_(b_)
                    ft_log[d if e == ends[0] else f'{d}@{e}'] = dict(heldout_mae=best[0], lr=best[2],
                                                                     n_fit=len(tr_ix), n_heldout=len(va_ix))
                P, Y = predict('test')
                mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
                if e == ends[0]:
                    out[d] = mm[0]; out_all[d] = mm
                else:
                    ends_out[e][d] = mm
                print(f'finetune days {d} end {e}: unseen MAE {mm[0]:.3f} {ft_log.get(d if e == ends[0] else f"{d}@{e}", "")}', flush=True)
            dump_eval(finetune_steps=a.eval_finetune, ft_lrs=a.ft_lrs, fit=ft_log, unseen_mae=out, unseen_all=out_all,
                      **_end_summary(ends, out_all, ends_out))
            return
        ends_out = {}
        for e, d in [(e, d) for e in ends for d in a.eval_days.split(',') if not (e and (d in ('0', 'full') or d.startswith('nn')))]:
            if e != ends[0]:
                if a.identity in ('learned', 'none', 'eac', 'cini'):
                    continue
                ends_out.setdefault(e, {})
            if a.identity in ('learned', 'none', 'eac', 'cini'):
                if d != a.eval_days.split(',')[0]:
                    out[d] = out[a.eval_days.split(',')[0]]; out_all[d] = out_all[a.eval_days.split(',')[0]]; continue
            elif d.startswith('nn'):           # baseline: copy the nearest known sensor's identity (window models)
                if win is None:
                    continue
                E = win.nearest_known(int(d[2:]))
                model.profile.copy_(E); eval_prof = E
            else:
                if v2 and d == '0':            # 0 days: no stored observation of a held-out node is read
                    E = ident(-1)
                    E = prof0.clone() if E is None else E
                else:
                    E = ident(0 if d in ('0', 'full') else int(d), e)
                if E is None:
                    continue
                if d == '0' and win is not None and (a.id_p0 or a.id_shrink):
                    E = win.eval_identity(-1)  # trained with a network-mean prior: 0 days -> prior
                elif d == '0':
                    E = E.clone(); E[hc] = E[kmask].mean(0)
                model.profile.copy_(E)
                eval_prof = E                  # predict() re-copies eval_prof for window models
                if a.identity not in ('profile', 'pca') or d in ('0', 'full'):
                    log_window(d, e, *hist_window(d, e))
            P, Y = predict('test')
            mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
            if e == ends[0]:
                out[d] = mm[0]; out_all[d] = mm
            else:
                ends_out[e][d] = mm
            print(f'eval days {d}' + (f' end {e}' if len(ends) > 1 else '') + f': unseen MAE {mm[0]:.3f}', flush=True)
        dump_eval(unseen_mae=out, unseen_all=out_all, **_end_summary(ends, out_all, ends_out))
        return
    best, best_state, wait, ep_times, log = float('inf'), None, 0, [], []
    t_train0 = time.time()                    # 2026-12-08 (Jiwon): total training wall time, logged only
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    best_ep, log_legacy = 0, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); losses = []
        scope('train')                         # training: seen nodes only in the network mean
        if cini_rows is not None:              # official epoch hooks: tau x0.97 every epoch; K-means centroids after warm-up
            with torch.no_grad():
                model.cini_tau.mul_(CINI_DECAY).clamp_(min=1e-4)
            if ep == CINI_WARM:
                model.cini_init_centroids(cini_rows, a.seed)
        perm = idx['train'][torch.randperm(len(idx['train']), device=dev)]
        for bi, ix in enumerate(perm.split(a.bs)):
            if a.max_batches and bi >= a.max_batches:
                break
            x, y = batch(ix)
            if sct is not None:                # SC-SAMG: episodic FO-MAML step (META_BATCH support tasks, 3 inner steps each)
                opt.zero_grad(set_to_none=True)
                losses.append(sct.meta_step(model, x, y, bias, train_cols, lambda p_, y_: masked_metrics(p_, y_)[0], ix=ix))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
                continue
            if win is not None and a.id_window:
                model.profile.copy_(win.sample())      # training: identity from a random short window, per sensor
            out, counts = model(x, bias=bias)
            loss = masked_metrics((out[..., 0] * std + mean)[..., train_cols], y[..., train_cols])[0]
            opt.zero_grad(set_to_none=True)
            if cini_rows is not None and ep >= CINI_WARM:      # Cini et al.: lambda = 0.5 after the 5 warm-up epochs
                (loss + CINI_LAM * model.cini_loss(cini_rows)).backward()
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            if a.lb:
                bias -= 1e-3 * torch.sign(counts.float() - counts.float().mean(-1, keepdim=True))
            losses.append(loss.item())
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        ep_times.append(time.time() - t0)
        sched.step()
        Pv, Yv = predict('val')
        vmae = masked_metrics(Pv[..., train_cols], Yv[..., train_cols])[0].item()   # held-out sensors never used for selection
        log.append((ep + 1, float(np.mean(losses)), vmae))
        if a.log_val_legacy and hold is not None and hasattr(model, 'mean_scope') and sct is None:   # diagnostic only
            Pl, Yl = predict_('val', mean_override='all')
            log_legacy.append((ep + 1, masked_metrics(Pl[..., train_cols], Yl[..., train_cols])[0].item()))
        if a.arm == 'mage' and a.switch_at and ep + 1 == a.switch_at and not hasattr(model, 'switched'):
            ent = streams.graph_entropy(model)
            print(f'switch check ep {ep + 1}: graph entropy ' + ' '.join(f'{v:.4f}' for v in ent), flush=True)
            if min(ent) > 0.99:                       # collapsed: swap experts for c_b * mean, keep everything else
                lite = streams.MAGEStream(margs, arm='lite', node_num=N, input_dim=C, output_dim=1,
                                          seq_len=a.seq_len, horizon=a.horizon).to(dev)
                own = model.state_dict(); new = lite.state_dict()
                lite.load_state_dict({k: (own[k] if k in own and own[k].shape == v.shape else v) for k, v in new.items()})
                with torch.no_grad():                 # collapsed MAGE computes (1 - lambda_b) * mean per block
                    coef = torch.tensor([1 + bk.attn.cal_lambda().item() for bk in (model.backbone1, model.backbone2, model.backbone3)])
                    lite.c_logit.copy_(torch.atanh(coef.clamp(-0.95, 0.95)))
                lr_now = opt.param_groups[0]['lr']
                lite.mean_mask, lite.mean_scope = getattr(model, 'mean_mask', None), getattr(model, 'mean_scope', 'legacy')
                model = lite; model.switched = ep + 1
                opt = torch.optim.Adam(model.parameters(), lr=lr_now, weight_decay=a.wd)
                sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[m - ep - 1 for m in [1, 30, 50, 70, 90, 130, 170, 210, 250, 290, 300] if m > ep + 1], gamma=0.5)
                best, best_state, wait = float('inf'), None, 0
                n_total = models.n_params(model)
                print(f'switched to slim model at epoch {ep + 1}: {n_total} params', flush=True)
                continue
        if a.arm and a.log_graph:   # per-epoch graph uniformity (1.0 = every expert is the sensor mean)
            print(f'graph_entropy ep {ep + 1} ' + ' '.join(f'{v:.4f}' for v in streams.graph_entropy(model)), flush=True)
        if vmae < best:
            best, wait, best_ep = vmae, 0, ep + 1
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()}, bias.clone())
        else:
            wait += 1
        if ep % 10 == 0 or wait == 0:
            print(f'ep {ep+1} train {np.mean(losses):.3f} val {vmae:.3f} best {best:.3f} {ep_times[-1]:.1f}s', flush=True)
        if wait >= a.patience:
            break
    train_total_s = time.time() - t_train0
    model.load_state_dict(best_state[0]); bias = best_state[1]
    if v2 and hold is not None:                # this run's own test: held-out nodes get their full stored history
        if win is not None:                    # (the k-day / 0-day table comes from the --eval_ckpt runs)
            eval_prof = win.eval_identity(0)
        elif a.identity == 'scpt':
            with torch.no_grad():
                model.profile.copy_(id_features.scpt_identity_v2(scpt_state, zdata, seen, model.profile, s0, anchor,
                                                                 dev=dev, full=True))
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    t_inf0 = time.time()
    P, Y = predict('test')
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    test_infer_s = time.time() - t_inf0     # 2026-12-08 (Jiwon): whole test split, logged only
    per_h = [[v.item() for v in masked_metrics(P[:, h], Y[:, h])] for h in range(a.horizon)]
    avg = [v.item() for v in masked_metrics(P, Y)]
    unseen = None
    if hold is not None:                       # accuracy on the sensors never used in training, and on the others
        hc = torch.from_numpy(np.where(hold)[0]).to(dev)
        unseen = dict(unseen_mae=masked_metrics(P[..., hc], Y[..., hc])[0].item(),
                      seen_mae=masked_metrics(P[..., train_cols], Y[..., train_cols])[0].item())
        print(f'unseen sensors MAE {unseen["unseen_mae"]:.3f} | seen sensors MAE {unseen["seen_mae"]:.3f}', flush=True)
    res = dict(vars(a), params=n_total, enc_params=n_enc, epochs_run=len(log), best_val_mae=best,
               test_mae=avg[0], test_rmse=avg[1], test_mape=avg[2], per_horizon=per_h,
               train_s_per_epoch=float(np.mean(ep_times)),
               train_total_s=train_total_s, test_infer_s=test_infer_s, n_test_samples=int(len(idx['test'])),
               peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None, log=log,
               graph_entropy=streams.graph_entropy(model) if a.arm else None,
               switched_at=getattr(model, 'switched', None), unseen=unseen, best_epoch=best_ep,
               stopped_by='patience' if wait >= a.patience else 'max_epochs', **run_info())
    if log_legacy:                             # what the leaky (all-node) validation would have selected
        res['log_val_legacy'] = log_legacy
        res['best_epoch_val_legacy'] = int(min(log_legacy, key=lambda r: r[1])[0])
    if sct is not None:                        # SC-SAMG: support / query overlap of the training tasks
        res['sc_tasks'] = dict(n_tasks=sct.n_tasks, n_overlap=sct.n_overlap, n_reject_fail=sct.n_reject_fail,
                               overlap_rate=sct.n_overlap / max(sct.n_tasks, 1), disjoint=bool(a.sc_disjoint))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # best weights + balancing bias, for the routing / regime analyses (re-run predictions later)
    ck = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'ckpt', os.path.basename(a.out).replace('.json', '.pt'))
    info = run_info()
    protocol.save_torch({'state': best_state[0], 'bias': best_state[1], 'args': vars(a), 'scpt': scpt_state,
                         'protocol': a.protocol, 'split': split, 'norm': norm, 'data_meta': info['data_meta'],
                         'git': info['git'], 'best_epoch': best_ep}, ck)
    res['ckpt'] = ck
    protocol.dump_json(res, a.out)             # written last and atomically: its existence means the run finished
    print(f'TEST MAE {avg[0]:.3f} RMSE {avg[1]:.3f} MAPE {avg[2]:.2f} | epochs {len(log)}', flush=True)


if __name__ == '__main__':
    main()
