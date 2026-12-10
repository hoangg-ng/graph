"""Train/evaluate MAGE with a chosen temporal encoder on PEMS0X; write one JSON per run.

Protocol follows the MAGE paper (Sec. 5 / LargeST platform) and official main.py:
Adam lr 0.02 wd 1e-4, MultiStepLR(0.5) at the official milestones, grad-clip 5, masked L1 on
raw flow, bs 64, <=300 epochs, patience 30 on val MAE, d=128, dG=32, 16 experts, top-4,
load-balancing bias updated by sign rule with lr 1e-3 (paper Eq. on beta_k; the line is
commented out in the release, we enable it as the paper describes).
The official engine is not usable as released (MAGE_enine.evaluate saves to /data/mjm1/... and
calls sys.exit(0)), so this is a re-implementation of the same loop with data kept on GPU.
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import models
import streams

ROOT = os.path.dirname(os.path.abspath(__file__))


MASK_ZERO = True   # 2026-12-09: PeMS: a 0 target is a missing reading (masked). --mask_zero 0 (KnowAir PM2.5): 0 is a value


def masked_metrics(pred, y):
    if not MASK_ZERO:                          # every target counts; MAPE over the non-zero targets only (undefined at 0)
        e = (pred - y).abs(); nz = y != 0
        return e.mean(), ((pred - y) ** 2).mean().sqrt(), (e[nz] / y[nz].abs()).mean() * 100
    m = (y != 0).float()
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
        vs = [by[str(e)][d] for e in ends if d in by.get(str(e), {})]   # history-free identities: e-independent (as v2)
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
    p.add_argument('--spd', type=int, default=0, help='2026-12-09: steps per day (0 = from the data: his.npz "spd", '
                   'else 288 = PeMS 5 min; KnowAir 8, CCAQ 24)')
    p.add_argument('--id_pca_k', type=int, default=8, help='2026-12-09: PCA embedding components (8 = paper / PeMS; KnowAir '
                   '4: its day curve has only 8 points)')
    p.add_argument('--mask_zero', type=int, default=1, help='2026-12-09: 1 = a 0 target is missing (PeMS); 0 = 0 is a '
                   'real value (KnowAir PM2.5)')
    p.add_argument('--hold_seed', type=int, default=123, help='2026-12-02: random draw of the held-out (unseen) sensors')
    p.add_argument('--hist_ends', default='0', help='2026-12-02 eval: comma list e; the k-day history ends e days before the '
                   'end of training (each e evaluated; results per e and averaged)')
    p.add_argument('--eval_ckpt', default='', help='2026-11-18: skip training; load this checkpoint and test unseen sensors at each --eval_days')
    p.add_argument('--eval_days', default='0,1,3,7,full',
                   help='unseen-sensor history for --eval_ckpt: 0 = no data (identity = mean of known sensors), k days, full')
    a = p.parse_args(argv)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32); torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    dev = torch.device(a.device)
    z = np.load(f'{ROOT}/{a.data_dir}/{a.dataset}/his.npz')
    spd = a.spd or (int(z['spd']) if 'spd' in z.files else 288)   # 2026-12-09: steps per day (PeMS 288)
    a.spd = spd
    global MASK_ZERO
    MASK_ZERO = bool(a.mask_zero)
    import id_features
    id_features.set_spd(spd)
    import samg_bb
    samg_bb.MASK_ZERO = MASK_ZERO
    data = torch.from_numpy(z['data']).to(dev)              # (T, N, C) normalised values + tod + dow
    mean, std = float(z['mean']), float(z['std'])
    flow = data[..., 0] * std + mean                         # raw flow for labels
    flow = torch.where(flow.abs() < 1e-3, torch.zeros_like(flow), flow)
    idx = {k: torch.from_numpy(np.load(f'{ROOT}/{a.data_dir}/{a.dataset}/idx_{k}.npy')).to(dev) for k in ['train', 'val', 'test']}
    N, C = data.shape[1], data.shape[2]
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
        G = streams.fixed_graph('cof' if a.arm == 'lite_cof' else 'road', z['data'], int(idx['train'][-1]) + 1,
                                (e.iloc[:, 0].values, e.iloc[:, 1].values))
    hold = None
    if a.holdout > 0:
        rng = np.random.default_rng(a.hold_seed)
        hold = np.zeros(N, bool); hold[rng.choice(N, int(round(a.holdout * N)), replace=False)] = True
        if a.leak_test:
            te0 = int(idx['test'][0]) - (a.seq_len - 1)            # test inputs untouched
            hc_ = torch.from_numpy(np.where(hold)[0]).to(dev)
            nz = torch.randn(te0, len(hc_), generator=torch.Generator().manual_seed(999)).to(dev)
            data[:te0, hc_, 0] = nz; flow[:te0, hc_] = nz * std + mean
            print(f'leak_test: unseen readings before t={te0} replaced by noise', flush=True)
    prof = streams.sensor_profile(z['data'], int(idx['train'][-1]) + 1, None if hold is None else ~hold, days=a.profile_days) if a.identity == 'profile' else None
    scpt_state = None
    if a.identity == 'scpt':                   # 2026-12-02: keep the SCPT encoder so test histories can be re-embedded
        import id_features
        prof, scpt_state = id_features.scpt_embedding(z['data'], int(idx['train'][-1]) + 1, None if hold is None else ~hold, dev=dev,
                                                      seed=a.seed, unseen_days=a.unseen_days, return_state=True,
                                                      std_known=bool(a.mask_unseen_all))
    elif a.identity in ('pca', 'scpt', 'hraw', 'hrel'):  # baselines / 2026-11-18 raw vs network-relative from published inductive methods, same slot as the profile
        import id_features
        prof = id_features.build(a.identity, z['data'], int(idx['train'][-1]) + 1, None if hold is None else ~hold, dev=dev, seed=a.seed,
                                 unseen_days=a.unseen_days, scale=(mean, std), k=a.id_pca_k)
    win = None
    if (a.identity == 'hrel' and (a.id_window or a.id_os)) or a.identity in ('wpca', 'wpcarel', 'whraw'):   # 2026-11-18 cold start (wpca*: PCA, short-window aware)
        import id_features
        win = id_features.WindowIdentity(f'{ROOT}/raw/ASTGNN/data/{a.dataset}/{a.dataset}.npz', z['data'], int(idx['train'][-1]) + 1,
                                         np.ones(N, bool) if hold is None else ~hold, use_os=bool(a.id_os), dev=dev, seed=a.seed,
                                         kind={'wpca': 'pca', 'wpcarel': 'pcarel', 'whraw': 'hraw'}.get(a.identity, 'hrel'),
                                         p0=a.id_p0, shrink=bool(a.id_shrink), kmax=a.id_kmax, p_full=a.id_pfull,
                                         tau=a.id_tau, prior=a.id_prior, k=a.id_pca_k)
        eval_prof = win.eval_identity(a.unseen_days)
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
    if hold is not None:
        model.mean_mask = torch.from_numpy(~hold).to(dev)
        model.mask_all = bool(a.mask_unseen_all)
        train_cols = torch.from_numpy(np.where(~hold)[0]).to(dev)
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
        sct = samg_bb.SupportTasks(data, flow, int(idx['train'][-1]) + 1, hold, a.seq_len, a.horizon, mean, std, a.seed, dev, spd=spd)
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

    def predict_(split):
        if win is not None:
            model.profile.copy_(eval_prof)             # evaluation: fixed identities (unseen sensors: last k days only)
        model.eval(); P, Y = [], []
        with torch.no_grad():
            for ix in idx[split].split(a.bs):
                x, y = batch(ix)
                P.append(model(x, bias=bias)[..., 0] * std + mean); Y.append(y)
        return torch.cat(P), torch.cat(Y)

    if a.eval_ckpt:                            # 2026-11-18: same trained model, unseen sensors given 0 / k / all days
        ck = torch.load(a.eval_ckpt, map_location=dev)
        model.load_state_dict(ck['state']); bias = ck['bias']
        hc = torch.from_numpy(np.where(hold)[0]).to(dev)
        if a.mask_unseen_all and hasattr(model, 'fill_unseen_experts'):
            model.fill_unseen_experts(hc)      # full MAGE: untrained expert rows of new sensors -> mean of known rows
        kmask = torch.from_numpy(~hold).to(dev)
        ends = [int(v) for v in a.hist_ends.split(',')]
        prof0 = model.profile.clone() if hasattr(model, 'profile') and model.profile is not None else None
        def ident(k, e=0):                     # identity with unseen sensors from their last k days (0 = all days)
            if win is not None:                # e: the k days end e days before the end of training
                return win.eval_identity(k, e)
            if a.identity in ('hraw', 'hrel') and k < 0:
                return None
            if a.identity in ('hraw', 'hrel'):
                return id_features.build(a.identity, z['data'], int(idx['train'][-1]) + 1, ~hold, dev=dev, seed=a.seed,
                                         unseen_days=k, scale=(mean, std), hist_end=e, k=a.id_pca_k).to(dev)
            if a.identity == 'scpt' and ck.get('scpt'):
                return id_features.scpt_identity(ck['scpt'], z['data'], int(idx['train'][-1]) + 1, ~hold, prof0, k, e, dev=dev)
            return None if k else prof0.clone()   # pca / scpt (old checkpoints) / profile: whole span only
        out, out_all = {}, {}                  # unseen MAE; unseen [MAE, RMSE, MAPE]
        if a.identity == 'scsamg':             # adapt on each k-day support ending e days early (no 0-day case in SC-SAMG)
            ends_out = {}
            skipped = {}
            for e, d in [(e, d) for e in ends for d in a.eval_days.split(',') if d != '0' and not (e and d == 'full')]:
                if d != "full" and int(d) * spd < a.seq_len + a.horizon:
                    # 2026-12-09: k days hold no support window (KnowAir 1 day = 8 steps < 12 + 12): no result for the cell
                    skipped[f'{d}@{e}'] = f'{int(d) * spd} steps < seq_len + horizon'
                    print(f'scsamg days {d} end {e}: skipped, {int(d) * spd} steps', flush=True)
                    continue
                P, Y = predict('test', sc_k=d, sc_end=e)
                mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
                if e == ends[0]:
                    out[d] = mm[0]; out_all[d] = mm
                else:
                    ends_out.setdefault(e, {})[d] = mm
                print(f'scsamg days {d} end {e}: unseen MAE {mm[0]:.3f}', flush=True)
            json.dump(dict(ckpt=a.eval_ckpt, identity=a.identity, dataset=a.dataset, unseen_mae=out, unseen_all=out_all,
                           hold_seed=a.hold_seed, skipped=skipped, **_end_summary(ends, out_all, ends_out)), open(a.out, 'w'))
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
                if d != '0':
                    hi = t_end - e * spd                   # 2026-12-02: k days ending e days before the end of training
                    lo = 0 if d == 'full' else hi - int(d) * spd
                    ixs = idx['train'][(idx['train'] - (a.seq_len - 1) >= lo) & (idx['train'] + a.horizon < hi)]
                    if len(ixs) == 0:              # 2026-12-09: window shorter than seq_len + horizon (KnowAir 1 day =
                        # 8 steps < 12 + 12): nothing to fit on; no result is reported for this cell (history not extended)
                        ft_log[d if e == ends[0] else f'{d}@{e}'] = dict(skipped=f'no fitting window in [{lo}, {hi}): '
                                                                          f'{hi - lo} steps < seq_len + horizon')
                        print(f'finetune days {d} end {e}: skipped, {hi - lo} steps < {a.seq_len + a.horizon}', flush=True)
                        continue
                    ntr = max(1, int(0.8 * len(ixs))); tr_ix, va_ix = ixs[:ntr], ixs[ntr:] if len(ixs) > ntr else ixs[-1:]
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
                    ft_log[d if e == ends[0] else f'{d}@{e}'] = dict(heldout_mae=best[0], lr=best[2])
                P, Y = predict('test')
                mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
                if e == ends[0]:
                    out[d] = mm[0]; out_all[d] = mm
                else:
                    ends_out[e][d] = mm
                print(f'finetune days {d} end {e}: unseen MAE {mm[0]:.3f} {ft_log.get(d if e == ends[0] else f"{d}@{e}", "")}', flush=True)
            json.dump(dict(ckpt=a.eval_ckpt, identity=a.identity, dataset=a.dataset, finetune_steps=a.eval_finetune,
                           ft_lrs=a.ft_lrs, fit=ft_log, unseen_mae=out, unseen_all=out_all, hold_seed=a.hold_seed,
                           **_end_summary(ends, out_all, ends_out)), open(a.out, 'w'))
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
                E = ident(0 if d in ('0', 'full') else int(d), e)
                if E is None:
                    continue
                if d == '0' and win is not None and (a.id_p0 or a.id_shrink):
                    E = win.eval_identity(-1)  # trained with a network-mean prior: 0 days -> prior
                elif d == '0':
                    E = E.clone(); E[hc] = E[kmask].mean(0)
                model.profile.copy_(E)
                eval_prof = E                  # predict() re-copies eval_prof for window models
            P, Y = predict('test')
            mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
            if e == ends[0]:
                out[d] = mm[0]; out_all[d] = mm
            else:
                ends_out[e][d] = mm
            print(f'eval days {d}' + (f' end {e}' if len(ends) > 1 else '') + f': unseen MAE {mm[0]:.3f}', flush=True)
        json.dump(dict(ckpt=a.eval_ckpt, identity=a.identity, dataset=a.dataset, unseen_mae=out, unseen_all=out_all,
                       hold_seed=a.hold_seed, **_end_summary(ends, out_all, ends_out)), open(a.out, 'w'))
        return
    best, best_state, wait, ep_times, log = float('inf'), None, 0, [], []
    t_train0 = time.time()                    # 2026-12-08 (Jiwon): total training wall time, logged only
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); losses = []
        if cini_rows is not None:              # official epoch hooks: tau x0.97 every epoch; K-means centroids after warm-up
            with torch.no_grad():
                model.cini_tau.mul_(CINI_DECAY).clamp_(min=1e-4)
            if ep == CINI_WARM:
                model.cini_init_centroids(cini_rows, a.seed)
        perm = idx['train'][torch.randperm(len(idx['train']), device=dev)]
        for ix in perm.split(a.bs):
            x, y = batch(ix)
            if sct is not None:                # SC-SAMG: episodic FO-MAML step (META_BATCH support tasks, 3 inner steps each)
                opt.zero_grad(set_to_none=True)
                losses.append(sct.meta_step(model, x, y, bias, train_cols, lambda p_, y_: masked_metrics(p_, y_)[0]))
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
        (torch.cuda.synchronize(dev) if dev.type == "cuda" else None); ep_times.append(time.time() - t0)
        sched.step()
        Pv, Yv = predict('val')
        vmae = masked_metrics(Pv[..., train_cols], Yv[..., train_cols])[0].item()   # held-out sensors never used for selection
        log.append((ep + 1, float(np.mean(losses)), vmae))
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
            best, wait = vmae, 0
            best_state = ({k: v.detach().clone() for k, v in model.state_dict().items()}, bias.clone())
        else:
            wait += 1
        if ep % 10 == 0 or wait == 0:
            print(f'ep {ep+1} train {np.mean(losses):.3f} val {vmae:.3f} best {best:.3f} {ep_times[-1]:.1f}s', flush=True)
        if wait >= a.patience:
            break
    train_total_s = time.time() - t_train0
    model.load_state_dict(best_state[0]); bias = best_state[1]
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
               peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0, log=log,
               graph_entropy=streams.graph_entropy(model) if a.arm else None,
               switched_at=getattr(model, 'switched', None), unseen=unseen)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # best weights + balancing bias, for the routing / regime analyses (re-run predictions later)
    ck = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'ckpt', os.path.basename(a.out).replace('.json', '.pt'))
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    torch.save({'state': best_state[0], 'bias': best_state[1], 'args': vars(a), 'scpt': scpt_state}, ck)
    json.dump(res, open(a.out, 'w'))
    print(f'TEST MAE {avg[0]:.3f} RMSE {avg[1]:.3f} MAPE {avg[2]:.2f} | epochs {len(log)}', flush=True)


if __name__ == '__main__':
    main()
