"""Train one model, or evaluate a trained model on the held-out (new) sensors. Writes one JSON per run.

Training (backbone recipe of MAGE, Ma et al. 2025): Adam lr 0.02, weight decay 1e-4, MultiStepLR(0.5) at MAGE's
milestones, gradient clipping 5, masked L1 on raw flow, batch 64, <= 300 epochs, early stopping with patience 30 on
the seen sensors' validation MAE. 20 % of the sensors are held out: they are not in the loss, not in model selection
and not in the network mean / expert hubs during training and validation.

Evaluation (--eval_ckpt): the trained model is applied to the held-out sensors with 0, 1, 3, 7 days or the whole
history of stored data. k-day histories end e = 0..6 days before the history anchor (--hist_ends); every method reads
the same window (protocol.history_window). Fitting baselines (Cini et al., EAC) fit only the new sensors' rows on the
stored days, with the learning rate and early stopping chosen on the last 20 % of those days.

Examples
  python train.py --dataset PEMS04 --backbone slim --identity nrsi --id_window 1 --id_p0 0.1 --id_shrink 1 \\
                  --hold_seed 123 --out results/demo/PEMS04_nrsi.json
  python train.py ... (same arguments) --eval_ckpt results/demo/ckpt/PEMS04_nrsi.pt --hist_ends 0,1,2,3,4,5,6 \\
                  --out results/demo/PEMS04_nrsi_eval.json
"""
import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import identity as idf
import model as mdl
import protocol

IDENTITIES = ['nrsi', 'pca', 'scpt', 'learned', 'none', 'cini', 'eac', 'scsamg']
NO_HISTORY = ('learned', 'none', 'eac', 'cini')               # identities that read no stored history (unfitted)
MILESTONES = [1, 30, 50, 70, 90, 130, 170, 210, 250, 290, 300]
CINI_WARM, CINI_LAM, CINI_LAM_FIT, CINI_DECAY = 5, 0.5, 10.0, 0.97   # Cini et al.: warm-up, lambda, fit lambda, tau decay


def masked_metrics(pred, y):
    """MAE, RMSE, MAPE over targets != 0 (0 = missing reading); NaN if no target is valid."""
    m = (y != 0).float()
    if m.sum() == 0:
        nan = torch.tensor(float('nan'), device=pred.device)
        return nan, nan, nan
    m = m / m.mean()
    err = (pred - y).abs() * m
    mae = err.mean()
    rmse = (((pred - y) ** 2) * m).mean().sqrt()
    mape = torch.where(y != 0, err / y.abs().clamp_min(1e-6), torch.zeros_like(err)).mean() * 100
    return mae, rmse, mape


def _end_summary(ends, first, rest):
    """Per history-end results and their average (0 days and the whole history do not depend on the end)."""
    if len(ends) == 1:
        return {}
    by = {str(ends[0]): first, **{str(e): v for e, v in rest.items()}}
    avg = {}
    for d, v in first.items():
        vs = [by[str(e)][d] for e in ends if d in by.get(str(e), {})]
        avg[d] = [float(np.mean([x[i] for x in vs])) for i in range(len(v))]
    return dict(unseen_all_ends=by, unseen_all_avg=avg)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='PEMS08')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--backbone', default='slim', choices=mdl.BACKBONES, help='slim = SlimMAGE, full = MAGE')
    p.add_argument('--identity', default='nrsi', choices=IDENTITIES)
    p.add_argument('--out', required=True)
    p.add_argument('--seq_len', type=int, default=12)
    p.add_argument('--horizon', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--lb', type=int, default=1, help="MAGE's expert load-balancing bias update (sign rule, lr 1e-3)")
    p.add_argument('--tf32', type=int, default=1)
    p.add_argument('--deterministic', type=int, default=0, help='1: deterministic cuDNN / torch algorithms (slower)')
    # held-out sensors
    p.add_argument('--holdout', type=float, default=0.2, help='fraction of sensors held out as new sensors')
    p.add_argument('--hold_seed', type=int, default=123, help='random draw of the held-out sensors')
    # computed identities (NRSI, PCA): window training and the network-mean prior
    p.add_argument('--id_window', type=int, default=0, help='1 = window training: identity from a random window per batch')
    p.add_argument('--id_p0', type=float, default=0.0, help='window training: share of 0-day windows (identity = prior)')
    p.add_argument('--id_shrink', type=int, default=0, help='1 = shrink a k-day identity toward the prior, w = k / (k + tau)')
    p.add_argument('--id_prior', default='net', choices=['net', 'known'],
                   help='prior: net = behaves like the network mean; known = average seen sensor')
    p.add_argument('--id_kmax', type=int, default=7, help='window training: longest short window (days)')
    p.add_argument('--id_pfull', type=float, default=0.3, help='window training: probability of the whole history')
    p.add_argument('--no_mean', type=int, default=0, help='ablation (slim): no network-mean term (c_b fixed at 0)')
    p.add_argument('--scpt_steps', type=int, default=2000, help='SCPT contrastive pre-training steps')
    # evaluation
    p.add_argument('--eval_ckpt', default='', help='skip training: load this checkpoint and test the new sensors')
    p.add_argument('--eval_days', default='0,1,3,7,full', help='days of stored history of the new sensors')
    p.add_argument('--hist_ends', default='0', help='comma list e: the k-day history ends e days before the anchor')
    p.add_argument('--eval_finetune', type=int, default=0, help='learned / cini / eac: fit the new rows, at most N steps')
    p.add_argument('--ft_lrs', default='0.003,0.01,0.03', help='fitting learning rates tried (plus no fitting)')
    p.add_argument('--allow_ckpt_mismatch', type=int, default=0, help='1 = warn only on checkpoint / setting mismatch')
    p.add_argument('--max_batches', type=int, default=0, help='smoke tests: at most this many batches per epoch')
    a = p.parse_args(argv)
    assert a.holdout > 0, 'this code evaluates held-out sensors (--holdout > 0)'
    return a


def main(argv=None):
    a = parse(argv)
    if a.deterministic:                         # must be set before cuBLAS is initialised
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    protocol.set_seed(a.seed, bool(a.deterministic))
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32); torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    dev = torch.device(a.device)

    # ---------------------------------------------------------------- data (normalised with seen sensors' statistics)
    Lz = protocol.load_dataset(a.data_dir, a.dataset, a.holdout, a.hold_seed)
    meta, zdata, raw = Lz['meta'], Lz['data'], Lz['raw']
    assert a.horizon == meta['horizon'] and a.seq_len <= meta['max_seq'], \
        f'{a.data_dir} was prepared for horizon {meta["horizon"]}, inputs <= {meta["max_seq"]}'
    data = torch.from_numpy(zdata).to(dev)
    mean, std = float(Lz['mean'][0]), float(Lz['std'][0])
    flow = torch.from_numpy(np.nan_to_num(Lz['flow'], nan=0.0)).to(dev)   # raw target; 0 = missing
    idx = {k: torch.from_numpy(Lz[f'idx_{k}']).to(dev) for k in ['train', 'val', 'test']}
    protocol.check_split(Lz['idx_train'], Lz['idx_val'], Lz['idx_test'], a.seq_len, a.horizon, len(zdata),
                         meta['b1'], meta['b2'])
    train_end, spd = int(meta['b1']), int(meta['steps_per_day'])       # training period = [0, b1)
    N, C = data.shape[1], data.shape[2]
    s0, D_days, anchor = protocol.day_grid(zdata[:, 0, -2], train_end, spd)   # stored-history day grid
    assert (s0, D_days, anchor) == (meta['s0'], meta['n_train_days'], meta['history_anchor'])
    hold = Lz['hold']; seen = ~hold
    hc = torch.from_numpy(np.where(hold)[0]).to(dev)         # held-out (new) sensors
    train_cols = torch.from_numpy(np.where(seen)[0]).to(dev)
    split = protocol.split_record(hold, a.holdout, a.hold_seed)
    norm = dict(mean=Lz['mean'].tolist(), std=Lz['std'].tolist(), nodes='seen', period=[0, train_end],
                channels=meta['channels'])
    xo = torch.arange(-(a.seq_len - 1), 1, device=dev)
    yo = torch.arange(1, a.horizon + 1, device=dev)

    def batch(ix):
        return data[ix[:, None] + xo], flow[ix[:, None] + yo]  # (b, T, N, C), (b, H, N)

    # ---------------------------------------------------------------- identity and model
    ck = torch.load(a.eval_ckpt, map_location=dev) if a.eval_ckpt else None
    prof, scpt_state, win = None, None, None
    cur = {}                                   # identity used in predictions (computed identities)
    if a.identity == 'scpt':
        if ck is not None:                     # evaluation: encoder and statistics from the checkpoint
            scpt_state, prof = ck['scpt'], torch.zeros(N, 32)
        else:
            prof, scpt_state = idf.scpt_embedding(zdata, train_end, seen, (s0, anchor), dev=dev, spd=spd,
                                                  seed=a.seed, steps=a.scpt_steps)
    if a.identity in ('nrsi', 'pca'):
        win = idf.WindowIdentity(raw, zdata, train_end, seen, kind=a.identity, dev=dev, seed=a.seed, p0=a.id_p0,
                                 shrink=bool(a.id_shrink), kmax=a.id_kmax, p_full=a.id_pfull, prior=a.id_prior, spd=spd)
        assert (win.s0, win.D) == (s0, D_days)
        cur['prof'] = win.eval_identity(-1)    # until test, held-out sensors hold the prior (no stored data read)
        prof = cur['prof'].clone()
    margs = SimpleNamespace(model_dim=128, recur_num=16, topk=4, node_num=N, feature_dim=C - 2, second=0, minute=288,
                            hour=0, day=7, week=0, weekday=0, month=0, quarter=0, year=0, bs=a.bs)
    model = mdl.Forecaster(margs, backbone=a.backbone,
                           identity='profile' if a.identity in ('nrsi', 'pca', 'scpt') else a.identity, profile=prof,
                           node_num=N, input_dim=C, output_dim=1, seq_len=a.seq_len, horizon=a.horizon).to(dev)
    if a.no_mean:
        with torch.no_grad():
            model.c_logit.zero_()
        model.c_logit.requires_grad_(False)
    model.mean_mask = torch.from_numpy(seen).to(dev)
    model.mean_scope = 'seen'
    n_total = mdl.n_params(model)
    print(f'{a.dataset} {a.backbone} {a.identity} seed={a.seed} hold_seed={a.hold_seed} params={n_total}', flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=MILESTONES, gamma=0.5)
    bias = torch.zeros(3, margs.recur_num, device=dev)
    sct = None
    if a.identity == 'scsamg':
        import scsamg
        sct = scsamg.SupportTasks(data, flow, train_end, hold, a.seq_len, a.horizon, mean, std, a.seed, dev,
                                  grid=(s0, D_days, spd))
    cini_rows = train_cols if a.identity == 'cini' else None

    def predict(split_, sc_k='val', sc_end=0):
        if sct is not None:                    # SC-SAMG: adapt on the support (validation: seen sensors' 7 days)
            with sct.deployed(model, sc_k, bias, sc_end):
                return _predict(split_)
        return _predict(split_)

    def _predict(split_):
        if win is not None:
            model.profile.copy_(cur['prof'])
        prev = model.mean_scope
        model.mean_scope = 'all' if split_ == 'test' else 'seen'   # validation never averages held-out sensors
        model.eval(); P, Y = [], []
        try:
            with torch.no_grad():
                for ix in idx[split_].split(a.bs):
                    x, y = batch(ix)
                    P.append(model(x, bias=bias)[..., 0] * std + mean); Y.append(y)
        finally:
            model.mean_scope = prev
        return torch.cat(P), torch.cat(Y)

    def hist_window(d, e):
        """Stored-history window [lo, hi) of d in {'0', k, 'full'}, ending e days before the anchor."""
        return protocol.history_window('full' if d == 'full' else int(d), 0 if d in ('0', 'full') else int(e),
                                       s0, D_days, spd)

    def ts(i):
        import pandas as pd
        return str(pd.Timestamp(meta['start']) + pd.Timedelta(minutes=int(meta['freq_min']) * int(i)))

    def run_info():
        info = dict(protocol=protocol.PROTOCOL_VERSION, split=split, norm=norm, git=protocol.git_commit(),
                    history_grid=dict(s0=s0, n_train_days=D_days, anchor=anchor, steps_per_day=spd,
                                      anchor_time=ts(anchor), train_end=train_end),
                    data_meta={k: meta[k] for k in ('raw_sha256', 'b1', 'b2', 'T', 'N', 'max_seq', 'horizon')},
                    torch=torch.__version__, deterministic=a.deterministic, tf32=a.tf32)
        if win is not None:
            info['window_probs'] = win.sample_probs()
        return info

    if a.eval_ckpt:
        evaluate(a, ck, model, bias, predict, batch, hist_window, ts, run_info, hc, seen, win, cur, scpt_state,
                 zdata, mean, std, split, norm, meta, sct, dev)
        return

    # ---------------------------------------------------------------- training
    best, best_state, wait, ep_times, log, best_ep = float('inf'), None, 0, [], [], 0
    t_train0 = time.time()
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); losses = []
        model.mean_scope = 'seen'
        if cini_rows is not None:              # Cini et al. epoch hooks: tau x0.97; K-means centroids after warm-up
            with torch.no_grad():
                model.cini_tau.mul_(CINI_DECAY).clamp_(min=1e-4)
            if ep == CINI_WARM:
                model.cini_init_centroids(cini_rows, a.seed)
        perm = idx['train'][torch.randperm(len(idx['train']), device=dev)]
        for bi, ix in enumerate(perm.split(a.bs)):
            if a.max_batches and bi >= a.max_batches:
                break
            x, y = batch(ix)
            if sct is not None:                # SC-SAMG: episodic FO-MAML step
                opt.zero_grad(set_to_none=True)
                losses.append(sct.meta_step(model, x, y, bias, train_cols, lambda p_, y_: masked_metrics(p_, y_)[0]))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
                continue
            if win is not None and a.id_window:
                model.profile.copy_(win.sample())      # window training: identity from a random window per sensor
            out, counts = model(x, bias=bias)
            loss = masked_metrics((out[..., 0] * std + mean)[..., train_cols], y[..., train_cols])[0]
            opt.zero_grad(set_to_none=True)
            if cini_rows is not None and ep >= CINI_WARM:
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
        vmae = masked_metrics(Pv[..., train_cols], Yv[..., train_cols])[0].item()   # seen sensors only
        log.append((ep + 1, float(np.mean(losses)), vmae))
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
    # this run's own test: held-out sensors get their whole stored history (the k-day table comes from --eval_ckpt)
    if win is not None:
        cur['prof'] = win.eval_identity(0)
    elif a.identity == 'scpt':
        with torch.no_grad():
            model.profile.copy_(idf.scpt_identity(scpt_state, zdata, seen, model.profile, s0, anchor, dev=dev, full=True))
    P, Y = predict('test')
    avg = [v.item() for v in masked_metrics(P, Y)]
    unseen = dict(unseen_mae=masked_metrics(P[..., hc], Y[..., hc])[0].item(),
                  seen_mae=masked_metrics(P[..., train_cols], Y[..., train_cols])[0].item())
    print(f'unseen sensors MAE {unseen["unseen_mae"]:.3f} | seen sensors MAE {unseen["seen_mae"]:.3f}', flush=True)
    res = dict(vars(a), params=n_total, epochs_run=len(log), best_val_mae=best, best_epoch=best_ep,
               stopped_by='patience' if wait >= a.patience else 'max_epochs',
               test_mae=avg[0], test_rmse=avg[1], test_mape=avg[2], unseen=unseen, log=log,
               train_s_per_epoch=float(np.mean(ep_times)), train_total_s=train_total_s, **run_info())
    ckp = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'ckpt', os.path.basename(a.out).replace('.json', '.pt'))
    info = run_info()
    protocol.save_torch({'state': best_state[0], 'bias': best_state[1], 'args': vars(a), 'scpt': scpt_state,
                         'protocol': protocol.PROTOCOL_VERSION, 'split': split, 'norm': norm,
                         'data_meta': info['data_meta'], 'git': info['git'], 'best_epoch': best_ep}, ckp)
    res['ckpt'] = ckp
    protocol.dump_json(res, a.out)             # written last and atomically: its existence means the run finished
    print(f'TEST MAE {avg[0]:.3f} RMSE {avg[1]:.3f} MAPE {avg[2]:.2f} | epochs {len(log)}', flush=True)


def evaluate(a, ck, model, bias, predict, batch, hist_window, ts, run_info, hc, seen, win, cur, scpt_state,
             zdata, mean, std, split, norm, meta, sct, dev):
    """Test a trained model on the held-out sensors with 0 / k / all stored days, for every history end e."""
    if ck.get('protocol') != protocol.PROTOCOL_VERSION:
        raise ValueError(f'checkpoint protocol {ck.get("protocol")} != {protocol.PROTOCOL_VERSION}')
    bad = protocol.check_ckpt_args(ck.get('args', {}), vars(a))
    if (ck.get('split') or {}).get('split_sha256') != split['split_sha256']:
        bad.append(('split_sha256', (ck.get('split') or {}).get('split_sha256'), split['split_sha256']))
    cn = ck.get('norm')
    if cn is None or not (np.allclose(cn['mean'], norm['mean']) and np.allclose(cn['std'], norm['std'])):
        bad.append(('norm', cn, norm))
    if ck.get('data_meta') and ck['data_meta'].get('raw_sha256') != meta['raw_sha256']:
        bad.append(('raw_sha256', ck['data_meta'].get('raw_sha256'), meta['raw_sha256']))
    if bad:
        msg = 'checkpoint / evaluation mismatch: ' + '; '.join(f'{k}: ckpt {u!r} vs now {v!r}' for k, u, v in bad)
        if not a.allow_ckpt_mismatch:
            raise ValueError(msg)
        print('WARNING ' + msg, flush=True)
    model.load_state_dict(ck['state']); bias.copy_(ck['bias'])
    model.mean_scope = 'all'                   # test: new sensors are live and enter the network mean
    model.fill_unseen_experts(hc)              # full MAGE: new sensors' expert rows = mean of the known rows
    kmask = torch.from_numpy(seen).to(dev)
    ends = [int(v) for v in a.hist_ends.split(',')]
    days = a.eval_days.split(',')
    prof0 = model.profile.clone() if hasattr(model, 'profile') else None
    windows = {}                               # 'd@e' -> [lo, hi, start time, end time] given to the method
    out, out_all, ends_out = {}, {}, {}

    def log_window(d, e, lo, hi):
        windows[f'{d}@{e}'] = [int(lo), int(hi), ts(lo), ts(hi)]

    def record(d, e, mm):
        if e == ends[0]:
            out[d] = mm[0]; out_all[d] = mm
        else:
            ends_out.setdefault(e, {})[d] = mm

    def test_unseen():
        P, Y = predict('test')
        return [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]

    def dump(**kw):
        protocol.dump_json(dict(ckpt=a.eval_ckpt, identity=a.identity, dataset=a.dataset, hold_seed=a.hold_seed,
                                eval_args=vars(a), train_args=ck.get('args'), history_windows=windows, **run_info(),
                                unseen_mae=out, unseen_all=out_all, **_end_summary(ends, out_all, ends_out), **kw),
                           a.out)

    if a.identity == 'scsamg':                 # adapt on each k-day support (no 0-day case in SC-SAMG)
        for e, d in [(e, d) for e in ends for d in days if d != '0' and not (e and d == 'full')]:
            P, Y = predict('test', sc_k=d, sc_end=e)
            lo, hi = sct.windows[(str(d), int(e))]
            assert (lo, hi) == hist_window(d, e)
            log_window(d, e, lo, hi)
            mm = [v_.item() for v_ in masked_metrics(P[..., hc], Y[..., hc])]
            record(d, e, mm)
            print(f'scsamg days {d} end {e}: unseen MAE {mm[0]:.3f}', flush=True)
        dump()
        return

    if a.identity in ('learned', 'eac', 'cini') and a.eval_finetune:   # fit the new sensors' rows on their k days
        rows_p = model.prompt.spatial_prompt if a.identity in ('learned', 'cini') else model.eac_U
        rows = [rows_p] + ([model.cini_S] if a.identity == 'cini' else [])
        st0 = {k_: v.clone() for k_, v in model.state_dict().items()}
        ft_log = {}

        def heldout(ix_):
            with torch.no_grad():
                E_, n_ = 0.0, 0
                for ch in ix_.split(64):
                    x_, y_ = batch(ch)
                    o_ = model(x_, bias=bias); o_ = o_[0] if isinstance(o_, tuple) else o_
                    E_ += masked_metrics((o_[..., 0] * std + mean)[..., hc], y_[..., hc])[0].item() * len(ch); n_ += len(ch)
            return E_ / n_

        for e, d in [(e, d) for e in ends for d in days if not (e and d in ('0', 'full'))]:
            if e != ends[0] and e not in ends_out:
                ends_out[e] = {}
            key = d if e == ends[0] else f'{d}@{e}'
            model.load_state_dict(st0)
            with torch.no_grad():
                for r_ in rows:
                    r_[hc] = r_[kmask].mean(0)  # start (and 0-day value): mean of the known rows
            fit_ok = d != '0'
            if fit_ok:   # fitting targets in [lo, c), held-out targets in [c, hi), c = lo + 0.8 (hi - lo)
                lo, hi = hist_window(d, e)
                log_window(d, e, lo, hi)
                f_, v_, _ = protocol.adapt_split(lo, hi, a.seq_len, a.horizon)
                tr_ix, va_ix = torch.from_numpy(f_).to(dev), torch.from_numpy(v_).to(dev)
                if len(tr_ix) == 0 or len(va_ix) == 0:
                    fit_ok = False
                    ft_log[key] = dict(heldout_mae=None, lr='none', reason='no fitting / held-out origins')
            if fit_ok:
                for p_ in model.parameters():
                    p_.requires_grad_(False)
                for r_ in rows:
                    r_.requires_grad_(True)
                rowmasks = [torch.zeros_like(r_) for r_ in rows]
                for m_ in rowmasks:
                    m_[hc] = 1
                model.eval()
                best = (heldout(va_ix), [r_.detach().clone() for r_ in rows], 'none')   # no fitting is a candidate
                for lr_ in [float(v) for v in a.ft_lrs.split(',')]:
                    with torch.no_grad():
                        for r_ in rows:
                            r_[hc] = r_[kmask].mean(0)
                    o2 = torch.optim.Adam(rows, lr=lr_)
                    g2 = torch.Generator(device='cpu').manual_seed(a.seed)
                    bv, bw, wait = heldout(va_ix), [r_.detach().clone() for r_ in rows], 0
                    for step in range(a.eval_finetune):
                        ix = tr_ix[torch.randint(0, len(tr_ix), (min(a.bs, len(tr_ix)),), generator=g2).to(dev)]
                        x, y = batch(ix)
                        o = model(x, bias=bias)
                        o = o[0] if isinstance(o, tuple) else o
                        l2 = masked_metrics((o[..., 0] * std + mean)[..., hc], y[..., hc])[0]
                        if a.identity == 'cini':   # regulariser kept on the new rows, centroids fixed, lambda 10
                            l2 = l2 + CINI_LAM_FIT * model.cini_loss(hc)
                        o2.zero_grad(set_to_none=True); l2.backward()
                        for r_, m_ in zip(rows, rowmasks):
                            r_.grad.mul_(m_)
                        o2.step()
                        if step % 25 == 24:    # early stopping on the held-out part (patience 4)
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
                ft_log[key] = dict(heldout_mae=best[0], lr=best[2], n_fit=len(tr_ix), n_heldout=len(va_ix))
            mm = test_unseen()
            record(d, e, mm)
            print(f'finetune days {d} end {e}: unseen MAE {mm[0]:.3f} {ft_log.get(key, "")}', flush=True)
        dump(finetune_steps=a.eval_finetune, ft_lrs=a.ft_lrs, fit=ft_log)
        return

    for e, d in [(e, d) for e in ends for d in days if not (e and d in ('0', 'full'))]:
        if a.identity in NO_HISTORY:               # no stored-history input: one evaluation covers every column
            if e != ends[0]:
                continue
            if d != days[0]:
                out[d] = out[days[0]]; out_all[d] = out_all[days[0]]; continue
        else:
            if d == '0':                       # no stored observation of a new sensor is read
                if win is not None and (a.id_p0 or a.id_shrink):
                    E = win.eval_identity(-1)  # trained with the network-mean prior: 0 days -> prior
                else:                          # otherwise: mean identity of the known sensors
                    E = win.eval_identity(-1) if win is not None else idf.scpt_identity(
                        scpt_state, zdata, seen, prof0, *hist_window('0', 0), dev=dev)
                    E = E.clone(); E[hc] = E[kmask].mean(0)
            else:
                k = 0 if d == 'full' else int(d)
                lo, hi = hist_window(d, e)
                if win is not None:
                    assert win.window_steps(k, e) == (lo, hi), (win.window_steps(k, e), lo, hi)
                    E = win.eval_identity(k, e)
                else:
                    E = idf.scpt_identity(scpt_state, zdata, seen, prof0, lo, hi, dev=dev, full=(k == 0))
            model.profile.copy_(E)
            if win is not None:
                cur['prof'] = E
            log_window(d, e, *hist_window(d, e))
        mm = test_unseen()
        record(d, e, mm)
        print(f'eval days {d}' + (f' end {e}' if len(ends) > 1 else '') + f': unseen MAE {mm[0]:.3f}', flush=True)
    dump()


if __name__ == '__main__':
    main()
