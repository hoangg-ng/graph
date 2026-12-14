"""2026-12-10 (Jiwon): STAEformer comparison of main (README "Same idea in a second backbone", others/run_newsensor.py
stage 4: train_other2.py --model staeformer --mixing mean --epochs 80 --holdout 0.2, identity none / enc / enc with
--enc_episodes 0) under protocol v2 (PROTOCOL_V2.md), so it can sit next to slim / full MAGE v2.

Kept from main (method and comparison settings): reimpl2.STAEformer (official PEMS configuration), network-mean
spatial mixing (U-Trans style), the trained history encoder with cold-start episodes and its full-history-only
ablation, Adam 1e-3, weight decay 0.0015, MultiStepLR [25, 45, 65] x 0.1, batch 16, 80 epochs, patience 30, masked MAE
loss on seen sensors, model selection on seen-sensor validation MAE.

Changed to protocol v2 (same as train.py --data_dir data_v2):
  * data: protocol.load_v2 (raw data, normalisation from the seen sensors x training period of each draw, target-based
    split, labels = raw flow); history-encoder day features from the seen sensors only (network mean and
    standardisation), day grid = protocol.day_grid (complete days before the anchor);
  * draws 123 / 124 / 125 (protocol.holdout_mask, = slim / full MAGE v2), seed 0;
  * network mean: training and validation = seen sensors (main: validation averaged every sensor), test = every sensor;
  * evaluation: unseen sensors get the common window protocol.history_days(k, e) for k = 1, 3, 7 and e = 0..6, 0 days =
    no history, full = every complete training day; results per end and averaged over the ends (train.py format:
    unseen_all, unseen_all_ends, unseen_all_avg; [MAE, RMSE, MAPE], zero targets masked).
Configurations (--config): none = no identity; enc = history encoder + cold-start episodes; enc_full = same encoder,
full histories only while training (enc_episodes 0).
usage: python stae_v2.py --dataset PEMS08 --config enc --hold_seed 123 --out results_stae_v2/PEMS08_enc_h123_s0.json
       [--leak_test 1] [--max_batches n --epochs n] (smoke)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import reimpl2  # noqa: E402
import id_features  # noqa: E402
import protocol  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--dataset', default='PEMS08')
p.add_argument('--config', required=True, choices=['none', 'enc', 'enc_full'])
p.add_argument('--hold_seed', type=int, default=123)
p.add_argument('--holdout', type=float, default=0.2)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=80)
p.add_argument('--patience', type=int, default=30)
p.add_argument('--max_batches', type=int, default=0, help='smoke: batches per epoch')
p.add_argument('--data_dir', default='data_v2')
p.add_argument('--hist_ends', default='0,1,2,3,4,5,6')
p.add_argument('--leak_test', type=int, default=0, help='check: unseen readings before the test inputs -> noise')
p.add_argument('--device', default='cuda:0')
p.add_argument('--out', required=True)
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = torch.device(a.device)
protocol.set_seed(a.seed)
t_start = time.time()

L = protocol.load_v2(a.data_dir, a.dataset, a.holdout, a.hold_seed)
zdata, hold = L['data'], L['hold']
T, N, C = zdata.shape
mean, std = float(L['mean'][0]), float(L['std'][0])
flow_np = np.nan_to_num(L['flow'])
b1 = int(L['meta']['b1'])
if a.leak_test:                                       # same check as train.py --leak_test
    te0 = int(L['idx_test'][0]) - 11
    hcn = np.where(hold)[0]
    nz = torch.randn(te0, len(hcn), generator=torch.Generator().manual_seed(999)).numpy()
    zdata = zdata.copy(); zdata[:te0, hcn, 0] = nz
    flow_np = flow_np.copy(); flow_np[:te0, hcn] = nz * std + mean
    print(f'leak_test: unseen readings before t={te0} replaced by noise', flush=True)
data = torch.from_numpy(zdata).to(dev)
flow = torch.from_numpy(flow_np.astype(np.float32)).to(dev)
idx = {k: torch.from_numpy(L[f'idx_{k}']).long().to(dev) for k in ('train', 'val', 'test')}
xo, yo = torch.arange(-11, 1, device=dev), torch.arange(1, 13, device=dev)
seen = torch.from_numpy(np.where(~hold)[0]).to(dev); unseen = torch.from_numpy(np.where(hold)[0]).to(dev)

identity = 'none' if a.config == 'none' else 'enc'
dayf, day_dow = None, None
s0, D, anchor = protocol.day_grid(zdata[:, 0, -2], b1, 288)
if identity == 'enc':
    # main: id_features.day_features('rel', ...) over the training span; v2: the training period ends at b1, the day grid
    # (complete days before the anchor) is protocol.day_grid's, network mean and standardisation from seen sensors
    dayf = id_features.day_features('rel', zdata, b1, ~hold, mean, std)
    assert (dayf['s0'], dayf['D']) == (s0, D), (dayf['s0'], dayf['D'], s0, D)
    day_dow = torch.from_numpy(np.rint(zdata[s0:s0 + D * 288:288, 0, -1] * 7) % 7)
model = reimpl2.STAEformer(N, identity=identity, day_feats=dayf, day_dow=day_dow).to(dev)
model.enc_episodes = a.config == 'enc'
model.fixed = 'mean'
model.mean_mask = torch.from_numpy(~hold).to(dev)
n_params = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0015)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [25, 45, 65], 0.1)
BS = 16


def run(x):
    inp = torch.stack([x[..., 0], x[..., C - 2], (x[..., C - 1] * 7).round()], -1)   # flow, tod, dow index
    return model(inp) * std + mean


def batch(ix):
    return data[ix[:, None] + xo], flow[ix[:, None] + yo]


def masked_metrics(P, Y):                             # = train.py masked_metrics (zero targets are missing)
    m = (Y != 0).float(); m = m / m.mean()
    err = (P - Y).abs() * m
    mape = torch.where(Y != 0, err / Y.abs().clamp_min(1e-6), torch.zeros_like(err)).mean() * 100
    return [err.mean().item(), ((((P - Y) ** 2) * m).mean().sqrt()).item(), mape.item()]


EVAL_BS = [64]                                        # main's evaluation batch; halved on CUDA OOM (2026-12-11: PEMS07,
                                                      # N = 883, does not fit 64 on a 24 GB GPU). Eval mode, no grad:
                                                      # the batch size does not change the predictions.


def predict(split, scope):
    model.eval(); model.mean_scope = scope
    while True:
        P, Y = [], []
        try:
            with torch.no_grad():
                for ix in idx[split].split(EVAL_BS[0]):
                    x, y = batch(ix); P.append(run(x)); Y.append(y)
            return torch.cat(P), torch.cat(Y)
        except torch.OutOfMemoryError:
            if EVAL_BS[0] == 1:
                raise
            del P, Y; torch.cuda.empty_cache()
            EVAL_BS[0] //= 2
            print(f'eval OOM -> eval batch {EVAL_BS[0]}', flush=True)


best, best_state, wait, log, ep_times = float('inf'), None, 0, [], []
for ep in range(a.epochs):
    model.train(); model.mean_scope = 'seen'; Ls = []; t0 = time.time()
    for i, ix in enumerate(idx['train'][torch.randperm(len(idx['train']), device=dev)].split(BS)):
        if a.max_batches and i >= a.max_batches:
            break
        x, y = batch(ix)
        out, y = run(x)[..., seen], y[..., seen]
        m = (y != 0).float(); m = m / m.mean()
        loss = ((out - y).abs() * m).mean()
        opt.zero_grad(); loss.backward(); opt.step(); Ls.append(loss.item())
    sched.step()
    Pv, Yv = predict('val', 'seen')                   # v2: validation never averages the held-out sensors
    v = masked_metrics(Pv[..., seen], Yv[..., seen])[0]
    ep_times.append(time.time() - t0)
    log.append((ep + 1, float(np.mean(Ls)), v))
    if v < best:
        best, wait, best_state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
    else:
        wait += 1
    print(f'ep {ep + 1} train {np.mean(Ls):.3f} val {v:.3f} best {best:.3f} {ep_times[-1]:.1f}s', flush=True)
    if a.patience and wait >= a.patience:
        break
train_s = time.time() - t_start
model.load_state_dict(best_state)
ck = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'ckpt', os.path.basename(a.out).replace('.json', '.pt'))
os.makedirs(os.path.dirname(ck), exist_ok=True)
protocol.save_torch(dict(state=best_state, args=vars(a)), ck)

# ---------------------------------------------------------------- test (new sensors are live: mean over every sensor)
t_eval = time.time()


def test_with(days):                                  # days: None (no identity) or (d0, d1) day indices for unseen
    if identity == 'enc':
        m = torch.ones(D, N, dtype=torch.bool, device=dev)
        m[:, unseen] = False
        if days is not None:
            m[days[0]:days[1], unseen] = True
        model.ev_mask = m
    P, Y = predict('test', 'all')
    return masked_metrics(P[..., unseen], Y[..., unseen]), masked_metrics(P[..., seen], Y[..., seen])


ends = [int(e) for e in a.hist_ends.split(',')]
out_all, ends_out, windows = {}, {}, {}
seen_mae = None
for d in ['0', '1', '3', '7', 'full']:
    for e in (ends if d in ('1', '3', '7') else [ends[0]]):
        if d == '0':
            days = (0, 0)
        elif d == 'full':
            days = protocol.history_days('full', 0, D)
        else:
            days = protocol.history_days(int(d), e, D)
        if days[0] < 0:
            continue
        um, sm = test_with(days)
        lo, hi = protocol.history_window('full' if d == 'full' else int(d), e, s0, D, 288)
        windows[f'{d}@{e}'] = [int(lo), int(hi)]
        if e == ends[0]:
            out_all[d] = um
        else:
            ends_out.setdefault(str(e), {})[d] = um
        if d == 'full':
            seen_mae = sm[0]
        print(f'days {d} end {e}: unseen MAE {um[0]:.3f}', flush=True)
by = {str(ends[0]): out_all, **ends_out}
avg = {d: [float(np.mean([by[str(e)][d][i] for e in ends if d in by.get(str(e), {})])) for i in range(3)] for d in out_all}
res = dict(model='staeformer', mixing='mean', config=a.config, identity=identity, enc_episodes=a.config == 'enc',
           dataset=a.dataset, seed=a.seed, hold_seed=a.hold_seed, protocol='v2', val_mean='seen', test_mean='all',
           seq_len=12, horizon=12, epochs_run=len(log), max_epochs=a.epochs, best_val_mae=best, log=log,
           train_s_per_epoch=float(np.mean(ep_times)), train_total_s=train_s, eval_s=time.time() - t_eval, params=n_params,
           unseen_all=out_all, unseen_all_ends=by, unseen_all_avg=avg, seen_mae_test_full=seen_mae,
           history_windows=windows, day_grid=dict(s0=s0, D=D, anchor=anchor),
           split=protocol.split_record(hold, a.holdout, a.hold_seed),
           norm=dict(mean=L['mean'].tolist(), std=L['std'].tolist(), nodes='seen', period=[0, b1]),
           eval_batch=EVAL_BS[0], leak_test=a.leak_test, git=protocol.git_commit(),
           gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
           peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else 0)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
protocol.dump_json(res, a.out, indent=1)
print('DONE', json.dumps({k: [round(v[0], 3)] for k, v in avg.items()}), flush=True)
