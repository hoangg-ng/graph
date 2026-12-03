"""2026-12-01: main comparison on unseen sensors, published forecasters under one protocol.
Protocol (same as the slim-MAGE study): PEMS04 / PEMS08, data_w288 split, 12 -> 12 steps, seed 0. 20 % of sensors
(rng 123) do not exist during training: their inputs are zeroed (a dead sensor) and they are excluded from the loss
and model selection. At test time their live inputs are given. A new sensor additionally has its last k training days
(k = 1, 3, 7; 'full' = whole training span) to set up its node-specific parameters:
  transductive models (node embeddings / node vectors): the unseen rows start from the known sensors' mean and are
  fitted on the k days with everything else frozen (chronological 80/20 split of the k days' forecast origins, early
  stopping on the last 20 %, at most 400 steps). 'k=0' = mean row, no fitting.
  inductive models (no node parameters): nothing to fit; the same number in every column.
Models
  stid      STID (Shao et al., CIKM 2022): node, time-of-day and day-of-week embeddings + MLP encoder
  gwnet     Graph WaveNet (Wu et al., IJCAI 2019), adaptive graph only (node vectors), reimpl.GWNet
  agcrn     AGCRN (Bai et al., NeurIPS 2020), node embeddings generate graph and weights, reimpl.AGCRN
  gwnet_road  Graph WaveNet with the road graph only (forward / backward transition matrices), no node parameters
  ignnk     the same road-graph Graph WaveNet trained IGNNK-style (Wu et al., AAAI 2021): every step a random 20 % of
            the known sensors is zeroed and must still be forecast, so the model learns to forecast a sensor from its
            neighbours (kriging for forecasting)
  ignnk_orig  IGNNK architecture (2026-12-01): three diffusion graph convolutions over the sensors with the 12 input
            steps as features (hidden 100, K = 2 forward and backward hops, Gaussian-kernel distance graph,
            residual on layer 2); each step a random U(0.1, 0.5) share of the known sensors is zeroed
  frigate   Frigate-style (Gupta et al., KDD 2023): per-sensor LSTM over the input, Lipschitz positional embedding
            (distance to 16 random anchor sets on the road graph) instead of a node embedding, 2 layers of gated
            message passing along road edges with distance / direction edge features, MLP head
  utrans    U-Trans (Zhang et al. 2026): STAEformer whose spatial attention is the uniform network mean, with the
            learned adaptive embedding (T x N x 80); transductive, unseen rows fitted on the k days
  utrans_noid  the same U-Trans backbone with no identity (adaptive embedding removed)
  ext:<name>  a published unseen-sensor method in others/unseen/<name>.py (interface in others/unseen/README.md)
Inductive models also report 'krig': the unseen sensors' live inputs zeroed at test (pure kriging, 0 own data).
Metrics on the unseen sensors: masked MAE / RMSE / MAPE (train.py). Results -> results/bench/<model>_<ds>.json"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import reimpl  # noqa: E402
from train import masked_metrics  # noqa: E402


class STID(nn.Module):
    """STID official defaults: embed 32, node / tod / dow embeddings 32, 3 residual MLP layers, input length 12."""

    def __init__(self, N, L=12, H=12, d=32, layers=3):
        super().__init__()
        self.node_emb = nn.Parameter(nn.init.xavier_uniform_(torch.empty(N, d)))
        self.tod_emb = nn.Parameter(nn.init.xavier_uniform_(torch.empty(288, d)))
        self.dow_emb = nn.Parameter(nn.init.xavier_uniform_(torch.empty(7, d)))
        self.ts = nn.Conv2d(L, d, 1)
        h = 4 * d
        self.enc = nn.ModuleList(nn.Sequential(nn.Conv2d(h, h, 1), nn.ReLU(), nn.Dropout(0.15), nn.Conv2d(h, h, 1))
                                 for _ in range(layers))
        self.out = nn.Conv2d(h, H, 1)

    def forward(self, x, tod, dow):                       # x: (B, L, N) normalised flow; tod, dow: (B,) long
        B, L, N = x.shape
        ts = self.ts(x.unsqueeze(-1))                     # (B, d, N, 1)
        h = torch.cat([ts, self.node_emb.T[None, :, :, None].expand(B, -1, -1, -1),
                       self.tod_emb[tod][:, :, None, None].expand(-1, -1, N, -1),
                       self.dow_emb[dow][:, :, None, None].expand(-1, -1, N, -1)], 1)
        for blk in self.enc:
            h = h + blk(h)
        return self.out(h)[..., 0]                        # (B, H, N)


class RoadGWNet(reimpl.GWNet):
    """Graph WaveNet with fixed road-graph supports (forward and backward random-walk matrices), no node vectors."""

    def __init__(self, N, A, **kw):
        super().__init__(N, **kw)
        del self.nodevec1, self.nodevec2
        for g in self.gconv:
            g.mlp = nn.Conv2d((2 * 2 + 1) * g.mlp.in_channels // 3, g.mlp.out_channels, 1)
        Af = A / np.maximum(A.sum(1, keepdims=True), 1e-9); Ab = A.T / np.maximum(A.T.sum(1, keepdims=True), 1e-9)
        self.register_buffer('Af', torch.tensor(Af, dtype=torch.float32))
        self.register_buffer('Ab', torch.tensor(Ab, dtype=torch.float32))

    def forward(self, x):
        if x.size(3) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(3), 0, 0, 0))
        x = self.start_conv(x)
        skip, sup = 0, [self.Af, self.Ab]
        for i in range(self.blocks * self.layers):
            res = x
            x = torch.tanh(self.filter_convs[i](res)) * torch.sigmoid(self.gate_convs[i](res))
            s = self.skip_convs[i](x)
            skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            x = self.gconv[i](x, sup)
            x = self.bn[i](x + res[:, :, :, -x.size(3):])
        return self.end_conv_2(F.relu(self.end_conv_1(F.relu(skip))))


class DGCN(nn.Module):
    """Diffusion graph convolution (IGNNK D_GCN): [x, P_f x, .., P_f^K x, P_b x, .., P_b^K x] -> linear."""

    def __init__(self, fin, fout, K):
        super().__init__(); self.K = K; self.lin = nn.Linear((2 * K + 1) * fin, fout)

    def forward(self, x, sup):                            # x (B, N, F)
        out = [x]
        for P in sup:
            h = x
            for _ in range(self.K):
                h = torch.einsum('nm,bmf->bnf', P, h); out.append(h)
        return self.lin(torch.cat(out, -1))


class IGNNK(nn.Module):
    def __init__(self, W, h=12, H=12, z=100, K=2):
        super().__init__()
        Pf = W / np.maximum(W.sum(1, keepdims=True), 1e-9); Pb = W.T / np.maximum(W.T.sum(1, keepdims=True), 1e-9)
        self.register_buffer('Pf', torch.tensor(Pf, dtype=torch.float32))
        self.register_buffer('Pb', torch.tensor(Pb, dtype=torch.float32))
        self.g1, self.g2, self.g3 = DGCN(h, z, K), DGCN(z, z, K), DGCN(z, H, K)

    def forward(self, x):                                 # x (B, L, N) -> (B, H, N)
        sup = [self.Pf, self.Pb]; x = x.transpose(1, 2)
        h1 = F.relu(self.g1(x, sup)); h2 = F.relu(self.g2(h1, sup)) + h1
        return self.g3(h2, sup).transpose(1, 2)


class Frigate(nn.Module):
    def __init__(self, src, dst, efeat, pos, H=12, d=64, layers=2):
        super().__init__()
        self.register_buffer('src', src); self.register_buffer('dst', dst)
        self.register_buffer('ef', efeat); self.register_buffer('pos', pos)
        self.lstm = nn.LSTM(3, d, batch_first=True)
        self.inp = nn.Linear(d + pos.shape[1], d)
        self.gate = nn.ModuleList(nn.Linear(2 * d + efeat.shape[1], d) for _ in range(layers))
        self.msg = nn.ModuleList(nn.Linear(d + efeat.shape[1], d) for _ in range(layers))
        self.upd = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, H))

    def forward(self, x):                                 # x (B, L, N, 3)
        B, L, N, _ = x.shape
        _, (hT, _) = self.lstm(x.permute(0, 2, 1, 3).reshape(B * N, L, 3))
        h0 = hT[-1].view(B, N, -1)
        h = F.relu(self.inp(torch.cat([h0, self.pos[None].expand(B, -1, -1)], -1)))
        deg = torch.zeros(N, device=x.device).index_add_(0, self.dst, torch.ones_like(self.dst, dtype=torch.float)).clamp_min(1)
        for g, m, u in zip(self.gate, self.msg, self.upd):
            hs, hd = h[:, self.src], h[:, self.dst]
            e = self.ef[None].expand(B, -1, -1)
            msg = torch.sigmoid(g(torch.cat([hd, hs, e], -1))) * m(torch.cat([hs, e], -1))
            agg = torch.zeros_like(h).index_add_(1, self.dst, msg) / deg[None, :, None]
            h = h + F.relu(u(torch.cat([h, agg], -1)))
        return self.out(torch.cat([h, h0], -1)).transpose(1, 2)


def lipschitz(N, src, dst, cost, m=16, seed=0):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G = csr_matrix((cost, (src, dst)), shape=(N, N))
    Dm = dijkstra(G, directed=False)
    fin = np.isfinite(Dm); Dm[~fin] = Dm[fin].max() * 1.5
    rng = np.random.default_rng(seed); E = np.zeros((N, m))
    for j in range(m):
        S = rng.choice(N, 2 ** (j % 5), replace=False)
        E[:, j] = Dm[:, S].min(1)
    return torch.tensor(E / E.max(), dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)  # one of the names below or ext:<name>
    _choices = ['stid', 'gwnet', 'agcrn', 'gwnet_road', 'ignnk', 'ignnk_orig', 'frigate', 'utrans', 'utrans_noid']
    p.add_argument('--dataset', default='PEMS08')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--fit_steps', type=int, default=400)
    p.add_argument('--resume', type=int, default=1, help='1 = save a checkpoint every epoch and resume from it')
    p.add_argument('--smoke', type=int, default=0, help='>0: test run, this many batches, 1 epoch, nothing saved')
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device('cuda:0')
    z = np.load(f'{ROOT}/data_w288/{a.dataset}/his.npz')
    data = torch.from_numpy(z['data']).to(dev); mean, std = float(z['mean']), float(z['std'])
    flow = data[..., 0] * std + mean; flow = torch.where(flow.abs() < 1e-3, torch.zeros_like(flow), flow)
    idx = {k: torch.from_numpy(np.load(f'{ROOT}/data_w288/{a.dataset}/idx_{k}.npy')).to(dev) for k in ('train', 'val', 'test')}
    N, C = data.shape[1], data.shape[2]
    rng = np.random.default_rng(123); hold = np.zeros(N, bool); hold[rng.choice(N, int(round(0.2 * N)), replace=False)] = True
    hc = torch.from_numpy(np.where(hold)[0]).to(dev); kc = torch.from_numpy(np.where(~hold)[0]).to(dev)
    live = torch.ones(N, device=dev); live[hc] = 0                        # training: unseen sensors do not exist yet
    xo, yo = torch.arange(-11, 1, device=dev), torch.arange(1, 13, device=dev)
    e = pd.read_csv(f'{ROOT}/raw/ASTGNN/data/{a.dataset}/{a.dataset}.csv')
    A = np.zeros((N, N)); A[e.iloc[:, 0].values, e.iloc[:, 1].values] = 1
    es, ed, ec = e.iloc[:, 0].values.astype(int), e.iloc[:, 1].values.astype(int), e.iloc[:, 2].values.astype(float)

    sched, clip, patience, node_param, ext = None, None, None, None, None
    if a.model.startswith('ext:'):
        import importlib
        mod = importlib.import_module('unseen.' + a.model[4:])
        ctx = dict(N=N, C=C, A=A, es=es, ed=ed, ec=ec, hold=hold, data=data, flow=flow, mean=mean, std=std,
                   t_end=int(idx['train'][-1]) + 1, idx_train=idx['train'], dev=dev, seed=a.seed)
        model = ext = mod.Model(ctx).to(dev)
        T_ = dict(lr=1e-3, wd=0.0, bs=64, epochs=100, patience=20, clip=None); T_.update(getattr(mod, 'TRAIN', {}))
        opt = torch.optim.Adam(model.parameters(), lr=T_['lr'], weight_decay=T_['wd'])
        bs, epochs, patience, clip = T_['bs'], T_['epochs'], T_['patience'], T_['clip']
        node_param = getattr(mod, 'NODE_PARAMS', None)     # transductive plug-in: per-sensor rows fitted on k days

        def run(x):
            return model(x) * std + mean
    elif a.model == 'stid':
        model = STID(N).to(dev); node_param = 'node_emb'
        opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 50, 80], 0.5); bs, epochs = 32, 100

        def run(x):
            tod = (x[:, -1, 0, C - 2] * 288).round().long().clamp(0, 287); dow = (x[:, -1, 0, C - 1] * 7).round().long() % 7
            return model(x[..., 0], tod, dow) * std + mean
    elif a.model == 'agcrn':
        emb = {'PEMS04': 10, 'PEMS08': 2}[a.dataset]
        model = reimpl.AGCRN(N, input_dim=1, hidden=64, horizon=12, num_layers=2, embed_dim=emb, cheb_k=2).to(dev)
        node_param = 'node_embeddings'; opt = torch.optim.Adam(model.parameters(), lr=3e-3); bs, epochs, patience = 64, 100, 15

        def run(x):
            return model(x[..., :1]) * std + mean
    elif a.model == 'ignnk_orig':
        sig = ec.std(); W = np.zeros((N, N)); W[es, ed] = np.exp(-(ec / sig) ** 2); W = np.maximum(W, W.T)
        model = IGNNK(W).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3); bs, epochs, patience = 64, 200, 20

        def run(x):
            return model(x[..., 0]) * std + mean
    elif a.model == 'frigate':
        src = np.concatenate([es, ed]); dst = np.concatenate([ed, es])
        ef = np.stack([np.concatenate([ec, ec]) / ec.max(), np.r_[np.ones(len(es)), -np.ones(len(es))]], 1)
        model = Frigate(torch.tensor(src, device=dev), torch.tensor(dst, device=dev),
                        torch.tensor(ef, dtype=torch.float32, device=dev), lipschitz(N, es, ed, ec).to(dev)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4); bs, epochs, patience, clip = 64, 200, 20, 5

        def run(x):
            return model(torch.stack([x[..., 0], x[..., C - 2], x[..., C - 1]], -1)) * std + mean
    elif a.model in ('utrans', 'utrans_noid'):
        import reimpl2
        model = reimpl2.STAEformer(N, identity='learned' if a.model == 'utrans' else 'none').to(dev)
        model.fixed = 'mean'; model.mean_mask = torch.from_numpy(~hold).to(dev)
        node_param = 'adaptive_embedding' if a.model == 'utrans' else None
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0015)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [25, 45, 65], 0.1); bs, epochs, patience = 16, 70, 30

        def run(x):
            return model(torch.stack([x[..., 0], x[..., C - 2], x[..., C - 1] * 7], -1)) * std + mean
    else:
        model = (reimpl.GWNet(N, in_dim=2, out_dim=12) if a.model == 'gwnet' else RoadGWNet(N, A, in_dim=2, out_dim=12)).to(dev)
        node_param = 'nodevec' if a.model == 'gwnet' else None
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4); bs, epochs, clip = 64, 100, 5

        def run(x):
            inp = torch.stack([x[..., 0], x[..., C - 2]], 1).transpose(2, 3)
            return model(F.pad(inp, (1, 0, 0, 0)))[..., 0] * std + mean
    epochs = a.epochs or epochs
    print(f'{a.model} {a.dataset} params {sum(p_.numel() for p_ in model.parameters())}', flush=True)

    def batch(ix, mask=None):
        x = data[ix[:, None] + xo].clone()
        m = live if mask is None else mask
        x[..., 0] = x[..., 0] * m + (1 - m) * (-mean / std)              # dead sensor: raw flow 0
        return x, flow[ix[:, None] + yo]

    def predict(split, mask_all=False):
        model.eval(); P, Y = [], []
        with torch.no_grad():
            for ix in idx[split].split(64):
                x, y = batch(ix, live if mask_all else torch.ones(N, device=dev)); P.append(run(x)); Y.append(y)
        return torch.cat(P), torch.cat(Y)

    best, state, wait, t0, ep0 = 1e9, None, 0, time.time(), 0
    if a.smoke:
        epochs, a.resume = 1, 0
        idx = {k: v[:a.smoke * bs] for k, v in idx.items()}
    ck = f'{HERE}/results/bench/ckpt/{a.model.replace("ext:", "")}_{a.dataset}_s{a.seed}.pt'
    if a.resume and os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c['model']); opt.load_state_dict(c['opt'])
        if sched and c['sched']:
            sched.load_state_dict(c['sched'])
        best, state, wait, ep0 = c['best'], c['state'], c['wait'], c['ep'] + 1
        print(f'resumed from epoch {ep0} (best {best:.3f}, wait {wait})', flush=True)
    stop, ep = bool(patience) and wait >= patience, ep0 - 1
    for ep in range(ep0, ep0 if stop else epochs):
        model.train(); L = []
        for ix in idx['train'][torch.randperm(len(idx['train']), device=dev)].split(bs):
            m = live
            if a.model == 'ignnk':                                         # random 20 % of known sensors also zeroed
                m = live * (torch.rand(N, device=dev) > 0.2).float()
            elif ext is not None and hasattr(ext, 'train_mask'):
                m = ext.train_mask(live)
            elif a.model == 'ignnk_orig':                                  # IGNNK: random U(0.1, 0.5) share zeroed
                m = live * (torch.rand(N, device=dev) > 0.1 + 0.4 * torch.rand(1, device=dev)).float()
            x, y = batch(ix, m)
            out = run(x)
            sel = kc
            loss = masked_metrics(out[..., sel], y[..., sel])[0]
            if ext is not None and hasattr(ext, 'extra_loss'):
                loss = loss + ext.extra_loss()
            opt.zero_grad(); loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); L.append(loss.item())
        if sched:
            sched.step()
        P, Y = predict('val', mask_all=True); v = masked_metrics(P[..., kc], Y[..., kc])[0].item()
        if v < best:
            best, wait, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
        print(f'ep {ep + 1} train {np.mean(L):.3f} val {v:.3f} best {best:.3f} {(time.time() - t0) / (ep + 1 - ep0):.1f}s/ep', flush=True)
        if a.resume:
            os.makedirs(os.path.dirname(ck), exist_ok=True)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict() if sched else None,
                            best=best, state=state, wait=wait, ep=ep), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
        if patience and wait >= patience:
            break
    model.load_state_dict(state)

    def unseen_metrics(krig=False):
        P, Y = predict('test', mask_all=krig)
        return [v.item() for v in masked_metrics(P[..., hc], Y[..., hc])], masked_metrics(P[..., kc], Y[..., kc])[0].item()

    res, t_end = {}, int(idx['train'][-1]) + 1
    if ext is not None and hasattr(ext, 'set_unseen_days'):            # method uses the new sensor's own k days
        for d in ('0', '1', '3', '7', 'full'):
            ext.set_unseen_days(d); m, seen = unseen_metrics(); res[d] = m
            print(f'days {d}: unseen MAE {m[0]:.3f} RMSE {m[1]:.3f} MAPE {m[2]:.2f}', flush=True)
        ext.set_unseen_days('0'); res['krig'] = unseen_metrics(krig=True)[0]
    elif node_param is None:
        m, seen = unseen_metrics()
        res = {d: m for d in ('0', '1', '3', '7', 'full')}
        res['krig'] = unseen_metrics(krig=True)[0]
    else:
        params = ([model.nodevec1, model.nodevec2] if node_param == 'nodevec' else
                  [getattr(model, n_) for n_ in node_param] if isinstance(node_param, (list, tuple)) else [getattr(model, node_param)])
        rows = lambda P_: P_[:, hc] if P_.shape[0] != N else P_[hc]           # nodevec2 is (10, N)
        st0 = {k: t.clone() for k, t in model.state_dict().items()}
        for d in ('0', '1', '3', '7', 'full'):
            model.load_state_dict(st0)
            with torch.no_grad():
                for P_ in params:
                    if P_.shape[0] == N:
                        P_[hc] = P_[kc].mean(0)
                    else:
                        P_[:, hc] = P_[:, kc].mean(1, keepdim=True)
            if d != '0':
                lo = 0 if d == 'full' else t_end - int(d) * 288
                ixs = idx['train'][(idx['train'] - 11 >= lo) & (idx['train'] + 12 < t_end)]
                ntr = int(0.8 * len(ixs)); tr_ix, va_ix = ixs[:ntr], ixs[ntr:]
                for p_ in model.parameters():
                    p_.requires_grad_(False)
                for P_ in params:
                    P_.requires_grad_(True)
                o2 = torch.optim.Adam(params, lr=1e-2); g2 = torch.Generator().manual_seed(a.seed)
                masks = [torch.zeros_like(P_) for P_ in params]
                for mk, P_ in zip(masks, params):
                    if P_.shape[0] == N:
                        mk[hc] = 1
                    else:
                        mk[:, hc] = 1
                full_mask = torch.ones(N, device=dev)

                def fit_val():
                    with torch.no_grad():
                        P2, Y2 = [], []
                        for ix in va_ix.split(64):
                            x, y = batch(ix, full_mask); P2.append(run(x)); Y2.append(y)
                        return masked_metrics(torch.cat(P2)[..., hc], torch.cat(Y2)[..., hc])[0].item()
                model.eval(); bv, bst, w2 = fit_val(), [P_.detach().clone() for P_ in params], 0
                for step in range(a.fit_steps):
                    ix = tr_ix[torch.randint(0, len(tr_ix), (min(32, len(tr_ix)),), generator=g2).to(dev)]
                    x, y = batch(ix, full_mask)
                    l2 = masked_metrics(run(x)[..., hc], y[..., hc])[0]
                    if ext is not None and hasattr(ext, 'fit_loss'):              # method's own regulariser on new rows
                        l2 = l2 + ext.fit_loss(hc)
                    o2.zero_grad(set_to_none=True); l2.backward()
                    for mk, P_ in zip(masks, params):
                        P_.grad.mul_(mk)
                    o2.step()
                    if step % 20 == 19:
                        v2 = fit_val()
                        if v2 < bv:
                            bv, bst, w2 = v2, [P_.detach().clone() for P_ in params], 0
                        else:
                            w2 += 1
                            if w2 >= 5:
                                break
                with torch.no_grad():
                    for P_, b_ in zip(params, bst):
                        P_.copy_(b_)
            m, seen = unseen_metrics()
            res[d] = m
            print(f'days {d}: unseen MAE {m[0]:.3f} RMSE {m[1]:.3f} MAPE {m[2]:.2f}', flush=True)
    if a.smoke:
        print('smoke unseen', {d: round(v[0], 3) for d, v in res.items()}, flush=True)
        return
    os.makedirs(f'{HERE}/results/bench', exist_ok=True)
    a.model = a.model.replace('ext:', '')
    json.dump(dict(model=a.model, dataset=a.dataset, seed=a.seed, best_val=best, epochs_run=ep + 1, seen_mae=seen,
                   unseen=res, metrics=['mae', 'rmse', 'mape']), open(f'{HERE}/results/bench/{a.model}_{a.dataset}.json', 'w'))
    print('unseen', {d: round(v[0], 3) for d, v in res.items()}, flush=True)


if __name__ == '__main__':
    main()
