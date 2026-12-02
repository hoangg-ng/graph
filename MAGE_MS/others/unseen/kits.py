"""KITS (Xu et al., "KITS: Inductive Spatio-Temporal Kriging with Increment Training Strategy", AAAI 2025,
arXiv 2311.02565; official code github.com/Sam1224/KITS), reimplemented as a plug-in for others/bench_unseen.py.

Reimplemented from the official code (files cited as [kits.py] = lib/nn/models/kits.py, [conv] =
lib/nn/layers/spatial_conv.py, [filler] = lib/fillers/gcn_cyc_virtual_filler.py, [train] = train.py,
[cfg] = config/kits/*_point.yaml, [pems07] = lib/datasets/pems07.py):

Graph [pems07 get_similarity, train]: directed edge list -> dist matrix (inf off-edge), sigma = std of the finite
  distances, A_ij = exp(-(d_ij / sigma)^2), entries < 0.1 zeroed (adj_threshold 0.1), diagonal 0. Supports
  [conv compute_support]: forward A / rowsum(A), backward A^T / rowsum(A^T).
Backbone [kits.py impute]: fc_1 Linear(1, 64) + ReLU per entry; 3 STGC layers, each = temporal concat of steps
  t-1, t, t+1 (F.unfold kernel 3, zero padding, m = 1) -> SpatialConvOrderK(order 1, forward + backward supports,
  include_self = False, i.e. A^- without self loops; here True, deviation 9) -> 1x1 conv -> ReLU; reference-based feature fusion (RFF)
  between STGC 2 and 3, fused with `smooth` Linear(128, 64) + ReLU; fc_2 Linear(64, 1) per entry.
RFF [kits.py impute]: per (sample, step), rescaled cosine similarity (cos + 1) / 2 of the layer-2 features; every
  unobserved entry takes the features of its most similar observed node, every observed entry those of its most
  similar unobserved node, each scaled by the similarity score; concat with own features -> smooth.
Increment training [filler training_step, kits.py forward]: training graph = observed nodes only; per batch,
  ratio r = n_obs / N, dynamic ratio r + 0.2 u, N_v = int(n_obs / (r + 0.2 u)) - n_obs virtual nodes with zero input
  and mask 0 are appended. Each virtual node i: pick a random existing entry (observed or earlier virtual), connect
  it and each of that entry's 1-hop neighbours with prob p ~ U[0, 1] (p drawn per virtual node), each edge
  forward / backward / both uniformly; virtual edge weights ~ U[0, 1) (torch.rand), observed block = original A.
  A new graph every training batch. At test the virtual nodes are gone and the full graph (with the unseen sensors)
  is used.
Node-aware cycle regulation [kits.py forward, filler]: stage 1 X^ = KM(X, M); pseudo target X~ = where(M, X, X^)
  (not detached, as in the code); stage 2 X^c = KM(X^ * (1 - M), 1 - M); loss = MAE(X^, X, M) + 1 * MAE(X^c, X~, all).
Hyperparameters [train, cfg]: d_hidden 64, Adam lr 2e-4, weight decay 0, batch 32, grad-norm clip 1.0, max 300
  epochs of 160 batches, early-stopping patience 50 epochs on val MAE, no adjacency dropout and default init
  (use_adj_drop / use_init default False), no whitening (the KITS filler overrides it).

Adaptation to 12 -> 12 forecasting and our harness (the deviations):
 1. Forecast head: KITS outputs a value per input step (kriging the current window). We keep the whole KITS model
    and its per-step head fc_2 (reconstruction X^ of the 12 input steps) and add one head Linear(12 * 64 -> 12) on
    each node's final STGC features (all 12 steps) giving the next-12-step forecast Y^. Imputing the future as the
    last 12 steps of a 24-step window was rejected: the receptive field of 3 STGC layers is +-3 steps, so horizons
    4..12 would see no input.
 2. Loss: harness loss MAE(Y^, Y) on the known sensors (raw units; plays KITS's stage-1 loss for the forecast)
    + KITS stage-1 kriging loss MAE(X^, X, M) on the input window (needed so X^ are meaningful pseudo inputs for
    the cycle) + lambda = 1 * cycle loss on all nodes incl. virtual ones, applied to both outputs:
    MAE(X^c, where(M, X, X^)) + MAE(Y^c, where(M_y, Y, Y^)). Extra terms are computed in standardised units and
    multiplied by std so that they are on the harness's raw-unit scale (KITS weights its two terms 1 : 1 in scaled
    units; multiplying by std keeps that 1 : 1 ratio).
 3. The cycle forecast term needs the known sensors' true future inside the model, which the harness does not
    pass to forward(); during training the batch origin is recovered from the input itself (time-of-day /
    day-of-week key of the last step, then exact match of the known sensors' last-step flow among the training
    origins with that key) and the target is read from ctx['flow'] (training period only, known sensors only).
    If no exact match is found the stage-1 forecast is used as the pseudo target for that sample.
 4. Mask: KITS's entry mask (observed and not missing) = raw flow != 0 (KITS PEMS07 also treats 0 as missing);
    masked inputs are set to 0 in standardised space as in KITS's ImputationDataset. A dead / unseen sensor is
    therefore an unobserved node: in the 'krig' test it is kriged exactly as in KITS; in the main test its live
    inputs make it observed.
 5. Input features: flow only (d_in = 1, as KITS); time-of-day / day-of-week channels unused.
 6. Scaling: harness z-score (KITS uses min-max 0..1500 for PEMS07, z-score for METR-LA / PEMS-BAY).
 7. Schedule: the harness has no LR scheduler, so lr is constant 2e-4 (KITS: cosine annealing 2e-4 -> 1e-4 over
    300 epochs). Epoch budget converted by optimisation steps: 300 x 160 = 48k steps ~ 145 of our epochs
    (~330 batches of 32 per epoch) -> epochs 150; patience 50 x 160 = 8k steps ~ 25 epochs.
 8. Virtual node count: our known ratio is 0.8, so int(n_obs / (0.8 + 0.2 u)) - n_obs can be 0 when u -> 1, which
    trips an assert in the official code (never reached there at ratio 0.5); we clamp N_v >= 1.
 9. Self loops ON (SELF_LOOP = True): the official model uses include_self = False (A^-, no self loops), which is
    right for kriging (the target's own value is not an input) but here a sensor's own 12-step history must reach
    its own forecast. With include_self = False the model does not learn to forecast (diagnostic on PEMS08, GPU 6, one
    epoch = 330 steps, val MAE on known sensors, raw units, forecast loss only: 93.3 without self loops vs 26.7
    with; full KITS loss: 95.4 vs 31.2; the full 19-epoch run without self loops was still at 82.9). It is not the
    learning rate (lr 1e-3: 93.2), not the extra losses (forecast loss only: 93.3), not isolation (connected
    sensors 85.0, isolated 123.5; threshold 0, no isolated sensor: 87.1). Using the self term (the [x] block of
    SpatialConvOrderK, include_self = True) is the 'w/ self-loop' variant of the paper's own self-loop ablation.
    With self loops a dead / unseen sensor's own input is 0 with mask 0, so kriging (the 'krig' run) is unaffected
    in kind.
Kept as in the official code although costly here: with sigma = std(edge distances) and threshold 0.1 only 61 %
(PEMS04) / 50 % (PEMS08) of the road edges survive (PEMS08: 34 of 136 known sensors isolated in the training
graph); with self loops an isolated sensor still forecasts from its own input. Switch: ADJ_THRESHOLD.
No learnable per-sensor parameters; no per-sensor history features, so set_unseen_days is not defined.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = dict(lr=2e-4, wd=0.0, bs=32, epochs=150, patience=25, clip=1.0)
EPS = 1e-8
ADJ_THRESHOLD = 0.1   # official adj_threshold; on PEMS04 / PEMS08 it removes 39 % / 50 % of the road edges
SELF_LOOP = True      # deviation 9: official include_self=False (A^-); True = the paper's 'w/ self-loop' variant


def supports(adj):                                        # [conv compute_support]
    fwd = adj / (adj.sum(1, keepdim=True) + EPS)
    bwd = adj.T / (adj.T.sum(1, keepdim=True) + EPS)
    return fwd, bwd


class SpatialConv(nn.Module):
    """SpatialConvOrderK(order=1, support_len=2, include_self=SELF_LOOP): 1x1 conv over [(x,) A_f x, A_b x]."""

    def __init__(self, c_in, c_out):
        super().__init__(); self.mlp = nn.Conv2d((2 + SELF_LOOP) * c_in, c_out, 1)

    def forward(self, x, sup):                            # x (b, c, n, s)
        return self.mlp(torch.cat(([x] if SELF_LOOP else []) + [torch.einsum('bcvl,wv->bcwl', x, a) for a in sup], 1))


def tcat(h, t=3):
    """F.unfold(kernel (3, n), padding (1, 0)) + reshape of the official code: channel = d * 3 + offset."""
    b, d, n, s = h.shape
    hp = F.pad(h, (t // 2, t // 2))
    return torch.stack([hp[..., k:k + s] for k in range(t)], 2).reshape(b, d * t, n, s)


class Model(nn.Module):
    def __init__(self, ctx, d=64, L=12, H=12):
        super().__init__()
        N, C = ctx['N'], ctx['C']
        self.N, self.C, self.mean, self.std = N, C, float(ctx['mean']), float(ctx['std'])
        dev = ctx['dev']
        # ---- KITS graph: thresholded Gaussian kernel of road distances, directed, no self loops
        es, ed, ec = np.asarray(ctx['es']), np.asarray(ctx['ed']), np.asarray(ctx['ec'], float)
        dist = np.full((N, N), np.inf); dist[es, ed] = ec
        sigma = dist[np.isfinite(dist)].std()
        W = np.exp(-np.square(dist / sigma)); W[W < ADJ_THRESHOLD] = 0.; np.fill_diagonal(W, 0.)
        self.register_buffer('W', torch.tensor(W, dtype=torch.float32))
        hold = np.asarray(ctx['hold'])
        kc = np.where(~hold)[0]
        self.register_buffer('kc', torch.tensor(kc, dtype=torch.long))
        self.ratio = len(kc) / N
        Wk = W[np.ix_(kc, kc)]                            # training graph: observed (known) sensors only
        self.obs_neighbors = [sorted(set(np.nonzero(Wk[i])[0].tolist()) | set(np.nonzero(Wk[:, i])[0].tolist()))
                              for i in range(len(kc))]
        self.rng = random.Random(ctx['seed']); self.nrng = np.random.default_rng(ctx['seed'])
        # ---- KITS model
        self.fc_1 = nn.Linear(1, d)
        self.gcn_1, self.gcn_2, self.gcn_3 = (SpatialConv(3 * d, d) for _ in range(3))
        self.smooth = nn.Linear(2 * d, d)
        self.fc_2 = nn.Linear(d, 1)                       # KITS per-step output (reconstruction of the window)
        self.head = nn.Linear(L * d, H)                   # added: next-12-step forecast (deviation 1)
        # ---- training-target lookup (deviation 3): origins of the training set keyed by (dow, tod)
        data, flow = ctx['data'], ctx['flow']
        self.data_flow, self.flow = data[..., 0], flow
        it = ctx['idx_train'].long()
        key = self._key(data[it, 0, C - 2], data[it, 0, C - 1])
        order = torch.argsort(key); ks, its = key[order], it[order]
        cnt = torch.bincount(ks, minlength=2016); mc = int(cnt.max())
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(ks), device=dev) - start[ks]
        cand = torch.full((2016, mc), -1, dtype=torch.long, device=dev); cand[ks, pos] = its
        self.register_buffer('cand', cand, persistent=False)
        self._extra = None

    @staticmethod
    def _key(tod, dow):
        return ((dow * 7).round().long() % 7) * 288 + (tod * 288).round().long().clamp(0, 287)

    # ------------------------------------------------------------------ KITS pieces
    def virtual_graph(self, n1, nv, device):
        """[kits.py forward, reset=True]: augmented adjacency with nv virtual nodes appended."""
        n2 = n1 + nv
        adj = torch.rand(n2, n2, device=device)
        adj[:n1, :n1] = self.W[self.kc][:, self.kc]
        adj = adj * (1. - torch.eye(n2, device=device))
        neighbors = [list(v) for v in self.obs_neighbors]
        rows, cols = [], []
        for i in range(n1, n2):
            e = self.rng.sample(range(len(neighbors)), 1)[0]
            nb = neighbors[e]; p = self.nrng.random()
            keep = np.where(self.nrng.random(len(nb)) < p)[0].tolist()
            ents = [e] + [nb[k] for k in keep]
            for en in ents:
                neighbors[en].append(i)
            neighbors.append(ents)
            for en in ents:
                c = self.rng.choice([0, 1, 2])            # 0 forward, 1 backward, 2 both
                if c in (0, 2):
                    rows.append(en); cols.append(i)
                if c in (1, 2):
                    rows.append(i); cols.append(en)
        m = torch.zeros(n2, n2, device=device); m[:n1, :n1] = 1
        if rows:
            m[torch.tensor(rows, device=device), torch.tensor(cols, device=device)] = 1
        return (adj * m).detach()

    def rff(self, h, mask):                               # h (b, d, n, s), mask (b, s, n) float
        b, d, n, s = h.shape
        feat = h.permute(0, 3, 2, 1).reshape(b * s, n, d)
        fm = mask.reshape(b * s, n, 1)
        qn = feat.norm(dim=2, keepdim=True)
        cos = torch.bmm(feat, feat.transpose(1, 2)) / (torch.bmm(qn, qn.transpose(1, 2)) + 1e-7)
        cos = (cos + 1.) / 2.
        s_obs, i_obs = (cos * fm).max(1)                  # per node: most similar observed node
        s_un, i_un = (cos * (1. - fm)).max(1)             # per node: most similar unobserved node
        v_unobs = torch.gather(feat, 1, i_obs[..., None].expand(-1, -1, d)) * s_obs[..., None]
        v_obs = torch.gather(feat, 1, i_un[..., None].expand(-1, -1, d)) * s_un[..., None]
        tr = v_unobs * (1. - fm) + v_obs * fm             # (bs, n, d)
        return tr.reshape(b, s, n, d).permute(0, 3, 2, 1)

    def impute(self, x, mask, sup):                       # x, mask (b, s, n); returns X^ (b, s, n), Y^ (b, H, n)
        b, s, n = x.shape
        h = F.relu(self.fc_1(x[..., None])).permute(0, 3, 2, 1)          # b d n s
        h = F.relu(self.gcn_1(tcat(h), sup))
        h = F.relu(self.gcn_2(tcat(h), sup))
        h = torch.cat([h, self.rff(h, mask)], 1)
        h = F.relu(self.smooth(h.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        h = F.relu(self.gcn_3(tcat(h), sup))                                # b d n s
        rec = self.fc_2(h.permute(0, 3, 2, 1))[..., 0]                      # b s n
        fc = self.head(h.permute(0, 2, 3, 1).reshape(b, n, -1)).transpose(1, 2)   # b H n
        return rec, fc

    # ------------------------------------------------------------------ harness interface
    def _targets(self, x):
        """Known sensors' true next-12 standardised flow and validity for a training batch (deviation 3)."""
        C, kc = self.C, self.kc
        key = self._key(x[:, -1, 0, C - 2], x[:, -1, 0, C - 1])
        cand = self.cand[key]                                               # (B, mc)
        last = self.data_flow[cand.clamp_min(0)][:, :, kc]                  # (B, mc, n1)
        dist = (last - x[:, -1, kc, 0][:, None]).abs().amax(-1)
        dist = torch.where(cand < 0, torch.full_like(dist, float('inf')), dist)
        dmin, j = dist.min(1)
        t = cand.gather(1, j[:, None])[:, 0].clamp_min(0)
        ti = t[:, None] + torch.arange(1, 13, device=x.device)
        y = self.data_flow[ti][:, :, kc]; valid = (self.flow[ti][:, :, kc] != 0) & (dmin < 1e-4)[:, None, None]
        return y, valid

    def forward(self, x):                                 # x (B, 12, N, C) -> (B, 12, N) standardised
        raw = x[..., 0] * self.std + self.mean
        if not self.training:
            self._extra = None
            m = (raw.abs() > 1e-3).float()
            xin = x[..., 0] * m
            return self.impute(xin, m, supports(self.W))[1]
        B, kc = x.shape[0], self.kc
        n1 = len(kc)
        nv = max(int(n1 / (self.ratio + 0.2 * self.nrng.random())) - n1, 1)
        sup = supports(self.virtual_graph(n1, nv, x.device))
        xk = x[:, :, kc, 0]
        m = torch.cat([(raw[:, :, kc].abs() > 1e-3).float(), x.new_zeros(B, 12, nv)], 2)
        xs = torch.cat([xk, x.new_zeros(B, 12, nv)], 2) * m
        rec, fc = self.impute(xs, m, sup)                                   # stage 1
        # node-aware cycle regulation
        rec_t = torch.where(m > 0, xs, rec)                                 # pseudo targets (not detached)
        y, yv = self._targets(x)
        fc_t = fc.clone()
        fc_t[:, :, :n1] = torch.where(yv, y, fc[:, :, :n1])
        rec_c, fc_c = self.impute(rec * (1. - m), 1. - m, sup)               # stage 2
        l_rec = ((rec - xs).abs() * m).sum() / m.sum().clamp_min(1)
        l_cyc = (rec_c - rec_t).abs().mean() + (fc_c - fc_t).abs().mean()
        self._extra = self.std * (l_rec + 1.0 * l_cyc)
        out = x.new_zeros(B, 12, self.N)
        out[:, :, kc] = fc[:, :, :n1]
        return out

    def extra_loss(self):
        return self._extra if self._extra is not None else 0.
