"""INCREASE (Zheng et al., "INCREASE: Inductive Graph Representation Learning for Spatio-Temporal Kriging", WWW 2023,
arXiv 2302.02738), reimplemented in PyTorch from the paper and the official TensorFlow code
(github.com/zhengchuanpan/INCREASE: Beijing/INCREASE/model.py = multi-relation model with attention fusion,
METR-LA/INCREASE/{train,utils}.py = traffic settings). Plug-in for others/bench_unseen.py --model ext:increase.

Architecture (per relation r, separate weights per relation as in the official code; d = 64):
  h_i      = FC[d relu, d](x_i,t)                                   per-sensor projection of the observed values
  y        = sum_{i in N_l^r} a_il h_i                                (Eq. 4, aggregate; code aggregates before the FC)
  x' = FC[d relu, d](h), y = FC[d relu, d](y)
  delta    = FC[d relu, d tanh]( sum_i a_il |y_l - x'_i| )           (Eq. 5, heterogeneity / bias)
  s~       = FC[d](y) + delta;  delta' = FC[d relu, d](delta);  s~ = FC[d relu, d](s~)          (Eq. 6, code order)
  beta     = exp(-relu(FC[d relu, d relu](delta')))                   (Eq. 9, relation-aware input gate)
  gamma_t  = exp(-relu(W delta'_{t-1} + b))                           (Eq. 10, relation-aware forget gate)
  z_t      = GRU([beta_t * s~_t, e_t], gamma_t * z_{t-1})             (Eqs. 7, 11; e_t = FC[d relu, d](onehot(tod)))
  fusion   lambda^r_t = softmax_r(v^T tanh(W z^r_t + b)),  y~_t = sum_r lambda^r_t z^r_t       (Eqs. 12-14)
  output   FC[d relu, d relu] (code: 3-layer output head) -> time projection 12 -> 12 -> FC[1]
Neighbours: top-K (K = 15, METR-LA traffic setting) KNOWN sensors per relation, self excluded, weights normalised
over the K (official utils.heterogeneous_relations). Training: every known sensor is a target estimated only from
the other known sensors (paper Sec. 3.6) -- this needs no node masking, so no train_mask hook.

Relations on PEMS (no POI / trajectory data):
  SP  exp(-dist^2 / eps^2), dist = undirected road shortest-path distance (Dijkstra on es/ed/ec), eps = std of the
      finite pairwise distances among known sensors (paper Eq. 1, official code).
  FS  max(0, Pearson(F_i, F_l)) (paper Eq. 2) with F = the sensor's mean daily flow profile (288 slots, missing = 0
      ignored) instead of POI counts; Pearson = cosine similarity of the mean-centred profiles. Known sensors:
      [0, t_end). Unseen sensors: their last k days, rebuilt in set_unseen_days(k); k = '0' (no own data, also
      before set_unseen_days is called) -> that unseen sensor's FS neighbours and weights fall back to its SP ones.
  TP  road-graph random walk instead of taxi trajectories (Eq. 3): P = D_out^-1 A along the directed edge list
      (traffic direction), a_il = sum_{s>=1} c^(s-1) P^s[i, l] (c = 0.85), i.e. the discounted probability that a
      walk leaving known sensor i reaches l; the neighbours of l are thus its upstream sensors.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# official: Adam lr 1e-3, no weight decay / clipping, patience 10 (train.py); epochs capped at the harness budget
TRAIN = dict(lr=1e-3, wd=0.0, bs=64, epochs=100, patience=10, clip=None)
K, D, T_DAY, C_TP = 15, 64, 288, 0.85


def fc(dims, acts):
    """Official FC(): a stack of Dense layers, each with its own activation (None = linear)."""
    layers = []
    for i, a in enumerate(acts):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if a == 'relu':
            layers.append(nn.ReLU())
        elif a == 'tanh':
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def top_k(rel, known, k):
    """official utils.heterogeneous_relations: rel[target, neighbour]; only known neighbours, no self loops."""
    r = np.full_like(rel, -1.0, dtype=np.float64)
    r[:, known] = rel[:, known]
    np.fill_diagonal(r, -1)
    nb = np.argsort(-r, axis=1, kind='stable')[:, :k]
    w = np.take_along_axis(r, nb, 1)
    w[w < 0] = 0
    w = w / (1e-10 + w.sum(1, keepdims=True))
    return nb, w


class Relation(nn.Module):
    """Spatial aggregation + relation-aware GRU for one relation (official model.py, one branch)."""

    def __init__(self, d=D):
        super().__init__()
        self.inp = fc([1, d, d], ['relu', None])
        self.fx = fc([d, d, d], ['relu', None])
        self.fy = fc([d, d, d], ['relu', None])
        self.fdelta = fc([d, d, d], ['relu', 'tanh'])
        self.fs = fc([d, d], [None])
        self.fdelta2 = fc([d, d, d], ['relu', None])
        self.fs2 = fc([d, d, d], ['relu', None])
        self.fbeta = fc([d, d, d], ['relu', 'relu'])
        self.fgamma = nn.Linear(d, d)
        self.gates = nn.Linear(3 * d, 2 * d)                 # GRU reset / update gates on [input(2d), z]
        self.cand = nn.Linear(3 * d, d)                       # GRU candidate on [input(2d), g * z]

    def forward(self, v, te, nb, w, Wd):
        # v (B, P, N) standardised flow; te (B, P, d); nb (N, K) long; w (N, K); Wd (N, N) dense version of w
        B, P, N = v.shape
        h = self.inp(v.unsqueeze(-1))                                         # (B, P, N, d)
        y = torch.einsum('nm,bpmd->bpnd', Wd, h)                              # Eq. 4 aggregation
        xk, y = self.fx(h), self.fy(y)
        diff = (y.unsqueeze(3) - xk[:, :, nb]).abs()                          # (B, P, N, K, d)
        delta = self.fdelta(torch.einsum('bpnkd,nk->bpnd', diff, w))          # Eq. 5
        s = self.fs(y) + delta                                                # Eq. 6
        delta2, s = self.fdelta2(delta), self.fs2(s)
        beta = torch.exp(-F.relu(self.fbeta(delta2)))                         # Eq. 9
        gamma = torch.exp(-F.relu(self.fgamma(delta2)))                       # Eq. 10 (used at t + 1)
        inp = torch.cat([beta * s, te[:, :, None].expand(-1, -1, N, -1)], -1)  # (B, P, N, 2d)
        z, out = torch.zeros(B, N, s.shape[-1], device=v.device, dtype=s.dtype), []
        for t in range(P):
            if t > 0:
                z = gamma[:, t - 1] * z                                       # Eq. 11 forget gate on z_{t-1}
            xt = inp[:, t]
            g, u = torch.sigmoid(self.gates(torch.cat([xt, z], -1))).chunk(2, -1)
            zc = torch.tanh(self.cand(torch.cat([xt, g * z], -1)))
            z = (1 - u) * z + u * zc                                          # Eq. 7
            out.append(z)
        return torch.stack(out, 2)                                            # (B, N, P, d)


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, C, dev = ctx['N'], ctx['C'], ctx['dev']
        self.N, self.C, self.t_end = N, C, ctx['t_end']
        self.hold = np.asarray(ctx['hold']); known = np.where(~self.hold)[0]
        self.flow, self.data = ctx['flow'], ctx['data']
        es, ed, ec = np.asarray(ctx['es']), np.asarray(ctx['ed']), np.asarray(ctx['ec'], dtype=float)

        # SP: undirected road shortest-path distance, Gaussian kernel with eps = std among known sensors
        G = csr_matrix((ec, (es, ed)), shape=(N, N))
        dist = dijkstra(G, directed=False)
        dk = dist[np.ix_(known, known)]; dk = dk[np.isfinite(dk) & ~np.eye(len(known), dtype=bool)]
        sp = np.exp(-dist ** 2 / dk.std() ** 2)                               # inf -> 0
        self.sp_nb, self.sp_w = top_k(sp, known, K)

        # TP: discounted random-walk reach probability along the directed road graph, a[i, l]; rel[l, i] = a[i, l]
        A = np.zeros((N, N)); A[es, ed] = 1
        Pm = A / np.maximum(A.sum(1, keepdims=True), 1e-9)
        M = Pm @ np.linalg.inv(np.eye(N) - C_TP * Pm)                         # sum_{s>=1} c^(s-1) P^s
        tp_nb, tp_w = top_k(M.T, known, K)

        # FS: known sensors from the whole training span; unseen ones start with no own data (SP fallback)
        self.prof_known = self._profiles(0)
        fs_nb, fs_w = self._fs_rows(self.prof_known, None)

        for name, (nb, w) in dict(sp=(self.sp_nb, self.sp_w), fs=(fs_nb, fs_w), tp=(tp_nb, tp_w)).items():
            self.register_buffer(f'nb_{name}', torch.tensor(nb, dtype=torch.long))
            self.register_buffer(f'w_{name}', torch.tensor(w, dtype=torch.float32))
        self.rels = ['sp', 'fs', 'tp']
        self.branch = nn.ModuleList(Relation() for _ in self.rels)
        self.te = nn.Sequential(nn.Embedding(T_DAY, D), nn.ReLU(), nn.Linear(D, D))   # FC on one-hot(time of day)
        self.att = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1, bias=False))  # Eq. 12
        self.out1 = fc([D, D, D], ['relu', 'relu'])
        self.time_proj = nn.Linear(12, 12)                                    # forecasting adaptation
        self.out2 = nn.Linear(D, 1)

    # ---------------------------------------------------------------- functional-similarity relation
    def _profiles(self, lo):
        """Mean daily profile (N, 288) of raw flow over data[lo : t_end], missing (0) ignored; NaN if no data."""
        fl = self.flow[lo:self.t_end].double()
        tod = (self.data[lo:self.t_end, 0, self.C - 2] * T_DAY).round().long().clamp(0, T_DAY - 1)
        obs = (fl > 0).double()
        s = torch.zeros(T_DAY, self.N, dtype=torch.float64, device=fl.device).index_add_(0, tod, fl * obs)
        c = torch.zeros_like(s).index_add_(0, tod, obs)
        prof = s / c                                                          # NaN where a slot is never observed
        tot = (s.sum(0) / c.sum(0))[None].expand_as(prof)                     # fill empty slots: sensor mean
        prof = torch.where(c > 0, prof, tot)
        return prof.T.cpu().numpy()

    def _fs_rows(self, prof, unseen_prof):
        """FS neighbours: Pearson (cosine of centred profiles) clipped at 0, known neighbours only."""
        P = prof.copy()
        has = np.ones(self.N, bool)
        if unseen_prof is None:
            has[self.hold] = False
        else:
            P[self.hold] = unseen_prof[self.hold]
            has &= np.isfinite(P).all(1)
        Pc = np.nan_to_num(P - P.mean(1, keepdims=True))
        Pc = Pc / np.maximum(np.linalg.norm(Pc, axis=1, keepdims=True), 1e-9)
        nb, w = top_k(Pc @ Pc.T, np.where(~self.hold)[0], K)
        nb[~has], w[~has] = self.sp_nb[~has], self.sp_w[~has]                 # no own data: SP neighbours
        return nb, w

    def set_unseen_days(self, k):
        if k == '0':
            nb, w = self._fs_rows(self.prof_known, None)
        else:
            lo = 0 if k == 'full' else max(0, self.t_end - int(k) * T_DAY)
            nb, w = self._fs_rows(self.prof_known, self._profiles(lo))
        self.nb_fs.copy_(torch.tensor(nb, device=self.nb_fs.device))
        self.w_fs.copy_(torch.tensor(w, device=self.w_fs.device, dtype=torch.float32))

    # ---------------------------------------------------------------- forward
    def forward(self, x):                                                     # x (B, 12, N, C)
        v = x[..., 0]
        tod = (x[:, :, 0, self.C - 2] * T_DAY).round().long().clamp(0, T_DAY - 1)
        te = self.te(tod)                                                     # (B, P, d) context e_t
        Z = []
        for name, br in zip(self.rels, self.branch):
            nb, w = getattr(self, f'nb_{name}'), getattr(self, f'w_{name}')
            Wd = torch.zeros(self.N, self.N, device=x.device).scatter_add_(1, nb, w)
            Z.append(br(v, te, nb, w, Wd))
        Z = torch.stack(Z, 3)                                                 # (B, N, P, R, d)
        lam = torch.softmax(self.att(Z), 3)                                   # Eq. 13
        y = (lam * Z).sum(3)                                                  # Eq. 14, (B, N, P, d)
        y = self.out1(y)
        y = self.time_proj(y.transpose(2, 3)).transpose(2, 3)                 # 12 input steps -> 12 horizons
        return self.out2(y)[..., 0].transpose(1, 2)                           # (B, 12, N)
