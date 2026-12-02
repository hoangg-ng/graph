"""STSM (Su, Qi, Tanin, Chang, Sarvi, "Spatial-temporal Forecasting for Regions without Observations", EDBT/IJCAI 2024,
arXiv 2401.10518), reimplemented from the paper and the official code (github.com/suzy0223/STSM: run_model.py,
models/cl_gcc_cnn_all.py, utils/funcs.py, utils/gen_fake_val.py, utils/fastDTW_adj_gen.py) as an `ext:` plug-in for
others/bench_unseen.py. Read the official code and copy its choices unless our data / harness force a change.

Method (official code)
- Pseudo-observations (gen_fake_val_weighed_mel): an unobserved (or masked) sensor's input series is the inverse-distance
  weighted average of ALL observed sensors' series, weights 1/dist normalised to sum 1.
- Two graphs. A_s: Gaussian kernel exp(-(d/std)^2) on pairwise distances, entries < eps_s = 0.05 dropped, then each row
  is a softmax of exp(w) over its non-zero entries and the diagonal is set to 1 (get_normalized_weighted_adj).
  A_t: DTW graph (fastDTW_adj_gen): per-day z-scored series of the first 7 days, banded DTW (band 12, L1 over days);
  every observed sensor links to its single most DTW-similar observed sensor (K_dtw_k = 1), every unobserved / masked
  sensor to its most similar observed sensor computed on its pseudo-observations (K_dtw_u = 1), self loops, symmetric
  degree normalisation D^-1/2 W D^-1/2 with row degrees (get_normalized_connective_adj).
  Observed sensors never receive messages from unobserved / masked ones (those columns are zeroed in observed rows).
- Backbone USPGCN_MultiD_Inductive_Tattr (hidden 64, filters [[64, 64], [64, 64]] for PEMS): input embedding
  fc(x) * fc_te(TE) with TE = raw time-of-day index (0..287); 2 blocks, each = TCN (Conv2d kernel (1, 2), dilations
  1, 2, 4, channels 64-32-64, causal pad + chomp, ReLU, dropout 0.2) + [max over the two graphs of (per-time-slot
  GCN stacks: a separate 2-layer gated GCN, GCN(A, Z) * sigmoid(GCN'(A, Z)), max over layers, for every one of the T
  input slots)]; output fc_time (T -> T') + LeakyReLU(0.01), fc_out (64 -> 1) + LeakyReLU(0.01), in raw units.
  Graph representation for contrast: last-step hidden state summed over the graph's sensors, projection head
  Linear-BN-ReLU-Linear (64).
- Selective masking: sub-graph of an observed sensor = its 1-hop neighbours (incl. itself) under the Gaussian adjacency
  thresholded at eps_sg = 0.5 (PEMS08) among observed sensors. Region score = cosine(mean member feature, mean feature
  of the unobserved region); distance score = 1 / dist(sub-graph centre, region centre). Each score: keep the top
  k = 35, zero the rest, rescale to mean aug_ratio / avg_sub-graph_size (aug_ratio = 0.5); p = average of the two.
  Every epoch: draw Bernoulli(p) sub-graphs (repeat) and add their members until >= int(0.5 * n_observed) sensors are
  masked; the masked sensors get pseudo-observations, lose their out-edges to observed sensors in A_s, and get new
  A_t rows from pseudo-observation DTW; their targets stay in the loss.
- Contrastive loss: the masked view (inputs_m) and the unmasked view (true inputs of all observed sensors, same
  graphs) of each window are a positive pair, other windows in the batch negatives; sim = cosine, tau = 0.5,
  loss = mean_b -log(e_bb / (sum_c e_bc - e_bb)), weight lambda (lweight) = 0.5 for PEMS08.
- Training (run_model.py / pems08.sh): Adam lr 1e-2, batch 32, 100 epochs, grad-norm clip 20, MSE loss in raw units.
  Test: full graph, unobserved sensors fed pseudo-observations.

Deviations (forced by our data / harness), see also the report in the paper table notes
1. Distances: no sensor coordinates in PEMS04/08 -> undirected shortest-path road distance over the edge list
   (es, ed, ec) replaces geodesic distance everywhere (pseudo-observation IDW, Gaussian A_s, sub-graphs, distance
   score). Disconnected pairs: 1.5 x largest finite distance for IDW / distance score, no edge in the Gaussian graphs.
2. Region features: no POI / OSM road attributes -> per-sensor road-graph features (in-degree, out-degree, mean incident
   edge length, number of sensors within the sub-graph radius, mean shortest-path distance to all sensors), min-max
   scaled to [0, 1] (keeps cosine >= 0 like POI counts). Structure only; no unseen-sensor data is read.
3. Distance score: no coordinates for centroids -> 1 / mean shortest-path distance between the sub-graph's members and
   the unseen sensors. Our unseen sensors are a random 20 % (not one contiguous region as in STSM); the "unobserved
   region" is the set of all unseen sensors.
4. Masking probabilities are clipped to [0, 1] (official torch.bernoulli would error if > 1).
5. Loss: the harness fixes masked MAE (raw units) on known sensors; STSM uses MSE. The contrastive weight stays 0.5,
   so relative to the prediction loss it is larger than in the official MSE setting. PEMS04 is not in the paper:
   lambda = 0.5 (PEMS08 value), eps_sg = 0.5, k = 35 (PEMS08 values).
6. Windows / epochs: the harness iterates all sliding 12-step origins per epoch; STSM uses non-overlapping windows with
   a random offset per epoch (1/12 of the origins with 12-step input). The mask (and its DTW rows) is therefore redrawn
   every 1/12 harness epoch, i.e. once per official epoch-equivalent. Budget: harness epochs 100 with patience 20 and
   model selection on known-sensor validation MAE (STSM: 100 epochs, selection on a held-out validation region).
7. Input / output: 12 -> 12 (STSM uses 24 -> 24 on PEMS). DTW on the first 7 days of the training period (as official).
8. Known-sensor DTW neighbours are found among known sensors (official: known + validation sensors).
9. During training the unseen sensors are absent, as in STSM (only observed sensors form the training graph): their
   columns are zeroed in both graphs and they are excluded from the representation sum.
10. Test with live unseen inputs (harness default): the graph is the official test graph (unseen sensors receive
   from known ones, known sensors do not receive from unseen ones) but an unseen sensor whose 12 inputs are not all
   raw 0 keeps its live input instead of the pseudo-observation. In the 'krig' run (dead inputs) it gets the IDW
   pseudo-observation, exactly STSM's own setting. No per-sensor history is used, so no set_unseen_days.
Unseen-sensor graph rows (A_t) use DTW of their pseudo-observations (built from known sensors' training data only)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = dict(lr=1e-2, wd=0.0, bs=32, epochs=100, patience=20, clip=20)   # official: Adam 1e-2, bs 32, clip 20

EPS_S, EPS_SG, TOPK, AUG_RATIO, TAU, LAMBDA = 0.05, 0.5, 35, 0.5, 0.5, 0.5
DTW_DAYS, DTW_BAND, TD, HID = 7, 12, 288, 64


# ------------------------------------------------------------------------------------------------ graph utilities
def shortest_path(N, es, ed, ec):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    return dijkstra(csr_matrix((ec, (es, ed)), shape=(N, N)), directed=False)


def gaussian(D, eps):
    fin = np.isfinite(D); std = D[fin].std()
    W = np.zeros_like(D); W[fin] = np.exp(-np.square(D[fin] / std)); W[W < eps] = 0
    return W


def day_norm(S):                                          # (n, days, Td) -> per-day z-score, std + 0.1 (official)
    return (S - S.mean(-1, keepdim=True)) / (S.std(-1, unbiased=False, keepdim=True) + 0.1)


@torch.no_grad()
def dtw(Sa, Sb, band=DTW_BAND, chunk=4096):
    """Banded DTW between paired series Sa[p], Sb[p] (P, days, Td), local cost = L1 over days (official compute_dtw).
    Vectorised over pairs; within a row the left-move recursion is solved with cumsum / cummin."""
    P, _, Td = Sa.shape; W = 2 * band + 1; out = []
    j = torch.arange(Td, device=Sa.device)[:, None] + torch.arange(W, device=Sa.device)[None] - band    # (Td, W)
    inv = (j < 0) | (j >= Td)
    for s in range(0, P, chunk):
        a, b = Sa[s:s + chunk], Sb[s:s + chunk]
        ap = F.pad(a, (band, band)).unfold(-1, W, 1)                                    # (p, days, Td, W): a[i+k-band]
        d = (ap - b[..., None]).abs().sum(1).double()                                   # (p, Td, W)
        d = d.masked_fill(inv, float('inf'))
        Dp = torch.full((d.shape[0], W + 1), float('inf'), device=d.device, dtype=d.dtype); Dp[:, band] = 0
        for i in range(Td):
            di = d[:, i]
            tmp = di + torch.minimum(Dp[:, :W], Dp[:, 1:])                             # diagonal / vertical moves
            c = torch.cumsum(di.masked_fill(inv[i], 0), 1)
            Di = (c + torch.cummin(tmp - c, 1).values).masked_fill(inv[i], float('inf'))  # horizontal moves
            Dp = torch.cat([Di, Dp[:, W:]], 1)
        out.append(Dp[:, band].float())
    return torch.cat(out)


def nearest_dtw(Sq, Sr):
    """For each query series (nq, days, Td) the index of the most DTW-similar reference series (nr, days, Td)."""
    nq, nr = Sq.shape[0], Sr.shape[0]
    qi, ri = torch.meshgrid(torch.arange(nq, device=Sq.device), torch.arange(nr, device=Sq.device), indexing='ij')
    Dm = dtw(Sq[qi.reshape(-1)], Sr[ri.reshape(-1)]).view(nq, nr)
    return Dm


# ------------------------------------------------------------------------------------------------ backbone
class TimeSlotGCN(nn.Module):
    """GCNBlock_Single for every input time slot (separate weights per slot), vectorised over slots.
    Layer: lhs * sigmoid(rhs), lhs/rhs = A (Z W) + b; output = max over layers."""

    def __init__(self, T, cin, filters):
        super().__init__()
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for f in filters:
            s = 1. / math.sqrt(f)                                                          # official reset_parameters
            self.W.append(nn.Parameter(torch.empty(T, cin, 2 * f).uniform_(-s, s)))
            self.b.append(nn.Parameter(torch.empty(T, 2 * f).uniform_(-s, s)))
            cin = f

    def forward(self, X, A):                              # X (B, T, N, C), A (N, N)
        outs = []
        for W, b in zip(self.W, self.b):
            H = torch.einsum('nm,btmd->btnd', A, torch.einsum('btnc,tcd->btnd', X, W)) + b[None, :, None]
            lhs, rhs = H.chunk(2, -1); X = lhs * torch.sigmoid(rhs); outs.append(X)
        return torch.stack(outs).max(0)[0]


class Chomp(nn.Module):
    def __init__(self, n):
        super().__init__(); self.n = n

    def forward(self, x):
        return x[..., :-self.n].contiguous()


class Block(nn.Module):                                   # USPBlock_Inductive_MSconv
    def __init__(self, T, C, filters, conv=(64, 32, 64), k=2):
        super().__init__()
        layers, cin = [], C
        for i, co in enumerate(conv):
            d = 2 ** i; pad = (k - 1) * d
            layers += [nn.Sequential(nn.Conv2d(cin, co, (1, k), dilation=(1, d), padding=(0, pad)), Chomp(pad),
                                     nn.ReLU(), nn.Dropout(0.2))]
            cin = co
        self.tempnet = nn.Sequential(*layers)
        self.gs, self.gt = TimeSlotGCN(T, C, filters), TimeSlotGCN(T, C, filters)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, X, As, At):                         # X (B, T, N, C)
        res = self.tempnet(X.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return torch.maximum(self.gs(X, As), self.gt(X, At)) + res


class Net(nn.Module):                                     # USPGCN_MultiD_Inductive_Tattr
    def __init__(self, T=12, H=12, C=HID, filters=((64, 64), (64, 64))):
        super().__init__()
        self.fc, self.fc_te = nn.Linear(1, C), nn.Linear(1, C)
        self.blocks = nn.ModuleList(Block(T, C, list(f)) for f in filters)
        self.fc_time, self.fc_out = nn.Linear(T, H), nn.Linear(filters[-1][-1], 1)
        c = filters[-1][-1]
        self.project = nn.Sequential(nn.Linear(c, c), nn.BatchNorm1d(c), nn.ReLU(), nn.Linear(c, c))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.414); nn.init.constant_(m.bias, 0)

    def forward(self, x, te, As, At):                     # x, te (B, T, N); returns raw-unit (B, H, N), last hidden
        X = self.fc(x[..., None]) * self.fc_te(te[..., None])
        for blk in self.blocks:
            X = blk(X, As, At)
        out = F.leaky_relu(self.fc_time(X.permute(0, 3, 2, 1)), 0.01).permute(0, 3, 2, 1)
        return F.leaky_relu(self.fc_out(out), 0.01)[..., 0], X[:, -1]


# ------------------------------------------------------------------------------------------------ plug-in
class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, C, dev = ctx['N'], ctx['C'], ctx['dev']
        self.N, self.C, self.mean, self.std = N, C, ctx['mean'], ctx['std']
        hold = np.asarray(ctx['hold'], bool); known = ~hold; self.hold_np, self.known_np = hold, known
        self.kidx = np.where(known)[0]; nk = len(self.kidx)
        self.gen = torch.Generator().manual_seed(int(ctx['seed']))

        # distances (substitute for geodesic): undirected shortest path on the road graph
        D = shortest_path(N, ctx['es'], ctx['ed'], ctx['ec']); fin = np.isfinite(D)
        Df = np.where(fin, D, 1.5 * D[fin].max())
        Winv = np.zeros((N, N)); off = ~np.eye(N, dtype=bool); Winv[off] = 1. / np.maximum(Df[off], 1e-6)
        self.register_buffer('Winv', torch.tensor(Winv, dtype=torch.float32, device=dev))
        self.register_buffer('Ws', torch.tensor(gaussian(D, EPS_S), dtype=torch.float32, device=dev))      # A_s kernel, eps 0.05

        # DTW series: first 7 days of the training period, raw flow (known sensors' data only is ever used)
        t7 = min(DTW_DAYS * TD, (ctx['t_end'] // TD) * TD)
        self.raw7 = ctx['flow'][:t7].T.contiguous().float()                                    # (N, t7) raw
        self.raw7[torch.from_numpy(hold).to(dev)] = 0                                            # never read
        self.days = t7 // TD
        S = day_norm(self.raw7.view(N, self.days, TD))
        kt = torch.from_numpy(self.kidx).to(dev)
        Dkk = nearest_dtw(S[kt], S[kt]); Dkk.fill_diagonal_(float('inf'))
        self.kk_nn = np.full(N, -1); self.kk_nn[self.kidx] = self.kidx[Dkk.argmin(1).cpu().numpy()]
        # unseen rows: DTW of their pseudo-observations (IDW over known sensors) vs known sensors
        hidx = np.where(hold)[0]
        self.hu_nn = np.full(N, -1)
        if len(hidx):
            ps = self._idw(torch.from_numpy(known).to(dev))[torch.from_numpy(hidx).to(dev)] @ self.raw7
            Dhu = nearest_dtw(day_norm(ps.view(len(hidx), self.days, TD)), S[kt])
            self.hu_nn[hidx] = self.kidx[Dhu.argmin(1).cpu().numpy()]

        # evaluation graph (official test graph): unobserved = unseen sensors
        U = torch.from_numpy(hold).to(dev); K = ~U
        As = self._norm_s(K[:, None] & U[None, :])
        Wt = torch.zeros(N, N, device=dev)
        Wt[self.kidx, self.kk_nn[self.kidx]] = 1
        if len(hidx):
            Wt[hidx, self.hu_nn[hidx]] = 1
        self.register_buffer('As_ev', As); self.register_buffer('At_ev', self._norm_t(Wt))
        self.register_buffer('Widw_ev', self._idw(K)); self.register_buffer('hold_t', U)
        self.register_buffer('known_f', K.float())

        # selective masking: sub-graphs (1-hop under Gaussian eps_sg among known sensors) and probabilities
        Wsg = gaussian(D, EPS_SG)[np.ix_(self.kidx, self.kidx)]
        self.nbhd = [list(np.where(Wsg[i] != 0)[0]) for i in range(nk)]                        # positions in kidx
        avg = np.mean([len(n) for n in self.nbhd])
        deg_in = np.bincount(ctx['ed'], minlength=N); deg_out = np.bincount(ctx['es'], minlength=N)
        inc = np.zeros(N); cnt = np.zeros(N)
        np.add.at(inc, ctx['es'], ctx['ec']); np.add.at(inc, ctx['ed'], ctx['ec'])
        np.add.at(cnt, ctx['es'], 1); np.add.at(cnt, ctx['ed'], 1)
        feat = np.stack([deg_in, deg_out, inc / np.maximum(cnt, 1), (gaussian(D, EPS_SG) != 0).sum(1),
                         Df.mean(1)], 1).astype(float)
        feat = (feat - feat.min(0)) / np.maximum(feat.max(0) - feat.min(0), 1e-9)
        ureg = feat[hidx].mean(0) if len(hidx) else feat.mean(0)
        sr, sd = np.zeros(nk), np.zeros(nk)
        for i, nb in enumerate(self.nbhd):
            g = self.kidx[nb]; f = feat[g].mean(0)
            sr[i] = f @ ureg / max(np.linalg.norm(f) * np.linalg.norm(ureg), 1e-12)
            sd[i] = 1. / max(Df[np.ix_(g, hidx)].mean() if len(hidx) else 1., 1e-6)
        ratio = AUG_RATIO / avg

        def topk_scale(s):
            s = s.copy(); s[np.argsort(-s)[TOPK:]] = 0
            return s * (ratio / max(s.mean(), 1e-12))
        self.p_sg = torch.tensor(np.clip((topk_scale(sr) + topk_scale(sd)) / 2, 0, 1), dtype=torch.float64)
        mx = set()
        for i in np.where(self.p_sg.numpy() > 0)[0]:
            mx |= set(self.nbhd[i])
        self.max_masked = len(mx)
        self.target = int(nk * AUG_RATIO)
        steps = math.ceil(len(ctx['idx_train']) / TRAIN['bs'])
        self.period = max(1, round(steps / 12))          # one official epoch (non-overlapping 12-step windows)
        self.calls, self.tr, self._cl = 0, None, None
        self.net = Net()

    # official get_normalized_weighted_adj on the Gaussian kernel with cut edges (cut[i, j]: i does not receive j)
    def _norm_s(self, cut):
        W = self.Ws.masked_fill(cut, 0)
        E = torch.where(W != 0, torch.exp(W), torch.zeros_like(W))
        A = E / E.sum(1, keepdim=True).clamp_min(1e-12); A.fill_diagonal_(1)
        return A

    @staticmethod
    def _norm_t(W):                                       # official get_normalized_connective_adj, self loops
        W = W.clone(); W.fill_diagonal_(1)
        d = W.sum(1).clamp_min(1e-4) ** -0.5
        return d[:, None] * W * d[None, :]

    def _idw(self, src):                                  # rows: IDW weights over source sensors (bool (N,))
        W = self.Winv * src[None].float()
        return W / W.sum(1, keepdim=True).clamp_min(1e-12)

    def _resample(self):
        """Official per-epoch selective masking (ada = 1) + training graphs."""
        dev = self.Ws.device; cur = set()
        while len(cur) < self.target:
            for sg in torch.where(torch.bernoulli(self.p_sg, generator=self.gen) == 1)[0].tolist():
                cur |= set(self.nbhd[sg])
                if len(cur) >= self.target:
                    break
            if len(cur) == self.max_masked:
                break
        cur = sorted(cur)
        if len(cur) == len(self.kidx):
            cur = cur[:self.target]
        M = np.zeros(self.N, bool); M[self.kidx[cur]] = True
        O = self.known_np & ~M
        Mt, Ot, Ht = (torch.from_numpy(v).to(dev) for v in (M, O, self.hold_np))
        As = self._norm_s((Ot[:, None] & Mt[None, :]) | Ht[None, :])     # unseen sensors absent in training
        Wt = torch.zeros(self.N, self.N, device=dev)
        oi = np.where(O)[0]; nn_ = self.kk_nn[oi]; keep = O[nn_]
        Wt[oi[keep], nn_[keep]] = 1                                       # observed rows keep unmasked DTW edges
        mi = np.where(M)[0]
        Widw = self._idw(Ot)
        if len(mi) and len(oi):
            ps = Widw[torch.from_numpy(mi).to(dev)] @ self.raw7
            Dmo = nearest_dtw(day_norm(ps.view(len(mi), self.days, TD)),
                              day_norm(self.raw7[torch.from_numpy(oi).to(dev)].view(len(oi), self.days, TD)))
            Wt[mi, oi[Dmo.argmin(1).cpu().numpy()]] = 1
        self.tr = dict(As=As, At=self._norm_t(Wt), Widw=Widw, M=Mt)

    def train_mask(self, live):
        if self.calls % self.period == 0:
            self._resample()
        self.calls += 1
        return live                                       # masking is done inside forward (two views needed)

    def extra_loss(self):
        cl, self._cl = self._cl, None
        return cl if cl is not None else torch.zeros((), device=self.Ws.device)

    def forward(self, x):                                 # x (B, 12, N, C) standardised
        x0, te = x[..., 0], x[..., self.C - 2] * TD       # TE = raw time-of-day index, as official
        if self.training and self.tr is not None:
            g = self.tr
            xm = torch.where(g['M'], torch.einsum('nm,btm->btn', g['Widw'], x0), x0)
            out, hm = self.net(xm, te, g['As'], g['At'])
            B = x.shape[0]
            if B > 1:                                     # unmasked view: true inputs of all known sensors
                _, hs = self.net(x0, te, g['As'], g['At'])
                kf = self.known_f[None, :, None]
                zm, zs = self.net.project((hm * kf).sum(1)), self.net.project((hs * kf).sum(1))
                sim = torch.exp(F.cosine_similarity(zm[:, None], zs[None], dim=-1) / TAU)
                pos = sim.diagonal()
                self._cl = LAMBDA * (-torch.log(pos / (sim.sum(1) - pos))).mean()
        else:
            dead = ((x0 * self.std + self.mean).abs() < 1e-3).all(1, keepdim=True) & self.hold_t   # (B, 1, N)
            xm = torch.where(dead, torch.einsum('nm,btm->btn', self.Widw_ev, x0), x0)
            out, _ = self.net(xm, te, self.As_ev, self.At_ev)
        return (out - self.mean) / self.std
