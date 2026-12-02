"""IGNNK (Wu, Zhuang, Labbe, Sun, "Inductive Graph Neural Networks for Spatiotemporal Kriging", AAAI 2021,
arXiv 2006.07527), reimplemented from the paper and the official code (github.com/Kaimaoge/IGNNK: basic_structure.py
D_GCN / IGNNK, IGNNK_train.py, IGNNK_train_metr.py, utils.py load_pems_data / calculate_random_walk_matrix) as an
`ext:` plug-in for others/bench_unseen.py, adapted from reconstructing the current window to forecasting.

Official method (what is reproduced)
- Graph (utils.load_pems_data, the traffic loader): directed distance graph from the (from, to, cost) list,
  W_ij = exp(-(d_ij / sigma)^2), sigma = std of the listed distances, entries < 0.1 set to 0, no symmetrisation, no
  self loops. Supports A_q = rw(W)^T, A_h = rw(W^T)^T with rw(W) = D^-1 W (row sums, 1/0 -> 0), recomputed on the
  sampled subgraph every training step (IGNNK_train: A_dynamic = A_s[know_mask][:, know_mask]).
- D_GCN(in, out, K) (basic_structure.py): features [x, A_q x, T_2(A_q) x, .., A_h x, T_2(A_h) x, ..] with the
  Chebyshev-style recursion T_k = 2 S T_{k-1} - T_{k-2} (2K + 1 terms), one matrix Theta ((2K+1) in, out) + bias,
  both U(-1/sqrt(out), 1/sqrt(out)). IGNNK(h, z, K): GNN1 = D_GCN(h, z, K) ReLU; GNN2 = D_GCN(z, z, K) ReLU, plus
  residual from GNN1; GNN3 = D_GCN(z, h, K) linear. The time axis is the feature axis (no RNN / TCN).
  Official defaults (IGNNK_train_metr.py / IGNNK_train.py): z = 100, K = 1 ("actual diffusion step K + 1": x, A_q x,
  A_h x), Adam lr 1e-3 (metr script; 1e-4 in the generic script), batch 4 windows, max_iter 200 (metr).
- Training (Algorithm 1 / IGNNK_train): each batch draws ONE random subgraph of n_o_n_m known nodes (shared by the
  batch's windows) and the subgraph's adjacency; for EACH window, n_m of the subgraph nodes are masked (input 0 for all
  h steps); input = value * observed_mask * missing_index / E_maxvalue (raw zeros = missing stay 0); the loss is over
  ALL subgraph nodes (observed and masked), excluding missing targets. Test: full graph, unknown nodes' input 0.
  METR-LA values: 207 nodes, n_u = 50 unknown, n_o_n_m = 150 sampled, n_m = 50 masked, E_maxvalue = 80 (mph).

Deviations (forced by our data / harness, or the forecasting adaptation)
1. Forecasting instead of reconstruction: the input is the 12 past steps (h = 12 features) and GNN3 outputs the 12
   future steps (D_GCN(z, 12, K)); the loss is on the future window. Everything else (masking, subgraph, layers) is
   unchanged, so a masked / unseen sensor's future is forecast from its neighbours' pasts (kriging + forecasting).
2. Subgraph sizes scaled to our known-sensor count Nk (PEMS08 136, PEMS04 246) with METR-LA's ratios:
   n_o_n_m = round(150 / 157 * Nk), n_m = round(n_o_n_m / 3).
3. The harness feeds one (N,) mask per batch (train_mask): it returns the subgraph membership (known AND sampled), and
   the per-window n_m masking among the subgraph nodes is done inside forward(). Non-sampled nodes are removed from
   the graph by zeroing their rows / columns of W before the random-walk normalisation (identical to slicing the
   subgraph out). The harness loss covers all known sensors; outputs of known sensors outside the subgraph are
   detached, so the gradient is that of the official loss on the subgraph nodes (up to a factor n_o_n_m / Nk).
4. Loss: harness masked MAE in raw units on known sensors (zero targets ignored) instead of MSE on value / E_maxvalue.
5. Scaling: E_maxvalue = maximum raw flow of the known sensors over the training period (80 mph was for speed);
   the model works on raw / E like the original (dead / masked = 0), and its output is mapped back to the harness'
   standardised scale. Only flow is used (no time-of-day / day-of-week, as in IGNNK).
6. Budget: the harness iterates all sliding origins per epoch (12x the official non-overlapping h-step windows per
   epoch), so 100 harness epochs with patience 20 and model selection on known-sensor validation MAE (official:
   200 epochs, selection on the test MAE of the unknown nodes, which we do not allow).
7. Graph: PEMS04/08 provide only the road edge list (adjacent sensors, road distance), while load_pems_data reads
   DCRNN's distance list of directed road distances between sensor pairs. Using the edge list itself with
   sigma = std of its (adjacent-only) distances keeps only half the edges and isolates 52 / 170 (PEMS08) and 67 / 307
   (PEMS04) sensors. So the distance list is rebuilt as the directed shortest road-path distance between all sensor
   pairs (Dijkstra over es -> ed with length ec, unreachable = no entry, no self distance), then exactly
   load_pems_data: W = exp(-(d / std(d))^2), W < 0.1 -> 0, directed. This gives about 25 (PEMS08) / 20 (PEMS04)
   neighbours per sensor; 7 / 26 sensors with no reachable pair stay isolated.
Test: full graph, no masking; live unseen inputs in the main setting, inputs 0 in the 'krig' run (IGNNK's native
setting). No learnable per-sensor parameters; no per-sensor history is used, so no set_unseen_days."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = dict(lr=1e-3, wd=0.0, bs=4, epochs=100, patience=20, clip=None)   # official metr: Adam 1e-3, batch 4

H_IN, H_OUT, Z, K = 12, 12, 100, 1
KERNEL_TH = 0.1                                  # load_pems_data: normalized_k
SUB_FRAC, MASK_FRAC = 150 / 157, 50 / 150        # METR-LA: n_o_n_m / known, n_m / n_o_n_m


def rw_supports(W):
    """A_q = (D^-1 W)^T, A_h = (D^-1 W^T)^T (official calculate_random_walk_matrix, zero degree -> 0)."""
    def rw(M):
        d = M.sum(-1, keepdim=True)
        return torch.where(d > 0, M / d.clamp_min(1e-12), torch.zeros_like(M))
    return rw(W).transpose(-1, -2), rw(W.transpose(-1, -2)).transpose(-1, -2)


class DGCN(nn.Module):
    """Official D_GCN: [x, T_k(A_q) x (k = 1..K), T_k(A_h) x (k = 1..K)] @ Theta + bias."""

    def __init__(self, fin, fout, k, activation='relu'):
        super().__init__()
        self.k, self.act = k, activation
        self.Theta1 = nn.Parameter(torch.empty(fin * (2 * k + 1), fout))
        self.bias = nn.Parameter(torch.empty(fout))
        s = 1.0 / math.sqrt(fout)
        nn.init.uniform_(self.Theta1, -s, s); nn.init.uniform_(self.bias, -s, s)

    def forward(self, x, Aq, Ah):                       # x (B, N, F)
        out = [x]
        for S in (Aq, Ah):
            x0, x1 = x, S @ x
            out.append(x1)
            for _ in range(2, self.k + 1):
                x2 = 2 * (S @ x1) - x0
                out.append(x2); x0, x1 = x1, x2
        # official ordering: (num_matrices, N, T, B) -> (B, N, T, num_matrices) -> T * num_matrices (feature-major)
        h = torch.stack(out, -1).flatten(-2) @ self.Theta1 + self.bias
        if self.act == 'relu':
            return F.relu(h)
        if self.act == 'selu':
            return F.selu(h)
        return h


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, dev = ctx['N'], ctx['dev']
        self.N, self.mean, self.std = N, ctx['mean'], ctx['std']
        es, ed, ec = ctx['es'], ctx['ed'], ctx['ec'].astype(float)
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        D = dijkstra(csr_matrix((ec, (es, ed)), shape=(N, N)), directed=True)        # deviation 7
        np.fill_diagonal(D, np.inf)                     # no self distances (load_pems_data: diagonal stays inf)
        fin = np.isfinite(D)
        W = np.where(fin, np.exp(-np.square(np.where(fin, D, 0.0) / D[fin].std())), 0.0)
        W[W < KERNEL_TH] = 0
        self.register_buffer('W', torch.tensor(W, dtype=torch.float32), persistent=False)
        Aq, Ah = rw_supports(self.W)
        self.register_buffer('Aq', Aq, persistent=False); self.register_buffer('Ah', Ah, persistent=False)
        known = ~ctx['hold']
        self.register_buffer('known', torch.from_numpy(known).to(dev), persistent=False)
        Nk = int(known.sum())
        self.n_sub = min(Nk, int(round(SUB_FRAC * Nk)))
        self.n_m = int(round(MASK_FRAC * self.n_sub))
        fl = ctx['flow'][:ctx['t_end']][:, torch.from_numpy(known).to(ctx['flow'].device)]
        self.E = float(fl.max())                        # E_maxvalue (deviation 5)
        self.GNN1, self.GNN2 = DGCN(H_IN, Z, K), DGCN(Z, Z, K)
        self.GNN3 = DGCN(Z, H_OUT, K, activation='linear')
        self.sub = None

    def train_mask(self, live):
        """One random subgraph of n_o_n_m known sensors per batch (IGNNK_train: know_mask)."""
        score = torch.rand(self.N, device=live.device).masked_fill(~self.known, 2.0)
        sub = torch.zeros(self.N, device=live.device)
        sub[score.argsort()[:self.n_sub]] = 1
        self.sub = sub
        return live * sub

    def forward(self, x):                               # x (B, 12, N, C) -> (B, 12, N) standardised
        raw = x[..., 0] * self.std + self.mean          # dead / missing -> 0
        raw = torch.where(raw.abs() < 1e-3, torch.zeros_like(raw), raw)
        xin = (raw / self.E).transpose(1, 2)            # (B, N, 12) time as features
        Aq, Ah = self.Aq, self.Ah
        sub = None
        if self.training and self.sub is not None:
            sub = self.sub
            Aq, Ah = rw_supports(self.W * sub[:, None] * sub[None, :])
            B = x.shape[0]                              # per-window n_m masked nodes among the subgraph
            score = torch.rand(B, self.N, device=x.device).masked_fill(sub[None] < 0.5, 2.0)
            msk = torch.ones(B, self.N, device=x.device)
            msk.scatter_(1, score.argsort(1)[:, :self.n_m], 0.0)
            xin = xin * msk[..., None]
        h1 = self.GNN1(xin, Aq, Ah)
        h2 = self.GNN2(h1, Aq, Ah) + h1
        out = self.GNN3(h2, Aq, Ah).transpose(1, 2) * self.E          # (B, 12, N) raw
        if sub is not None:                             # known sensors outside the subgraph: no gradient (dev. 3)
            out = torch.where(sub[None, None] > 0.5, out, out.detach())
        return (out - self.mean) / self.std
