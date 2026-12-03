"""Frigate (Gupta, Mahto, Bedathur, Ranu et al., "Frigate: Frugal Spatio-temporal Forecasting on Road Networks",
KDD 2023, arXiv 2306.08277), reimplemented from the paper and the official code (github.com/idea-iitd/Frigate:
model/model.py, model/trainer.py, utils/data_utils.py, train.py, run.sh) as an `ext:` plug-in for
others/bench_unseen.py. Where paper and code differ, the official code is followed (noted below).

Official model (model/model.py, run.sh: gnn_input 18, gnn_hidden 64, enc_input 64, enc_hidden 64, dec_hidden 64,
output 1, nlayers 10, past = future = 12, keep_tod)
- Node input per time step (data_utils): [(flow - mu) / sig, (tod - mu) / sig, Lipschitz (16)] = 18; mu, sig are the
  scalar flow statistics (applied to the tod channel too, a quirk kept here). A sensor without observations
  (unseen) has ALL its value channels set to -mu / sig (= raw 0) at all steps; its Lipschitz features are kept.
  There is no separate observed-indicator; "raw value == 0" is the missing marker (used by the mean offset below).
- Lipschitz embedding (paper Sec. 4.1): m = 16 random anchor nodes, L_v[i] = (sp(a_i, v) + sp(v, a_i)) / 2 with sp the
  shortest road-length path on the directed road graph.
- FrigateConv (MessagePassing, aggr = 'add'), applied to every time step (siamese over time):
  message j -> i: gate_ij * lin(x_j), gate_ij = Sigmoid(Lin(3, 1)(ReLU(Lin(48, 3)([lin_ew(w_ij) (16), L_i, L_j])))),
  lin_ew = Linear(1, 16) on the scalar edge weight; out_i = L2normalize(sum_j message); no root / self term
  (lin_r is computed but unused, the root term is commented out), no bias besides the Linear biases.
  GNN: FrigateConv(18, 64), 8 x FrigateConv(64, 64), FrigateConv(64, 32), ReLU after every layer (10 layers).
  The GNN runs on the graph and, with shared weights, on the reversed graph (flipped edge_index, same edge weights);
  the two 32-d outputs are concatenated (64). The node's own input never reaches it directly (only neighbours'
  messages, or itself through directed cycles), which is what makes Frigate forecast sensors without data.
- Mean offset (GNN last layer, frozen SAGEConv mean with weight 1, no root): per step, mean of the NON-ZERO raw values
  of the 1-hop in-neighbours (NaN -> 0), same on the reversed graph (out-neighbours), averaged: (m_fwd + m_rev) / 2;
  node_mean = time-average of that over the 12 input steps.
- Encoder: 2-layer LSTM(64 -> 64, dropout 0.1) over the 12 GNN outputs of each node, learned initial (h_0, c_0)
  (2, 64) shared by all nodes, forget-gate biases set to 1; last output kept.
- Decoder: 2-layer LSTM(64 + 1 -> 64, proj_size 1, dropout 0.1), learned h_0 (2, 1), c_0 (2, 64), start token s (1, 1);
  autoregressive for 12 steps: input [enc_out, prev + node_mean], output prev + node_mean (raw units). Teacher
  forcing is hard-disabled in the code (TFRate = 0.), so not used.
- Training (trainer.py, train.py): unseen nodes dead in the input and absent from the targets (loss only on the seen
  target nodes), no extra masking of seen nodes, L1 loss in raw units, AdamW lr 5e-4, batch 32 windows, linear decay
  to 0 (no warm-up), no clipping, 50 epochs, early stopping patience 5 (paper: 15), full 10-hop neighbourhoods
  (NeighborSampler sizes -1), 70/20/10 time split.

Deviations (forced by our data / harness, or code bugs not reproduced)
1. Node masking: the official code has none (the harness' training, unseen sensors dead and out of the loss, is
   exactly the official one), so no train_mask is defined. Frigate's robustness to dead inputs comes from the
   architecture (no self term), not from masking. Observed / unobserved status is implicit, as in the official code:
   a dead sensor (x[..., 0] == -mean/std at all 12 steps) gets -mean/std in its time-of-day channel too, and raw zeros
   are excluded from the neighbour mean offset.
2. Lipschitz: no coordinates; sp = Dijkstra over the directed road edge list (es -> ed, length ec); anchors: 16
   random nodes (seeded with ctx seed); unreachable pairs (inf, the paper's 'missing anchor') -> 1.5 x the largest
   finite value; the embedding is divided by its maximum to [0, 1] (the official npz is not public; the 48-d gate MLP
   needs a bounded scale). Edge weight w_ij = road distance / max distance.
3. Official bug not reproduced: the gate indexes the global Lipschitz table with the sampler's LOCAL node ids
   (lipschitz_embeddings[edge_index_i] after NeighborSampler relabelling); here the correct global ids are used.
4. Official quirk not reproduced: the decoder's LSTM state and last output carry over from one node to the next in
   its per-node Python loop; here every node starts from the learned initial state (vectorised over B x N).
5. Full-graph computation instead of NeighborSampler with sizes -1 (identical outputs for the target nodes).
6. Optimiser: the harness' Adam with constant lr 5e-4 and no weight decay (official AdamW with default wd 0.01 and a
   linear decay to 0; the harness has no scheduler hook). Batch 32 windows, every known sensor is a target in every
   step (official: 32 windows x 32 target nodes per step), so one harness epoch has fewer, larger steps: epochs 100,
   patience 15 (paper's value), model selection on known-sensor validation MAE (official: unseen-node validation MAE).
7. Loss: harness masked MAE in raw units on known sensors (official plain L1; zero targets are rare in PEMS).
8. Paper vs code (code followed): the paper's separate in/out aggregation with W1 [h || m_out || m_in], moment
   features (Mlp3) and Mlp1(t) initial state are, in the code, the forward/reversed-graph passes, the neighbour-mean
   offset and the tod input channel.
9. Units of the decoder: the official decoder adds the raw neighbour mean and feeds back / emits raw values, so the
   LSTM projection (bounded hidden state) must produce residuals in raw units. With PEMS flow (std 146 vs the
   official speed data) this does not train at lr 5e-4: after 1 epoch on PEMS08 the known-sensor validation MAE was
   104.7, the same as the neighbour-mean offset alone (98.7; last-value MAE 25.9). The decoder therefore runs on
   flow / std (offset, feedback and output divided by std, raw zero kept at 0, output multiplied back): the official
   computation expressed in units of one std. DEC_UNITS_STD = False restores raw units.
No learnable per-sensor parameters (Lipschitz features are fixed graph features); no per-sensor history is used, so
no set_unseen_days."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEC_UNITS_STD = True     # deviation 9: decoder works on flow / std instead of raw flow (False = official raw units)
TRAIN = dict(lr=5e-4, wd=0.0, bs=32, epochs=100, patience=15, clip=None)

N_ANCHORS, GNN_HID, ENC_IN, ENC_HID, DEC_HID, OUT_DIM, NLAYERS, FUTURE = 16, 64, 64, 64, 64, 1, 10, 12


def lipschitz_embedding(N, es, ed, ec, m=N_ANCHORS, seed=0):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G = csr_matrix((ec, (es, ed)), shape=(N, N))
    D = dijkstra(G, directed=True)
    a = np.random.default_rng(seed).choice(N, m, replace=False)
    fwd, bwd = D[a, :].T, D[:, a]                        # (N, m): sp(a_i -> v), sp(v -> a_i)
    # deviation 10: on PEMS04 almost no (anchor, sensor) pair is connected in BOTH directions, so the plain mean of
    # the two directed distances is inf nearly everywhere (all features equal, then 0/0 = NaN). Use the mean of the
    # finite directions; if neither is finite, the undirected road distance; only then 1.5 x the largest distance.
    nf = np.isfinite(fwd).astype(float) + np.isfinite(bwd)
    L = np.where(nf > 0, (np.nan_to_num(fwd, posinf=0) + np.nan_to_num(bwd, posinf=0)) / np.maximum(nf, 1), np.inf)
    U = dijkstra(G, directed=False)[a, :].T
    L = np.where(np.isfinite(L), L, U)
    fin = np.isfinite(L)
    L[~fin] = 1.5 * L[fin].max()
    return L / max(L.max(), 1e-9)


class FrigateConv(nn.Module):
    def __init__(self, fin, fout, d_lip=N_ANCHORS):
        super().__init__()
        self.lin = nn.Linear(fin, fout)
        self.lin_ew = nn.Linear(1, 16)
        self.gate = nn.Sequential(nn.Linear(16 + 2 * d_lip, 3), nn.ReLU(), nn.Linear(3, 1), nn.Sigmoid())

    def forward(self, x, src, dst, w, lip):              # x (B, T, N, F); edges src -> dst
        g = self.gate(torch.cat([self.lin_ew(w[:, None]), lip[dst], lip[src]], 1))    # (E, 1), i = dst, j = src
        msg = self.lin(x)[:, :, src] * g
        out = torch.zeros(*x.shape[:2], x.shape[2], msg.shape[-1], device=x.device, dtype=msg.dtype)
        out = out.index_add_(2, dst, msg)
        return F.normalize(out, p=2., dim=-1)


class GNN(nn.Module):
    def __init__(self, fin, hid, fout, nlayers):
        super().__init__()
        self.gc = nn.ModuleList([FrigateConv(fin, hid)] + [FrigateConv(hid, hid) for _ in range(nlayers - 2)]
                                + [FrigateConv(hid, fout)])

    def forward(self, x, raw, src, dst, w, lip):
        for conv in self.gc:
            x = F.relu(conv(x, src, dst, w, lip))
        nz = (raw != 0).to(raw.dtype)                    # raw (B, T, N)
        s = torch.zeros_like(raw).index_add_(2, dst, raw[:, :, src])
        c = torch.zeros_like(raw).index_add_(2, dst, nz[:, :, src])
        mean = torch.where(c > 0, s / c.clamp_min(1e-12), torch.zeros_like(s))      # NaN -> 0
        return x, mean


def forget_bias_one(lstm):
    for n, p in lstm.named_parameters():
        if 'bias' in n:
            k = p.shape[0]
            with torch.no_grad():
                p[k // 4:k // 2].fill_(1.)


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, C, dev = ctx['N'], ctx['C'], ctx['dev']
        self.N, self.C, self.mean, self.std = N, C, ctx['mean'], ctx['std']
        self.dead = -self.mean / self.std
        es, ed, ec = ctx['es'].astype(np.int64), ctx['ed'].astype(np.int64), ctx['ec'].astype(float)
        lip = lipschitz_embedding(N, es, ed, ec, seed=ctx['seed'])
        self.register_buffer('lip', torch.tensor(lip, dtype=torch.float32), persistent=False)
        self.register_buffer('src', torch.from_numpy(es), persistent=False)
        self.register_buffer('dst', torch.from_numpy(ed), persistent=False)
        self.register_buffer('w', torch.tensor(ec / ec.max(), dtype=torch.float32), persistent=False)

        self.gnn = GNN(2 + N_ANCHORS, GNN_HID, ENC_IN // 2, NLAYERS)
        self.enc = nn.LSTM(ENC_IN, ENC_HID, batch_first=True, num_layers=2, dropout=0.1)
        self.enc_h0 = nn.Parameter(torch.randn(2, ENC_HID)); self.enc_c0 = nn.Parameter(torch.randn(2, ENC_HID))
        self.dec = nn.LSTM(ENC_HID + OUT_DIM, DEC_HID, proj_size=OUT_DIM, batch_first=True, num_layers=2, dropout=0.1)
        self.dec_h0 = nn.Parameter(torch.randn(2, OUT_DIM)); self.dec_c0 = nn.Parameter(torch.randn(2, DEC_HID))
        self.s = nn.Parameter(torch.randn(1, OUT_DIM))
        forget_bias_one(self.enc); forget_bias_one(self.dec)

    def forward(self, x):                                # x (B, 12, N, C) -> (B, 12, N) standardised
        B, T, N, _ = x.shape
        v = x[..., 0]
        dead = ((v - self.dead).abs() < 1e-4).all(1, keepdim=True)          # (B, 1, N) sensor without data
        tod = torch.where(dead, torch.full_like(v, self.dead), (x[..., self.C - 2] - self.mean) / self.std)
        v = torch.where(dead, torch.full_like(v, self.dead), v)
        raw = v * self.std + self.mean
        raw = torch.where(raw.abs() < 1e-3, torch.zeros_like(raw), raw)
        feat = torch.cat([v[..., None], tod[..., None], self.lip[None, None].expand(B, T, -1, -1)], -1)

        hf, mf = self.gnn(feat, raw, self.src, self.dst, self.w, self.lip)
        hr, mr = self.gnn(feat, raw, self.dst, self.src, self.w, self.lip)            # reversed graph
        hs = torch.cat([hf, hr], -1)                     # (B, T, N, 64)
        node_mean = ((mf + mr) / 2).mean(1)              # (B, N) raw

        seq = hs.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        h0 = self.enc_h0[:, None].expand(-1, B * N, -1).contiguous()
        c0 = self.enc_c0[:, None].expand(-1, B * N, -1).contiguous()
        enc = self.enc(seq, (h0, c0))[0][:, -1:]         # (BN, 1, 64)

        u = self.std if DEC_UNITS_STD else 1.0           # deviation 9
        nm = node_mean.reshape(B * N, 1, 1) / u
        last = self.s[None].expand(B * N, 1, -1)
        h = self.dec_h0[:, None].expand(-1, B * N, -1).contiguous()
        c = self.dec_c0[:, None].expand(-1, B * N, -1).contiguous()
        outs = []
        for _ in range(FUTURE):
            last, (h, c) = self.dec(torch.cat([enc, last + nm], -1), (h, c))
            outs.append(last + nm)
        y = torch.cat(outs, 1).view(B, N, FUTURE).transpose(1, 2) * u        # raw units
        return (y - self.mean) / self.std
