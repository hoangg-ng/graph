"""EAC (Chen, Liang, "Expand and Compress: Exploring Tuning Principles for Continual Spatio-Temporal Graph Forecasting",
ICLR 2025, arXiv 2410.12593), reimplemented from the paper and the official code (github.com/Onedean/EAC; model
src/model/model.py EAC_Model + src/model/gcn_conv.py BatchGCNConv, trainer src/trainer/default_trainer.py, config
conf/PEMS/eac.json) as a transductive plug-in for bench_unseen.py.

Official method (what is reproduced here):
  backbone      TrafficStream-style (EAC_Model): input = the 12 standardised flow steps of each node as a 12-dim feature;
                gcn1 = BatchGCNConv(12 -> 64, gcn=False): Linear(adj @ x) + Linear_noBias(x), adj = row-normalised
                undirected road graph adj / (rowsum + 1e-6), no self loops; ReLU; tcn1 = Conv1d(1 -> 1, kernel 3,
                dilation 1, padding 1) sliding over the 64 hidden features of each node; gcn2 = BatchGCNConv(64 -> 12);
                residual + the raw (un-prompted) input; GELU; fc Linear(12 -> 12) -> 12 horizons; dropout 0.
  prompt        "expand": a node-level prompt added to the input, x <- x + P[node]; "compress": P is low-rank,
                P = U V with U (N, r) per-node coefficients and V (r, 12) a shared basis, rank r = 6, both initialised
                U(-0.1, 0.1).
  first period  (year == begin_year) backbone, U and V trained jointly on the nodes that exist then.
  later periods backbone (gcn1, tcn1, gcn2, fc) frozen; U is expanded with fresh rows for the new nodes
                (expand_adaptive_params) and U, V are tuned on the new period's data.
  hyper-params  AdamW lr 0.03, batch 64, 100 epochs, early stopping patience 5 (stop when 6 epochs in a row fail
                to improve the validation MAE), MSE loss, no clipping, no scheduler (conf/PEMS/eac.json).

Mapping to this benchmark: the known sensors are EAC's first period (backbone + their prompt rows + V trained
jointly); a new sensor is a node added in the next period. The harness resets the new rows of U to the known rows'
mean (k = 0 stops there) and fits them on the new sensors' last k days with everything else frozen.
NODE_PARAMS = ['U']: U is the only per-node factor of the compressed prompt; V is the shared basis and stays frozen
at fit time (it is shared by all sensors, so tuning it would also change the known sensors' prompts, which the
protocol does not allow). A new sensor therefore gets r = 6 free parameters, its coefficients on the learned basis.

Deviations (forced by the benchmark protocol / harness, or choices where needed):
  1. Fit stage: only U[new] is tuned (harness: Adam lr 1e-2, batch 32, at most --fit_steps steps, early stopping on
     the last 20 % of the k-day windows, MAE loss), starting from the known rows' mean instead of U(-0.1, 0.1).
     Official later-period tuning also updates V and uses lr 0.03 / MSE on the whole new period.
  2. Graph: in training (unseen sensors dead in the whole batch) the unseen sensors are removed from the graph
     (rows / columns zeroed before row normalisation), as in EAC's first period where new nodes do not exist; with
     their live inputs (fitting and test) the full graph is used, as EAC's frozen backbone uses the next period's
     expanded graph. The switch is made per batch on whether all unseen sensors' inputs are dead.
     The benchmark's directed edge list is symmetrised (EAC builds an undirected networkx graph).
  3. Loss: the harness' masked MAE (raw units) instead of MSE; validation MAE on the known sensors (as official).
  4. Optimiser: the harness' Adam with wd 0 instead of AdamW (decoupled weight decay 0.01, the torch default);
     decoupled decay cannot be expressed through the harness' Adam weight_decay.
  5. Early stopping: harness stops when wait >= patience, so patience = 6 reproduces the official counter > 5.
  6. Inputs: flow only, as in the official model (time-of-day / day-of-week channels are not used). The official
     code standardises inputs and regresses raw targets; here the output is standardised (harness interface).
No other per-sensor parameters."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN = dict(lr=0.03, wd=0.0, bs=64, epochs=100, patience=6, clip=None)
NODE_PARAMS = ['U']

HID, RANK, L, H, DROPOUT = 64, 6, 12, 12, 0.0


def row_norm(A):
    return A / (A.sum(1, keepdim=True) + 1e-6)


class BatchGCNConv(nn.Module):
    """Official BatchGCNConv with gcn=False: weight_neigh(adj @ x) + weight_self(x) (no bias on the self term)."""

    def __init__(self, fin, fout):
        super().__init__()
        self.weight_neigh = nn.Linear(fin, fout, bias=True)
        self.weight_self = nn.Linear(fin, fout, bias=False)

    def forward(self, x, adj):                                  # x (B, N, F), adj (N, N)
        return self.weight_neigh(torch.matmul(adj, x)) + self.weight_self(x)


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N = ctx['N']
        A = torch.tensor(np.maximum(ctx['A'], ctx['A'].T), dtype=torch.float32)
        A.fill_diagonal_(0)
        known = torch.from_numpy(~ctx['hold']).float()
        self.register_buffer('adj_full', row_norm(A))
        self.register_buffer('adj_known', row_norm(A * known[:, None] * known[None, :]))
        self.register_buffer('hc', torch.from_numpy(np.where(ctx['hold'])[0]))
        self.dead = -ctx['mean'] / ctx['std']
        self.gcn1 = BatchGCNConv(L, HID)
        self.tcn1 = nn.Conv1d(1, 1, kernel_size=3, dilation=1, padding=1)
        self.gcn2 = BatchGCNConv(HID, L)
        self.fc = nn.Linear(L, H)
        self.U = nn.Parameter(torch.empty(N, RANK).uniform_(-0.1, 0.1))   # per-node prompt coefficients
        self.V = nn.Parameter(torch.empty(RANK, L).uniform_(-0.1, 0.1))   # shared prompt basis

    def forward(self, x):                                       # x (B, 12, N, C) -> (B, 12, N) standardised
        x0 = x[..., 0].transpose(1, 2)                          # (B, N, 12)
        B, N, _ = x0.shape
        absent = bool(self.hc.numel()) and bool((x0[:, self.hc] == self.dead).all())
        adj = self.adj_known if absent else self.adj_full
        h = x0 + (self.U @ self.V)[None]                        # node-level low-rank prompt on the input
        h = F.relu(self.gcn1(h, adj))                           # (B, N, 64)
        h = self.tcn1(h.reshape(B * N, 1, HID)).reshape(B, N, HID)
        h = self.gcn2(h, adj)                                   # (B, N, 12)
        h = self.fc(F.gelu(h + x0))
        h = F.dropout(h, p=DROPOUT, training=self.training)
        return h.transpose(1, 2)
