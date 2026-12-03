"""Cini, Marisca, Zambon, Alippi, "Taming Local Effects in Graph-based Spatiotemporal Forecasting", NeurIPS 2023
(arXiv 2302.04071), reimplemented in plain PyTorch from the paper and the official code
(github.com/Graph-Machine-Learning-Group/taming-local-effects-stgnns, built on tsl; model
lib/nn/models/base/time_then_graph_isotropic.py + prototypes.py, embeddings lib/nn/layers/embeddings.py, regulariser
lib/nn/predictor.py, configs config/static/{benchmarks,tab_pems}.yaml, model/ttg_iso.yaml, embedding/*.yaml) as a
transductive plug-in for bench_unseen.py.

Which model / regulariser: the paper's transfer experiment (Sec. 7 "Transfer", Tab. 5, Tab. 6 = PEMS04 with 1 day /
3 days / 1 week / 2 weeks of target data, App. A "Transfer learning experiment") trains a global-local TTS-IMP
(time-then-space, isotropic message passing) with node embeddings fed to encoder and decoder, then fits only the new
nodes' embeddings with all shared weights frozen. Of the two regularisers it proposes, the clustering one is used
here (REG = 'clustering'): it is the best variant on PEMS04 in Tab. 5 (19.91 vs 20.19 variational vs 20.27 plain) and
in 3 of the 4 columns of Tab. 6 (variational wins only at 1 day), ties on PEMS08, and it is the one the paper keeps
active while fitting the new embeddings (lambda raised to 10), which is what fit_loss() does. REG = 'variational' and
REG = 'none' are also implemented (see the bottom of this docstring).

Official model (what is reproduced here):
  inputs        target x (flow, globally standardised: tsl StandardScaler over time and nodes, as in the harness)
                concatenated with exogenous u = [sin, cos of time of day] (datetime_encoded('day')) + one-hot day of
                week (datetime_onehot('weekday')), 9 dims (add_exogenous True in benchmarks.yaml), and the node
                embedding (add_embedding_before ['encoding', 'decoding'], ttg_iso.yaml).
  encoder       Linear(1 + 9 + 32 -> 64), no activation (STGNN.encoder).
  time          1-layer GRU (tsl RNN, cell 'gru', return_only_last_state) over the 12 steps of every node, hidden 64.
  space         2 x NonlinearDiffConv (tab_pems.yaml: add_backward True -> tsl DiffConv k = 1, root_weight True,
                'asym' norm): out = ELU(W [h, P_f h, P_b h] + b), P_f = mean over in-neighbours (edges src -> dst
                normalised by the in-degree of dst), P_b = the same on the reversed edges; binary directed road
                graph without self loops (dataset/pems.yaml: method binary, include_self False). No residual.
  decoder       tsl MLPDecoder on [h, emb]: Linear(64 + 32 -> 64) -> ELU -> Linear(64 -> 12) (one output per step).
  sizes         hidden 64, embedding 32 (benchmarks.yaml; App. A "64 neurons ... embedding size 32").
  clustering    (ClusterizedNodeEmbedding, embedding/clusterized.yaml, App. A) embedding table V (N, 32) and
                assignment logits S (N, K) per node, centroids C (K, 32) shared, K = 10 (App. A; the yaml says 5),
                all initialised U(-1/sqrt(d), 1/sqrt(d)), S ~ U(0, 1). Loss = mean_i || V_i - M_i C ||_2 with
                M = softmax(S / tau + Gumbel noise) (estimator 'gt', exactly as in the code: noise not divided by
                tau); tau starts at 1 and is multiplied by 0.97 at the start of every epoch (floor 1e-4); weight 0 for
                the first 5 warm-up epochs (EmbeddingPredictor.warm_up = 5), then lambda = 0.5 (App. A); at the start
                of epoch 5 the centroids are set by K-means on V and S is set to cdist(V, C) (init_centroids, as in
                the code). The embedding enters the forward pass directly (no clustering in the forward pass).
  training      Adam lr 3e-3 (optimizer/lr0.003_gamma0.25.yaml), batch 64, grad-norm clip 5 (default.yaml), MAE loss,
                early stopping on validation MAE with patience 50, at most 300 epochs (benchmarks.yaml).
  transfer      (App. A) fit only the new nodes' V' and S' with the centroids C fixed, clustering weight raised to
                lambda = 10, everything else frozen.

Mapping to this benchmark: the known sensors are the source network (model + their embeddings trained jointly); the
unseen sensors are the new nodes of the transfer experiment. NODE_PARAMS = ['emb', 'assign'] (V and S rows); the
harness resets the unseen rows to the known rows' mean (k = 0 stops there) and fits them on the unseen sensors' last
k days with everything else (incl. the centroids) frozen, adding fit_loss(hc) = 10 * clustering loss on those rows.

Deviations (forced by the benchmark protocol / harness, or choices where needed):
  1. Fitting (harness): Adam lr 1e-2, batch 32, at most --fit_steps (400) steps, early stopping on the last 20 % of
     the k-day windows, MAE on the unseen sensors only, unseen rows initialised at the known rows' mean. Official:
     lr 1e-3, up to 2000 epochs with patience 100 on a separate validation week, V' ~ U(-1/sqrt(d), 1/sqrt(d)),
     S' ~ U(0, 1), loss on the whole new network.
  2. New nodes join the existing network instead of forming a separate network: during training (and validation)
     the unseen sensors are dead, so they are removed from the graph (their rows / columns zeroed before the degree
     normalisation), as new nodes do not exist in the source network; once their live inputs are given (fitting,
     test) the full graph is used. The switch is per batch, on whether all unseen sensors' inputs are dead (as in
     eac.py). Training / validation losses are on the known sensors only (harness).
  3. No learning-rate schedule: the official MultiStepLR (gamma 0.25 at epochs 50, 100, 150) cannot be expressed
     through the harness, which has no scheduler hook for plug-ins; the initial lr 3e-3 is kept constant.
  4. Epoch length: one harness epoch is a full pass over the training windows (~157 / 165 batches of 64 on PEMS04 /
     PEMS08) instead of at most 300 random batches; max epochs (300) and patience (50) are kept in epochs.
  5. The clustering loss and the K-means initialisation during training use the known sensors' rows only (the
     unseen sensors do not exist then; their rows are reset by the harness anyway). K-means uses random_state = seed.
  6. Inputs: flow + time of day / day of week (the benchmark's common information set), which matches the official
     setup (target + datetime covariates). Loss is the harness' masked MAE in raw units (official: masked MAE on the
     inverse-transformed output, scale_target False), so the same objective.
  7. Single network: the official transfer pre-trains on 3 PEMS datasets and transfers to the 4th; here the source
     network is the 80 % known sensors of the same dataset (the benchmark's new-sensor protocol).
No other per-sensor learnable parameters (GRU, encoder, message passing, decoder and centroids are shared).

REG = 'variational' (VariationalNodeEmbedding): NODE_PARAMS = ['emb', 'log_var']; mean ~ U(-0.01, 0.01), log_var =
log 0.2 (code; the paper writes sigma = 0.2); training samples mu + sigma * eps, adds beta * KL(N(mu, sigma) || N(0, I))
(mean over the known sensors) with beta = 0.05 after the 5 warm-up epochs; evaluation uses the posterior mean. For
fitting the paper removes the regulariser, so fit_loss returns 0 and (the harness fits in eval mode) only the mean rows
change. REG = 'none': plain embedding table (the paper's 'Embeddings' row), NODE_PARAMS = ['emb']."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REG = 'clustering'                  # 'clustering' (default, see docstring), 'variational' or 'none'
TRAIN = dict(lr=3e-3, wd=0.0, bs=64, epochs=300, patience=50, clip=5)
NODE_PARAMS = {'clustering': ['emb', 'assign'], 'variational': ['emb', 'log_var'], 'none': ['emb']}[REG]

HID, EMB, N_EXOG, L, H = 64, 32, 9, 12, 12
WARM_UP = 5                                         # EmbeddingPredictor.warm_up: no regulariser before this epoch
K_CLUST, LAMBDA, LAMBDA_FIT, TAU_DECAY = 10, 0.5, 10.0, 0.97
BETA, INIT_VAR = 0.05, 0.2


def asym_norm(A):
    """tsl asymmetric_norm(dim=1) on edges src -> dst: P[dst, src] = A[src, dst] / in-degree(dst), as (N, N)."""
    At = A.t()
    deg = At.sum(1, keepdim=True)
    return torch.where(deg > 0, At / deg.clamp_min(1e-12), torch.zeros_like(At))


class DiffConvELU(nn.Module):
    """tsl DiffConv(k=1, root_weight=True, add_backward=True) + ELU: ELU(W [x, P_f x, P_b x] + b)."""

    def __init__(self, fin, fout):
        super().__init__()
        self.lin = nn.Linear(3 * fin, fout)

    def forward(self, h, Pf, Pb):                   # h (B, N, F)
        return F.elu(self.lin(torch.cat([h, torch.matmul(Pf, h), torch.matmul(Pb, h)], -1)))


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, C = ctx['N'], ctx['C']
        self.C, self.dead, self.seed = C, -ctx['mean'] / ctx['std'], ctx['seed']
        A = torch.tensor(ctx['A'], dtype=torch.float32)
        A.fill_diagonal_(0)                         # include_self False (root weight instead)
        known = torch.from_numpy(~ctx['hold']).float()
        Ak = A * known[:, None] * known[None, :]
        self.register_buffer('Pf_full', asym_norm(A)); self.register_buffer('Pb_full', asym_norm(A.t()))
        self.register_buffer('Pf_known', asym_norm(Ak)); self.register_buffer('Pb_known', asym_norm(Ak.t()))
        self.register_buffer('hc', torch.from_numpy(np.where(ctx['hold'])[0]))
        self.register_buffer('kc', torch.from_numpy(np.where(~ctx['hold'])[0]))
        # epoch counter and Gumbel temperature live in the state dict so that harness checkpoints resume them
        self.register_buffer('epoch', torch.tensor(-1, dtype=torch.long))
        self.register_buffer('tau', torch.tensor(1.0))

        # node embeddings (the only per-sensor parameters)
        b = 1.0 / math.sqrt(EMB)
        if REG == 'variational':
            self.emb = nn.Parameter(torch.empty(N, EMB).uniform_(-1e-2, 1e-2))
            self.log_var = nn.Parameter(torch.full((N, EMB), math.log(INIT_VAR)))
        else:
            self.emb = nn.Parameter(torch.empty(N, EMB).uniform_(-b, b))
        if REG == 'clustering':
            self.centroids = nn.Parameter(torch.empty(K_CLUST, EMB).uniform_(-b, b))
            self.assign = nn.Parameter(torch.empty(N, K_CLUST).uniform_(0.0, 1.0))

        self.encoder = nn.Linear(1 + N_EXOG + EMB, HID)
        self.gru = nn.GRU(HID, HID, num_layers=1, batch_first=True)
        self.mp = nn.ModuleList([DiffConvELU(HID, HID) for _ in range(2)])
        self.dec = nn.Sequential(nn.Linear(HID + EMB, HID), nn.ELU(), nn.Linear(HID, H))

    # ---------------------------------------------------------------- epoch hooks (official on_train_epoch_start)
    def train(self, mode=True):
        super().train(mode)
        if mode:                                    # bench_unseen calls model.train() once at the start of each epoch
            self.epoch += 1
            if REG == 'clustering':
                if int(self.epoch) == WARM_UP:
                    self.init_centroids()
                self.tau.mul_(TAU_DECAY).clamp_(min=1e-4)
        return self

    @torch.no_grad()
    def init_centroids(self):
        from sklearn.cluster import KMeans
        X = self.emb[self.kc].detach().cpu().numpy()
        km = KMeans(n_clusters=K_CLUST, random_state=self.seed, n_init='auto').fit(X)
        self.centroids.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=self.emb.device))
        self.assign.copy_(torch.cdist(self.emb, self.centroids))

    # ---------------------------------------------------------------- regularisers
    def clustering_loss(self, rows):
        logits = self.assign[rows]
        g = -torch.log(-torch.log(torch.rand_like(logits)))
        M = torch.softmax(logits / self.tau + g, -1)    # estimator 'gt'
        return torch.norm(self.emb[rows] - M @ self.centroids, p=2, dim=-1).mean()

    def kl(self, rows):
        mu, lv = self.emb[rows], self.log_var[rows]
        return (-0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp(), -1)).mean()

    def extra_loss(self):
        if int(self.epoch) < WARM_UP or REG == 'none':
            return torch.zeros((), device=self.emb.device)
        if REG == 'clustering':
            return LAMBDA * self.clustering_loss(self.kc)
        return BETA * self.kl(self.kc)

    def fit_loss(self, hc):
        if REG == 'clustering':                    # App. A: centroids fixed, lambda raised to 10 for the new nodes
            return LAMBDA_FIT * self.clustering_loss(hc)
        return torch.zeros((), device=self.emb.device)  # variational: regulariser removed at fine-tuning (App. A)

    # ---------------------------------------------------------------- forward
    def node_emb(self):
        if REG == 'variational' and self.training:
            return self.emb + torch.exp(self.log_var / 2) * torch.randn_like(self.emb)
        return self.emb

    def forward(self, x):                           # x (B, 12, N, C) -> (B, 12, N) standardised
        B, T, N, _ = x.shape
        absent = bool(self.hc.numel()) and bool(((x[:, :, self.hc, 0] - self.dead).abs() < 1e-4).all())
        Pf, Pb = (self.Pf_known, self.Pb_known) if absent else (self.Pf_full, self.Pb_full)
        tod = x[:, :, 0, self.C - 2] * 2 * math.pi
        dow = (x[:, :, 0, self.C - 1] * 7).round().long() % 7
        u = torch.cat([torch.sin(tod)[..., None], torch.cos(tod)[..., None], F.one_hot(dow, 7).float()], -1)
        e = self.node_emb()                         # (N, EMB)
        h = torch.cat([x[..., :1], u[:, :, None].expand(-1, -1, N, -1), e[None, None].expand(B, T, -1, -1)], -1)
        h = self.encoder(h)                         # (B, T, N, HID)
        # the harness fits the new rows in eval mode with gradients; cuDNN's RNN has no eval-mode backward, so the
        # native kernel is used then (same function: the GRU has no dropout)
        with torch.backends.cudnn.flags(enabled=self.training or not torch.is_grad_enabled()):
            _, hT = self.gru(h.permute(0, 2, 1, 3).reshape(B * N, T, HID))
        h = hT[-1].view(B, N, HID)
        for layer in self.mp:
            h = layer(h, Pf, Pb)
        return self.dec(torch.cat([h, e[None].expand(B, -1, -1)], -1)).transpose(1, 2)
