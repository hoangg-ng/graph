"""ST-FiT (Lei, Dong, Li, Chen, "ST-FiT: Inductive Spatial-Temporal Forecasting with Limited Training Data", AAAI 2025,
arXiv 2412.10912), reimplemented from the paper and the official code (github.com/LzyFischer/InductiveST; ST-FiT =
configs/STGCN_ST/PEMS0{4,8}.yml with model STGCN_n, trainer src/trainer/train.py) as a plug-in for bench_unseen.py.

Official pipeline (what is reproduced here, file names refer to the official repo):
  backbone      STGCN_n (src/model/stgcn_n): 2 ST-Conv blocks, each = gated causal temporal conv (GLU, kernel 3) ->
                ChebConv (K = 3, sym. normalisation, lambda_max = 2, PyG) -> ReLU -> gated temporal conv -> dropout 0;
                no layer norm; hidden 64; time 12 -> 10 -> 8 -> 6 -> 4; Linear(4 * 64 -> 12) on the flattened output.
  temporal aug. (STGCN_n.forward, aug_node) VAE over the whole 24-step window (12 in + 12 out, all input channels):
                one-shot linear encoder (mu, logvar), z = mu + eps * std * 0.1, one-shot linear decoder. Each training
                step draws |V_train| random pairs (with replacement) of training nodes and mixes their latents with
                lambda = 0.5 -> |V_train| pseudo nodes, decoded to 24-step windows; their 12 input steps are appended
                to the node set (the pseudo nodes take part in graph learning and message passing).
                VAE loss = 2-weighted KL [mean over windows of -2 * sum(1 + logvar - mu^2 - e^logvar)] + similarity
                MSE(window_i, pseudo) + MSE(window_j, pseudo); forecast-consistency loss L_fst = MAE (raw units)
                between the backbone forecast of the pseudo nodes and the pseudo nodes' own decoded last 12 steps.
  graph learner (src/model/graph_learner/simlearner.py, cosine, dynamic) no road graph is used at all: per sample,
                h = L2norm(Linear(C * 12 -> 64)(input window)), S = h h^T (B, N, N); S min-max normalised over the batch
                tensor, minus sparse_threshold 0.9; logits exp(10 [S, -S]); hard Gumbel-softmax (tau 1, straight
                through) -> binary graph whose sampled edges (weight 1, gradient straight through) feed ChebConv.
                At inference the graph is sampled the same way over all (incl. new) nodes.
  training      (src/trainer/train.py) one Adam over all parameters, alternating by epoch: even epochs update only
                the VAE with 0.01 * (KL + sim) + L_fst (backbone and graph learner frozen, loss only on pseudo nodes);
                odd epochs update backbone + graph learner with the MAE on the real training nodes only (VAE frozen,
                pseudo nodes are still generated and used as context). lr 2e-3 with MultiStepLR([1, 50, 100], 0.5)
                stepped on odd epochs only, wd 1e-4, batch 16, 100 epochs, early stopping tolerance 10 counted on odd
                epochs only, model selection on validation MAE of the training nodes.

Deviations (forced by the benchmark protocol / harness, or choices where paper and code disagree):
  1. Node split: the benchmark's 80 % known / 20 % unseen (rng 123) instead of ST-FiT's BFS-connected 10 % training
     nodes. During training the unseen sensors are removed from the node set (as in ST-FiT, where untrained nodes do
     not exist at training time) instead of being fed as dead sensors; their output rows are 0 and excluded from the
     loss by the harness. Number of pseudo nodes = number of known sensors (code: |V_train|).
  2. Input channels: flow, time of day, day of week (the benchmark's common information set) instead of the code's
     flow, occupancy, speed (input_size 3 in both). Set USE_OS = True for the original channels (dead sensors' occupancy
     and speed are then zeroed too, so the 'krig' run does not leak).
  3. Loss on the real nodes: the harness' masked MAE (zeros in the target ignored) instead of the plain MAE.
  4. Learning rate: constant 1e-3 (the harness has no scheduler hook). The official schedule is 2e-3 for the first two
     epochs and 1e-3 from then until the last epoch, so this matches it for 98 of 100 epochs.
  5. Early stopping: the harness validates after every epoch; the VAE-only epochs cannot change validation predictions
     (pseudo nodes are training-only) except for the Gumbel sampling noise, so patience = 2 x 10 = 20 epochs mirrors
     the official 10 backbone epochs.
  6. Validation: harness protocol (unseen sensors present as dead sensors, MAE on known sensors), official code drops
     them. Evaluation batches are 64 (harness) instead of 16; the graph's min-max normalisation is over the batch.
  7. The paper's L_gf = L_fst + L_ori and cosine similarity loss (Eq. 5) differ from the official code (L_ori only in
     backbone epochs; MSE similarity, the config default aug_loss = 'MSE'); the code is followed.
  8. Unused modules of the official code (the encoder LSTM, decoder LSTMCell, layer norm / batch norm, VAE high-pass
     path with is_vae = False) are not instantiated; they receive no gradient there, so results are unaffected.
  9. ChebConv on the per-sample learned graph is computed densely (B, N, N) rather than with PyG sparse edge lists;
     only sampled edges enter the normalisation and receive gradient, so it is numerically the same operator.
 10. The harness passes only the 12 input steps to forward(); the 12 future steps of the known sensors (needed by the
     VAE, which encodes the 24-step window) are looked up from ctx['data'] by matching the batch to its training
     origin (known sensors only; unseen sensors' data are never read).
No learnable per-sensor parameters: the model is inductive (graph learned from each window's values)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

USE_OS = False                      # True: official input channels flow, occupancy, speed (see deviation 2)
TRAIN = dict(lr=1e-3, wd=1e-4, bs=16, epochs=100, patience=20, clip=None)

HID, LATENT, KT, KCHEB = 64, 64, 3, 3
ANCHOR_LAMBDA, VAE_VAR, KL_W, AUG_W = 0.5, 0.1, 2.0, 0.01
SPARSE_TH, GUMBEL_TAU = 0.9, 1.0


class TemporalConv(nn.Module):
    """Official TemporalConv (GLU): (x_p + align(x)) * sigmoid(x_q), causal conv (Kt, 1) without padding."""

    def __init__(self, cin, cout, kt=KT):
        super().__init__()
        self.cin, self.cout, self.kt = cin, cout, kt
        self.align = nn.Conv2d(cin, cout, 1) if cin > cout else None
        self.conv = nn.Conv2d(cin, 2 * cout, (kt, 1))

    def forward(self, x):                                       # x (B, L, N, C) -> (B, L - kt + 1, N, cout)
        x = x.permute(0, 3, 1, 2)                               # (B, C, L, N)
        if self.align is not None:
            xin = self.align(x)
        elif self.cin < self.cout:
            xin = F.pad(x, (0, 0, 0, 0, 0, self.cout - self.cin))
        else:
            xin = x
        xin = xin[:, :, self.kt - 1:]
        h = self.conv(x)
        out = (h[:, :self.cout] + xin) * torch.sigmoid(h[:, -self.cout:])
        return out.permute(0, 2, 3, 1)


class DenseChebConv(nn.Module):
    """PyG ChebConv(K, normalization='sym', lambda_max=2) on a per-sample weighted graph G (B, N, N), G[b, r, c] = edge
    r -> c. L_hat = -D^-1/2 A D^-1/2 (self loops removed, D = out-degree); messages r -> c: out = L_hat^T x."""

    def __init__(self, cin, cout, K=KCHEB):
        super().__init__()
        self.lins = nn.ModuleList(nn.Linear(cin, cout, bias=False) for _ in range(K))
        self.bias = nn.Parameter(torch.zeros(cout))
        for l in self.lins:
            nn.init.xavier_uniform_(l.weight)                   # PyG Linear 'glorot'

    @staticmethod
    def lap(G):
        n = G.shape[-1]
        M = G * ((G > 0) & ~torch.eye(n, dtype=torch.bool, device=G.device)).to(G.dtype)   # sampled edges only
        deg = M.sum(-1)                                         # isolated node -> 0 (PyG masked_fill), NaN-free grad
        d = torch.where(deg > 0, deg.clamp_min(1e-12).pow(-0.5), torch.zeros_like(deg))
        return -(d[:, :, None] * M * d[:, None, :]).transpose(1, 2)                         # (B, c, r)

    def forward(self, x, L):                                    # x (B, T, N, C), L (B, N, N) target x source
        tx0 = x
        out = self.lins[0](tx0)
        if len(self.lins) > 1:
            tx1 = torch.einsum('bcr,btrf->btcf', L, x)
            out = out + self.lins[1](tx1)
            for lin in self.lins[2:]:
                tx2 = 2 * torch.einsum('bcr,btrf->btcf', L, tx1) - tx0
                out = out + lin(tx2)
                tx0, tx1 = tx1, tx2
        return out + self.bias


class STConv(nn.Module):
    def __init__(self, cin, hid):
        super().__init__()
        self.t1, self.g, self.t2 = TemporalConv(cin, hid), DenseChebConv(hid, hid), TemporalConv(hid, hid)

    def forward(self, x, L):
        return self.t2(F.relu(self.g(self.t1(x), L)))           # dropout 0, batch_norm False in the config


class SimLearner(nn.Module):
    """Official SimLearner, node2edge 'cosine', dynamic graph, gumbel_softmax True, sparse_threshold 0.9."""

    def __init__(self, cin, L=12, hid=HID):
        super().__init__()
        self.fc = nn.Linear(cin * L, hid)

    def forward(self, x):                                       # x (B, L, N, C) -> binary graph (B, N, N)
        B, L, N, C = x.shape
        h = F.normalize(self.fc(x.permute(0, 2, 3, 1).reshape(B, N, C * L)), p=2, dim=2)   # (B, N, C, L) order
        S = torch.bmm(h, h.transpose(1, 2))
        S = (S - S.min()) / (S.max() - S.min()) - SPARSE_TH
        logits = torch.exp(torch.stack([S, -S], -1) * 10)
        return F.gumbel_softmax(logits, tau=GUMBEL_TAU, hard=True)[..., 0]


class VAE(nn.Module):
    """Official one-shot VAE: Linear(W*C -> latent) for mu and logvar, Linear(latent -> W*C) decoder."""

    def __init__(self, cin, W=24):
        super().__init__()
        self.W, self.C = W, cin
        self.fc_mu, self.fc_logvar = nn.Linear(W * cin, LATENT), nn.Linear(W * cin, LATENT)
        self.dec = nn.Linear(HID, W * cin)

    def encode(self, x):                                        # x (R, W, C)
        x = x.reshape(-1, self.W * self.C)
        return self.fc_mu(x), self.fc_logvar(x)

    def decode(self, z):
        return self.dec(z).view(-1, self.W, self.C)


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        N, C, dev = ctx['N'], ctx['C'], ctx['dev']
        self.N, self.mean, self.std = N, ctx['mean'], ctx['std']
        self.ch = [0, 1, 2] if USE_OS else [0, C - 2, C - 1]
        cin = len(self.ch)
        self.dead = -self.mean / self.std
        kc = torch.from_numpy((~ctx['hold']).nonzero()[0]).long().to(dev)
        self.register_buffer('kc', kc, persistent=False)
        self.Nk = len(kc)

        self.block1, self.block2 = STConv(cin, HID), STConv(HID, HID)
        self.out = nn.Linear(HID * 4, 12)
        self.graph = SimLearner(cin)
        self.vae = VAE(cin)

        # training-origin lookup for the 12 future steps (known sensors only; deviation 10)
        data = ctx['data']
        org = ctx['idx_train'].long().to(dev)
        win = data[org[:, None] + torch.arange(-11, 1, device=dev)][:, :, kc, 0].double().reshape(len(org), -1)
        g = torch.Generator(device='cpu').manual_seed(0)
        R = torch.randn(win.shape[1], 32, generator=g, dtype=torch.float64).to(dev)
        self.register_buffer('org', org, persistent=False)
        self.register_buffer('R', R, persistent=False)
        self.register_buffer('keys', win @ R, persistent=False)
        self.register_buffer('dk', data[:, kc][..., self.ch].contiguous(), persistent=False)  # known sensors only
        self.epoch, self._extra = -1, None

    # ---------------------------------------------------------------- alternating epochs (official trainer)
    def aug_epoch(self):
        return self.epoch % 2 == 0

    def train(self, mode=True):
        super().train(mode)
        if mode:                                                # bench_unseen calls model.train() once per epoch
            self.epoch += 1
            aug = self.aug_epoch()
            for n, p in self.named_parameters():
                p.requires_grad_(n.startswith('vae.') == aug)
        return self

    def extra_loss(self):
        e, self._extra = self._extra, None
        return e if e is not None else torch.zeros((), device=self.kc.device)

    # ---------------------------------------------------------------- forward
    def backbone(self, x):                                      # x (B, 12, N, cin) -> (B, 12, N)
        L = DenseChebConv.lap(self.graph(x))
        h = self.block2(self.block1(x, L), L)                   # (B, 4, N, HID)
        B, T, N, H = h.shape
        return self.out(h.permute(0, 2, 1, 3).reshape(B, N, T * H)).transpose(1, 2)

    def inputs(self, x):
        z = x[..., self.ch]
        if USE_OS:                                              # dead sensor: occupancy / speed also 0 (standardised)
            dead = (x[..., 0] - self.dead).abs().amax(1, keepdim=True) < 1e-6
            z = torch.where(dead[..., None] & (torch.arange(len(self.ch), device=x.device) > 0), torch.zeros_like(z), z)
        return z

    def future(self, xk):                                       # xk (B, 12, Nk) flow of known sensors
        q = xk.double().reshape(len(xk), -1) @ self.R
        t = self.org[torch.cdist(q, self.keys).argmin(1)]
        return self.dk[t[:, None] + torch.arange(1, 13, device=xk.device)]          # (B, 12, Nk, cin)

    def forward(self, x):                                       # x (B, 12, N, C) -> (B, 12, N) standardised flow
        if not self.training:
            return self.backbone(self.inputs(x))
        B, Nk = x.shape[0], self.Nk
        hist = self.inputs(x[:, :, self.kc])                    # unseen sensors removed (deviation 1)
        full = torch.cat([hist, self.future(x[:, :, self.kc, 0])], 1)       # (B, 24, Nk, cin)
        aug = self.aug_epoch()
        with torch.set_grad_enabled(aug):
            rows = full.permute(0, 2, 1, 3).reshape(B * Nk, 24, -1)
            mu, logvar = self.vae.encode(rows)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) * VAE_VAR
            kl = torch.mean(-KL_W * torch.sum(1 + logvar - mu ** 2 - logvar.exp(), 1))
            p0, p1 = torch.randint(0, Nk, (2, Nk), device=x.device)          # dynamic_mix, with replacement
            zb = z.view(B, Nk, -1)
            pz = ANCHOR_LAMBDA * zb[:, p0] + (1 - ANCHOR_LAMBDA) * zb[:, p1]
            pseudo = self.vae.decode(pz.reshape(B * Nk, -1)).view(B, Nk, 24, -1).permute(0, 2, 1, 3)   # (B, 24, Nk, cin)
            sim = F.mse_loss(full[:, :, p0], pseudo) + F.mse_loss(full[:, :, p1], pseudo)
        pred = self.backbone(torch.cat([hist, pseudo[:, :12]], 2))           # (B, 12, 2 Nk)
        out = torch.zeros(B, 12, self.N, device=x.device, dtype=pred.dtype)
        if aug:                                                 # VAE epoch: loss on pseudo nodes only
            fst = ((pred[:, :, Nk:] - pseudo[:, 12:, :, 0]) * self.std).abs().mean()
            self._extra = AUG_W * (kl + sim) + fst
            out[:, :, self.kc] = pred[:, :, :Nk].detach()
        else:                                                   # backbone epoch: MAE on real nodes (harness)
            self._extra = None
            out[:, :, self.kc] = pred[:, :, :Nk]
        return out
