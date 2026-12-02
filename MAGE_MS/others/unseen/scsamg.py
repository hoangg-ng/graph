"""SC-SAMG (Wang, Wang, Wang, Gan, Ju, "Cold-Start Traffic State Forecasting at Unseen Sensor Locations via
Support-Conditioned Meta-Graph Learning", Sensors 26(15):4995, 2026, doi 10.3390/s26154995). Reimplemented from
the paper text (no public code).

Paper -> this file
  Support-set encoder (Sec. 4.1, Eqs. 4-5): per sensor s_v = [mean, std, Theil-Sen slope (x window length),
    48-bin time-of-day profile, missing rate] of the support series, z_v = shared GRU (width 32) over the sensor's
    12-step support windows, r_v = [s_v; z_v]. C_uv = max over lags 0..3 of clipped lagged Pearson correlation
    corr(x_u(t + l), x_v(t)), diagonal 0, computed from data only (no grad).
  Graph learner (Sec. 4.2, Eqs. 6-11): e_v = MLP(r_v) (d = 16, no ID lookup); M = ReLU(Q K^T / sqrt(d) + eta C),
    diagonal masked, top-k (k = 20) per row, row softmax; A = gamma softmax(M) + (1 - gamma) A_dist with
    gamma = sigmoid(w^T mean_v r_v + b).
  Backbone (Sec. 4.3, Eqs. 12-16): AGCRN-style GRU, GConv(H) = (I + A) H (E W) + E b with shared weight pools,
    hidden 64, linear head on the last hidden state -> 12 horizons.
  Meta-learning (Sec. 4.4, Eqs. 17-20): first-order MAML over all parameters (encoder, graph learner, backbone);
    n = 3 inner SGD steps with alpha = 1e-3 on the support loss (masked MAE on the target sensors), embeddings
    and graph regenerated at each inner step; outer Adam beta = 1e-3, grad-norm clip 5. Pseudo-target tasks are
    sampled from the source (known) sensors, K in {1, 3, 7} days.
  Test (set_unseen_days): the unseen sensors are the targets; the support set is data[t_end - k*288 : t_end];
    n = 3 inner steps on it, then the adapted parameters and regenerated graph are used for the test forecasts.

Choices the paper leaves open (see report): GRU pooled by mean over windows; 2 AGCRN layers; A_dist = row-normalised
Gaussian kernel of road distance (symmetrised edge list); 30 % of known sensors as pseudo-targets per task (70/30
split); support period placed at a random position in the training span (not forced before the query batch);
outer loss = harness loss (all known sensors) instead of pseudo-targets only; meta-batch = 8 tasks, each with
8 of the 64 query windows; inner support mini-batch 64 windows in training, 256 at test; for k = 0 the unseen
sensors have an empty support (missing rate 1, zeros), known sensors' descriptors come from the
last 7 training days and the inner loop runs on the known sensors over those days (also used for the per-epoch
validation, so model selection sees the adapted model); 'full' uses [0, t_end) for everyone. Losses are masked MAE
in raw flow units (as the harness)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

TRAIN = dict(lr=1e-3, wd=0.0, bs=64, epochs=100, patience=20, clip=5)

D_EMB, HID, D_Z, TOD_BINS, TOPK = 16, 64, 32, 48, 20
INNER_STEPS, ALPHA, META_BATCH = 3, 1e-3, 8
SUP_BS_TRAIN, SUP_BS_TEST, GRU_WIN = 64, 256, 32
TARGET_FRAC, KS = 0.3, (1, 3, 7)


class Net(nn.Module):
    def __init__(self, d_s):
        super().__init__()
        self.sup_gru = nn.GRU(1, D_Z, batch_first=True)
        d_r = d_s + D_Z
        self.mlp = nn.Sequential(nn.Linear(d_r, 64), nn.ReLU(), nn.Linear(64, D_EMB))
        self.Wq = nn.Linear(D_EMB, D_EMB, bias=False); self.Wk = nn.Linear(D_EMB, D_EMB, bias=False)
        self.eta = nn.Parameter(torch.tensor(1.0))
        self.gate = nn.Linear(d_r, 1)
        cin = [1 + HID, HID + HID]
        self.Wg = nn.ParameterList(nn.Parameter(torch.randn(D_EMB, c, 2 * HID) * math.sqrt(1 / c / D_EMB)) for c in cin)
        self.bg = nn.ParameterList(nn.Parameter(torch.zeros(D_EMB, 2 * HID)) for _ in cin)
        self.Wc = nn.ParameterList(nn.Parameter(torch.randn(D_EMB, c, HID) * math.sqrt(1 / c / D_EMB)) for c in cin)
        self.bc = nn.ParameterList(nn.Parameter(torch.zeros(D_EMB, HID)) for _ in cin)
        self.head = nn.Linear(HID, 12)

    def graph(self, s, win, wmask, C, Adist):
        """s (N, d_s); win (N, W, 12) support windows; wmask (N,) 1 if the sensor has support; -> E, A."""
        N, W, L = win.shape
        _, h = self.sup_gru(win.reshape(N * W, L, 1))
        z = h[-1].view(N, W, D_Z).mean(1) * wmask[:, None]
        r = torch.cat([s, z], -1)
        E = self.mlp(r)
        M = F.relu(self.Wq(E) @ self.Wk(E).T / math.sqrt(D_EMB) + self.eta * C)
        M = M.masked_fill(torch.eye(N, dtype=torch.bool, device=M.device), float('-inf'))
        k = min(TOPK, N - 1)
        thr = M.topk(k, -1).values[:, -1:]
        M = M.masked_fill(M < thr, float('-inf'))
        gam = torch.sigmoid(self.gate(r.mean(0)))
        A = gam * torch.softmax(M, -1) + (1 - gam) * Adist
        return E, A

    def gconv(self, X, A, Wn, bn):                            # Wn = E W (N, i, o), bn = E b (N, o)
        AX = X + torch.einsum('nm,bmc->bnc', A, X)
        return torch.einsum('bni,nio->bno', AX, Wn) + bn

    def forward(self, x, s, win, wmask, C, Adist):
        """x (B, 12, N) standardised flow -> (B, 12, N)."""
        E, A = self.graph(s, win, wmask, C, Adist)
        B, L, N = x.shape
        inp = x.unsqueeze(-1)                                   # (B, L, N, 1)
        for li in range(2):
            Wg, bg = torch.einsum('nd,dio->nio', E, self.Wg[li]), E @ self.bg[li]
            Wc, bc = torch.einsum('nd,dio->nio', E, self.Wc[li]), E @ self.bc[li]
            H = x.new_zeros(B, N, HID); outs = []
            for t in range(L):
                X = inp[:, t]
                zr = torch.sigmoid(self.gconv(torch.cat([X, H], -1), A, Wg, bg))
                u, rg = zr.split(HID, -1)
                Ht = torch.tanh(self.gconv(torch.cat([X, rg * H], -1), A, Wc, bc))
                H = u * H + (1 - u) * Ht; outs.append(H)
            inp = torch.stack(outs, 1)
        return self.head(H).transpose(1, 2)                     # (B, 12, N)


class Model(nn.Module):
    def __init__(self, ctx):
        super().__init__()
        self.N, self.C, self.dev = ctx['N'], ctx['C'], ctx['dev']
        self.data, self.flow = ctx['data'], ctx['flow']
        self.mean, self.std = ctx['mean'], ctx['std']
        self.t_end = int(ctx['t_end'])
        self.hold = torch.from_numpy(ctx['hold']).to(self.dev)
        self.known = torch.where(~self.hold)[0]
        self.gen = torch.Generator(device=self.dev).manual_seed(int(ctx['seed']))
        es, ed, ec = ctx['es'], ctx['ed'], ctx['ec']
        Wd = np.zeros((self.N, self.N)); Wd[es, ed] = np.exp(-(ec / ec.std()) ** 2); Wd = np.maximum(Wd, Wd.T)
        Wd = Wd / np.maximum(Wd.sum(1, keepdims=True), 1e-9)
        self.register_buffer('Adist', torch.tensor(Wd, dtype=torch.float32))
        self.net = Net(2 + 1 + TOD_BINS + 1)
        self.snap = None
        self.test_feats = None                                   # set by set_unseen_days
        self.xo = torch.arange(-11, 1, device=self.dev); self.yo = torch.arange(1, 13, device=self.dev)

    # ---------------- support features (data only) ----------------
    def feats(self, lo, hi, has, n_win, rand):
        """Support period [lo, hi) for all sensors; has (N,) bool = sensor has support in that period."""
        x = self.data[lo:hi, :, 0]                               # (T, N) standardised
        obs = (self.flow[lo:hi] > 0) & has[None]
        T, N = x.shape
        o = obs.float(); cnt = o.sum(0).clamp_min(1)
        mu = (x * o).sum(0) / cnt
        sd = (((x - mu) ** 2) * o).sum(0).div(cnt).sqrt()
        miss = 1 - o.mean(0)
        # Theil-Sen slope on hourly means (<= 96 points), times the window length
        hrs = T // 12
        xh = (x[:hrs * 12] * o[:hrs * 12]).view(hrs, 12, N).sum(1); oh = o[:hrs * 12].view(hrs, 12, N).sum(1)
        sel = torch.linspace(0, hrs - 1, min(hrs, 96), device=x.device).long()
        yv = torch.where(oh[sel] > 0, xh[sel] / oh[sel].clamp_min(1), torch.full_like(xh[sel], float('nan')))
        tt = sel.float() / max(hrs - 1, 1)
        iu = torch.triu_indices(len(sel), len(sel), 1, device=x.device)
        sl = (yv[iu[1]] - yv[iu[0]]) / (tt[iu[1]] - tt[iu[0]])[:, None]
        tau = torch.nan_to_num(sl.nanmedian(0).values, 0.0)
        # time-of-day profile
        tod = (self.data[lo:hi, 0, self.C - 2] * 288).round().long().clamp(0, 287) * TOD_BINS // 288
        oh_t = F.one_hot(tod, TOD_BINS).float()                  # (T, 48)
        prof = (oh_t.T @ (x * o)) / (oh_t.T @ o).clamp_min(1)    # (48, N)
        s = torch.cat([mu[:, None], sd[:, None], tau[:, None], prof.T, miss[:, None]], -1) * has[:, None]
        s[:, -1] = torch.where(has, miss, torch.ones_like(miss))
        # lagged clipped Pearson correlation, lags 0..3 steps
        xc = torch.where(obs, x, mu[None].expand_as(x)) - mu
        Cm = torch.zeros(N, N, device=x.device)
        for l in range(4):
            a, b = xc[l:], xc[:T - l]                            # a = x_u(t + l), b = x_v(t)
            na, nb = a.norm(dim=0).clamp_min(1e-6), b.norm(dim=0).clamp_min(1e-6)
            Cm = torch.maximum(Cm, (a.T @ b) / (na[:, None] * nb[None]))
        Cm = Cm.clamp_min(0) * has[:, None] * has[None]
        Cm.fill_diagonal_(0)
        # support windows for the GRU (raw 12-step chunks inside the period)
        starts = (torch.randint(0, T - 11, (n_win,), device=x.device, generator=self.gen) if rand
                  else torch.linspace(0, T - 12, n_win, device=x.device).long())
        win = x[starts[:, None] + torch.arange(12, device=x.device)].permute(2, 0, 1) * obs[starts[:, None] +
              torch.arange(12, device=x.device)].permute(2, 0, 1)    # (N, W, 12)
        return dict(s=s, win=win, wmask=has.float(), C=Cm, Adist=self.Adist)

    def origins(self, lo, hi):
        return torch.arange(lo + 11, hi - 12, device=self.dev)

    def batch(self, ix, live):
        x = self.data[ix[:, None] + self.xo, :, 0]               # (B, 12, N)
        x = x * live + (1 - live) * (-self.mean / self.std)
        return x, self.flow[ix[:, None] + self.yo]

    def sup_loss(self, params, f, ix, live, tgt):
        x, y = self.batch(ix, live)
        p = functional_call(self.net, params, (x,), f) * self.std + self.mean
        p, y = p[..., tgt], y[..., tgt]
        m = (y != 0).float()
        return ((p - y).abs() * m).sum() / m.sum().clamp_min(1)

    def adapt(self, params, f, sup_ix, live, tgt, bs, rand):
        """First-order inner loop: n SGD steps on the support loss, graph regenerated every step."""
        fast = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        was = self.net.training; self.net.train()                # cuDNN GRU backward needs train mode (no dropout)
        for step in range(INNER_STEPS):
            if rand:
                ix = sup_ix[torch.randint(0, len(sup_ix), (min(bs, len(sup_ix)),), device=self.dev, generator=self.gen)]
            else:
                ix = sup_ix[torch.linspace(0, len(sup_ix) - 1, min(bs, len(sup_ix)), device=self.dev).long()]
            with torch.enable_grad():
                g = torch.autograd.grad(self.sup_loss(fast, f, ix, live, tgt), list(fast.values()), allow_unused=True)
            fast = {k: (v - ALPHA * gi if gi is not None else v).detach().requires_grad_(True)
                    for (k, v), gi in zip(fast.items(), g)}
        self.net.train(was)
        return {k: v.detach() for k, v in fast.items()}

    # ---------------- harness interface ----------------
    def forward(self, x):
        xf = x[..., 0]
        if not self.training:
            if self.test_feats is not None:                      # after set_unseen_days: adapted params in self.net
                return self.net(xf, **self.test_feats)
            # validation during training: the k = 0 deployment (adapt on the known sensors' last 7 days), cached
            key = tuple(p._version for p in self.net.parameters())
            if getattr(self, '_val_key', None) != key:
                self._val = self.deploy('0', dict(self.net.named_parameters())); self._val_key = key
            fast, f = self._val
            return functional_call(self.net, fast, (xf,), f)
        params = dict(self.net.named_parameters())
        outs = []
        for xc in xf.chunk(META_BATCH, 0):
            K = KS[int(torch.randint(0, len(KS), (1,), device=self.dev, generator=self.gen))]
            lo = int(torch.randint(0, self.t_end - K * 288 + 1, (1,), device=self.dev, generator=self.gen))
            hi = lo + K * 288
            perm = self.known[torch.randperm(len(self.known), device=self.dev, generator=self.gen)]
            tgt = perm[:max(1, int(TARGET_FRAC * len(self.known)))]
            has = ~self.hold
            live = has.float()
            f = self.feats(lo, hi, has, GRU_WIN, True)
            fast = self.adapt(params, f, self.origins(lo, hi), live, tgt, SUP_BS_TRAIN, True)
            # FO-MAML: forward at the adapted point, gradient flows to the shared init with identity Jacobian
            fp = {k: v + (fast[k] - v).detach() for k, v in params.items()}
            outs.append(functional_call(self.net, fp, (xc,), f))
        return torch.cat(outs, 0)

    def deploy(self, k, params):
        """Test-time task. k > 0: targets = unseen sensors, support = their (and everyone's) last k training days.
        k = 0 (no own data; also used for validation): unseen sensors absent from the support, the inner loop runs on
        the known sensors' last 7 training days (the paper has no K = 0 case)."""
        hi = self.t_end
        if k == '0':
            lo, has, tgt = hi - 7 * 288, ~self.hold, self.known
        else:
            lo = 0 if k == 'full' else hi - int(k) * 288
            has, tgt = torch.ones(self.N, dtype=torch.bool, device=self.dev), torch.where(self.hold)[0]
        f = self.feats(lo, hi, has, SUP_BS_TEST, False)
        return self.adapt(params, f, self.origins(lo, hi), has.float(), tgt, SUP_BS_TEST, False), f

    def set_unseen_days(self, k):
        if self.snap is None:
            self.snap = {n: p.detach().clone() for n, p in self.net.named_parameters()}
        with torch.no_grad():
            for n, p in self.net.named_parameters():
                p.copy_(self.snap[n])
        fast, f = self.deploy(k, dict(self.net.named_parameters()))
        with torch.no_grad():
            for n, p in self.net.named_parameters():
                p.copy_(fast[n])
        self.test_feats = f
