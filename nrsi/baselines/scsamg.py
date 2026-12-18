"""SC-SAMG (Wang et al., Sensors 26(15):4995, 2026) ported into our backbone (train.py --identity scsamg).

A sensor's identity is SC-SAMG's support-set representation, computed from its own k-day support set and added to the
model input through the same slot as the computed identities (embed() -> the model's prof_proj). Training is
SC-SAMG's episodic first-order MAML; at test the model adapts on the k support days.

Kept from the paper (Sec. 4.1, 4.4)
  support encoder   s_v = [mean, std, Theil-Sen slope, 48-bin time-of-day profile, missing rate] of the support series
                    (standardised flow); z_v = shared GRU (width 32) over 12-step support windows (mean over windows;
                    32 random windows per training task, 256 evenly spaced at test); e_v = MLP([s_v; z_v]) (84 -> 64 -> 16).
  episodes          meta-batch of 8 tasks per batch of 64 windows; per task a support length K in {1, 3, 7} days at a
                    random position in the training period, 30 % of the seen sensors as pseudo-new targets.
  FO-MAML           3 inner SGD steps, alpha = 1e-3, on the support loss; all parameters adapted; the outer gradient is
                    taken at the adapted point and applied to the shared initialisation; outer loss on all seen sensors.
  test              targets = new sensors; support = every sensor's k stored days (protocol.history_window); 3 inner
                    steps, then forecast with the adapted parameters. No 0-day case (the paper has none).
  validation        inner loop on the seen sensors' 7 days before the history anchor, MAE on the seen sensors.

Deviations (backbone and protocol)
  1. No meta-graph: the backbone's own spatial module is kept; only the representation e_v carries the support.
  2. e_v enters as an additive input prompt (16 -> 128) instead of AGCRN node-adaptive weight pools.
  3. Outer optimiser, schedule and model selection are the backbone's (Adam 0.02, wd 1e-4, <= 300 epochs, patience 30).
  4. Dropout (FFN, 0.3): training inner steps run in train mode; test / validation adaptation in eval mode.
  5. Inner loss = masked MAE on standardised flow (raw-unit loss made the inner steps diverge).
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

import protocol

D_EMB, D_Z, TOD_BINS = 16, 32, 48
D_S = 2 + 1 + TOD_BINS + 1
INNER_STEPS, ALPHA, META_BATCH = 3, 1e-3, 8
SUP_BS_TRAIN, SUP_BS_TEST, GRU_WIN = 64, 256, 32
TARGET_FRAC, KS = 0.3, (1, 3, 7)


def add_params(model, d):
    """r_v = [s_v; GRU(support windows)], e_v = MLP(r_v), mapped to the model width (same slot as NRSI)."""
    model.sc_gru = nn.GRU(1, D_Z, batch_first=True)
    model.sc_mlp = nn.Sequential(nn.Linear(D_S + D_Z, 64), nn.ReLU(), nn.Linear(64, D_EMB))
    model.prof_proj = nn.Linear(D_EMB, d)
    model.sc_feats = None                                                # set per task / deployment below


def embed(model):
    """Node representation e_v = MLP([s_v; mean_w GRU(support window w)]) from model.sc_feats."""
    f = model.sc_feats
    N_, W_, L_ = f['win'].shape
    # cuDNN's RNN has no eval-mode backward (test-time adaptation runs in eval mode): native kernel then, same function
    with torch.backends.cudnn.flags(enabled=model.training or not torch.is_grad_enabled()):
        _, h = model.sc_gru(f['win'].reshape(N_ * W_, L_, 1))
    z = h[-1].view(N_, W_, -1).mean(1) * f['wmask'][:, None]
    return model.sc_mlp(torch.cat([f['s'], z], -1))


def _mae(pred, y):
    m = (y != 0).float()
    return ((pred - y).abs() * m).sum() / m.sum().clamp_min(1)


class SupportTasks:
    def __init__(self, data, flow, t_end, hold, seq_len, horizon, mean, std, seed, dev, grid):
        """grid: (s0, D, steps_per_day) of the stored-history day grid (protocol.day_grid)."""
        self.data, self.flow, self.t_end = data, flow, int(t_end)
        self.N, self.C = data.shape[1], data.shape[2]
        self.mean, self.std, self.dev = mean, std, dev
        self.hold = torch.as_tensor(hold, device=dev)
        self.known = torch.where(~self.hold)[0]
        self.unseen = torch.where(self.hold)[0]
        self.xo = torch.arange(-(seq_len - 1), 1, device=dev); self.yo = torch.arange(1, horizon + 1, device=dev)
        self.L, self.H = seq_len, horizon
        self.gen = torch.Generator(device=dev).manual_seed(int(seed))
        self.grid = grid
        self.windows = {}                                       # (k, end) -> [lo, hi) used at test (logged)

    def feats(self, lo, hi, has, n_win, rand):
        """Support features of every sensor from [lo, hi); sensors outside `has` get no support data."""
        x = self.data[lo:hi, :, 0]                               # (T, N) standardised flow
        obs = (self.flow[lo:hi] > 0) & has[None]
        T, N = x.shape
        o = obs.float(); cnt = o.sum(0).clamp_min(1)
        mu = (x * o).sum(0) / cnt
        sd = (((x - mu) ** 2) * o).sum(0).div(cnt).sqrt()
        miss = 1 - o.mean(0)
        hrs = T // 12                                            # Theil-Sen slope on hourly means (<= 96 points)
        xh = (x[:hrs * 12] * o[:hrs * 12]).view(hrs, 12, N).sum(1); oh = o[:hrs * 12].view(hrs, 12, N).sum(1)
        sel = torch.linspace(0, hrs - 1, min(hrs, 96), device=x.device).long()
        yv = torch.where(oh[sel] > 0, xh[sel] / oh[sel].clamp_min(1), torch.full_like(xh[sel], float('nan')))
        tt = sel.float() / max(hrs - 1, 1)
        iu = torch.triu_indices(len(sel), len(sel), 1, device=x.device)
        sl = (yv[iu[1]] - yv[iu[0]]) / (tt[iu[1]] - tt[iu[0]])[:, None]
        tau = torch.nan_to_num(sl.nanmedian(0).values, 0.0)
        tod = (self.data[lo:hi, 0, self.C - 2] * 288).round().long().clamp(0, 287) * TOD_BINS // 288
        oh_t = F.one_hot(tod, TOD_BINS).float()
        prof = (oh_t.T @ (x * o)) / (oh_t.T @ o).clamp_min(1)    # (48, N)
        s = torch.cat([mu[:, None], sd[:, None], tau[:, None], prof.T, miss[:, None]], -1) * has[:, None]
        s[:, -1] = torch.where(has, miss, torch.ones_like(miss))
        ar = torch.arange(self.L, device=x.device)
        starts = (torch.randint(0, T - self.L + 1, (n_win,), device=x.device, generator=self.gen) if rand
                  else torch.linspace(0, T - self.L, n_win, device=x.device).long())
        win = (x[starts[:, None] + ar] * obs[starts[:, None] + ar]).permute(2, 0, 1)   # (N, W, L)
        return dict(s=s, win=win, wmask=has.float())

    def origins(self, lo, hi):
        return torch.arange(lo + self.L - 1, hi - len(self.yo), device=self.dev)

    def batch(self, ix):
        return self.data[ix[:, None] + self.xo], self.flow[ix[:, None] + self.yo]

    def adapt(self, model, params, sup_ix, tgt, bs, rand, bias):
        """First-order inner loop, in place: n SGD steps on the support loss (representation recomputed each step)."""
        for _ in range(INNER_STEPS):
            if rand:
                ix = sup_ix[torch.randint(0, len(sup_ix), (min(bs, len(sup_ix)),), device=self.dev, generator=self.gen)]
            else:
                ix = sup_ix[torch.linspace(0, len(sup_ix) - 1, min(bs, len(sup_ix)), device=self.dev).long()]
            x, y = self.batch(ix)
            # cuDNN cannot backpropagate through a GRU in eval mode: the GRU (dropout 0, so train and eval mode compute
            # the same) runs in train mode for this step
            rnn = [m for m in model.modules() if isinstance(m, torch.nn.RNNBase) and not m.training and m.dropout == 0]
            for m in rnn:
                m.train()
            with torch.enable_grad():
                o = model(x, bias=bias); o = o[0] if isinstance(o, tuple) else o
                l = _mae((o[..., 0] * self.std + self.mean)[..., tgt], y[..., tgt]) / self.std   # standardised units
                g = torch.autograd.grad(l, params, allow_unused=True)
            for m in rnn:
                m.eval()
            with torch.no_grad():
                for p, gi in zip(params, g):
                    if gi is not None:
                        p.sub_(ALPHA * gi)

    def meta_step(self, model, x, y, bias, train_cols, loss_fn):
        """One outer batch: META_BATCH tasks, FO-MAML. Accumulates .grad on the shared init; returns the query loss."""
        params = [p for p in model.parameters() if p.requires_grad]
        theta = [p.detach().clone() for p in params]
        B, total = x.shape[0], 0.0
        has = ~self.hold
        model.mean_scope = 'seen'                               # training: held-out sensors never in the mean
        spd = self.grid[2]
        for xc, yc in zip(x.chunk(META_BATCH, 0), y.chunk(META_BATCH, 0)):
            K = KS[int(torch.randint(0, len(KS), (1,), device=self.dev, generator=self.gen))]
            lo = int(torch.randint(0, self.t_end - K * spd + 1, (1,), device=self.dev, generator=self.gen))
            hi = lo + K * spd
            perm = self.known[torch.randperm(len(self.known), device=self.dev, generator=self.gen)]
            tgt = perm[:max(1, int(TARGET_FRAC * len(self.known)))]
            model.sc_feats = self.feats(lo, hi, has, GRU_WIN, True)
            self.adapt(model, params, self.origins(lo, hi), tgt, SUP_BS_TRAIN, True, bias)
            out, _ = model(xc, bias=bias)
            l = loss_fn((out[..., 0] * self.std + self.mean)[..., train_cols], yc[..., train_cols])
            (l * len(xc) / B).backward()                         # gradient at the adapted point -> shared init
            with torch.no_grad():
                for p, t in zip(params, theta):
                    p.copy_(t)
            total += l.item() * len(xc) / B
        return total

    def window(self, k, end=0):
        """Support period [lo, hi): protocol.history_window; 'val' = the 7 complete days before the history anchor."""
        s0, D, spd = self.grid
        if k == 'val':
            return protocol.history_window(7, 0, s0, D, spd)
        return protocol.history_window('full' if k == 'full' else int(k), int(end), s0, D, spd)

    @contextmanager
    def deployed(self, model, k, bias, end=0):
        """k = 'val': inner loop on the seen sensors' 7-day support (targets = seen, mean over seen sensors);
        k = '1' / '3' / '7' / 'full': targets = new sensors, support = everyone's k days ending `end` days before the
        history anchor, mean over all sensors. Parameters are adapted in place and restored on exit."""
        lo, hi = self.window(k, end)
        if k == 'val':
            has, tgt = ~self.hold, self.known
        else:
            has, tgt = torch.ones(self.N, dtype=torch.bool, device=self.dev), self.unseen
            self.windows[(str(k), int(end))] = [int(lo), int(hi)]
        params = [p for p in model.parameters() if p.requires_grad]
        theta = [p.detach().clone() for p in params]
        was, scope = model.training, model.mean_scope
        model.mean_scope = 'seen' if k == 'val' else 'all'
        model.eval()
        model.sc_feats = self.feats(lo, hi, has, SUP_BS_TEST, False)
        self.adapt(model, params, self.origins(lo, hi), tgt, SUP_BS_TEST, False, bias)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, t in zip(params, theta):
                    p.copy_(t)
            model.train(was)
            model.mean_scope = scope
