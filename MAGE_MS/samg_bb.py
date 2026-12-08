"""SC-SAMG (Wang et al., Sensors 26(15):4995, 2026) ported into our backbone (slim MAGE) for the same-backbone table.

train.py --identity scsamg: a sensor's identity is SC-SAMG's support-set node representation, computed from its own
k-day support set and added to the prompt through the slot computed identities use (streams.MAGEStream.sc_embed ->
prof_proj). Training is SC-SAMG's episodic first-order MAML; testing adapts on the k support days. The reference
implementation in its own backbone (AGCRN) is others/unseen/scsamg.py; this file keeps its constants and code.

Kept from the paper (Sec. 4.1, 4.4) / others/unseen/scsamg.py
  support encoder   s_v = [mean, std, Theil-Sen slope (x window length), 48-bin time-of-day profile, missing rate] of
                    the support series (standardised flow), z_v = shared GRU (width 32) over 12-step support windows
                    (mean over windows; 32 random windows per training task, 256 evenly spaced at test),
                    r_v = [s_v; z_v], e_v = MLP(r_v) (84 -> 64 -> 16, ReLU), no per-sensor lookup.
  episodes          one task per chunk of the query batch (meta-batch 8 chunks of the 64 windows); per task a support
                    length K in {1, 3, 7} days at a random position in the training span, 30 % of the known sensors
                    as pseudo-targets; every known sensor's representation comes from that support period.
  FO-MAML           n = 3 inner SGD steps, alpha = 1e-3, on the support loss (masked MAE on the pseudo-targets over
                    64 random support windows), representation recomputed at each step; ALL parameters adapted
                    (support encoder + forecaster, as in the paper); outer gradient taken at the adapted point
                    (identity Jacobian) and applied to the shared initialisation; outer loss on all known sensors.
  test              targets = unseen sensors; support = everyone's last k training days ('full' = whole span);
                    3 inner steps on it (256 evenly spaced windows), then forecast with the adapted parameters and the
                    representations of that support. No 0-day case (paper has none).
  validation        (model selection during training) the k = 0-style deployment of scsamg.py: inner loop on the
                    known sensors' last 7 training days, validation MAE on the known sensors with the adapted model.

Deviations (backbone or protocol), all deliberate:
  1. No meta-graph. Our backbone's spatial module (the network mean c_b * mean over sensors) is kept unchanged, so
     SC-SAMG's graph learner (Q K^T + eta C, top-20, gate, A_dist) and the lagged-correlation matrix C are not used;
     only the node representation e_v carries the support information.
  2. e_v enters as an additive prompt prof_proj(e_v) (16 -> 128) instead of AGCRN node-adaptive weight pools E W.
  3. Outer optimiser / schedule / model selection are our backbone's (Adam lr 0.02, wd 1e-4, MultiStepLR, clip 5,
     <= 300 epochs, patience 30) for parity with the other same-backbone rows (paper: Adam 1e-3).
  4. Backbone has dropout (FFN, 0.3): training-time inner steps run in train mode (as the outer step); test-time and
     validation adaptation run in eval mode (deterministic; network mean over all live sensors as at test).
  5. Inputs of all sensors are always given (our protocol): sensors outside the support only lack representation
     data (s_v zero with missing rate 1, z_v zero), their inputs are not blanked; held-out sensors stay excluded
     from loss and network mean in training as for every identity.
  6. Inner (support) loss is the masked MAE on standardised flow (= raw-unit MAE / std), i.e. alpha = 1e-3 applies to
     the normalised loss. With the raw-unit loss (our outer loss) the inner SGD steps (gradient norms ~1e2-1e3) blew
     the model up within ~10 outer steps. The outer (query) loss stays the backbone's raw-unit masked MAE.
  7. --hist_ends e (test): the k-day support ends e days before the end of training, as for the other identities.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F

D_EMB, D_Z, TOD_BINS = 16, 32, 48
D_S = 2 + 1 + TOD_BINS + 1
INNER_STEPS, ALPHA, META_BATCH = 3, 1e-3, 8
SUP_BS_TRAIN, SUP_BS_TEST, GRU_WIN = 64, 256, 32
TARGET_FRAC, KS = 0.3, (1, 3, 7)


MASK_ZERO = True   # 2026-12-09: set by train.py (--mask_zero 0: a 0 target is a real value, KnowAir PM2.5)


def _mae(pred, y):
    m = (y != 0).float() if MASK_ZERO else torch.ones_like(y)
    return ((pred - y).abs() * m).sum() / m.sum().clamp_min(1)


class SupportTasks:
    def __init__(self, data, flow, t_end, hold, seq_len, horizon, mean, std, seed, dev, spd=288):
        self.data, self.flow, self.t_end = data, flow, int(t_end)
        self.spd = int(spd)                                      # 2026-12-09: steps per day (PeMS 288)
        # 2026-12-09: support lengths whose K days hold at least one support window (seq_len inputs + horizon targets).
        # PeMS (288) and CCAQ (24): all of (1, 3, 7), unchanged. KnowAir (8 steps a day): 1 day cannot hold one -> (3, 7).
        self.ks = tuple(K for K in KS if K * self.spd >= seq_len + horizon)
        self.N, self.C = data.shape[1], data.shape[2]
        self.mean, self.std, self.dev = mean, std, dev
        self.hold = torch.zeros(self.N, dtype=torch.bool, device=dev) if hold is None else torch.as_tensor(hold, device=dev)
        self.known = torch.where(~self.hold)[0]
        self.unseen = torch.where(self.hold)[0]
        self.xo = torch.arange(-(seq_len - 1), 1, device=dev); self.yo = torch.arange(1, horizon + 1, device=dev)
        self.L = seq_len
        self.gen = torch.Generator(device=dev).manual_seed(int(seed))

    # ---------------- support features (data only; scsamg.py Model.feats without the correlation matrix) ----------
    def feats(self, lo, hi, has, n_win, rand):
        x = self.data[lo:hi, :, 0]                               # (T, N) standardised flow
        obs = (self.flow[lo:hi] > 0) & has[None]
        T, N = x.shape
        o = obs.float(); cnt = o.sum(0).clamp_min(1)
        mu = (x * o).sum(0) / cnt
        sd = (((x - mu) ** 2) * o).sum(0).div(cnt).sqrt()
        miss = 1 - o.mean(0)
        sph = max(1, self.spd // 24)                             # steps per hour (PeMS 12); KnowAir: per 3-h step
        hrs = T // sph                                           # Theil-Sen slope on hourly means (<= 96 points)
        xh = (x[:hrs * sph] * o[:hrs * sph]).view(hrs, sph, N).sum(1); oh = o[:hrs * sph].view(hrs, sph, N).sum(1)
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
            # cuDNN cannot backpropagate through a GRU in eval mode (test-time adaptation): the GRUs (dropout 0, so train
            # and eval mode compute the same) run in train mode for this step; per model, so safe with thread workers
            rnn = [m for m in model.modules() if isinstance(m, torch.nn.RNNBase) and not m.training and m.dropout == 0]
            for m in rnn:
                m.train()
            with torch.enable_grad():
                o = model(x, bias=bias); o = o[0] if isinstance(o, tuple) else o
                # support loss in standardised units (deviation 6): raw-unit MAE = std x this, which made 3 SGD steps of
                # alpha = 1e-3 diverge within ~10 outer steps in the smoke test
                l = _mae((o[..., 0] * self.std + self.mean)[..., tgt], y[..., tgt]) / self.std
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
        for xc, yc in zip(x.chunk(META_BATCH, 0), y.chunk(META_BATCH, 0)):
            K = self.ks[int(torch.randint(0, len(self.ks), (1,), device=self.dev, generator=self.gen))]
            lo = int(torch.randint(0, self.t_end - K * self.spd + 1, (1,), device=self.dev, generator=self.gen))
            hi = lo + K * self.spd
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

    @contextmanager
    def deployed(self, model, k, bias, end=0):
        """k = 'val': inner loop on the known sensors' last 7 days (targets = known); k = '1'/'3'/'7'/'full': targets =
        unseen sensors, support = everyone's k days ending `end` days before the end of training ('full' = [0, t_end)).
        Parameters are adapted in place and restored on exit."""
        hi = self.t_end
        if k == 'val':
            lo, has, tgt = hi - 7 * self.spd, ~self.hold, self.known
        else:
            hi = self.t_end - (0 if k == 'full' else int(end)) * self.spd
            lo = 0 if k == 'full' else hi - int(k) * self.spd
            has, tgt = torch.ones(self.N, dtype=torch.bool, device=self.dev), self.unseen
        params = [p for p in model.parameters() if p.requires_grad]
        theta = [p.detach().clone() for p in params]
        was = model.training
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
