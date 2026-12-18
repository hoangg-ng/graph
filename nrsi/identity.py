"""Sensor identities computed from a sensor's stored history (no per-sensor parameters).

NRSI (ours, `WindowIdentity(kind='nrsi')`): for each stored day d and hour h,
    r_i(d, h) = log(x_i(d, h) + 1) - log(xbar(d, h) + 1),
x_i = mean flow of sensor i in that hour, xbar = mean over the seen sensors in the same day and hour. The identity is
the average over the stored days, standardised per hour with the seen sensors' whole-history statistics (24 values).
Effects that scale every sensor on a day (weekends, holidays, weather) cancel in the ratio.

PCA embedding (baseline, Wang et al., arXiv 2411.11448; `kind='pca'`): each day projected on the first 8 principal
components of the seen sensors' days (baselines/pca.py); averaged over the stored days in the same way.

Both identities are defined for any set of days, so a sensor's identity can be computed from a window of k days:
  sample()            training (window training): every batch, each sensor gets a random window -- 0 days with
                      probability p0, else the whole history with probability p_full, else k ~ U{1..7} consecutive
                      days at a random position (shares with p0 = 0.1, p_full = 0.3: 10 % / 27 % / 63 %);
  eval_identity(k, e) test: seen sensors use their whole history, new sensors the k days that end e days before the
                      history anchor (protocol.history_window); k = -1: no stored day.
Network-mean prior (shrink=True, p0 > 0): a sensor with no stored day gets the prior "behaves like the network mean"
(all log ratios 0; prior='known' uses the average seen sensor instead); a k-day identity is shrunk toward it with weight
w = k / (k + tau) per hour, tau = day-to-day variance / between-sensor variance of the seen sensors (empirical Bayes).

The PCA projection itself is in baselines/pca.py; SCPT is in baselines/scpt.py.
"""
import numpy as np
import torch

from baselines import pca


class WindowIdentity:
    def __init__(self, raw, data, train_end, mask, kind='nrsi', dev='cuda', p_full=0.3, kmax=7, seed=0, k=8,
                 p0=0.0, shrink=False, prior='net', spd=288):
        """raw: (T, N, F) raw observations (channel 0 = flow); data: normalised model input (calendar in the last two
        channels); only [0, train_end) is read. mask: bool (N,) of the seen sensors."""
        r = raw[:train_end].astype(np.float64)
        slot = np.rint(data[:train_end, 0, -2] * spd).astype(int) % spd
        s0 = int(np.argmax(slot == 0)); D = (train_end - s0) // spd; N = r.shape[1]   # whole days from midnight
        if kind == 'nrsi':
            nb = 24 if spd % 24 == 0 else spd
            Hf = np.clip(r[s0:s0 + D * spd, :, 0], 0, None).reshape(D, nb, spd // nb, N).mean(2)   # (D, 24, N)
            P = np.log((Hf + 1.0) / (Hf[:, :, mask].mean(2, keepdims=True) + 1.0)).transpose(0, 2, 1)   # (D, N, 24)
        elif kind == 'pca':
            P = pca.daily_projections(data, s0, D, spd, mask, k)            # (D, N, k)
        else:
            raise ValueError(kind)
        full = P.mean(0)
        self.mu, self.sd = full[mask].mean(0), full[mask].std(0) + 1e-6
        prior = np.zeros(P.shape[2]) if (kind == 'nrsi' and prior == 'net') else self.mu
        self.prior = torch.tensor((prior - self.mu) / self.sd, dtype=torch.float32, device=dev)
        within = P[:, mask].var(0).mean(0); between = full[mask].var(0) + 1e-9
        self.tau = torch.tensor(within / between, dtype=torch.float32, device=dev)
        self.p0, self.shrink = p0, shrink
        # cumulative sums over days: a window's average costs two lookups
        self.C = torch.tensor(np.concatenate([np.zeros((1,) + P.shape[1:]), np.cumsum(P, 0)]), dtype=torch.float32, device=dev)
        self.mu_t = torch.tensor(self.mu, dtype=torch.float32, device=dev); self.sd_t = torch.tensor(self.sd, dtype=torch.float32, device=dev)
        self.D, self.N, self.mask, self.p_full, self.kmax, self.dev = D, N, mask, p_full, kmax, dev
        self.s0, self.spd, self.kind = s0, spd, kind
        self.g = torch.Generator(device='cpu').manual_seed(seed)

    def sample_probs(self):
        """Per-sensor window shares of sample(): full p_full (1 - p0), 0 days p0, 1..kmax days (1 - p_full)(1 - p0)."""
        return dict(full=self.p_full * (1 - self.p0), zero=self.p0, short=(1 - self.p_full) * (1 - self.p0), kmax=self.kmax)

    def _window(self, s, k):
        """Identity of every sensor from days [s, s + k); k = 0 -> prior. s, k: (N,) long."""
        n = torch.arange(self.N, device=self.dev)
        kc = k.clamp_min(1)
        s = torch.minimum(s, self.D - kc)
        E = ((self.C[s + kc, n] - self.C[s, n]) / kc[:, None].float() - self.mu_t) / self.sd_t
        kf = k[:, None].float()
        if self.shrink:
            w = kf / (kf + self.tau)                                       # (N, F); k = 0 -> w = 0
            E = w * E + (1 - w) * self.prior
        return torch.where(kf > 0, E, self.prior.expand_as(E))

    def sample(self):
        k = torch.randint(1, self.kmax + 1, (self.N,), generator=self.g)
        full = torch.rand(self.N, generator=self.g) < self.p_full
        k = torch.where(full, torch.full_like(k, self.D), k)
        if self.p0:
            k = torch.where(torch.rand(self.N, generator=self.g) < self.p0, torch.zeros_like(k), k)
        s = (torch.rand(self.N, generator=self.g) * (self.D - k.clamp_min(1) + 1).float()).long()
        return self._window(s.to(self.dev), k.to(self.dev))

    def window_steps(self, unseen_days=0, hist_end=0):
        """Time-step window [lo, hi) that eval_identity(unseen_days, hist_end) reads for the new sensors (0 = full)."""
        if unseen_days == 0:
            return self.s0, self.s0 + self.D * self.spd
        d0 = self.D - hist_end - unseen_days
        return self.s0 + d0 * self.spd, self.s0 + (d0 + unseen_days) * self.spd

    def eval_identity(self, unseen_days=0, hist_end=0):
        """Seen sensors: whole history. New sensors: k = unseen_days days ending hist_end days early (0 = whole
        history, -1 = no stored day)."""
        k = torch.full((self.N,), self.D, dtype=torch.long)
        s = torch.zeros(self.N, dtype=torch.long)
        if unseen_days:
            un = torch.from_numpy(~self.mask)
            k[un] = max(unseen_days, 0)
            s[un] = self.D - hist_end - max(unseen_days, 0)
        return self._window(s.to(self.dev), k.to(self.dev))
