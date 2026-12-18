"""Sensor identities computed from a sensor's stored history (no per-sensor parameters).

NRSI (ours, `WindowIdentity(kind='nrsi')`): for each stored day d and hour h,
    r_i(d, h) = log(x_i(d, h) + 1) - log(xbar(d, h) + 1),
x_i = mean flow of sensor i in that hour, xbar = mean over the seen sensors in the same day and hour. The identity is
the average over the stored days, standardised per hour with the seen sensors' whole-history statistics (24 values).
Effects that scale every sensor on a day (weekends, holidays, weather) cancel in the ratio.

PCA embedding (Wang et al., arXiv 2411.11448, Eq. 2; `kind='pca'`): each day of a sensor is a 288-step curve of its
normalised flow, projected on the first 8 principal components of the seen sensors' days; averaged over stored days.

Both identities are defined for any set of days, so a sensor's identity can be computed from a window of k days:
  sample()            training (window training): every batch, each sensor gets a random window -- 0 days with
                      probability p0, else the whole history with probability p_full, else k ~ U{1..7} consecutive
                      days at a random position (shares with p0 = 0.1, p_full = 0.3: 10 % / 27 % / 63 %);
  eval_identity(k, e) test: seen sensors use their whole history, new sensors the k days that end e days before the
                      history anchor (protocol.history_window); k = -1: no stored day.
Network-mean prior (shrink=True, p0 > 0): a sensor with no stored day gets the prior "behaves like the network mean"
(all log ratios 0; prior='known' uses the average seen sensor instead); a k-day identity is shrunk toward it with weight
w = k / (k + tau) per hour, tau = day-to-day variance / between-sensor variance of the seen sensors (empirical Bayes).

SCPT (Prabowo et al., DMKD 2024): a contrastively pre-trained convolutional encoder of 2-day windows of a sensor's
flow (kernels 13 / 12 / 24, mean-std-max pooling, 32-d), pre-trained with NT-Xent on the seen sensors and frozen.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
            Z = data[s0:s0 + D * spd, :, 0].astype(np.float64).reshape(D, spd, N).transpose(0, 2, 1)   # (D, N, 288)
            X = Z[:, mask].reshape(-1, spd); mu5 = X.mean(0)
            _, _, Vt = np.linalg.svd(X - mu5, full_matrices=False)
            P = (Z - mu5) @ Vt[:k].T                                         # (D, N, k)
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


# ---------------------------------------------------------------- SCPT
class SCPTEncoder(nn.Module):
    def __init__(self, h=32, out=32):
        super().__init__()
        self.c1 = nn.Conv1d(1, h, 13, padding=6)
        self.c2 = nn.Conv1d(h, h, 12, stride=12)
        self.c3 = nn.Conv1d(h, h, 24, stride=24)
        self.fc = nn.Linear(3 * h, out)

    def forward(self, x):                                        # (B, L) -> (B, out)
        h = F.relu(self.c1(x[:, None]))
        h = F.relu(self.c2(h))
        h = F.relu(self.c3(h))
        return self.fc(torch.cat([h.mean(-1), h.std(-1), h.amax(-1)], -1))


def _scpt_window(enc, x, un, lo, hi, L, spd, tile=False):
    """SCPT embedding of sensors `un` from their stored history [lo, hi) (whole days). 1 day is repeated to the 2-day
    input; k >= 2 days: 2-day crops with a 1-day stride; tile=True (whole history): non-overlapping 2-day windows."""
    n_days = (hi - lo) // spd
    seg = x[un, lo:hi]
    if n_days <= 0:
        raise ValueError('empty SCPT window')
    if n_days == 1:
        crops = [seg.repeat(1, 2)]
    elif tile:
        crops = [seg[:, j * L:(j + 1) * L] for j in range((hi - lo) // L)]
    else:
        crops = [seg[:, j * spd:j * spd + L] for j in range(n_days - 1)]
    return torch.stack([enc(c) for c in crops]).mean(0)


def scpt_identity(state, data, mask, E, lo, hi, dev='cuda', full=False):
    """Test: identity E (N, 32) with the new sensors (~mask) re-embedded by the saved encoder from [lo, hi) and
    standardised with the saved seen-sensor statistics. lo == hi (0 days): mean of the seen sensors' embeddings."""
    E = E.clone(); un = torch.from_numpy(np.where(~mask)[0]).to(E.device)
    if hi <= lo:
        E[un] = E[torch.from_numpy(np.where(mask)[0]).to(E.device)].mean(0)
        return E
    enc = SCPTEncoder().to(dev); enc.load_state_dict(state['enc']); enc.eval()
    x = torch.tensor(data[:hi, :, 0].T, dtype=torch.float32, device=dev)   # nothing after the window is loaded
    with torch.no_grad():
        R = _scpt_window(enc, x, un.to(dev), lo, hi, state['L'], state['spd'], tile=full)
    mu, sd = [torch.as_tensor(v, dtype=torch.float32).to(E.device) for v in (state['mu'], state['sd'])]
    E[un] = torch.nan_to_num((R.to(E.device) - mu) / sd)
    return E


def scpt_embedding(data, train_end, mask, full_window, dev='cuda', steps=2000, spd=288, tau=0.1, seed=0):
    """Pre-train the SCPT encoder (NT-Xent on random 2-day crops of the seen sensors in [0, train_end), noise 0.1,
    10 % masking) and embed the seen sensors from the whole history `full_window`. New sensors hold the 0-day embedding
    until test. Returns (E (N, 32), state for the checkpoint)."""
    L = 2 * spd
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.tensor(data[:train_end, :, 0].T, dtype=torch.float32, device=dev)   # (N, T)
    N, T = x.shape
    tr = torch.from_numpy(np.where(mask)[0]).to(dev)
    enc = SCPTEncoder().to(dev)
    head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32)).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-3)

    def view():                                                  # random 2-day crop + noise + 10 % masking
        st = torch.randint(0, T - L, (len(tr),), generator=g).to(dev)
        v = x[tr[:, None], st[:, None] + torch.arange(L, device=dev)]
        v = v + 0.1 * torch.randn_like(v)
        return v * (torch.rand_like(v) > 0.1)

    for it in range(steps):
        z1, z2 = F.normalize(head(enc(view())), dim=-1), F.normalize(head(enc(view())), dim=-1)
        z = torch.cat([z1, z2]); n = len(tr)
        sim = z @ z.T / tau; sim.fill_diagonal_(-1e9)
        target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(dev)
        loss = F.cross_entropy(sim, target)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 500 == 0 or it == steps - 1:
            print(f'scpt pretrain step {it} nt-xent {loss.item():.3f}', flush=True)
    enc.eval()
    lo, hi = full_window
    with torch.no_grad():
        Es = _scpt_window(enc, x, tr, lo, hi, L, spd, tile=True).cpu().numpy()   # seen sensors only
    mu, sd = Es.mean(0), Es.std(0) + 1e-6
    E = np.zeros((N, Es.shape[1]), np.float32)
    E[mask] = (Es - mu) / sd
    E[~mask] = E[mask].mean(0)
    state = dict(enc={k_: v.cpu() for k_, v in enc.state_dict().items()}, mu=torch.tensor(mu), sd=torch.tensor(sd),
                 L=L, spd=spd, full_window=[int(lo), int(hi)])
    return torch.tensor(np.nan_to_num(E), dtype=torch.float32), state
