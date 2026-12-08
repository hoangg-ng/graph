"""Computed sensor-identity features from published inductive methods (2026-11-09), as baselines for our profile.
Each returns an (N, F) tensor from the TRAINING span only; columns standardised across sensors. Sensors outside
`mask` (unseen sensors) never influence the fitted map, they are only passed through it.

  pca_embedding  : PCA embedding of "Unveiling the Inflexibility of Adaptive Embedding in Traffic Forecasting"
                   (arXiv 2411.11448, Eq. 2): each day of a sensor is a 288-slot vector; PCA fitted on training
                   sensors' days; a sensor's embedding = its day vectors projected and averaged over training days.
                   k = 8 (the paper's best for STAEformer on PEMS03).
  scpt_embedding : SCPT-style spatial encoder (Prabowo et al., arXiv 2305.05237, Sec. 3.3-3.4): three convolutions
                   (kernels 13, 12, 24; strides 1, 12, 24), mean / std / max pooling, FC -> 32; pre-trained with the
                   NT-Xent contrastive loss on two stochastic 2-day views per training sensor, then frozen. A sensor's
                   embedding = the encoder averaged over all 2-day windows of its training span. (SCPT's DCT
                   decoupling and gated adapter belong to its forecaster and are not used: here the encoder output
                   only replaces the sensor identity, exactly like our profile.)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _standardise(E, ref=None):
    """Columns standardised across sensors. ref: bool mask of the sensors whose statistics are used (protocol v2:
    the seen sensors, so held-out sensors cannot shift the scale); None = every sensor (v1, leaks held-out rows)."""
    R = E if ref is None else E[ref]
    E = (E - R.mean(0)) / (R.std(0) + 1e-6)
    return torch.tensor(np.nan_to_num(E), dtype=torch.float32)


def pca_embedding(data, train_end, mask=None, k=8, std_ref=None):
    x = data[:train_end, :, 0]                                   # normalised flow, (T, N)
    slot = np.rint(data[:train_end, 0, -2] * 288).astype(int) % 288
    s0 = int(np.argmax(slot == 0))                               # align days to midnight
    D = (train_end - s0) // 288
    Z = x[s0:s0 + D * 288].reshape(D, 288, -1).transpose(0, 2, 1)   # (D, N, 288)
    fit = Z if mask is None else Z[:, mask]
    X = fit.reshape(-1, 288); mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    P = Vt[:k].T                                                 # (288, k)
    E = ((Z - mu) @ P).mean(0)                                   # (N, k)
    return _standardise(E, std_ref)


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


def _scpt_short(enc, x, un, unseen_days, hist_end=0, L=576):
    """SCPT embedding of sensors `un` from the k days ending `hist_end` days before the end of x (2026-12-02)."""
    hi = x.shape[1] - hist_end * 288
    last = x[un, hi - unseen_days * 288:hi]                      # (n, k * 288)
    if unseen_days == 1:
        crops = [last.repeat(1, 2)]                              # one day, repeated to the 2-day input length
    else:
        crops = [last[:, j * 288:j * 288 + L] for j in range(unseen_days - 1)]   # 2-day crops, 1-day stride
    return torch.stack([enc(c) for c in crops]).mean(0)


def _scpt_window(enc, x, un, lo, hi, L, spd, tile=False):
    """2026-12-03 (v2): SCPT embedding of sensors `un` from their stored history [lo, hi) (whole days, protocol.
    history_window). Method-internal use of the window (unchanged from v1): 1 day is repeated to the 2-day input; k >= 2
    days -> 2-day crops with a 1-day stride; tile=True (full history, and known sensors) -> non-overlapping 2-day
    windows."""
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


def scpt_identity_v2(state, data, mask, E, lo, hi, dev='cuda', full=False):
    """Evaluation (v2): checkpoint identity E (N, F) with the unseen sensors (~mask) re-embedded by the saved encoder
    from [lo, hi) and standardised with the saved SEEN-sensor statistics. lo == hi (0 days): the default embedding,
    the mean of the seen sensors' embeddings (no stored data of the unseen sensors is read)."""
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


def scpt_embedding_v2(data, train_end, mask, full_window, dev='cuda', steps=2000, spd=288, tau=0.1, seed=0):
    """Protocol v2 SCPT (2026-12-03). Pre-training: NT-Xent on random 2-day crops of the SEEN sensors in the training
    period [0, train_end). Identity: seen sensors embedded from the common full history `full_window` = [s0, anchor);
    held-out sensors get the default (0-day) embedding during training, so no held-out data is read before testing.
    Standardisation statistics come from the seen sensors only. Returns (E (N, 32) tensor, state for the checkpoint)."""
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
    E[~mask] = E[mask].mean(0)                                  # held-out rows: default (0-day) embedding
    state = dict(enc={k_: v.cpu() for k_, v in enc.state_dict().items()}, mu=torch.tensor(mu), sd=torch.tensor(sd),
                 L=L, spd=spd, version='v2', std_ref='seen', full_window=[int(lo), int(hi)])
    return torch.tensor(np.nan_to_num(E), dtype=torch.float32), state


def scpt_identity(state, data, train_end, mask, E, unseen_days, hist_end=0, dev='cuda'):
    """Evaluation (2026-12-02): identity E (N, F, from the checkpoint) with the unseen sensors (~mask) re-embedded by the
    saved SCPT encoder from their k days ending hist_end days before the end of training (k = 0: whole span), using the
    training-time standardisation, so known rows are unchanged."""
    enc = SCPTEncoder().to(dev); enc.load_state_dict(state['enc']); enc.eval(); L = state['L']
    x = torch.tensor(data[:train_end, :, 0].T, dtype=torch.float32, device=dev)
    un = torch.from_numpy(np.where(~mask)[0]).to(dev); T = x.shape[1]
    with torch.no_grad():
        if unseen_days:
            R = _scpt_short(enc, x, un, unseen_days, hist_end, L)
        else:
            W = x[un, :(T // L) * L].reshape(len(un), T // L, L)
            R = torch.stack([enc(W[:, j]) for j in range(W.shape[1])]).mean(0)
    mu, sd = [torch.as_tensor(v, dtype=torch.float32).to(E.device) for v in (state['mu'], state['sd'])]
    E = E.clone(); E[un.to(E.device)] = torch.nan_to_num((R.to(E.device) - mu) / sd)
    return E


def scpt_embedding(data, train_end, mask=None, dev='cuda', steps=2000, L=576, tau=0.1, seed=0, unseen_days=0, return_state=False,
                   std_known=False):
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.tensor(data[:train_end, :, 0].T, dtype=torch.float32, device=dev)   # (N, T)
    N, T = x.shape
    tr = torch.arange(N, device=dev) if mask is None else torch.from_numpy(np.where(mask)[0]).to(dev)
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
    with torch.no_grad():
        W = x[:, :(T // L) * L].reshape(N, T // L, L)            # all non-overlapping 2-day windows
        E = torch.stack([enc(W[:, j]) for j in range(W.shape[1])]).mean(0)
        if unseen_days and mask is not None:   # 2026-12-01: unseen sensors embedded from their last k days only
            un = torch.from_numpy(np.where(~mask)[0]).to(dev)
            E[un] = _scpt_short(enc, x, un, unseen_days, 0, L)
        E = E.cpu().numpy()
    if std_known and mask is not None:         # 2026-12-07: standardise with the known sensors only (no unseen data)
        mu, sd = E[mask].mean(0), E[mask].std(0) + 1e-6
        Es = torch.tensor(np.nan_to_num((E - mu) / sd), dtype=torch.float32)
        return (Es, dict(enc={k_: v.cpu() for k_, v in enc.state_dict().items()}, mu=torch.tensor(mu), sd=torch.tensor(sd), L=L)) \
            if return_state else Es
    if return_state:                           # 2026-12-02: keep the encoder + standardisation for re-embedding at test
        mu, sd = E.mean(0), E.std(0) + 1e-6
        return _standardise(E), dict(enc={k_: v.cpu() for k_, v in enc.state_dict().items()}, mu=torch.tensor(mu), sd=torch.tensor(sd), L=L)
    return _standardise(E)


def hourly_identity(data, train_end, mask, kind='raw', unseen_days=0, scale=(0.0, 1.0), hist_end=0):
    """2026-11-18: does dividing by the network mean give new sensors a better identity from a few days?
    24 values per sensor: log hourly flow profile ('raw') or log(sensor / network mean of the known sensors over the
    same days and hours) ('rel'). Known sensors (mask) use their whole training span; unseen sensors (~mask) use only
    the last `unseen_days` full days before the end of training (0 = whole span too). Columns standardised with the
    known sensors' statistics only."""
    mu, sd = scale
    x = data[:train_end, :, 0] * sd + mu                         # raw flow
    slot = np.rint(data[:train_end, 0, -2] * 288).astype(int) % 288
    s0 = int(np.argmax(slot == 0)); D = (train_end - s0) // 288
    X = np.clip(x[s0:s0 + D * 288], 0, None).reshape(D, 24, 12, -1).mean(2)   # (days, hours, N)
    m = X[:, :, mask].mean(2, keepdims=True)                     # network mean of known sensors, same days / hours
    A = np.log(X + 1) if kind == 'raw' else np.log((X + 1) / (m + 1))
    E = A.mean(0).T                                              # (N, 24), whole span
    if unseen_days:
        E[~mask] = A[D - hist_end - unseen_days:D - hist_end].mean(0).T[~mask]   # new sensors: only their last k days
    E = (E - E[mask].mean(0)) / (E[mask].std(0) + 1e-6)
    return torch.tensor(np.nan_to_num(E), dtype=torch.float32)


def build(kind, data, train_end, mask=None, dev='cuda', seed=0, k=8, unseen_days=0, scale=(0.0, 1.0), hist_end=0,
          std_ref=None):
    # std_ref (v2): bool mask of the nodes whose statistics standardise the columns (hourly_identity always uses mask)
    if kind in ('hraw', 'hrel'):
        return hourly_identity(data, train_end, np.ones(data.shape[1], bool) if mask is None else mask,
                               kind[1:], unseen_days, scale, hist_end)
    if kind == 'pca':
        return pca_embedding(data, train_end, mask, k=k, std_ref=std_ref)
    if kind == 'scpt':
        return scpt_embedding(data, train_end, mask, dev=dev, seed=seed, unseen_days=unseen_days)
    raise ValueError(kind)


# ---------------------------------------------------------------- new-sensor identity (2026-11-16)
def day_features(kind, data, train_end, mask, flow_mean, flow_std, k=8, legacy_stats=False):
    """Per-DAY identity features over the training span, so an identity can be formed from any subset of days:
      'pca' : the PCA embedding above, one projection per day (D, N, k)
      'rel' : network-relative profile, log((sensor flow + 1) / (network mean flow + 1)) per hour (D, N, 24); the
              network mean is over the `mask` (training) sensors on the SAME day and hour, which cancels day effects
              (holiday, weather) from a short history.
    Returns dict(day=(D, N, F) float tensor, mu, sd (F,)) with identity(days) = (day[days].mean(0) - mu) / sd.
    mu / sd come from the training sensors' full-span identities (legacy_stats: all sensors, as pca_embedding did,
    to reproduce the features stored in the 2026-11-09/15 checkpoints)."""
    slot = np.rint(data[:train_end, 0, -2] * 288).astype(int) % 288
    s0 = int(np.argmax(slot == 0)); D = (train_end - s0) // 288
    x = data[s0:s0 + D * 288, :, 0]                                   # normalised flow
    if kind == 'pca':
        Z = x.reshape(D, 288, -1).transpose(0, 2, 1)                  # (D, N, 288)
        X = Z[:, mask].reshape(-1, 288); mu0 = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mu0, full_matrices=False)
        day = (Z - mu0) @ Vt[:k].T                                    # (D, N, k)
    elif kind == 'rel':
        raw = np.clip(x * flow_std + flow_mean, 0, None)
        H = raw.reshape(D, 24, 12, -1).mean(2)                        # (D, 24, N) hourly flow
        m = H[:, :, mask].mean(2, keepdims=True)
        day = np.log((H + 1) / (m + 1)).transpose(0, 2, 1)            # (D, N, 24)
    else:
        raise ValueError(kind)
    full = day.mean(0)
    ref = full if legacy_stats else full[mask]
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    t = lambda a: torch.tensor(np.nan_to_num(a), dtype=torch.float32)
    return dict(day=t(day), mu=t(mu), sd=t(sd), s0=s0, D=D)


def identity_from_days(feats, days):
    """(N, F) standardised identity from a list/array of day indices (the same days for every sensor)."""
    return (feats['day'][days].mean(0) - feats['mu']) / feats['sd']


class WindowIdentity:
    """2026-11-18 cold-start test: network-relative identity from a window of days, resampled during training.
    Per day and hour: log(sensor / network mean of known sensors) for flow, and with use_os also occupancy and speed
    (24 or 72 values per sensor). A window's identity = the average over its days (cumulative sums, so sampling is cheap).
      sample()          : training; each sensor gets a random window: whole span with prob p_full, else k ~ U{1..7}
                          days at a random position in the training span
      eval_identity(k)  : known sensors whole span; unseen sensors only their last k days (0 = whole span)
    Columns standardised with the known sensors' whole-span statistics."""

    def __init__(self, raw_path, data, train_end, mask, use_os=False, dev='cuda', p_full=0.3, kmax=7, seed=0, kind='hrel', k=8,
                 p0=0.0, shrink=False, tau=0.0, prior='net', spd=288):
        # raw_path: path of the raw npz (key 'data'), or the raw (T, N, F) array itself (protocol v2: prep.py --v2).
        # Only [0, train_end) is read. spd: steps per day; hourly bins (24 per day when spd is a multiple of 24).
        r = (np.load(raw_path)['data'] if isinstance(raw_path, str) else raw_path)[:train_end].astype(np.float64)
        slot = np.rint(data[:train_end, 0, -2] * spd).astype(int) % spd
        s0 = int(np.argmax(slot == 0)); D = (train_end - s0) // spd; N = r.shape[1]
        nb = 24 if spd % 24 == 0 else spd
        H = lambda c: np.clip(r[s0:s0 + D * spd, :, c], 0, None).reshape(D, nb, spd // nb, N).mean(2)   # (D, 24, N)
        rel = lambda X, eps: np.log((X + eps) / (X[:, :, mask].mean(2, keepdims=True) + eps))
        if kind == 'hrel':
            parts = [rel(H(0), 1.0)] + ([rel(H(1), 1e-3), rel(H(2), 1.0)] if use_os else [])
            P = np.concatenate(parts, 1).transpose(0, 2, 1)                  # (D, N, F)
        elif kind == 'hraw':   # 2026-12-01 ablation: same windows, log hourly values without dividing by the network mean
            parts = [np.log(H(0) + 1.0)] + ([np.log(H(1) + 1e-3), np.log(H(2) + 1.0)] if use_os else [])
            P = np.concatenate(parts, 1).transpose(0, 2, 1)
        else:   # 2026-11-18 PCA embedding (arXiv 2411.11448) per day; kind 'pcarel' = PCA of network-relative day curves
            if kind == 'pca':
                Z = data[s0:s0 + D * spd, :, 0].astype(np.float64).reshape(D, spd, N)            # normalised flow, as the paper
            else:
                F5 = np.clip(r[s0:s0 + D * spd, :, 0], 0, None).reshape(D, spd, N)
                Z = np.log((F5 + 1) / (F5[:, :, mask].mean(2, keepdims=True) + 1))
            Z = Z.transpose(0, 2, 1)                                         # (D, N, 288)
            X = Z[:, mask].reshape(-1, spd); mu5 = X.mean(0)
            _, _, Vt = np.linalg.svd(X - mu5, full_matrices=False)
            P = (Z - mu5) @ Vt[:k].T                                         # (D, N, k); window mean = projected mean curve
        full = P.mean(0)
        self.mu, self.sd = full[mask].mean(0), full[mask].std(0) + 1e-6
        # 2026-12-01 network-mean prior. prior = identity of a sensor that behaves exactly like the network mean
        # (log ratio 0) for hrel; the known sensors' mean for the other kinds. shrink: a k-day identity is pulled toward
        # the prior with weight w = k / (k + tau) per feature, tau = within-sensor day-to-day variance / between-sensor
        # variance of whole-span identities (known sensors; empirical Bayes). p0: share of 0-day windows in training.
        prior = np.zeros(P.shape[2]) if (kind == 'hrel' and prior == 'net') else self.mu     # prior 'known': average known sensor
        self.prior = torch.tensor((prior - self.mu) / self.sd, dtype=torch.float32, device=dev)
        within = P[:, mask].var(0).mean(0); between = full[mask].var(0) + 1e-9
        self.tau = torch.tensor(within / between if not tau else np.full(P.shape[2], tau), dtype=torch.float32, device=dev)
        self.p0, self.shrink = p0, shrink
        self.C = torch.tensor(np.concatenate([np.zeros((1,) + P.shape[1:]), np.cumsum(P, 0)]), dtype=torch.float32, device=dev)
        self.mu_t = torch.tensor(self.mu, dtype=torch.float32, device=dev); self.sd_t = torch.tensor(self.sd, dtype=torch.float32, device=dev)
        self.D, self.N, self.mask, self.p_full, self.kmax, self.dev = D, N, mask, p_full, kmax, dev
        self.s0, self.spd, self.kind = s0, spd, kind
        self.g = torch.Generator(device='cpu').manual_seed(seed)

    def sample_probs(self):
        """Actual per-sensor window probabilities of sample() (2026-12-03 review): the full span is drawn first with
        p_full, then a 0-day window replaces any draw with p0, so P(full) = p_full (1 - p0), P(0 d) = p0,
        P(1..kmax d) = (1 - p_full)(1 - p0)."""
        return dict(full=self.p_full * (1 - self.p0), zero=self.p0, short=(1 - self.p_full) * (1 - self.p0), kmax=self.kmax)

    def _window(self, s, k):                                                # s, k: (N,) long on dev; k = 0 -> prior
        n = torch.arange(self.N, device=self.dev)
        kc = k.clamp_min(1)
        s = torch.minimum(s, self.D - kc)                                  # k = 0 rows: any valid window (replaced)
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

    def nearest_known(self, unseen_days):
        """Baseline: each unseen sensor takes the whole-span identity of the known sensor whose identity over the same
        last k days is closest (no shrinkage)."""
        D, n = self.D, torch.arange(self.N, device=self.dev)
        short = ((self.C[D, n] - self.C[D - unseen_days, n]) / unseen_days - self.mu_t) / self.sd_t
        full = ((self.C[D, n] - self.C[0, n]) / D - self.mu_t) / self.sd_t
        km = torch.from_numpy(self.mask).to(self.dev); kn = torch.where(km)[0]; un = torch.where(~km)[0]
        j = torch.cdist(short[un], short[kn]).argmin(1)
        out = full.clone(); out[un] = full[kn[j]]
        return out

    def window_steps(self, unseen_days=0, hist_end=0):
        """Time-step window [lo, hi) that eval_identity(unseen_days, hist_end) reads for the unseen sensors (0 = full)."""
        if unseen_days == 0:
            return self.s0, self.s0 + self.D * self.spd
        d0 = self.D - hist_end - unseen_days
        return self.s0 + d0 * self.spd, self.s0 + (d0 + unseen_days) * self.spd

    def eval_identity(self, unseen_days=0, hist_end=0):                    # -1 = no days (prior)
        k = torch.full((self.N,), self.D, dtype=torch.long)
        s = torch.zeros(self.N, dtype=torch.long)
        if unseen_days:
            un = torch.from_numpy(~self.mask)
            k[un] = max(unseen_days, 0)
            s[un] = self.D - hist_end - max(unseen_days, 0)                 # 2026-12-02: k days ending hist_end days early
        return self._window(s.to(self.dev), k.to(self.dev))
