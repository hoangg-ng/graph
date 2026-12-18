"""SCPT (Prabowo et al., DMKD 2024), "Traffic forecasting on new roads using spatial contrastive pre-training".

A convolutional encoder of 2-day windows of a sensor's normalised flow (kernels 13 / 12 / 24, mean-std-max pooling,
32-d) is pre-trained with NT-Xent on the seen sensors and frozen. A sensor's identity is its standardised embedding,
mapped to the model width by the same shared linear layer as NRSI. A new sensor is embedded from its k stored days;
with 0 days it gets the mean seen embedding.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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
