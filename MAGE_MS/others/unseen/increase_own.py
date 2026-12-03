"""INCREASE + the target's own readings (our adaptation; plug-in `--model ext:increase_own`).

Published INCREASE (unseen/increase.py) is a kriging model: a target location is estimated only from its neighbours,
because in kriging the target has no sensor. In our protocol a new sensor is installed and its last 12 readings are an
input to every method (IGNNK, KITS, STSM, ST-FiT, Frigate take them as the node's own features). Pure INCREASE throws
them away, which makes it 4-5x worse than every other method (PEMS08 unseen MAE 83-106) for a reason unrelated to its
spatial design.

Adaptation (the only change): one extra branch "self" next to the three relation branches. It encodes the target's
own input sequence with the same per-step projection + context embedding as a relation branch, runs a GRU over the 12
steps, and enters the existing relation-attention fusion (Eqs. 12-14) as a fourth branch. The neighbour relations,
heterogeneity terms, gates, output head and training are unchanged (unseen/increase.py). A sensor without data
(dead input) gives the self branch a constant input, so the model falls back to its neighbour branches.
"""
import torch
import torch.nn as nn

from unseen import increase as base
from unseen.increase import D, T_DAY, fc

TRAIN = base.TRAIN


class Model(base.Model):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.self_inp = fc([1, D, D], ['relu', None])
        self.self_gru = nn.GRU(2 * D, D, batch_first=True)

    def forward(self, x):                                                     # x (B, 12, N, C)
        v = x[..., 0]
        B, P, N = v.shape
        tod = (x[:, :, 0, self.C - 2] * T_DAY).round().long().clamp(0, T_DAY - 1)
        te = self.te(tod)                                                     # (B, P, d)
        Z = []
        for name, br in zip(self.rels, self.branch):
            nb, w = getattr(self, f'nb_{name}'), getattr(self, f'w_{name}')
            Wd = torch.zeros(self.N, self.N, device=x.device).scatter_add_(1, nb, w)
            Z.append(br(v, te, nb, w, Wd))                                    # (B, N, P, d)
        h = torch.cat([self.self_inp(v.unsqueeze(-1)), te[:, :, None].expand(-1, -1, N, -1)], -1)   # (B, P, N, 2d)
        zs, _ = self.self_gru(h.permute(0, 2, 1, 3).reshape(B * N, P, 2 * D))
        Z.append(zs.reshape(B, N, P, D))
        Z = torch.stack(Z, 3)                                                 # (B, N, P, R + 1, d)
        lam = torch.softmax(self.att(Z), 3)
        y = self.out1((lam * Z).sum(3))
        y = self.time_proj(y.transpose(2, 3)).transpose(2, 3)
        return self.out2(y)[..., 0].transpose(1, 2)                           # (B, 12, N)
