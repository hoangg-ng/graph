"""Forecaster: MAGE (Ma et al., NeurIPS 2025) or SlimMAGE, with a choice of sensor identity.

The official MAGE code (git submodule `official/`) provides the prompt pool (time-of-day and day-of-week embeddings and
MAGE's learned per-sensor embedding), the three pre-norm blocks (RMSNorm, SwiGLU FFN) and, for full MAGE, the graph
experts and the router. Both backbones keep MAGE's wiring: a linear encoder of the 12-step input, three blocks, block 3
fed with H0 - X2, and two linear decoders on blocks 3 and 1.

Backbone (spatial module of each block)
  full : MAGE's routed graph experts, S = S+ X - lambda S- X (16 experts, top-4 router, 32 hubs), computed in factorised
         form so no N x N matrix is formed.
  slim : SlimMAGE. The experts, router and lambda are removed; the block adds tanh(c_b) * mean over sensors of RMSNorm(H)
         (one learned scalar per block). MAGE's trained experts converge to this network mean.

Sensor identity (added to the encoder output, same slot as MAGE's learned embedding)
  learned : MAGE's learned embedding (one 128-d row per sensor)
  none    : no identity
  profile : a computed identity (NRSI, identity.py; PCA or SCPT, baselines/) mapped by one shared linear layer to 128-d
  cini    : learned embedding + the clustering regulariser of Cini et al. (NeurIPS 2023; baselines/cini.py)
  eac     : low-rank prompt U V added to the input flow (EAC, Chen & Liang, ICLR 2025; baselines/eac.py)
  scsamg  : support-set representation of SC-SAMG (Wang et al., Sensors 2026; baselines/scsamg.py)

Which sensors enter the network mean and the expert hubs (`mean_scope`): 'seen' in training and validation (held-out
sensors cannot influence the seen sensors' forecasts, loss or model selection), 'all' at test (new sensors are live).
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'official'))
from src.models import MAGE as M  # noqa: E402
from baselines import cini, eac, scsamg  # noqa: E402

BACKBONES = ('slim', 'full')


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def _flatten(x):
    """(b, T, n, C) -> (b, n, T * C): the input window of each sensor."""
    b, T, n, C = x.shape
    return x.transpose(1, 2).reshape(b, n, -1)


class GraphOps:
    """Routed positive / negative graph operators of one MAGE block, applied in factorised form."""

    def __init__(self, attn, route, known=None):
        E1 = torch.softmax(attn.E1, dim=-1)                  # (2, e, n, dG)  hub -> sensor
        E2 = attn.E2 if known is None else attn.E2.masked_fill(~known, float('-inf'))   # hubs read `known` sensors only
        self.E2 = torch.softmax(E2, dim=-1)                  # (2, e, dG, n)  sensor -> hub
        b, n, e = route.shape
        # A[s]: (b, n, e * dG), the sensor -> (expert, hub) weights including the route
        self.A = [(route.unsqueeze(-1) * E1[s].permute(1, 0, 2).unsqueeze(0)).reshape(b, n, -1) for s in (0, 1)]
        self.lam = attn.cal_lambda()                         # = -lambda (MAGE's coefficient of S-)

    def apply(self, s, Z):
        """S+ Z (s = 0) or S- Z (s = 1). Z: (b, n, f)."""
        b, n, f = Z.shape
        Zh = torch.einsum('edj,bjf->bedf', self.E2[s], Z).reshape(b, -1, f)   # (b, e * dG, f)
        return torch.bmm(self.A[s], Zh)


class Forecaster(M.MAGE):
    def __init__(self, model_args, backbone='slim', identity='learned', profile=None, **kw):
        super().__init__(model_args, **kw)
        assert backbone in BACKBONES, backbone
        self.backbone = backbone
        d, C, T, H = model_args.model_dim, self.input_dim, self.seq_len, self.horizon * self.output_dim
        N = self.node_num
        # same modules and creation order as the experiment code, so seeds and checkpoints carry over
        del self.encoder, self.decoder, self.decoder2
        self.encoders = nn.ModuleList([nn.Linear(T * C, d)])
        self.decoders = nn.ModuleList([nn.Linear(d, H)])
        self.decoders2 = nn.ModuleList([nn.Linear(d, H)])
        if backbone == 'slim':      # drop the graph experts, router and lambda: one network-mean scalar per block
            for bk in self.blocks():
                del bk.attn
            self.c_logit = nn.Parameter(torch.full((3,), 0.5))
        self.identity = identity
        self.mean_mask = None       # bool (N,): the seen sensors
        self.mean_scope = 'all'     # 'seen' or 'all' (set per phase by train.py)
        if identity not in ('learned', 'cini'):
            self.prompt.spatial_prompt = nn.Parameter(torch.zeros_like(self.prompt.spatial_prompt), requires_grad=False)
        # baselines: parameters created in this order so seeds and checkpoints carry over
        if identity == 'cini':
            cini.add_params(self, N, d)
        if identity == 'scsamg':
            scsamg.add_params(self, d)
        if identity == 'eac':
            eac.add_params(self, N, self.seq_len)
        if identity == 'profile':
            self.register_buffer('profile', profile.float())
            self.prof_proj = nn.Linear(profile.shape[1], d)

    def blocks(self):
        return self.backbone1, self.backbone2, self.backbone3

    def mean_nodes(self):
        """Bool mask of the sensors in the network mean / expert hubs, or None for every sensor."""
        if self.mean_scope == 'all' or self.mean_mask is None:
            if self.mean_scope == 'seen':
                raise RuntimeError("mean_scope 'seen' needs mean_mask")
            return None
        if self.mean_scope == 'seen':
            return self.mean_mask
        raise ValueError(self.mean_scope)

    def block(self, i, H, bias, known):
        """Block i: U = H + S(RMSNorm(H)), out = U + FFN(RMSNorm(U)). Returns (out, top-k expert indices)."""
        bk = self.blocks()[i]
        if self.backbone == 'slim':
            X = bk.attn_norm(H)
            M_ = X.mean(1, keepdim=True) if known is None else X[:, known].mean(1, keepdim=True)
            U = H + torch.tanh(self.c_logit[i]) * M_
            topk = torch.zeros(H.shape[0], H.shape[1], 1, dtype=torch.long, device=H.device)
        else:
            # the router reads its own RMSNorm(H) node, as in the experiment code: same values, and the same
            # gradient summation order, so stored full-MAGE runs reproduce bit for bit
            route, topk = bk.attn.selector(bk.attn_norm(H), bias)
            X = bk.attn_norm(H)
            ops = GraphOps(bk.attn, route, known)
            U = H + (ops.apply(0, X) + ops.lam * ops.apply(1, X))
        return U + bk.ffn(bk.ffn_norm(U)), topk

    def forward(self, x, bias=(0, 0, 0)):
        """x: (b, 12, N, C) -> (b, 12, N, 1); in training also the expert load counts (3, 16)."""
        if self.identity == 'eac':
            x = eac.prompt_input(self, x)
        prompt = self.prompt(x)                              # calendar embeddings + learned embedding (if any)
        if self.identity == 'profile':
            prompt = prompt + self.prof_proj(self.profile)
        elif self.identity == 'scsamg':
            prompt = prompt + self.prof_proj(scsamg.embed(self))
        h = self.encoders[0](_flatten(x)) + prompt           # H0
        known = self.mean_nodes()
        z, t1 = self.block(0, h, bias[0], known)
        x2, t2 = self.block(1, z, bias[1], known)
        x3, t3 = self.block(2, h - x2, bias[2], known)
        y = 0 + (self.decoders[0](x3) + self.decoders2[0](z))
        out = y.reshape(y.shape[0], self.node_num, self.horizon, -1).transpose(1, 2)
        if self.training:
            K = self.args.recur_num
            if known is not None:                            # load-balancing counts from the seen sensors only
                t1, t2, t3 = (t[:, known] for t in (t1, t2, t3))
            return out, torch.stack([torch.bincount(t.flatten(), minlength=K) for t in (t1, t2, t3)])
        return out

    def fill_unseen_experts(self, unseen):
        """Full MAGE at test: a new sensor's expert parameters were never trained. Its hub -> sensor rows (E1) and
        sensor -> hub logits (E2) are set to the mean of the known sensors, so it enters the experts like an average
        known sensor."""
        if self.backbone == 'slim':
            return
        known = torch.ones(self.node_num, dtype=torch.bool, device=unseen.device); known[unseen] = False
        with torch.no_grad():
            for bk in self.blocks():
                bk.attn.E1[:, :, unseen] = bk.attn.E1[:, :, known].mean(2, keepdim=True)
                bk.attn.E2[..., unseen] = bk.attn.E2[..., known].mean(-1, keepdim=True)
