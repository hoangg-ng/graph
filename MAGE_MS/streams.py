"""Step 8: MAGE with separate time-scale streams and scale-dependent graph depth (research_design.md).

The input window is average-pooled by s in {1, 2, 4, 8}. Each scale gets its own linear encoder
and its own decoder pair, and runs through MAGE's three blocks (same wiring, hyper-residual
h - x into block 3). Everything inside a block is shared across scales: router, E1/E2, lambda,
norms and SwiGLU FFN. Routing is computed once per block from the finest scale and reused.

Per block and scale the graph operator is S_m = P^k_m - lambda * S-, with S+/S- MAGE's
routed positive/negative mixtures and P = (I + S+)/2. Powers are applied by repeated factorised
multiplication, so no N x N matrix is formed and the cost stays O(N).
"""
import torch
import torch.nn as nn

import models
from models import M, _pool

SCALES = (1, 2, 4, 8)
ARMS = {
    # arm: (scales, k per scale or a mode name)
    'mage': ((1,), 'mage'),          # MAGE's own operator S+ - lambda S-, one scale: code check
    'lazy1': ((1,), (1,)),           # lazy operator only
    'shared': (SCALES, (1, 1, 1, 1)),
    'proposed': (SCALES, (1, 2, 4, 8)),
    'reversed': (SCALES, (8, 4, 2, 1)),
    'uniform': (SCALES, 'uniform'),
    'uniform0': (SCALES, 'uniform0'),   # pure node mean, no learned S- (proposal's 'global mean mixing')
    'nomix': (SCALES, 'nomix'),
    'nomix1': ((1,), 'nomix'),
    'lite': ((1,), 'lite'),           # MAGE with the (collapsed) graph experts replaced by c_b * sensor mean
    # 2026-11-07: slim + structure.  S_b(X) = c_b * mean(X) + d_b * G X
    'lite_cof': ((1,), 'lite'),       # G fixed from training data: top-10 co-fluctuating sensors (no parameters)
    'lite_road': ((1,), 'lite'),      # G fixed: row-normalised road adjacency (no parameters)
    'lite_r2': ((1,), 'lite'), 'lite_r8': ((1,), 'lite'), 'lite_r32': ((1,), 'lite'),   # G learned, rank r (method A)       # MAGE with the spatial operator set to 0: value of space
    'learned': (SCALES, 'learned'),
}
KMAX = 8
CINI_K = 10        # Cini et al. App. A: K = 10 centroids


class GraphOps:
    """Routed positive / negative graph operators of one MAGE block, applied in factorised form."""

    def __init__(self, attn, route, lam_e=None, known=None):
        E1 = torch.softmax(attn.E1, dim=-1)                  # (2, e, n, dG)
        E2 = attn.E2 if known is None else attn.E2.masked_fill(~known, float('-inf'))   # 2026-12-07: hubs read known sensors only
        self.E2 = torch.softmax(E2, dim=-1)                  # (2, e, dG, n)
        b, n, e = route.shape
        # A[s]: (b, n, e*dG), the node -> (expert, hub) weights including the route
        self.A = [(route.unsqueeze(-1) * E1[s].permute(1, 0, 2).unsqueeze(0)).reshape(b, n, -1) for s in (0, 1)]
        self.lam = attn.cal_lambda()                         # = -lambda (MAGE's coefficient of S-)
        if lam_e is not None:
            # bounded variant (review of 2026-11-02): one sigmoid coefficient per expert,
            # S- := sum_e r_e * lambda_e * S-_e with lambda_e in (0, 1), applied with coefficient -1
            A1 = (route * lam_e).unsqueeze(-1) * E1[1].permute(1, 0, 2).unsqueeze(0)
            self.A[1] = A1.reshape(b, n, -1)
            self.lam = -1.0

    def apply(self, s, Z):
        """S+ Z (s = 0) or S- Z (s = 1). Z: (b, n, f)."""
        b, n, f = Z.shape
        Zh = torch.einsum('edj,bjf->bedf', self.E2[s], Z).reshape(b, -1, f)   # (b, e*dG, f)
        return torch.bmm(self.A[s], Zh)

    def lazy(self, Z):
        return 0.5 * (Z + self.apply(0, Z))

    def power(self, Z, k):
        for _ in range(k):
            Z = self.lazy(Z)
        return Z


def stream_block(bk, Hs, bias, mode, gamma=None, lam_e=None, c=None, known=None):
    """One MAGE block (Pre_Norm_Transformer `bk`) applied to every scale stream."""
    if mode == 'lite':   # no graph experts, router or lambda: U = H + c(LN H), c = mean term (+ structure)
        out = []
        for H in Hs:
            X = bk.attn_norm(H)
            U = H + c(X)
            out.append(U + bk.ffn(bk.ffn_norm(U)))
        return out, torch.zeros(Hs[0].shape[0], Hs[0].shape[1], 1, dtype=torch.long, device=Hs[0].device)
    attn = bk.attn
    route, topk = attn.selector(bk.attn_norm(Hs[0]), bias)
    ops = GraphOps(attn, route, lam_e, known)
    out = []
    for m, H in enumerate(Hs):
        X = bk.attn_norm(H)
        if mode == 'mage':
            S = ops.apply(0, X) + ops.lam * ops.apply(1, X)
        elif mode == 'uniform0':
            S = X.mean(1, keepdim=True).expand_as(X)
        elif mode == 'nomix':
            S = torch.zeros_like(X)
        elif mode == 'uniform':
            S = X.mean(1, keepdim=True).expand_as(X) + ops.lam * ops.apply(1, X)
        elif mode == 'learned':
            w = torch.softmax(gamma[m], -1)
            Z, S = X, w[0] * X
            for k in range(1, KMAX + 1):
                Z = ops.lazy(Z)
                S = S + w[k] * Z
            S = S + ops.lam * ops.apply(1, X)
        else:                                                # tuple of powers
            S = ops.power(X, mode[m]) + ops.lam * ops.apply(1, X)
        U = H + S
        out.append(U + bk.ffn(bk.ffn_norm(U)))
    return out, topk


class HierLinear(nn.Module):
    """Rank hierarchy (2026-11-07):  W(n, t) = W_general + U_t diag(z_t) V_t + U_s diag(z_n) V_s.

    W_general: full-rank Linear shared by all sensors and times (the general predictor).
    Time level: rank r, coefficients z_t from time-of-day (288 slots) and day-of-week embeddings.
    Sensor level: rank r, coefficients z_n per sensor (r numbers per sensor; bases U_s, V_s shared).
    V_t and V_s start at zero, so training starts from the general model (coarse to fine)."""

    def __init__(self, fin, fout, N, r):
        super().__init__()
        self.g = nn.Linear(fin, fout)
        self.Ut, self.Us = (nn.Parameter(torch.randn(fin, r) / fin ** 0.5) for _ in range(2))
        self.Vt, self.Vs = (nn.Parameter(torch.zeros(r, fout)) for _ in range(2))
        self.z_tod, self.z_dow = nn.Embedding(288, r), nn.Embedding(7, r)
        nn.init.ones_(self.z_tod.weight); nn.init.zeros_(self.z_dow.weight)
        self.z_n = nn.Parameter(torch.ones(N, r))

    def forward(self, x, tod, dow):  # x: (b, n, fin); tod, dow: (b,) long
        zt = (self.z_tod(tod) + self.z_dow(dow))[:, None, :]                    # (b, 1, r)
        return self.g(x) + ((x @ self.Ut) * zt) @ self.Vt + ((x @ self.Us) * self.z_n) @ self.Vs


class MAGEStream(M.MAGE):
    def __init__(self, model_args, arm='proposed', lam='mage', graph_fix=0, hier_rank=0, fixed_graph=None,
                 identity='learned', profile=None, **kw):
        super().__init__(model_args, **kw)
        self.arm = arm
        self.scales, self.mode = ARMS[arm]
        d, C, T, H = model_args.model_dim, self.input_dim, self.seq_len, self.horizon * self.output_dim
        N = self.node_num
        del self.encoder, self.decoder, self.decoder2
        self.hier = hier_rank > 0
        lin = (lambda i, o: HierLinear(i, o, N, hier_rank)) if self.hier else nn.Linear
        self.encoders = nn.ModuleList(lin((T // s) * C, d) for s in self.scales)
        self.decoders = nn.ModuleList(lin(d, H) for _ in self.scales)
        self.decoders2 = nn.ModuleList(lin(d, H) for _ in self.scales)
        # graph_fix (2026-11-07): in released MAGE the E1/E2 logits start in U(0, 1), the softmax is near-uniform,
        # and Adam + L2 decay drives them to 0, so every graph expert becomes the sensor mean. Start them with a
        # real spread (N(0, 1)); train.py also exempts them from weight decay when this flag is set.
        if self.mode == 'lite':   # drop E1/E2, router, lambda and the unused outer projection entirely
            for bk in (self.backbone1, self.backbone2, self.backbone3):
                del bk.attn
            self.c_logit = nn.Parameter(torch.full((3,), 0.5))
            self.lite_kind = 'g' if arm in ('lite_cof', 'lite_road') else ('r' if arm.startswith('lite_r') else None)
            if self.lite_kind:
                self.d_logit = nn.Parameter(torch.zeros(3))                 # structure term starts switched off
            if self.lite_kind == 'g':
                assert fixed_graph is not None, 'lite_cof / lite_road need fixed_graph'
                self.register_buffer('G', fixed_graph.float())
            if self.lite_kind == 'r':
                r_ = int(arm[6:])
                self.U = nn.Parameter(torch.randn(3, N, r_)); self.V = nn.Parameter(torch.randn(3, r_, N))
        # sensor identity (2026-11-08): 'learned' = MAGE's per-sensor embedding (default); 'profile' = a shared linear map
        # of statistics computed from each sensor's training data (no per-sensor parameters; works for unseen sensors);
        # 'none' = no sensor identity at all.
        self.identity = identity
        # Network-mean scope (2026-12-03, protocol v2). mean_mask: bool (N,) of the seen (training) sensors.
        # mean_scope says which nodes enter the mean, set explicitly per phase by the caller (train.py):
        #   'seen'   : only mean_mask nodes (training and validation: held-out nodes must not influence the seen
        #              nodes' forecasts, loss or model selection)
        #   'all'    : every node (test: new sensors are live and part of the network)
        #   'legacy' : v1 rule, seen nodes in train mode and ALL nodes in eval mode (leaks held-out nodes into
        #              validation; kept only to reproduce pre-fix runs and old scripts that set mean_mask)
        # model.train() / model.eval() keep controlling dropout only.
        self.mean_mask = None
        self.mean_scope = 'legacy'
        self.mask_all = False                              # 2026-12-07: True = unseen sensors excluded from every shared
                                                           # spatial state (mean, expert hubs, routing counts) in training,
                                                           # validation and test, not only in training
        if identity not in ('learned', 'cini'):
            self.prompt.spatial_prompt = nn.Parameter(torch.zeros_like(self.prompt.spatial_prompt), requires_grad=False)
        if identity == 'cini':    # 2026-12-02 Cini et al. (NeurIPS 2023) clustering regulariser on our learned embedding
            K_, d_ = CINI_K, model_args.model_dim     # (official init: centroids U(-1/sqrt(d), 1/sqrt(d)), logits U(0, 1))
            self.cini_C = nn.Parameter(torch.empty(K_, d_).uniform_(-d_ ** -0.5, d_ ** -0.5))
            self.cini_S = nn.Parameter(torch.empty(N, K_).uniform_(0.0, 1.0))
            self.register_buffer('cini_tau', torch.tensor(1.0))          # Gumbel temperature (x0.97 per epoch)
        if identity == 'scsamg':  # 2026-12-02 SC-SAMG support-set encoder (samg_bb.py): r_v = [s_v; GRU(support)], e_v = MLP(r_v)
            import samg_bb
            self.sc_gru = nn.GRU(1, samg_bb.D_Z, batch_first=True)
            self.sc_mlp = nn.Sequential(nn.Linear(samg_bb.D_S + samg_bb.D_Z, 64), nn.ReLU(), nn.Linear(64, samg_bb.D_EMB))
            self.prof_proj = nn.Linear(samg_bb.D_EMB, model_args.model_dim)   # same slot as computed identities
            self.sc_feats = None                                             # set per task / deployment by samg_bb
        if identity == 'eac':     # 2026-12-02 EAC (Chen & Liang, ICLR 2025) mechanism: low-rank node prompt U V added to
            r_ = 6                # the input flow of each sensor (official rank 6, init U(-0.1, 0.1)); U rows are per sensor
            self.eac_U = nn.Parameter(torch.empty(self.node_num, r_).uniform_(-0.1, 0.1))
            self.eac_V = nn.Parameter(torch.empty(r_, self.seq_len).uniform_(-0.1, 0.1))
        if identity == 'profile':
            self.register_buffer('profile', profile.float())
            self.prof_proj = nn.Linear(profile.shape[1], model_args.model_dim)
        if graph_fix:
            for bk in (self.backbone1, self.backbone2, self.backbone3):
                nn.init.normal_(bk.attn.E1, 0, 1.0); nn.init.normal_(bk.attn.E2, 0, 1.0)
        self.gamma = nn.Parameter(torch.zeros(len(self.scales), KMAX + 1)) if self.mode == 'learned' else None
        # lam='mage': MAGE's unconstrained scalar lambda per block (default, all earlier runs).
        # lam='sigmoid': lambda_e = sigmoid(theta_be) per block and expert, started at MAGE's lambda_init.
        self.lam_kind = lam
        if lam == 'sigmoid':
            init = torch.tensor([self.backbone1.attn.lambda_init, self.backbone2.attn.lambda_init,
                                 self.backbone3.attn.lambda_init])
            self.lam_logit = nn.Parameter(torch.logit(init)[:, None].repeat(1, model_args.recur_num))
        elif lam != 'mage':
            raise ValueError(lam)

    def c(self, i):
        if self.mode != 'lite':
            return None

        def spatial(X):                       # X: (b, N, f)
            # 2026-12-09 merge: Hoang's mask_all (unseen sensors out of the mean in every phase) takes precedence;
            # otherwise protocol v2's explicit mean_scope (see mean_nodes)
            nodes = self.mean_mask if (self.mask_all and self.mean_mask is not None) else self.mean_nodes()
            if nodes is not None:
                M = X[:, nodes].mean(1, keepdim=True)
            else:
                M = X.mean(1, keepdim=True)
            S = torch.tanh(self.c_logit[i]) * M
            if self.lite_kind == 'g':
                S = S + torch.tanh(self.d_logit[i]) * torch.matmul(self.G, X)
            elif self.lite_kind == 'r':       # rank-r learned graph softmax(U) softmax(V), applied in factorised form
                GX = torch.softmax(self.U[i], -1) @ (torch.softmax(self.V[i], -1) @ X)
                S = S + torch.tanh(self.d_logit[i]) * GX
            return S
        return spatial

    def mean_nodes(self):
        """Bool mask of the nodes averaged by the network-mean term, or None for every node (see mean_scope)."""
        if self.mean_scope == 'all' or self.mean_mask is None:
            if self.mean_scope == 'seen' and self.mean_mask is None:
                raise RuntimeError("mean_scope 'seen' needs mean_mask")
            return None
        if self.mean_scope == 'seen':
            return self.mean_mask
        if self.mean_scope == 'legacy':
            return self.mean_mask if self.training else None
        raise ValueError(self.mean_scope)

    def cini_loss(self, rows):
        """Cini et al. clustering loss (official estimator 'gt'): mean_i || V_i - softmax(S_i / tau + g) C ||_2."""
        E, logits = self.prompt.spatial_prompt[rows], self.cini_S[rows]
        g = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-10, 1 - 1e-7)))
        M = torch.softmax(logits / self.cini_tau + g, -1)
        return torch.norm(E - M @ self.cini_C, p=2, dim=-1).mean()

    @torch.no_grad()
    def cini_init_centroids(self, rows, seed):
        """End of warm-up (official init_centroids): K-means on the known rows -> C; S = cdist(V, C) for all rows."""
        from sklearn.cluster import KMeans
        E = self.prompt.spatial_prompt
        km = KMeans(n_clusters=self.cini_C.shape[0], random_state=seed, n_init='auto').fit(E[rows].detach().cpu().numpy())
        self.cini_C.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=E.device))
        self.cini_S.copy_(torch.cdist(E, self.cini_C))

    def sc_embed(self):
        """SC-SAMG node representation e_v = MLP([s_v; mean_w GRU(support window w)]) from self.sc_feats."""
        f = self.sc_feats
        N_, W_, L_ = f['win'].shape
        # cuDNN's RNN has no eval-mode backward (test-time adaptation runs in eval mode): native kernel then, same function
        with torch.backends.cudnn.flags(enabled=self.training or not torch.is_grad_enabled()):
            _, h = self.sc_gru(f['win'].reshape(N_ * W_, L_, 1))
        z = h[-1].view(N_, W_, -1).mean(1) * f['wmask'][:, None]
        return self.sc_mlp(torch.cat([f['s'], z], -1))

    def lam_e(self, i):
        return torch.sigmoid(self.lam_logit[i]) if self.lam_kind == 'sigmoid' else None

    def forward(self, x, label=None, bias=(0, 0, 0)):
        if self.identity == 'eac':
            x = torch.cat([x[..., :1] + (self.eac_U @ self.eac_V).T[None, :, :, None], x[..., 1:]], -1)
        prompt = self.prompt(x)
        if self.identity == 'profile':
            prompt = prompt + self.prof_proj(self.profile)
        elif self.identity == 'scsamg':
            prompt = prompt + self.prof_proj(self.sc_embed())
        if self.hier:
            tod = (x[:, -1, 0, -2] * 288).round().long().clamp(0, 287)
            dow = (x[:, -1, 0, -1] * 7).round().long().clamp(0, 6)
            ap = lambda m, v: m(v, tod, dow)
        else:
            ap = lambda m, v: m(v)
        hs = [ap(enc, _pool(x, s)) + prompt for s, enc in zip(self.scales, self.encoders)]
        if self.mask_all and self.mean_mask is not None:
            kn = self.mean_mask                # Hoang's v1 leak fix: unseen sensors out of the hubs in every phase
        elif self.mean_scope in ('seen', 'all'):
            kn = self.mean_nodes()             # 2026-12-10 protocol v2 for full MAGE: hubs read the same nodes as the slim
        else:                                  # mean term (training / validation: seen nodes; test: every node)
            kn = None                          # legacy (v1 runs without mask_all): unchanged
        zs, topk1 = stream_block(self.backbone1, hs, bias[0], self.mode, self.gamma, self.lam_e(0), self.c(0), kn)
        xs, topk2 = stream_block(self.backbone2, zs, bias[1], self.mode, self.gamma, self.lam_e(1), self.c(1), kn)
        xs, topk3 = stream_block(self.backbone3, [h - x for h, x in zip(hs, xs)], bias[2], self.mode, self.gamma,
                                 self.lam_e(2), self.c(2), kn)
        y = sum(ap(D, x) + ap(D2, z) for D, D2, x, z in zip(self.decoders, self.decoders2, xs, zs))
        b = y.shape[0]
        out = y.reshape(b, self.node_num, self.horizon, -1).transpose(1, 2)
        if self.training:
            K = self.args.recur_num
            if kn is not None:                 # load-balancing counts from the known sensors only
                topk1, topk2, topk3 = (t[:, kn] for t in (topk1, topk2, topk3))
            return out, torch.stack([torch.bincount(t.flatten(), minlength=K) for t in (topk1, topk2, topk3)])
        return out

    def fill_unseen_experts(self, unseen, hub_read=False):
        """2026-12-07, full MAGE at test: a new sensor's hub->sensor rows of E1 (never trained) := mean of the known rows.
        hub_read (2026-12-10, protocol v2, test scope 'all'): the sensor->hub logits of E2 for new sensors (never trained:
        masked out of every training / validation step) := mean of the known sensors' logits, so a new sensor enters
        each hub with the weight of an average known sensor."""
        if self.mode == 'lite':
            return
        known = torch.ones(self.node_num, dtype=torch.bool, device=unseen.device); known[unseen] = False
        with torch.no_grad():
            for bk in (self.backbone1, self.backbone2, self.backbone3):
                bk.attn.E1[:, :, unseen] = bk.attn.E1[:, :, known].mean(2, keepdim=True)
                if hub_read:
                    bk.attn.E2[..., unseen] = bk.attn.E2[..., known].mean(-1, keepdim=True)

    def encoder_params(self):
        return models.n_params(self.encoders)


def graph_entropy(model):
    """Mean normalised entropy of the hub->sensor weights softmax(E2) per block (1.0 = collapsed to the mean)."""
    if getattr(model, 'mode', None) == 'lite':
        return None
    out = []
    for bk in (model.backbone1, model.backbone2, model.backbone3):
        p = torch.softmax(bk.attn.E2[0].detach().float(), -1)
        out.append((-(p * p.clamp_min(1e-12).log()).sum(-1) / torch.log(torch.tensor(float(p.shape[-1])))).mean().item())
    return out


def fixed_graph(kind, data, train_end, edges, k=10):
    """Parameter-free graphs for lite_cof / lite_road, built from the TRAINING span only.
    cof : each sensor's top-k sensors by correlation of anomalies (value minus the usual slot-of-week value), weights =
          correlations (clipped at 0), row-normalised.   road: symmetric road adjacency, row-normalised."""
    import numpy as np
    N = data.shape[1]
    if kind == 'road':
        A = np.zeros((N, N)); A[edges[0], edges[1]] = 1; A = np.maximum(A, A.T)
    else:
        x = data[:train_end, :, 0]
        sw = (np.rint(data[:train_end, 0, -1] * 7).astype(int) % 7) * 288 + np.rint(data[:train_end, 0, -2] * 288).astype(int) % 288
        usual = np.zeros((2016, N))
        for i in range(2016):
            m = sw == i
            if m.any():
                usual[i] = x[m].mean(0)
        R = np.nan_to_num(np.corrcoef((x - usual[sw]).T)); np.fill_diagonal(R, -np.inf)
        A = np.zeros((N, N)); top = np.argsort(-R, 1)[:, :k]
        for i in range(N):
            A[i, top[i]] = np.clip(R[i, top[i]], 0, None)
    A = A / np.clip(A.sum(1, keepdims=True), 1e-9, None)
    return torch.tensor(A, dtype=torch.float32)


def sensor_profile(data, train_end, mask=None, days=0, std_ref=None):
    """Computed sensor profile (2026-11-08), training span only: what the learned sensor embeddings were found to
    encode. Per sensor: hourly weekday and weekend mean profiles (24 + 24, standardised per sensor), log volume,
    log(AM peak / PM peak), and slope and R^2 on the network-average anomaly (average over `mask` sensors if given).
    days > 0: use only the last `days` days of the training span (a new sensor with little history).
    Returns an (N, 52) tensor, columns standardised across sensors (std_ref: bool mask of the sensors whose statistics
    are used; protocol v2 passes the seen sensors, None = all sensors as in v1)."""
    import numpy as np
    start = max(0, train_end - days * 288) if days else 0
    data = data[start:train_end]; train_end = len(data)
    x = data[:train_end, :, 0]
    N = x.shape[1]
    slot = np.rint(data[:train_end, 0, -2] * 288).astype(int) % 288
    dow = np.rint(data[:train_end, 0, -1] * 7).astype(int) % 7
    hour = slot // 12
    wd = np.stack([x[(hour == h) & (dow < 5)].mean(0) for h in range(24)], 1)          # N x 24
    we = np.stack([x[(hour == h) & (dow >= 5)].mean(0) for h in range(24)], 1)
    vol = x.mean(0)
    std = lambda m: (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
    sw = dow * 288 + slot
    usual = np.zeros((2016, N))
    for i in range(2016):
        m = sw == i
        if m.any():
            usual[i] = x[m].mean(0)
    a = x - usual[sw]; a = (a - a.mean(0)) / (a.std(0) + 1e-6)
    g = a[:, mask].mean(1) if mask is not None else a.mean(1)
    slope = (a * g[:, None]).sum(0) / (g ** 2).sum()
    share = 1 - ((a - g[:, None] * slope) ** 2).mean(0) / a.var(0)
    am = np.stack([x[(slot // 12 == h) & (dow < 5)].mean(0) for h in (7, 8)]).max(0)
    pm = np.stack([x[(slot // 12 == h) & (dow < 5)].mean(0) for h in (16, 17)]).max(0)
    lv = np.log(np.clip(vol - vol.min() + 1, 1e-6, None))
    F = np.c_[std(wd), std(we), lv, np.log(np.clip(am - am.min() + 1, 1e-6, None)) - np.log(np.clip(pm - pm.min() + 1, 1e-6, None)), slope, share]
    R = F if std_ref is None else F[std_ref]
    F = (F - R.mean(0)) / (R.std(0) + 1e-6)
    return torch.tensor(np.nan_to_num(F), dtype=torch.float32)
