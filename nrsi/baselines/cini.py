"""Cini et al. (NeurIPS 2023), "Taming local effects in graph-based spatiotemporal forecasting".

MAGE's learned per-sensor embedding V plus the paper's clustering regulariser: K = 10 learnable centroids C and
assignment logits S; loss || V_i - softmax(S_i / tau + Gumbel) C ||_2 (official estimator 'gt'), weight lambda = 0.5,
added after a 5-epoch warm-up that ends with K-means initialisation of C; tau decays x0.97 per epoch.
A new sensor's row (and its assignment logits) is fitted on its k stored days with the model frozen (train.py
--eval_finetune), the regulariser kept with lambda = 10 and the centroids fixed. With 0 days it gets the mean seen row.
"""
import torch
import torch.nn as nn

K = 10                    # App. A: K = 10 centroids
WARM, LAM, LAM_FIT, DECAY = 5, 0.5, 10.0, 0.97   # warm-up epochs, lambda, lambda when fitting, tau decay per epoch


def add_params(model, N, d):
    """Official init: centroids U(-1/sqrt(d), 1/sqrt(d)), assignment logits U(0, 1)."""
    model.cini_C = nn.Parameter(torch.empty(K, d).uniform_(-d ** -0.5, d ** -0.5))
    model.cini_S = nn.Parameter(torch.empty(N, K).uniform_(0.0, 1.0))
    model.register_buffer('cini_tau', torch.tensor(1.0))                 # Gumbel temperature


def loss(model, rows):
    """mean_i || V_i - softmax(S_i / tau + g) C ||_2 over the sensors `rows`."""
    E, logits = model.prompt.spatial_prompt[rows], model.cini_S[rows]
    g = -torch.log(-torch.log(torch.rand_like(logits).clamp(1e-10, 1 - 1e-7)))
    M_ = torch.softmax(logits / model.cini_tau + g, -1)
    return torch.norm(E - M_ @ model.cini_C, p=2, dim=-1).mean()


@torch.no_grad()
def init_centroids(model, rows, seed):
    """End of warm-up (official init_centroids): K-means on the seen rows -> C; S = cdist(V, C) for all rows."""
    from sklearn.cluster import KMeans
    E = model.prompt.spatial_prompt
    km = KMeans(n_clusters=model.cini_C.shape[0], random_state=seed, n_init='auto').fit(E[rows].detach().cpu().numpy())
    model.cini_C.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=E.device))
    model.cini_S.copy_(torch.cdist(E, model.cini_C))
