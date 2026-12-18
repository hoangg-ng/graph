"""EAC (Chen & Liang, ICLR 2025), "Expand and compress: exploring tuning principles for continual spatio-temporal
graph forecasting".

A low-rank prompt U V (rank 6, init U(-0.1, 0.1)) is added to each sensor's input flow; U has one row per sensor.
A new sensor's row of U is fitted on its k stored days with the model frozen (train.py --eval_finetune); with 0 days
it gets the mean seen row.
"""
import torch
import torch.nn as nn

RANK = 6


def add_params(model, N, T):
    model.eac_U = nn.Parameter(torch.empty(N, RANK).uniform_(-0.1, 0.1))
    model.eac_V = nn.Parameter(torch.empty(RANK, T).uniform_(-0.1, 0.1))


def prompt_input(model, x):
    """x: (b, T, N, C); adds (U V)^T to the flow channel."""
    return torch.cat([x[..., :1] + (model.eac_U @ model.eac_V).T[None, :, :, None], x[..., 1:]], -1)
