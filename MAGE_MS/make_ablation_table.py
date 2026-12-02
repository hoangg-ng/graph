"""Ablation table (12 -> 12, seed 0) -> results/ablation12/ablation_table.md"""
import json, os
R = os.path.dirname(os.path.abspath(__file__))
ROWS = [('Full model: ours + network-mean prior', 'ours_prior'),
        ('A. no prior (ours)', 'ours'), ('A. 0-day windows only', 'p0only'), ('A. shrinkage only', 'shrinkonly'),
        ('B. shrink toward known-sensor mean', 'prior_known'),
        ('C. fixed τ = 0.5 day', 'tau0.5'), ('C. fixed τ = 2 days', 'tau2'),
        ('D. 0-day share 5 %', 'p0_0.05'), ('D. 0-day share 20 %', 'p0_0.2'),
        ('E. no network mean in backbone', 'prior_nomean'),
        ('E. no identity', 'noid'), ('E. no identity, no network mean', 'noid_nomean')]
D = ['0', '1', '3', '7', 'full']
L = ['# Ablations (12 → 12 steps, seed 0, unseen-sensor MAE; known = MAE on training sensors)', '',
     '| Variant | ' + ' | '.join(f'{ds} {d}' for ds in ('PEMS04', 'PEMS08') for d in D + ['known']) + ' |',
     '|---|' + '---|' * 12]
for name, v in ROWS:
    c = []
    for ds in ('PEMS04', 'PEMS08'):
        b = 'results/main12' if v in ('ours', 'ours_prior', 'noid') else 'results/ablation12'
        u = json.load(open(f'{R}/{b}/{ds}_{v}_eval.json'))['unseen_mae']
        c += [f'{u[d]:.2f}' for d in D] + [f"{json.load(open(f'{R}/{b}/{ds}_{v}.json'))['unseen']['seen_mae']:.2f}"]
    L.append(f'| {name} | ' + ' | '.join(c) + ' |')
open(f'{R}/results/ablation12/ablation_table.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
