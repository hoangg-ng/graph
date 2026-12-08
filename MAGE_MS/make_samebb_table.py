"""Table 2 (fair comparison): every new-sensor mechanism inside the same backbone (slim MAGE, 12 -> 12, seed 0,
20 % unseen sensors). Same training data, optimiser, model selection and evaluation; only how a new sensor is
represented differs. "–" = not run yet / not applicable. -> results/samebb/samebb_table.md
Table 1 (each published method in its own model) is make_paper_table.py -> results/main12/paper_table.md.
Rows are published methods only, named by their paper. Plain embedding fine-tuning without Cini et al.'s regulariser
(results/samebb/<ds>_learned_ft_eval.json) is not a paper's method and is kept for the appendix only."""
import json, os

import numpy as np

R = os.path.dirname(os.path.abspath(__file__))
D = ['0', '1', '3', '7', 'full']
DS = ['PEMS04', 'PEMS08']


def load(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def ev(p):
    d = load(p)
    return d['unseen_all'] if d else None


def scpt(ds):
    u = {}
    for k in ('1', '3', '7'):
        d = load(f'results/main12/{ds}_scpt_k{k}.json')
        if d:
            u[k] = [d['unseen']['unseen_mae'], None, None]
    return u or None


DRAWS = [123, 124, 125]
BB = os.environ.get('RB', 'slim')       # 2026-12-07: RB=mage -> the full-MAGE runs (results/robust_mage)
RDIR = 'results/robust' if BB == 'slim' else f'results/robust_{BB}'


def robust(m):
    """mean and std over the 3 unseen-sensor draws of each draw's end-day-averaged [MAE, RMSE, MAPE] (None if incomplete)."""
    def get(ds):
        per = [load(f"{'results/robust' if m == 'linreg' else RDIR}/{ds}_{m}_h{h}_eval.json") for h in DRAWS]   # linreg: no backbone
        if any(p is None for p in per):
            return None
        res = {}
        for d in D:
            v = [p.get('unseen_all_avg', p['unseen_all']).get(d) for p in per]
            if all(x is not None for x in v):
                res[d] = [float(np.mean([x[i] for x in v])) for i in range(3)], [float(np.std([x[i] for x in v])) for i in range(3)]
        return res
    return get


ROWS = [  # name, venue, mechanism inside our backbone, getter
    ('PCA embedding', 'arXiv 2024', 'PCA of the k-day daily curves as identity', robust('pca')),
    ('SCPT', 'DMKD 2024', 'contrastive encoder (pretrained on known sensors) embeds the k days', robust('scpt')),
    ('Cini et al.', 'NeurIPS 2023', 'learned embedding with clustering regulariser; new rows fitted on k days', robust('cini')),
    ('EAC', 'ICLR 2025', 'low-rank input prompt U V; new rows of U fitted on k days', robust('eac')),
    ('SC-SAMG', 'Sensors 2026', 'support-set encoder + meta-learned adaptation on the k days', robust('scsamg')),
    ('Ours', '', 'relative profile of k days, window training, network-mean prior', robust('ours')),
]


def table(metric, title, ds):
    vals = {n: g(ds) for n, _, _, g in ROWS}
    best = {}
    for d in D:
        c = [v[d][0][metric] for v in vals.values() if v and d in v]
        best[d] = min(c) if c else None
    L = [f'### {ds} — {title}', '', '| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |', '|---|---|---|---|---|---|---|']
    for n, ven, _, _ in ROWS:
        v, c = vals[n], []
        for d in D:
            x, sd = (v[d][0][metric], v[d][1][metric]) if v and d in v else (None, None)
            s = '–' if x is None else f'{x:.2f} ± {sd:.2f}'
            if x is not None and best[d] is not None and abs(x - best[d]) < 1e-9:
                s = f'**{x:.2f}** ± {sd:.2f}'
            c.append(s)
        L.append(f'| {"**Ours**" if n == "Ours" else n} | {ven} | ' + ' | '.join(c) + ' |')
    return L


out = ['# Table 2: same backbone (slim MAGE), unseen sensors, 12 → 12 steps, seed 0, mean ± std over 3 unseen-sensor draws', '',
       'Every mechanism runs inside the same model, trained and evaluated identically; only the representation of a new '
       'sensor differs. Fitting methods: new rows start from the mean of the known rows (0 d stops there), then are '
       'fitted on the k days with the model frozen; learning rate from {3e-3, 1e-2, 3e-2} and early stopping on the last '
       '20 % of the k days. SC-SAMG has no 0-day case. Chronos-Bolt has no backbone to share and is only in Table 1. '
       'Each cell: mean ± std over 3 random draws of the 20 % unseen sensors (123 / 124 / 125); within a draw, the k-day '
       'history ends 0, 1, ..., 6 days before the end of training and the 7 results are averaged. '
       'Bold = best mean in column; "–" = not run yet or not applicable. Table 1 (each published method in its own '
       'model) is archived in results/archive_table1/.', '',
       '| Method | Venue | Mechanism in our backbone |', '|---|---|---|'] + [f'| {n.strip()} | {v} | {h} |' for n, v, h, _ in ROWS] + ['']
mae = []
for ds in DS:
    for m, t in ((0, 'MAE'), (1, 'RMSE'), (2, 'MAPE (%)')):
        t_ = table(m, t, ds)
        out += t_ + ['']
        if m == 0:
            mae += t_ + ['']
os.makedirs(os.path.join(R, 'results/samebb'), exist_ok=True)
open(os.path.join(R, 'results/samebb/samebb_table' + ('' if BB == 'slim' else f'_{BB}') + '.md'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(mae))
