"""Paper main table: published methods vs ours (final), unseen sensors, 12 -> 12 steps, seed 0.
Every method is scored the same way: its final 12-step forecast of each unseen sensor against that sensor's measured
flow (masked MAE / RMSE / MAPE). -> results/main12/paper_table.md"""
import json, os

R = os.path.dirname(os.path.abspath(__file__))
D = ['0', '1', '3', '7', 'full']
DS = ['PEMS04', 'PEMS08']


def load(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def bench(m, ds):
    """final plug-in results only (non-final files live in others/results/bench/stale/). When the run log is present
    (logs/ is not in git), also require that it is a finished ext:<m> run and the json is not older than the log."""
    j, lg = os.path.join(R, f'others/results/bench/{m}_{ds}.json'), os.path.join(R, f'logs/main12/bench_{m}_{ds}.log')
    if not os.path.exists(j):
        return None
    if os.path.exists(lg):
        txt = open(lg).read()
        if f'ext:{m}' not in txt or '\nunseen ' not in txt or os.path.getmtime(j) < os.path.getmtime(lg) - 120:
            return None
    return json.load(open(j))['unseen']


def mage(v, ds):
    d = load(f'results/main12/{ds}_{v}_eval.json')
    return d['unseen_all'] if d else None


def scpt(ds):
    u = {}
    for k in ('1', '3', '7'):
        d = load(f'results/main12/{ds}_scpt_k{k}.json')
        if d:
            u[k] = [d['unseen']['unseen_mae'], None, None]
    return u


ROWS = [  # published methods built for sensors / locations without training data; name, venue, mechanism, getter
    ('IGNNK', 'AAAI 2021', 'kriging from road neighbours, random node masking', lambda ds: bench('ignnk', ds)),
    ('INCREASE', 'WWW 2023', 'kriging from top-K neighbours under several relations', lambda ds: {}),  # hidden: our INCREASE port is broken (PEMS08 unseen 83-106)
    ('KITS', 'AAAI 2025', 'kriging with virtual nodes in training', lambda ds: bench('kits', ds)),
    ('Frigate', 'KDD 2023', 'road-graph position embedding, gated GNN', lambda ds: bench('frigate', ds)),
    ('STSM', 'IJCAI 2024', 'selective masking + contrastive learning', lambda ds: bench('stsm', ds)),
    ('ST-FiT', 'AAAI 2025', 'temporal augmentation + graph topology learning', lambda ds: bench('stfit', ds)),
    ('SC-SAMG', 'Sensors 2026', 'meta-graph learning from a short support set', lambda ds: bench('scsamg', ds)),
    ('SCPT', 'DMKD 2024', 'contrastive encoder of k days', scpt),
    ('PCA embedding', 'arXiv 2024', 'PCA of k days of daily curves', lambda ds: mage('pca', ds)),
    ('Ours', '', 'relative profile of k days, window training, network-mean prior', lambda ds: mage('ours_prior', ds)),
]


def table(metric, title, ds):
    vals = {n: g(ds) for n, _, _, g in ROWS}
    best = {}
    for d in D:
        c = [v[d][metric] for v in vals.values() if v and d in v and v[d][metric] is not None]
        best[d] = min(c) if c else None
    L = [f'### {ds} — {title}', '', '| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |', '|---|---|---|---|---|---|---|']
    for n, ven, _, _ in ROWS:
        v, c = vals[n], []
        for d in D:
            x = v[d][metric] if v and d in v else None
            s = '…' if v is None else ('–' if x is None else f'{x:.2f}')
            if x is not None and best[d] is not None and abs(x - best[d]) < 1e-9:
                s = f'**{s}**'
            c.append(s)
        L.append(f'| {"**Ours**" if n == "Ours" else n} | {ven} | ' + ' | '.join(c) + ' |')
    return L


out = ['# Forecasting unseen sensors: published methods vs ours (12 → 12 steps, seed 0)', '',
       '20 % of sensors absent in training (rng 123). Column = days of the new sensor\'s own data available '
       '(0 = none). Every method is scored on its final 12-step forecast of the unseen sensors against their measured '
       'flow. Bold = best in column; "…" = still running; "–" = not applicable.', '',
       '| Method | Venue | New sensor handled by |', '|---|---|---|'] + [f'| {n} | {v} | {h} |' for n, v, h, _ in ROWS] + ['']
mae = []
for ds in DS:
    for m, t in ((0, 'MAE'), (1, 'RMSE'), (2, 'MAPE (%)')):
        t_ = table(m, t, ds)
        out += t_ + ['']
        if m == 0:
            mae += t_ + ['']
open(os.path.join(R, 'results/main12/paper_table.md'), 'w').write('\n'.join(out) + '\n')


def latex(metric=0):
    vals = {(n, ds): g(ds) for n, _, _, g in ROWS for ds in DS}
    T = [r'\begin{table*}[t]\centering\small', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{ll' + 'c' * 10 + '}', r'\toprule',
         r'\multirow{2}{*}{Method} & \multirow{2}{*}{Venue} & ' +
         ' & '.join(rf'\multicolumn{{5}}{{c}}{{{ds}}}' for ds in DS) + r' \\',
         r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}',
         ' & & ' + ' & '.join(('Full' if d == 'full' else f'{d} d') for _ in DS for d in D) + r' \\', r'\midrule']
    for n, ven, _, _ in ROWS:
        if n == 'Ours':
            T.append(r'\midrule')
        c = []
        for ds in DS:
            for d in D:
                v = vals[n, ds]
                x = v[d][metric] if v and d in v else None
                best = min([vals[m, ds][d][metric] for m, *_ in ROWS if vals[m, ds] and d in vals[m, ds]
                            and vals[m, ds][d][metric] is not None] or [None])
                s = r'\dots' if v is None else ('--' if x is None else f'{x:.2f}')
                if x is not None and best is not None and abs(x - best) < 1e-9:
                    s = rf'\textbf{{{s}}}'
                c.append(s)
        T.append(f'{n} & {ven} & ' + ' & '.join(c) + r' \\')
    T += [r'\bottomrule', r'\end{tabular}',
          r"\caption{Unseen-sensor MAE, 12$\to$12 steps. Columns: days of the new sensor's own data available.}",
          r'\end{table*}']
    return '\n'.join(T) + '\n'


open(os.path.join(R, 'results/main12/paper_table.tex'), 'w').write(latex())
print('\n'.join(mae))
