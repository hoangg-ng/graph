"""ARCHIVED (2026-12-02: the paper shows Table 2 only, make_samebb_table.py). Table 1: published methods, each in its own model, vs ours, unseen sensors, 12 -> 12 steps, seed 0.
Every method is scored the same way: its final 12-step forecast of each unseen sensor against that sensor's measured
flow (masked MAE / RMSE / MAPE). -> results/archive_table1/paper_table.md"""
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


def no0(u):
    return {k: v for k, v in u.items() if k != '0'} if u else u


def scpt(ds):
    u = {}
    for k in ('1', '3', '7'):
        d = load(f'results/main12/{ds}_scpt_k{k}.json')
        if d:
            u[k] = [d['unseen']['unseen_mae'], None, None]
    return u


ROWS = [  # published methods for the same setting: a new sensor with 0-7 days of its own data, forecasting
    ('SCPT', 'DMKD 2024', 'contrastive encoder of k days', scpt),
    ('PCA embedding', 'arXiv 2024', 'PCA of k days of daily curves', lambda ds: mage('pca', ds)),
    ('SC-SAMG', 'Sensors 2026', 'meta-graph learning from a k-day support set', lambda ds: no0(bench('scsamg', ds))),  # needs a support set; paper has no 0-day case
    ('Embedding fine-tuning (Cini et al.)', 'NeurIPS 2023', 'new embedding rows fitted on k days, clustering regulariser', lambda ds: bench('cini', ds)),
    ('EAC', 'ICLR 2025', 'new low-rank prompt rows fitted on k days, backbone frozen', lambda ds: bench('eac', ds)),
    ('Chronos-Bolt (zero-shot)', 'TMLR 2024', 'pretrained time-series model on the sensor\'s own k days + 12 readings', lambda ds: bench('chronos_chronos-bolt-base', ds)),
    ('Ours', '', 'relative profile of k days, window training, network-mean prior', lambda ds: mage('ours_prior', ds)),
]
# Methods for locations without a sensor (kriging / unobserved-location forecasting: IGNNK, INCREASE, KITS, Frigate,
# STSM, ST-FiT) solve a different task and are not in this table; plug-ins and partial results: others/unseen/,
# others/results/bench/.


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
open(os.path.join(R, 'results/archive_table1/paper_table.md'), 'w').write('\n'.join(out) + '\n')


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


open(os.path.join(R, 'results/archive_table1/paper_table.tex'), 'w').write(latex())
print('\n'.join(mae))
