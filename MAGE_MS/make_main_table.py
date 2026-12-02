"""Main comparison table (12 -> 12 steps, unseen sensors, seed 0) -> results/main12/main_table.md"""
import json, os

R = os.path.dirname(os.path.abspath(__file__))
DAYS = ['0', '1', '3', '7', 'full']
DS = ['PEMS04', 'PEMS08']


def load(p):
    p = os.path.join(R, p)
    return json.load(open(p)) if os.path.exists(p) else None


def mage(v):
    """slim MAGE eval -> {day: [mae, rmse, mape]}, seen MAE"""
    out = {}
    for ds in DS:
        e, t = load(f'results/main12/{ds}_{v}_eval.json'), load(f'results/main12/{ds}_{v}.json')
        out[ds] = (e['unseen_all'] if e else None, t['unseen']['seen_mae'] if t else None)
    return out


def bench(m):
    out = {}
    for ds in DS:
        d = load(f'others/results/bench/{m}_{ds}.json')
        out[ds] = (d['unseen'], d['seen_mae']) if d else (None, None)
    return out


def scpt():
    out = {}
    for ds in DS:
        u, seen = {}, []
        for k in ('1', '3', '7'):
            d = load(f'results/main12/{ds}_scpt_k{k}.json')
            if d:
                u[k] = [d['unseen']['unseen_mae'], None, None]; seen.append(d['unseen']['seen_mae'])
        out[ds] = (u, sum(seen) / len(seen) if seen else None)
    return out


def simple():
    s, out = load('results/history/simple.json'), {}
    for ds in DS:
        out[ds] = ({'persist': s[ds]['persistence']},
                   {k: [s[ds][f'HA {k} d'], None, None] for k in ('1', '3', '7', 'full')})
    return out


ROWS = [  # (group, name, test-time adaptation, source)
    ('No identity', 'Slim MAGE, no identity', 'none', mage('noid')),
    ('No identity', 'Graph WaveNet, road graph only', 'none', bench('gwnet_road')),
    ('No identity', 'IGNNK-style kriging (road graph)', 'none', bench('ignnk')),
    ('Learned identity, fitted on own k days', 'STID', 'gradient', bench('stid')),
    ('Learned identity, fitted on own k days', 'Graph WaveNet (adaptive graph)', 'gradient', bench('gwnet')),
    ('Learned identity, fitted on own k days', 'AGCRN', 'gradient', bench('agcrn')),
    ('Learned identity, fitted on own k days', 'Slim MAGE, learned', 'gradient', mage('learned')),
    ('Computed identity', 'SCPT encoder (trained per k)', 'none', scpt()),
    ('Computed identity', 'PCA embedding (as published)', 'none', mage('pca')),
    ('Ours', 'Relative profile + window training', 'none', mage('ours')),
    ('Ours', '+ network-mean prior (0-day windows, shrinkage)', 'none', mage('ours_prior')),
]


def f(x, nd=2):
    return '–' if x is None else f'{x:.{nd}f}'


def best_per_col(metric, ds):
    b = {}
    for d in DAYS:
        vals = [r[3][ds][0][d][metric] for r in ROWS if r[3][ds][0] and d in r[3][ds][0]
                and r[3][ds][0][d][metric] is not None]
        b[d] = min(vals) if vals else None
    return b


lines = ['# Main comparison: forecasting unseen sensors (12 → 12 steps, seed 0)', '',
         'Unseen = 20 % of sensors (rng 123), never seen in training. Each column gives the new sensor k days of its own '
         'data before the test period (0 = none). "gradient" = the new sensor\'s embedding row is fitted on those k days '
         'with the trained model frozen (Adam, lr 1e-2, early stopping on the last 20 %). Bold = best in column. '
         'Known MAE = test MAE on the 80 % training sensors.', '']
sim = simple()
for metric, mname in ((0, 'MAE'), (1, 'RMSE'), (2, 'MAPE (%)')):
    lines += [f'## {mname}', '']
    hdr = '| Method | Test-time fit | ' + ' | '.join(f'{ds} {d}{"" if d == "full" else " d"}' for ds in DS for d in DAYS)
    if metric == 0:
        hdr += ' | ' + ' | '.join(f'{ds} known' for ds in DS)
    lines += [hdr + ' |', '|' + '---|' * (2 + 5 * len(DS) + (len(DS) if metric == 0 else 0))]
    bests = {ds: best_per_col(metric, ds) for ds in DS}
    if metric == 0:
        lines.append('| *Persistence (last value)* | none | ' + ' | '.join(
            f(sim[ds][0]['persist']) for ds in DS for _ in DAYS) + ' | – | – |')
        lines.append('| *Historical average of own k days* | none | ' + ' | '.join(
            ('–' if d == '0' else f(sim[ds][1][d][0])) for ds in DS for d in DAYS) + ' | – | – |')
    group = None
    for g, name, ad, src in ROWS:
        if g != group:
            lines.append(f'| **{g}** |' + ' |' * (1 + 5 * len(DS) + (len(DS) if metric == 0 else 0)))
            group = g
        cells = []
        for ds in DS:
            u = src[ds][0]
            for d in DAYS:
                v = u[d][metric] if u and d in u else None
                s = f(v)
                if v is not None and bests[ds][d] is not None and abs(v - bests[ds][d]) < 1e-9:
                    s = f'**{s}**'
                cells.append(s)
        if metric == 0:
            cells += [f(src[ds][1]) for ds in DS]
        lines.append(f'| {name} | {ad} | ' + ' | '.join(cells) + ' |')
    lines.append('')

open(os.path.join(R, 'results/main12/main_table.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
