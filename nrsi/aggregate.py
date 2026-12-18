"""Result tables from results/<backbone>/*_eval.json -> results/tables.md and results/per_draw.csv.

Aggregation: within a held-out draw, the k-day results (k = 1, 3, 7) are first averaged over the 7 history end
offsets e = 0..6 (they share the trained model and the test period); 0 days and the whole history do not depend on e.
A cell is the mean +- sample standard deviation (ddof 1) over the 3 held-out draws. Consistency check: every method of
a (backbone, dataset, draw) has the same split hash and normalisation statistics, and every method that reads stored
history used the same [start, end) for each (k, e). The script exits with status 1 if a check fails.

  python aggregate.py
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = ['0', '1', '3', '7', 'full']
DL = {'0': '0 d', '1': '1 d', '3': '3 d', '7': '7 d', 'full': 'Full'}
MET = ['MAE', 'RMSE', 'MAPE']
DATASETS = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']
MAIN = [  # key, label, venue, fits parameters for a new sensor
    ('none', '*No identity (reference)*', '–', 'no'),
    ('learned', 'Learned embedding (MAGE)', 'NeurIPS 2025', 'no'),
    ('pca', 'PCA embedding', 'arXiv 2024', 'no'),
    ('scpt', 'SCPT', 'DMKD 2024', 'no'),
    ('cini', 'Cini et al.', 'NeurIPS 2023', 'yes'),
    ('eac', 'EAC', 'ICLR 2025', 'yes'),
    ('scsamg', 'SC-SAMG', 'Sensors 2026', 'yes'),
    ('nrsi', '**NRSI (ours)**', '', 'no'),
]
ABL = [  # key, identity, window training, 0-day windows, shrinkage
    ('rel', 'relative profile', 'no', 'no', 'no'),
    ('rel_win', 'relative profile', 'yes', 'no', 'no'),
    ('nrsi_noshrink', 'relative profile', 'yes', 'yes', 'no'),
    ('nrsi_no0day', 'relative profile', 'yes', 'no', 'yes'),
    ('nrsi', 'relative profile (NRSI)', 'yes', 'yes', 'yes'),
    ('nrsi_prior_known', 'NRSI, prior = average seen sensor', 'yes', 'yes', 'yes'),
    ('nrsi_nomean', 'NRSI, backbone without network mean', 'yes', 'yes', 'yes'),
    ('pca', 'PCA embedding', 'no', 'no', 'no'),
    ('pca_win', 'PCA embedding', 'yes', 'no', 'no'),
    ('pca_win_prior', 'PCA embedding', 'yes', 'yes', 'yes'),
    ('none', 'none', '–', '–', '–'),
]
PAT = re.compile(r'(PEMS\d\d)_(.+)_h(\d+)_s(\d+)_eval\.json$')


def load_backbone(bb):
    """{(dataset, method): {draw: {d: [MAE, RMSE, MAPE]}}} and the evaluation records (for the checks)."""
    vals, evs = defaultdict(dict), []
    for f in sorted(glob.glob(os.path.join(HERE, 'results', bb, '*_eval.json'))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        ds, meth, h, seed = m[1], m[2], int(m[3]), int(m[4])
        ev = json.load(open(f))
        allv, avg = ev.get('unseen_all', {}), ev.get('unseen_all_avg') or {}
        v = {d: (avg[d] if d in ('1', '3', '7') and d in avg else allv[d]) for d in D if d in allv or d in avg}
        vals[(ds, meth)].setdefault(h, []).append(v)       # several training seeds: averaged below
        evs.append((ds, h, meth, ev))
    out = {k: {h: {d: list(np.mean([x[d] for x in vs if d in x], 0)) for d in D if any(d in x for x in vs)}
               for h, vs in by.items()} for k, by in vals.items()}
    return out, evs


def checks(bb, evs):
    groups = defaultdict(list)
    for ds, h, m, ev in evs:
        groups[(ds, h)].append((m, ev))
    res, ok_all = [], True
    for (ds, h), lst in sorted(groups.items()):
        hs = {ev['split']['split_sha256'] for _, ev in lst}
        nm = {json.dumps(np.round(ev['norm']['mean'], 6).tolist()) for _, ev in lst}
        win = defaultdict(set)
        for _, ev in lst:
            for k, w in (ev.get('history_windows') or {}).items():
                win[k].add((w[0], w[1]))
        bad = {k: sorted(v) for k, v in win.items() if len(v) > 1}
        ok = len(hs) == 1 and len(nm) == 1 and not bad
        ok_all &= ok
        res.append(f"- {bb} {ds} draw {h}: {'PASS' if ok else 'FAIL'} ({len(lst)} methods, split hashes {len(hs)}, "
                   f"normalisation variants {len(nm)}, window mismatches {len(bad)})")
    return res, ok_all


def cell(by, d, i):
    x = [v[d][i] for v in by.values() if d in v]
    return (float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, len(x)) if x else None


def main_table(V, ds, i=0, rows=MAIN):
    present = [r for r in rows if (ds, r[0]) in V]
    cells = {r[0]: {d: cell(V[(ds, r[0])], d, i) for d in D} for r in present}
    best = {d: min((c[d][0] for c in cells.values() if c[d]), default=None) for d in D}
    L = ['| Method | Venue | Fits per sensor | ' + ' | '.join(DL[d] for d in D) + ' |', '|---|---|---|' + '---|' * len(D)]
    for key, label, venue, fit in present:
        cs = []
        for d in D:
            c = cells[key][d]
            if c is None:
                cs.append('–')
            else:
                s = f'{c[0]:.2f}'
                cs.append((f'**{s}**' if abs(c[0] - best[d]) < 5e-3 else s) + f' ± {c[1]:.2f}')
        L.append(f'| {label} | {venue} | {fit} | ' + ' | '.join(cs) + ' |')
    return L


def main():
    V = {bb: load_backbone(bb) for bb in ('slim', 'full')}
    L = ['# Results', '',
         'Held-out (new) sensor MAE, 12 → 12 steps. Cell: mean ± sample sd over 3 draws of held-out sensors (20 %); '
         'k-day columns are first averaged over the 7 history end days. Bold: lowest mean in the column. "–": the '
         'method has no such setting (SC-SAMG needs at least one stored day).', '']
    per_draw = []
    for bb, title in (('slim', 'SlimMAGE backbone (main)'), ('full', 'Full MAGE backbone')):
        vals, _ = V[bb]
        for i, met in enumerate(MET):
            L += [f'## {title} — {met}', '']
            for ds in DATASETS:
                if any((ds, r[0]) in vals for r in MAIN):
                    L += [f'**{ds}**', ''] + main_table(vals, ds, i) + ['']
        for (ds, m), by in sorted(vals.items()):
            for h, v in sorted(by.items()):
                for d, x in v.items():
                    per_draw.append(dict(backbone=bb, dataset=ds, method=m, hold_seed=h, days=d,
                                         MAE=x[0], RMSE=x[1], MAPE=x[2]))
    # ablation, both backbones (no network-mean ablation in full MAGE: it has no network-mean term)
    for bb, title in (('slim', 'SlimMAGE'), ('full', 'MAGE')):
        vals = V[bb][0]
        L += [f'## Ablation ({title}) — MAE at 0 and 1 stored days', '',
              '| Identity | Window training | 0-day windows | Shrinkage | ' +
              ' | '.join(f'{ds} 0 d | {ds} 1 d' for ds in DATASETS) + ' |', '|---|---|---|---|' + '---|' * (2 * len(DATASETS))]
        for key, ident, w, z, s in ABL:
            if not any((ds, key) in vals for ds in DATASETS):
                continue
            cs = []
            for ds in DATASETS:
                for d in ('0', '1'):
                    c = cell(vals.get((ds, key), {}), d, 0) if (ds, key) in vals else None
                    cs.append('–' if c is None else f'{c[0]:.2f}')
            L.append(f'| {ident} | {w} | {z} | {s} | ' + ' | '.join(cs) + ' |')
        L.append('')
    vals = V['slim'][0]
    L += ['', '## NRSI in both backbones — MAE', '', '| Dataset | Backbone | ' + ' | '.join(DL[d] for d in D) + ' |',
          '|---|---|' + '---|' * len(D)]
    for ds in DATASETS:
        for bb in ('full', 'slim'):
            by = V[bb][0].get((ds, 'nrsi'))
            if by:
                L.append(f'| {ds} | {"MAGE" if bb == "full" else "SlimMAGE"} | ' +
                         ' | '.join(f'{c[0]:.2f} ± {c[1]:.2f}' for c in (cell(by, d, 0) for d in D)) + ' |')
    # head-to-head counts (SlimMAGE): NRSI vs the best unfitted / fitted published method per setting
    L += ['', '## NRSI against the best published method per setting (SlimMAGE, MAE, mean over draws)', '',
          '| Dataset | vs best of PCA / SCPT (0 d … Full) | vs best of Cini / EAC / SC-SAMG (1 d … Full) |', '|---|---|---|']
    win_u = win_f = n_u = n_f = 0
    for ds in DATASETS:
        if (ds, 'nrsi') not in vals:
            continue
        row = []
        for group, days in ((('pca', 'scpt'), D), (('cini', 'eac', 'scsamg'), D[1:])):
            parts = []
            for d in days:
                o = cell(vals[(ds, 'nrsi')], d, 0)[0]
                b = min(((cell(vals[(ds, m)], d, 0) or (np.inf,))[0], m) for m in group if (ds, m) in vals)
                rel = 100 * (b[0] - o) / b[0]
                parts.append(f'{DL[d]}: {rel:+.1f} % vs {b[1]}')
                if group[0] == 'pca':
                    n_u += 1; win_u += o < b[0]
                else:
                    n_f += 1; win_f += o < b[0]
            row.append('; '.join(parts))
        L.append(f'| {ds} | ' + ' | '.join(row) + ' |')
    L += ['', f'Positive = NRSI has lower MAE. NRSI is lower in {win_u} of {n_u} settings against PCA / SCPT and in '
          f'{win_f} of {n_f} against the fitting methods.', '', '## Consistency checks', '']
    ok = True
    for bb in ('slim', 'full'):
        lines, o = checks(bb, V[bb][1])
        L += lines; ok &= o
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    open(os.path.join(HERE, 'results', 'tables.md'), 'w').write('\n'.join(L) + '\n')
    with open(os.path.join(HERE, 'results', 'per_draw.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['backbone', 'dataset', 'method', 'hold_seed', 'days', 'MAE', 'RMSE', 'MAPE'])
        w.writeheader(); w.writerows(per_draw)
    print(f'results/tables.md, results/per_draw.csv; consistency: {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
