"""Protocol v2 result tables (2026-12-03, PROTOCOL_V2.md 11.5-11.6). Usage: python aggregate_v2.py [--tag v2]

Aggregation
  * within a held-out draw (and training seed) the k-day results (k = 1, 3, 7) are averaged over the 7 history end
    offsets e = 0..6 FIRST (they share days, the trained model and the test period: not independent observations);
    0 days and full history do not depend on e and are taken once;
  * with several training seeds, a draw's value is the mean over its seeds (seed-level numbers are in per_draw.csv);
  * table cell = mean +- SAMPLE standard deviation (ddof = 1) over the held-out draws, n = number of draws;
  * paired comparisons: difference = MAE(first) - MAE(second) per draw, its mean, sd, and the 95 % Student t
    interval over draws (n = 3: 2 degrees of freedom; draws share nodes and the dataset, so the interval is
    indicative only; an interval containing 0 is NOT evidence of equivalence).
Consistency checks (written to checks.json; the script exits with status 1 if one fails)
  * every method of a (dataset, draw) has the same split hash and normalisation statistics;
  * every method that reads a stored history used the same [start, end) for each (k, e).
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = ['0', '1', '3', '7', 'full']
MET = ['MAE', 'RMSE', 'MAPE']
MAIN = ['none', 'pca', 'scpt', 'cini', 'eac', 'scsamg', 'ours']
ABL = ['none', 'pca', 'pca_win', 'pca_win_prior', 'hrel', 'hrel_win', 'ours', 'ours_noshrink', 'ours_no0day',
       'ours_nomean', 'ours_prior_known', 'scsamg_e20', 'scsamg_disjoint']
LABEL = {'none': 'No identity', 'pca': 'PCA', 'scpt': 'SCPT', 'cini': 'Cini et al.', 'eac': 'EAC',
         'scsamg': 'SC-SAMG (backbone port)', 'ours': 'Ours', 'pca_win': 'PCA + Window',
         'pca_win_prior': 'PCA + Window + 0-day + Shrink', 'hrel': 'Hrel', 'hrel_win': 'Hrel + Window',
         'ours_noshrink': 'Ours w/o Shrinkage', 'ours_no0day': 'Ours w/o 0-day training',
         'ours_nomean': 'Ours w/o network mean', 'ours_prior_known': 'Ours, seen-mean prior',
         'scsamg_e20': 'SC-SAMG, 20-epoch budget', 'scsamg_disjoint': 'SC-SAMG, disjoint support/query'}
PAIRS = [  # (first, second, question)
    ('ours', 'none', 'A. does a node identity help?'),
    ('pca_win', 'pca', 'B. window training, PCA features'),
    ('hrel_win', 'hrel', 'C. window training, Hrel features'),
    ('hrel_win', 'pca_win', 'D. Hrel vs PCA, both with window training'),
    ('ours', 'pca_win_prior', 'E. Hrel vs PCA, window + 0-day + shrinkage'),
    ('ours', 'ours_noshrink', 'F. shrinkage'),
    ('ours', 'ours_no0day', 'G. 0-day training'),
    ('ours', 'ours_prior_known', 'prior: network mean vs seen-node mean'),
    ('ours', 'pca', 'Ours vs PCA'), ('ours', 'scpt', 'Ours vs SCPT'), ('ours', 'cini', 'Ours vs Cini et al.'),
    ('ours', 'eac', 'Ours vs EAC'), ('ours', 'scsamg', 'Ours vs SC-SAMG'),
]


def tcrit(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:
        return {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}.get(df, 1.96)


def load(p):
    with open(p) as f:
        return json.load(f)


def cell_values(ev):
    """{d: [MAE, RMSE, MAPE]} of one evaluation file, k-day values averaged over the history end offsets."""
    out, n_ends = {}, 1
    allv, avg = ev.get('unseen_all', {}), ev.get('unseen_all_avg')
    if ev.get('unseen_all_ends'):
        n_ends = len(ev['unseen_all_ends'])
    for d in D:
        if d in ('1', '3', '7') and avg and d in avg:
            out[d] = avg[d]
        elif d in allv:
            out[d] = allv[d]
    return out, n_ends


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='v2')
    a = p.parse_args()
    R = os.path.join(HERE, 'results', a.tag)
    jobs = {c['name']: c for c in load(os.path.join(R, 'jobs.json'))['chains']}
    vals = defaultdict(dict)          # (ds, m) -> {(h, seed): {d: [3]}}
    evs, trains = {}, {}
    rows = []
    for name, c in jobs.items():
        ep, tp = os.path.join(HERE, c['steps'][1]['out']), os.path.join(HERE, c['steps'][0]['out'])
        if os.path.exists(tp):
            trains[name] = load(tp)
        if not os.path.exists(ep):
            continue
        ev = load(ep); evs[name] = ev
        v, n_ends = cell_values(ev)
        vals[(c['dataset'], c['method'])][(c['hold_seed'], c['seed'])] = v
        for d, x in v.items():
            rows.append(dict(dataset=c['dataset'], method=c['method'], hold_seed=c['hold_seed'], seed=c['seed'], days=d,
                             n_ends=n_ends if d in ('1', '3', '7') else 1, MAE=x[0], RMSE=x[1], MAPE=x[2]))
    datasets = sorted({c['dataset'] for c in jobs.values()})

    def per_draw(ds, m, d, i):
        """{draw: value averaged over training seeds}"""
        by = defaultdict(list)
        for (h, s), v in vals.get((ds, m), {}).items():
            if d in v and v[d][i] is not None:
                by[h].append(v[d][i])
        return {h: float(np.mean(x)) for h, x in by.items()}

    # ---------------------------------------------------------------- consistency checks
    checks, fail = [], False
    groups = defaultdict(list)
    for name, ev in evs.items():
        c = jobs[name]
        groups[(c['dataset'], c['hold_seed'])].append((c['method'], ev))
    for (ds, h), lst in sorted(groups.items()):
        hs = {ev['split']['split_sha256'] for _, ev in lst if ev.get('split')}
        nm = {json.dumps(np.round(ev['norm']['mean'], 6).tolist()) for _, ev in lst if ev.get('norm')}
        win = defaultdict(set)
        for m, ev in lst:
            for k, w in (ev.get('history_windows') or {}).items():
                win[k].add((w[0], w[1]))
        bad_w = {k: sorted(v) for k, v in win.items() if len(v) > 1}
        ok = len(hs) == 1 and len(nm) == 1 and not bad_w
        fail |= not ok
        checks.append(dict(dataset=ds, hold_seed=h, methods=sorted(m for m, _ in lst), split_hashes=sorted(hs),
                           n_norm_variants=len(nm), window_mismatch=bad_w, windows={k: sorted(v)[0] for k, v in win.items()},
                           ok=ok))

    # ---------------------------------------------------------------- tables
    L = [f'# Protocol v2 results ({a.tag})', '',
         'Unseen nodes, 12 -> 12 steps. Cell: mean ± sample sd (ddof = 1) over held-out draws [n]; k-day columns are '
         'first averaged over the 7 history end offsets within each draw. "–" = missing. Not comparable with v1 '
         'numbers (different normalisation, split, validation and history windows).', '']
    for title, ms in (('Main (same backbone)', MAIN), ('Ablation / controls', ABL)):
        for ds in datasets:
            for i, met in enumerate(MET):
                L += [f'## {title} — {ds} — {met}', '', '| Method | ' + ' | '.join(D) + ' |', '|---|' + '---|' * len(D)]
                for m in ms:
                    if (ds, m) not in vals:
                        continue
                    cells = []
                    for d in D:
                        x = list(per_draw(ds, m, d, i).values())
                        if not x:
                            cells.append('–')
                        elif len(x) == 1:
                            cells.append(f'{x[0]:.3f} [1]')
                        else:
                            cells.append(f'{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f} [{len(x)}]')
                    L.append(f'| {LABEL.get(m, m)} | ' + ' | '.join(cells) + ' |')
                L.append('')
    L += ['## Paired differences (MAE, first − second; negative = first better)', '',
          '| Dataset | Comparison | Days | per-draw differences | mean | sd | 95 % t CI |', '|---|---|---|---|---|---|---|']
    for ds in datasets:
        for m1, m2, q in PAIRS:
            if (ds, m1) not in vals or (ds, m2) not in vals:
                continue
            for d in D:
                a1, a2 = per_draw(ds, m1, d, 0), per_draw(ds, m2, d, 0)
                hs = sorted(set(a1) & set(a2))
                if not hs:
                    continue
                diff = np.array([a1[h] - a2[h] for h in hs])
                if len(diff) > 1:
                    sd = diff.std(ddof=1); hw = tcrit(len(diff) - 1) * sd / np.sqrt(len(diff))
                    ci = f'[{diff.mean() - hw:+.3f}, {diff.mean() + hw:+.3f}]'; sds = f'{sd:.3f}'
                else:
                    ci, sds = '–', '–'
                L.append(f'| {ds} | {q} ({m1} − {m2}) | {d} | ' + ', '.join(f'h{h}: {x:+.3f}' for h, x in zip(hs, diff))
                         + f' | {diff.mean():+.3f} | {sds} | {ci} |')
    L += ['', '## Training runs', '', '| Run | epochs run | best epoch | stopped by | s / epoch | best val MAE | '
          'legacy-val best epoch | SC-SAMG support/query overlap |', '|---|---|---|---|---|---|---|---|']
    for name in sorted(trains):
        t = trains[name]
        ov = t.get('sc_tasks', {}).get('overlap_rate')
        L.append(f"| {name} | {t.get('epochs_run')} | {t.get('best_epoch')} | {t.get('stopped_by')} | "
                 f"{t.get('train_s_per_epoch', 0):.1f} | {t.get('best_val_mae', float('nan')):.3f} | "
                 f"{t.get('best_epoch_val_legacy', '–')} | {'–' if ov is None else f'{ov:.2f}'} |")
    L += ['', '## Consistency checks', '']
    for c in checks:
        L.append(f"- {c['dataset']} h{c['hold_seed']}: {'PASS' if c['ok'] else 'FAIL'} — {len(c['methods'])} methods, "
                 f"split hashes {len(c['split_hashes'])}, normalisation variants {c['n_norm_variants']}, "
                 f"window mismatches {len(c['window_mismatch'])}")
    open(os.path.join(R, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(checks, open(os.path.join(R, 'checks.json'), 'w'), indent=1)
    with open(os.path.join(R, 'per_draw.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'method', 'hold_seed', 'seed', 'days', 'n_ends', 'MAE', 'RMSE', 'MAPE'])
        w.writeheader(); w.writerows(rows)
    print('\n'.join(L[:60]))
    print(f'... -> {R}/summary.md, per_draw.csv, checks.json; consistency: {"FAIL" if fail else "PASS"}')
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
