"""2026-12-08 (Jiwon): one table for the full-MAGE same-backbone comparison over every dataset.

Sources (read only, nothing is retrained or rewritten):
  results/robust_mage/        PEMS04, PEMS08  (Hoang, commit d1f50b3, run_robust.py RB=mage)
  results/robust_mage_ext/    PEMS03, PEMS07, ... (run_mage_ext.py: the same run_robust.py definitions)
Cells as make_samebb_table.py (RB=mage): per draw the end-day-averaged [MAE, RMSE, MAPE] ('unseen_all_avg'), then
mean ± np.std (ddof = 0, as Hoang's table) over the draws 123 / 124 / 125. all_runs.csv also has the sample sd (ddof = 1)
per cell in summary.csv, and per run: parameters, s / epoch, total training time, test inference time, GPU and commit.
Times measured under different GPUs / concurrent jobs are not comparable; the GPU and the number of concurrent steps on
it are listed with them. Usage: python aggregate_mage_ext.py [--ext results/robust_mage_ext] [--out results/mage_all]
"""
import argparse
import csv
import json
import os

import numpy as np

R = os.path.dirname(os.path.abspath(__file__))
D = ['0', '1', '3', '7', 'full']
DRAWS = [123, 124, 125]
METHODS = [('pca', 'PCA embedding', 'arXiv 2024'), ('scpt', 'SCPT', 'DMKD 2024'), ('cini', 'Cini et al.', 'NeurIPS 2023'),
           ('eac', 'EAC', 'ICLR 2025'), ('scsamg', 'SC-SAMG', 'Sensors 2026'), ('ours', 'Ours', '')]


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext', default='results/robust_mage_ext')
    ap.add_argument('--out', default='results/mage_all')
    ap.add_argument('--datasets', default='PEMS03,PEMS04,PEMS07,PEMS08')   # air quality (KnowAir, CCAQ) not in the paper
    a = ap.parse_args()
    src = {ds: 'results/robust_mage' if ds in ('PEMS04', 'PEMS08') else a.ext for ds in a.datasets.split(',')}
    runs, cells = [], {}
    for ds, sd in src.items():
        for m, _, _ in METHODS:
            per = {}
            for h in DRAWS:
                ev = load(os.path.join(R, sd, f'{ds}_{m}_h{h}_eval.json'))
                tr = load(os.path.join(R, sd, f'{ds}_{m}_h{h}.json')) or {}
                trm = load(os.path.join(R, sd, f'{ds}_{m}_h{h}.json.meta.json')) or {}
                evm = load(os.path.join(R, sd, f'{ds}_{m}_h{h}_eval.json.meta.json')) or {}
                if ev is None:
                    continue
                avg = ev.get('unseen_all_avg', ev['unseen_all'])
                per[h] = avg
                info = dict(dataset=ds, backbone='MAGE (full)', arm=tr.get('arm'), method=m, train_seed=tr.get('seed'),
                            hold_seed=h, seq_len=tr.get('seq_len'), horizon=tr.get('horizon'), params=tr.get('params'),
                            epochs_run=tr.get('epochs_run'), max_epochs=tr.get('epochs'), best_val_mae=tr.get('best_val_mae'),
                            train_s_per_epoch=tr.get('train_s_per_epoch'), train_total_s=tr.get('train_total_s'),
                            train_wall_s=trm.get('wall_s'), test_infer_s=tr.get('test_infer_s'),
                            n_test_samples=tr.get('n_test_samples'), eval_wall_s=evm.get('wall_s'),
                            peak_mem_mb=tr.get('peak_mem_mb'), gpu=trm.get('gpu'),
                            concurrent_steps_on_gpu=trm.get('concurrent_steps_on_gpu'),
                            git_commit=(trm.get('git') or {}).get('commit') or ('d1f50b3 (Hoang)' if sd == 'results/robust_mage' else None),
                            config=json.dumps({k: tr.get(k) for k in ('lr', 'wd', 'bs', 'epochs', 'patience', 'tf32', 'holdout',
                                                                      'mask_unseen_all', 'identity', 'id_window', 'id_p0',
                                                                      'id_shrink', 'unseen_days', 'data_dir')}),
                            source=sd)
                for d in D:
                    if d in avg and avg[d] is not None:
                        runs.append(dict(info, history=d, MAE=avg[d][0], RMSE=avg[d][1], MAPE=avg[d][2]))
            for d in D:
                v = [per[h][d] for h in DRAWS if h in per and per[h].get(d) is not None]
                if v:
                    x = np.array(v, dtype=float)
                    cells[(ds, m, d)] = dict(n=len(v), mean=x.mean(0).tolist(), std0=x.std(0).tolist(),
                                             std1=(x.std(0, ddof=1).tolist() if len(v) > 1 else [None] * 3))
    out = os.path.join(R, a.out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'all_runs.json'), 'w') as f:
        json.dump(runs, f, indent=1)
    if runs:
        with open(os.path.join(out, 'all_runs.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
            w.writeheader(); w.writerows(runs)
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'method', 'history', 'n_draws', 'MAE', 'MAE_sd0', 'MAE_sd1', 'RMSE', 'RMSE_sd0', 'RMSE_sd1',
                    'MAPE', 'MAPE_sd0', 'MAPE_sd1'])
        for (ds, m, d), c in cells.items():
            w.writerow([ds, m, d, c['n']] + sum(([c['mean'][i], c['std0'][i], c['std1'][i]] for i in range(3)), []))
    L = ['# Full MAGE, same backbone, unseen sensors, 12 → 12 steps, seed 0, mean ± std over unseen-sensor draws', '',
         'Format and statistics as results/samebb/samebb_table_mage.md (std = np.std, ddof 0, over the draws; within a '
         'draw the k-day history ends 0..6 days before the end of training and the 7 results are averaged). PEMS04 / '
         'PEMS08: Hoang\'s runs (results/robust_mage, commit d1f50b3), not retrained. Other datasets: run_mage_ext.py with '
         'the same run_robust.py definitions. [n] = number of draws if fewer than 3. Bold = best mean in column.', '',
         ('Air quality (prep_air.py, same v1 rules; target PM2.5): KnowAir 3-hourly (12 -> 12 steps = 36 h -> 36 h; PM2.5 = 0 '
         'counted as a value, MAPE over non-zero targets; PCA 4 components), CCAQ hourly (12 h -> 12 h). KnowAir 1 day = 8 '
         'steps cannot hold one 12 + 12 sample: Cini / EAC fine-tuning and SC-SAMG have no 1-day result (–), and SC-SAMG '
         'trains with 3- and 7-day support tasks only. ' if {'KnowAir', 'CCAQ'} & set(src) else '')   # air note only with air data
         + 'Generated: ' + __import__('time').strftime('%Y-%m-%d %H:%M') + '.', '']
    for ds in src:
        for i, t in ((0, 'MAE'), (1, 'RMSE'), (2, 'MAPE (%)')):
            if not any((ds, m, d) in cells for m, _, _ in METHODS for d in D):
                continue
            best = {d: min([cells[(ds, m, d)]['mean'][i] for m, _, _ in METHODS if (ds, m, d) in cells] or [None])
                    if any((ds, m, d) in cells for m, _, _ in METHODS) else None for d in D}
            L += [f'### {ds} — {t}', '', '| Method | Venue | 0 d | 1 d | 3 d | 7 d | Full |', '|---|---|---|---|---|---|---|']
            for m, name, ven in METHODS:
                cs = []
                for d in D:
                    c = cells.get((ds, m, d))
                    if c is None:
                        cs.append('–'); continue
                    x, s = c['mean'][i], c['std0'][i]
                    txt = f'**{x:.2f}** ± {s:.2f}' if abs(x - best[d]) < 1e-9 else f'{x:.2f} ± {s:.2f}'
                    cs.append(txt + (f" [{c['n']}]" if c['n'] < 3 else ''))
                L.append(f"| {'**Ours**' if m == 'ours' else name} | {ven} | " + ' | '.join(cs) + ' |')
            L.append('')
    with open(os.path.join(out, 'table.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:40]))
    print(f'-> {out}/table.md, summary.csv, all_runs.csv, all_runs.json ({len(runs)} rows)')


if __name__ == '__main__':
    main()
