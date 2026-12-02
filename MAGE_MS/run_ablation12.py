"""2026-12-01: ablations of our additions, 12 -> 12, seed 0, PEMS04 / PEMS08, 20 % unseen sensors, GPUs 1 and 6.
Starts after run_main_table.py finishes. Reference rows from results/main12: ours (relative + window training) and
ours_prior (+ 10 % 0-day windows + shrinkage toward the network mean, tau estimated). Each variant changes one thing:
  A prior parts      p0only (0-day windows, no shrinkage), shrinkonly (shrinkage, no 0-day windows)
  B shrink target    prior_known (average known sensor instead of "behaves like the network mean")
  C tau              tau0.5, tau2 (fixed, in days) instead of estimated from the known sensors
  D 0-day share      p0_0.05, p0_0.2 (instead of 0.1)
  E network mean     prior_nomean (ours_prior without the network-mean term), noid_nomean (no identity, no mean)
Not repeated (done elsewhere): window vs no window training, relative profile vs PCA.
Each checkpoint is evaluated at 0 / 1 / 3 / 7 days / full. Results -> results/ablation12/."""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PY = os.path.abspath('.venv/bin/python')
MAIN_OUT = '/tmp/claude-1905239533/-research-cbim-vast-hn315-graph/9a56283d-e28d-4979-b3e3-50ccf97f0662/tasks/b076utr14.output'
while not (os.path.exists(MAIN_OUT) and 'ALL DONE' in open(MAIN_OUT).read()):
    time.sleep(60)
B = ['--seq_len', '12', '--arm', 'lite', '--seed', '0', '--tf32', '1', '--data_dir', 'data_w288', '--holdout', '0.2']
W = ['--identity', 'hrel', '--id_window', '1']
P = W + ['--id_p0', '0.1', '--id_shrink', '1']
V = {'p0only': W + ['--id_p0', '0.1'], 'shrinkonly': W + ['--id_shrink', '1'],
     'prior_known': P + ['--id_prior', 'known'], 'tau0.5': P + ['--id_tau', '0.5'], 'tau2': P + ['--id_tau', '2'],
     'p0_0.05': W + ['--id_p0', '0.05', '--id_shrink', '1'], 'p0_0.2': W + ['--id_p0', '0.2', '--id_shrink', '1'],
     'prior_nomean': P + ['--no_mean', '1'], 'noid_nomean': ['--identity', 'none', '--no_mean', '1']}
for d in ('logs/ablation12', 'results/ablation12'):
    os.makedirs(d, exist_ok=True)
env = lambda g: dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g))
jobs = [(f'{ds}_{v}', ['--dataset', ds] + B + a + ['--out', f'results/ablation12/{ds}_{v}.json']) for v, a in V.items() for ds in ('PEMS04', 'PEMS08')]
jobs = [j for j in jobs if not os.path.exists(f'results/ablation12/{j[0]}.json')]
print(time.strftime('%m-%d %H:%M'), len(jobs), 'jobs', flush=True)
procs, workers = [], [(g, w) for w in range(2) for g in (1, 6)]
for i, (g, w) in enumerate(workers):
    mine = [(f'logs/ablation12/{n}.log', argv) for n, argv in jobs[i::len(workers)]]
    if mine:
        jf = f'logs/ablation12/batch_gpu{g}_{w}.json'; json.dump(mine, open(jf, 'w'))
        procs.append(subprocess.Popen([PY, 'batch_run.py', jf], env=env(g), stdout=open(f'logs/ablation12/batch_gpu{g}_{w}.out', 'w'), stderr=subprocess.STDOUT))
for p in procs:
    p.wait()
print(time.strftime('%m-%d %H:%M'), 'training done', flush=True)
for ds in ('PEMS04', 'PEMS08'):
    for v, a in V.items():
        out = f'results/ablation12/{ds}_{v}_eval.json'
        if not os.path.exists(out):
            subprocess.run([PY, 'train.py', '--dataset', ds] + B + a + ['--eval_ckpt', f'results/ablation12/ckpt/{ds}_{v}.pt', '--out', out],
                           env=env(1), stdout=open(f'logs/ablation12/eval_{ds}_{v}.log', 'w'), stderr=subprocess.STDOUT)
print('ALL DONE', flush=True)
