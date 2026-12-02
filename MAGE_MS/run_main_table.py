"""2026-12-01: main comparison table, unseen sensors, 12 -> 12 steps, seed 0, PEMS04 / PEMS08, GPUs 1 and 6.
Published forecasters (others/bench_unseen.py): STID, Graph WaveNet, AGCRN (node parameters fitted on the new sensor's
k days), road-graph Graph WaveNet and IGNNK-style training (no node parameters).
Slim MAGE at 12 steps (train.py): no identity, learned embedding (+ fitted on k days), PCA embedding, SCPT (k days),
ours (relative profile + window training) and ours + network-mean prior (0-day windows + shrinkage).
STAEformer / U-Trans-style rows come from the existing 12-step runs (others/results/newsensor/).
Results -> others/results/bench/, results/main12/."""
import json
import os
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PY = os.path.abspath('.venv/bin/python')
B = ['--seq_len', '12', '--arm', 'lite', '--seed', '0', '--tf32', '1', '--data_dir', 'data_w288', '--holdout', '0.2']
V = {'noid': ['--identity', 'none'], 'learned': ['--identity', 'learned'], 'pca': ['--identity', 'wpca'],
     'ours': ['--identity', 'hrel', '--id_window', '1'],
     'ours_prior': ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1']}
for k in (1, 3, 7):
    V[f'scpt_k{k}'] = ['--identity', 'scpt', '--unseen_days', str(k)]
for d in ('logs/main12', 'results/main12', 'others/results/bench'):
    os.makedirs(d, exist_ok=True)
env = lambda g: dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g))

# 1) slim MAGE jobs: one batch process per GPU (threads)
jobs = [(f'{ds}_{v}', ['--dataset', ds] + B + a + ['--out', f'results/main12/{ds}_{v}.json']) for v, a in V.items() for ds in ('PEMS04', 'PEMS08')]
jobs = [j for j in jobs if not os.path.exists(f'results/main12/{j[0]}.json')]
procs = []
for i, g in enumerate((1, 6)):
    mine = [(f'logs/main12/{n}.log', argv) for n, argv in jobs[i::2]]
    if mine:
        jf = f'logs/main12/batch_gpu{g}.json'; json.dump(mine, open(jf, 'w'))
        procs.append(subprocess.Popen([PY, 'batch_run.py', jf], env=env(g), stdout=open(f'logs/main12/batch_gpu{g}.out', 'w'), stderr=subprocess.STDOUT))
print(time.strftime('%m-%d %H:%M'), len(jobs), 'slim MAGE jobs', flush=True)

# 2) published models: two sequential queues per GPU
Q = {(1, 0): [('agcrn', 'PEMS04'), ('ignnk', 'PEMS08')], (1, 1): [('gwnet', 'PEMS08'), ('stid', 'PEMS04'), ('gwnet_road', 'PEMS04')],
     (6, 0): [('gwnet', 'PEMS04'), ('stid', 'PEMS08')], (6, 1): [('agcrn', 'PEMS08'), ('gwnet_road', 'PEMS08'), ('ignnk', 'PEMS04')]}


def queue(g, items):
    for m, ds in items:
        if os.path.exists(f'others/results/bench/{m}_{ds}.json'):
            continue
        subprocess.run([PY, 'bench_unseen.py', '--model', m, '--dataset', ds], cwd='others', env=env(g),
                       stdout=open(f'logs/main12/bench_{m}_{ds}.log', 'w'), stderr=subprocess.STDOUT)
        print(time.strftime('%m-%d %H:%M'), 'bench', m, ds, 'done', flush=True)


th = [threading.Thread(target=queue, args=(g, it)) for (g, _), it in Q.items()]
for t in th:
    t.start()
for p in procs:
    p.wait()
print(time.strftime('%m-%d %H:%M'), 'slim MAGE training done', flush=True)

# 3) slim MAGE evaluation at 0 / 1 / 3 / 7 / full (GPU 1)
for ds in ('PEMS04', 'PEMS08'):
    for v, extra in (('learned', ['--eval_finetune', '300']), ('pca', []), ('ours', []), ('ours_prior', []), ('noid', [])):
        out = f'results/main12/{ds}_{v}_eval.json'
        if not os.path.exists(out):
            subprocess.run([PY, 'train.py', '--dataset', ds] + B + V[v] + ['--eval_ckpt', f'results/main12/ckpt/{ds}_{v}.pt', '--out', out] + extra,
                           env=env(1), stdout=open(f'logs/main12/eval_{ds}_{v}.log', 'w'), stderr=subprocess.STDOUT)
print(time.strftime('%m-%d %H:%M'), 'slim MAGE eval done', flush=True)
for t in th:
    t.join()
print('ALL DONE', flush=True)
