"""2026-12-01: comparison baselines and the network-mean prior for unseen sensors (slim MAGE, seed 0, 20 % unseen, rng 123).
Not duplicated: window training and relative-vs-PCA (done elsewhere). Training jobs (GPUs 1 and 6, 2 batch processes each):
  learned        : learned embedding with holdout (checkpoint for the fine-tune baseline)
  scpt_k{1,3,7}  : SCPT-style encoder, unseen sensors embedded from their last k days
  win_p0         : relative + window training + 10 % 0-day windows (identity = network-mean prior)
  win_shrink     : as win_p0, and every k-day identity shrunk toward the prior, w = k / (k + tau)
  pca_win_shrink : PCA + window training + 0-day windows + shrinkage toward the known mean (control)
Then, on GPU 1: fine-tune the learned embedding of the new sensors on their k days (300 steps); nearest-known-sensor
identity on the existing window checkpoints; eval at 0/1/3/7/full of the new checkpoints. -> results/baselines/."""
import glob
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PY = os.path.abspath('.venv/bin/python')
GPUS, PROCS = (1, 6), 2
BASE = ['--seq_len', '96', '--arm', 'lite', '--seed', '0', '--tf32', '1', '--data_dir', 'data_w288', '--holdout', '0.2']
V = {'learned': ['--identity', 'learned'],
     'win_p0': ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1'],
     'win_shrink': ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'],
     'pca_win_shrink': ['--identity', 'wpca', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1']}
for k in (1, 3, 7):
    V[f'scpt_k{k}'] = ['--identity', 'scpt', '--unseen_days', str(k)]
for d in ('logs/baselines', 'results/baselines'):
    os.makedirs(d, exist_ok=True)
jobs = [(f'{ds}_{v}', ['--dataset', ds] + BASE + a + ['--out', f'results/baselines/{ds}_{v}.json'])
        for v, a in V.items() for ds in ('PEMS04', 'PEMS08')]
jobs = [j for j in jobs if not os.path.exists(f'results/baselines/{j[0]}.json')]
print(len(jobs), 'training jobs', flush=True)
procs, workers = [], [(g, w) for w in range(PROCS) for g in GPUS]
for i, (g, w) in enumerate(workers):
    mine = [(f'logs/baselines/{n}.log', argv) for n, argv in jobs[i::len(workers)]]
    if not mine:
        continue
    jf = f'logs/baselines/batch_gpu{g}_{w}.json'; json.dump(mine, open(jf, 'w'))
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([PY, 'batch_run.py', jf], env=env, stdout=open(f'logs/baselines/batch_gpu{g}_{w}.out', 'w'),
                                  stderr=subprocess.STDOUT))
    print(time.strftime('%m-%d %H:%M'), 'gpu', g, 'process', w, ':', len(mine), 'jobs', flush=True)
for p in procs:
    p.wait()
print(time.strftime('%m-%d %H:%M'), 'training done', flush=True)

# evaluation (sequential, GPU 1)
env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(GPUS[0]))
ev = []
for ds in ('PEMS04', 'PEMS08'):
    ev.append([f'results/baselines/{ds}_learned_ft.json', ['--dataset', ds] + BASE + V['learned'] +
               ['--eval_ckpt', f'results/baselines/ckpt/{ds}_learned.pt', '--eval_finetune', '300']])
    for v in ('win_p0', 'win_shrink', 'pca_win_shrink'):
        ev.append([f'results/baselines/{ds}_{v}_eval.json', ['--dataset', ds] + BASE + V[v] +
                   ['--eval_ckpt', f'results/baselines/ckpt/{ds}_{v}.pt', '--eval_days', '0,1,3,7,full,nn1,nn3,nn7']])
    for ck in sorted(glob.glob(f'results/coldstart/ckpt/{ds}_win_k*.pt') + glob.glob(f'results/coldstart/ckpt/{ds}_pca_win_k*.pt')):
        name = os.path.basename(ck)[:-3]
        a = ['--identity', 'wpca'] if 'pca' in name else ['--identity', 'hrel']
        ev.append([f'results/baselines/{name}_nn.json', ['--dataset', ds] + BASE + a + ['--id_window', '1', '--eval_ckpt', ck,
                                                                                     '--eval_days', 'nn1,nn3,nn7']])
ev = [e for e in ev if not os.path.exists(e[0])]
for out, argv in ev:
    log = out.replace('results/baselines/', 'logs/baselines/eval_').replace('.json', '.log')
    subprocess.run([PY, 'train.py'] + argv + ['--out', out], env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)
    print(time.strftime('%m-%d %H:%M'), 'eval', os.path.basename(out), 'ok' if os.path.exists(out) else 'FAILED', flush=True)
print('ALL DONE', flush=True)
