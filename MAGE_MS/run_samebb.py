"""2026-12-02: same-backbone comparison. Every new-sensor mechanism inside slim MAGE (12 -> 12, seed 0, 20 % unseen):
  learned + fine-tune  (Cini et al. NeurIPS 2023 mechanism): existing checkpoint results/main12/ckpt/<ds>_learned.pt,
                       re-evaluated with fair fitting (lr from 3e-3 / 1e-2 / 3e-2 by held-out MAE, early stopping)
  eac + fine-tune      (EAC, ICLR 2025 mechanism): low-rank input prompt U V, train here, then fit U rows the same way
Other rows (no identity, PCA, SCPT, ours) come from results/main12/. Results -> results/samebb/.
Usage: python run_samebb.py [gpu_a gpu_b]   (default 2 3)"""
import os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PY = os.path.abspath('.venv/bin/python')
GPUS = [int(g) for g in sys.argv[1:3]] or [2, 3]
B = ['--seq_len', '12', '--arm', 'lite', '--seed', '0', '--tf32', '1', '--data_dir', 'data_w288', '--holdout', '0.2']
FT = ['--eval_finetune', '1000', '--ft_lrs', '0.003,0.01,0.03']
os.makedirs('results/samebb', exist_ok=True); os.makedirs('logs/samebb', exist_ok=True)


def run(g, name, argv):
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g))
    r = subprocess.run([PY, 'train.py'] + argv, env=env, stdout=open(f'logs/samebb/{name}.log', 'w'), stderr=subprocess.STDOUT)
    print(time.strftime('%m-%d %H:%M'), 'GPU', g, name, 'exit', r.returncode, flush=True)


def stream(g, ds):
    out = f'results/samebb/{ds}_learned_ft_eval.json'
    if not os.path.exists(out):
        run(g, f'{ds}_learned_ft_eval', ['--dataset', ds] + B + ['--identity', 'learned', '--eval_ckpt',
                                                                f'results/main12/ckpt/{ds}_learned.pt', '--out', out] + FT)
    if not os.path.exists(f'results/samebb/{ds}_eac.json'):
        run(g, f'{ds}_eac', ['--dataset', ds] + B + ['--identity', 'eac', '--out', f'results/samebb/{ds}_eac.json'])
    out = f'results/samebb/{ds}_eac_eval.json'
    if not os.path.exists(out):
        run(g, f'{ds}_eac_eval', ['--dataset', ds] + B + ['--identity', 'eac', '--eval_ckpt',
                                                          f'results/samebb/ckpt/{ds}_eac.pt', '--out', out] + FT)


T = [threading.Thread(target=stream, args=(g, ds)) for g, ds in zip(GPUS, ('PEMS04', 'PEMS08'))]
for t in T:
    t.start()
for t in T:
    t.join()
print(time.strftime('%m-%d %H:%M'), 'ALL DONE', flush=True)
