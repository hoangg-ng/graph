"""Experiment runner: every (backbone, dataset, held-out draw, method) chain = one training run + one evaluation run,
each its own `python train.py` process. Results: results/<backbone>/<DATASET>_<method>_h<draw>_s<seed>{,_eval}.json.

  python run.py make --backbone slim --groups main,ablation          # write results/slim/jobs.json
  python run.py run  --backbone slim --gpus 0,1 --per_gpu 2          # run the missing chains (resumable)
  python run.py list --backbone slim

A result JSON exists only when its run finished (written atomically, last). A claim file records host + pid; a stale
claim (process gone) is taken over, failures are logged in logs/<backbone>/failed.txt.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

BASE = ['--seq_len', '12', '--tf32', '1', '--data_dir', 'data', '--holdout', '0.2']
ENDS = ['--hist_ends', '0,1,2,3,4,5,6']
FT = ['--eval_finetune', '1000', '--ft_lrs', '0.003,0.01,0.03']
NRSI = ['--identity', 'nrsi', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1']

# name: (group, training args, extra evaluation args)
METHODS = {
    # same-backbone comparison
    'none': ('main', ['--identity', 'none'], []),                       # reference: no sensor identity
    'pca': ('main', ['--identity', 'pca'], []),
    'scpt': ('main', ['--identity', 'scpt'], []),
    'cini': ('main', ['--identity', 'cini'], FT),
    'eac': ('main', ['--identity', 'eac'], FT),
    'scsamg': ('main', ['--identity', 'scsamg'], ['--eval_days', '1,3,7,full']),
    'nrsi': ('main', NRSI, []),
    'learned': ('main', ['--identity', 'learned'], []),                 # MAGE's learned embedding (the problem)
    # ablation: identity x window training x 0-day windows + shrinkage
    'pca_win': ('ablation', ['--identity', 'pca', '--id_window', '1'], []),
    'pca_win_prior': ('ablation', ['--identity', 'pca', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'], []),
    'rel': ('ablation', ['--identity', 'nrsi'], []),                    # relative profile, full-history training
    'rel_win': ('ablation', ['--identity', 'nrsi', '--id_window', '1'], []),
    'nrsi_noshrink': ('ablation', ['--identity', 'nrsi', '--id_window', '1', '--id_p0', '0.1'], []),
    'nrsi_no0day': ('ablation', ['--identity', 'nrsi', '--id_window', '1', '--id_shrink', '1'], []),
    'nrsi_nomean': ('ablation', NRSI + ['--no_mean', '1'], []),
    'nrsi_prior_known': ('ablation', NRSI + ['--id_prior', 'known'], []),
}


def paths(backbone):
    return dict(jobs=f'results/{backbone}/jobs.json', claim=f'logs/{backbone}/claim', logs=f'logs/{backbone}',
                res=f'results/{backbone}')


def make_chains(a):
    out = []
    smoke_tr = ['--epochs', '1', '--max_batches', '3', '--scpt_steps', '20'] if a.smoke else []
    smoke_ev = ['--hist_ends', '0,1'] if a.smoke else ENDS
    for seed in [int(s) for s in a.seeds.split(',')]:
        for h in [int(x) for x in a.draws.split(',')]:
            for ds in a.datasets.split(','):
                for m, (g, idarg, evarg) in METHODS.items():
                    if g not in a.groups.split(','):
                        continue
                    if m == 'nrsi_nomean' and a.backbone == 'full':   # full MAGE has no network-mean term
                        continue
                    base = ['--dataset', ds, '--backbone', a.backbone] + BASE + ['--seed', str(seed), '--hold_seed', str(h)] + idarg
                    name = f'{ds}_{m}_h{h}_s{seed}'
                    R = paths(a.backbone)['res']
                    tr, ck, ev = f'{R}/{name}.json', f'{R}/ckpt/{name}.pt', f'{R}/{name}_eval.json'
                    evx = list(evarg)
                    if a.smoke and '--eval_finetune' in evx:
                        evx[evx.index('--eval_finetune') + 1] = '20'
                    out.append(dict(name=name, method=m, dataset=ds, hold_seed=h, seed=seed, steps=[
                        dict(kind='train', out=tr, argv=base + smoke_tr + ['--out', tr]),
                        dict(kind='eval', out=ev, argv=base + smoke_tr + ['--eval_ckpt', ck, '--out', ev] + smoke_ev + evx)]))
    return out


def cmd_make(a):
    P = paths(a.backbone)
    os.makedirs(P['res'], exist_ok=True)
    old = json.load(open(P['jobs'])) if os.path.exists(P['jobs']) else dict(chains=[])
    names = {c['name'] for c in old['chains']}
    new = [c for c in make_chains(a) if c['name'] not in names]
    new.sort(key=lambda c: c['method'] != 'scsamg')      # longest chains (SC-SAMG) are claimed first
    J = dict(backbone=a.backbone, chains=old['chains'] + new)
    tmp = P['jobs'] + '.tmp'
    json.dump(J, open(tmp, 'w'), indent=1); os.replace(tmp, P['jobs'])
    print(f"{len(J['chains'])} chains ({len(new)} new) -> {P['jobs']}")


def _alive(info):
    if info.get('host') != socket.gethostname():
        return True                                   # cannot check another host: treat as alive
    try:
        os.kill(int(info['pid']), 0)
        return True
    except (OSError, ValueError, KeyError):
        return False


def claim(P, lock, only=None):
    with lock:
        J = json.load(open(P['jobs']))
        for c in J['chains']:
            if all(os.path.exists(s['out']) for s in c['steps']) or (only and c['name'] not in only):
                continue
            f = f"{P['claim']}/{c['name']}"
            if os.path.exists(f):
                try:
                    info = json.load(open(f))
                except Exception:
                    info = {}
                if _alive(info) or info.get('failed'):
                    continue
                os.remove(f)                          # stale claim (runner died): take it over
            try:
                fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            with os.fdopen(fd, 'w') as fh:
                json.dump(dict(host=socket.gethostname(), pid=os.getpid(), time=time.time()), fh)
            return c
    return None


def say(gpu, *x):
    print(time.strftime('%m-%d %H:%M:%S ') + f'GPU {gpu} ' + ' '.join(map(str, x)), flush=True)


def worker(P, gpu, i, lock, only=None):
    time.sleep(5 * i)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0')
    while True:
        c = claim(P, lock, only)
        if c is None:
            return
        for s in c['steps']:
            if os.path.exists(s['out']):
                continue
            log = f"{P['logs']}/{c['name']}_{s['kind']}.log"
            say(gpu, 'start', c['name'], s['kind'])
            t0 = time.time()
            with open(log, 'w') as f:
                f.write('$ ' + ' '.join([PY, 'train.py'] + s['argv']) + '\n'); f.flush()
                rc = subprocess.run([PY, 'train.py'] + s['argv'], cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            ok = rc == 0 and os.path.exists(s['out'])
            say(gpu, 'done' if ok else f'FAILED rc={rc}', c['name'], s['kind'], f'{(time.time() - t0) / 60:.1f} min')
            if not ok:
                with lock, open(f"{P['logs']}/failed.txt", 'a') as fh:
                    fh.write(f"{time.strftime('%F %T')} {c['name']} {s['kind']} rc={rc} log={log}\n")
                with open(f"{P['claim']}/{c['name']}", 'w') as fh:   # keep the claim, marked failed (no retry loop)
                    json.dump(dict(host=socket.gethostname(), pid=os.getpid(), failed=True, step=s['kind']), fh)
                break


def cmd_run(a):
    P = paths(a.backbone)
    os.makedirs(P['claim'], exist_ok=True)
    lock = threading.Lock()
    only = set(a.only.split(',')) if a.only else None
    T = [threading.Thread(target=worker, args=(P, g, i, lock, only)) for g in a.gpus.split(',') for i in range(a.per_gpu)]
    for t in T:
        t.start()
    for t in T:
        t.join()
    print('ALL DONE', flush=True)


def cmd_list(a):
    P = paths(a.backbone)
    for c in json.load(open(P['jobs']))['chains']:
        st = ['done' if os.path.exists(s['out']) else 'todo' for s in c['steps']]
        flag = ' (claimed)' if os.path.exists(f"{P['claim']}/{c['name']}") else ''
        print(c['name'], ' '.join(f"{s['kind']}:{x}" for s, x in zip(c['steps'], st)) + flag)


if __name__ == '__main__':
    os.chdir(HERE)
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['make', 'run', 'list'])
    p.add_argument('--backbone', default='slim', choices=['slim', 'full'])
    p.add_argument('--groups', default='main,ablation')
    p.add_argument('--datasets', default='PEMS03,PEMS04,PEMS07,PEMS08')
    p.add_argument('--draws', default='123,124,125')
    p.add_argument('--seeds', default='0')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--gpus', default='0')
    p.add_argument('--per_gpu', type=int, default=1)
    p.add_argument('--only', default='', help='run: comma list of chain names (default: every chain)')
    a = p.parse_args()
    {'make': cmd_make, 'run': cmd_run, 'list': cmd_list}[a.cmd](a)
