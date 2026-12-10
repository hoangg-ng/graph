"""Protocol v2 experiment runner (2026-12-03, PROTOCOL_V2.md). Replaces run_robust.py for the corrected experiments.

Differences from run_robust.py
  * every train / eval step is its own `python train.py ...` PROCESS (run_robust.py ran them as threads of one
    process, which share the torch / numpy / python RNG state and the cuDNN flags);
  * results, checkpoints, logs and claims live under a versioned tag (results/<tag>/, logs/<tag>/), so v1 results are
    never picked up or overwritten;
  * an output JSON exists only when its run finished (train.py writes it atomically, last); a claim records host + pid
    and is taken over when that process is gone (stale claim after a crash), failures are logged in
    logs/<tag>/failed.txt and the chain stops at the failed step.

Usage
  python run_v2.py make  [--tag v2] [--groups main,ablation] [--datasets PEMS04,PEMS08] [--draws 123,124,125]
                         [--seeds 0] [--scsamg_epochs 300] [--smoke]
  python run_v2.py list  [--tag v2]                       (jobs and their state)
  python run_v2.py run   [--tag v2] --gpus 0,1,2,3 --per_gpu 2 [--only NAME,NAME]
`make` appends missing chains to results/<tag>/jobs.json (existing chains are kept, as in run_robust.py).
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

BASE = ['--seq_len', '12', '--arm', 'lite', '--tf32', '1', '--data_dir', 'data_v2', '--holdout', '0.2']
ENDS = ['--hist_ends', '0,1,2,3,4,5,6']
FT = ['--eval_finetune', '1000', '--ft_lrs', '0.003,0.01,0.03']
OURS = ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1']

# name: (group, identity / training args, extra evaluation args)
METHODS = {
    # main table (same backbone)
    'none': ('main', ['--identity', 'none'], []),
    'pca': ('main', ['--identity', 'wpca'], []),
    'scpt': ('main', ['--identity', 'scpt'], []),
    'cini': ('main', ['--identity', 'cini'], FT),
    'eac': ('main', ['--identity', 'eac'], FT),
    'scsamg': ('main', ['--identity', 'scsamg'], ['--eval_days', '1,3,7,full']),   # epochs: --scsamg_epochs (300)
    'ours': ('main', OURS, []),
    # controlled ablation (8.2): identity x window training x 0-day training + shrinkage
    'pca_win': ('ablation', ['--identity', 'wpca', '--id_window', '1'], []),
    'pca_win_prior': ('ablation', ['--identity', 'wpca', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'], []),
    'hrel': ('ablation', ['--identity', 'hrel'], []),
    'hrel_win': ('ablation', ['--identity', 'hrel', '--id_window', '1'], []),
    'ours_noshrink': ('ablation', ['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1'], []),
    'ours_no0day': ('ablation', ['--identity', 'hrel', '--id_window', '1', '--id_shrink', '1'], []),
    'ours_nomean': ('ablation', OURS + ['--no_mean', '1'], []),
    'ours_prior_known': ('ablation', OURS + ['--id_prior', 'known'], []),     # Hrel with the seen-mean prior (as PCA)
    # diagnostic: SC-SAMG with the v1 budget (20 epochs), for the convergence comparison (9.3)
    'scsamg_e20': ('scsamg_budget', ['--identity', 'scsamg', '--epochs', '20'], ['--eval_days', '1,3,7,full']),
    # 2026-12-10 (user request): learned per-sensor embedding, for the problem slide (unseen sensors have no trained row)
    'learned': ('problem', ['--identity', 'learned'], []),
    'scsamg_disjoint': ('scsamg_budget', ['--identity', 'scsamg', '--sc_disjoint', '1'], ['--eval_days', '1,3,7,full']),
}


def paths(tag):
    return dict(jobs=f'results/{tag}/jobs.json', claim=f'logs/{tag}/claim', logs=f'logs/{tag}', res=f'results/{tag}')


def make_chains(a):
    out = []
    groups = a.groups.split(',')
    smoke_tr = ['--epochs', '1', '--max_batches', '3', '--scpt_steps', '20'] if a.smoke else []
    smoke_ev = (['--hist_ends', '0,1'] if a.smoke else ENDS)
    for seed in [int(s) for s in a.seeds.split(',')]:
        for h in [int(x) for x in a.draws.split(',')]:
            for ds in a.datasets.split(','):
                for m, (g, idarg, evarg) in METHODS.items():
                    if g not in groups:
                        continue
                    idarg = list(idarg)
                    if m in ('scsamg', 'scsamg_disjoint'):
                        idarg += ['--epochs', str(a.scsamg_epochs)]
                    base = ['--dataset', ds] + BASE + ['--seed', str(seed), '--hold_seed', str(h)] + idarg
                    name = f'{ds}_{m}_h{h}_s{seed}'
                    tr = f'results/{a.tag}/{name}.json'
                    ck = f'results/{a.tag}/ckpt/{name}.pt'
                    ev = f'results/{a.tag}/{name}_eval.json'
                    evx = list(evarg)
                    if a.smoke and '--eval_finetune' in evx:
                        evx[evx.index('--eval_finetune') + 1] = '20'
                    diag = [] if m.startswith('scsamg') else ['--log_val_legacy', '1']   # 4.4: leaky-validation choice
                    out.append(dict(name=name, method=m, dataset=ds, hold_seed=h, seed=seed, steps=[
                        dict(kind='train', out=tr, argv=base + smoke_tr + diag + ['--out', tr]),
                        dict(kind='eval', out=ev, argv=base + smoke_tr + ['--eval_ckpt', ck, '--out', ev] + smoke_ev + evx)]))
    return out


def cmd_make(a):
    P = paths(a.tag)
    os.makedirs(P['res'], exist_ok=True)
    old = json.load(open(P['jobs'])) if os.path.exists(P['jobs']) else dict(chains=[])
    names = {c['name'] for c in old['chains']}
    new = [c for c in make_chains(a) if c['name'] not in names]
    new.sort(key=lambda c: not c['method'].startswith('scsamg'))   # longest chains (SC-SAMG) are claimed first
    J = dict(tag=a.tag, final=True, chains=old['chains'] + new)
    tmp = P['jobs'] + '.tmp'
    json.dump(J, open(tmp, 'w'), indent=1); os.replace(tmp, P['jobs'])
    n_tr = sum(1 for c in J['chains'] for s in c['steps'] if s['kind'] == 'train')
    print(f"{len(J['chains'])} chains ({len(new)} new), {n_tr} training runs -> {P['jobs']}")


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
            if all(os.path.exists(s['out']) for s in c['steps']):
                continue
            if only and c['name'] not in only:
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
        ok = True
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
    P = paths(a.tag)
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
    P = paths(a.tag)
    J = json.load(open(P['jobs']))
    for c in J['chains']:
        st = ['done' if os.path.exists(s['out']) else 'todo' for s in c['steps']]
        cl = f"{P['claim']}/{c['name']}"
        flag = ' (claimed)' if os.path.exists(cl) else ''
        print(c['name'], ' '.join(f"{s['kind']}:{x}" for s, x in zip(c['steps'], st)) + flag)


if __name__ == '__main__':
    os.chdir(HERE)
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['make', 'run', 'list'])
    p.add_argument('--tag', default='v2')
    p.add_argument('--groups', default='main,ablation')
    p.add_argument('--datasets', default='PEMS04,PEMS08')
    p.add_argument('--draws', default='123,124,125')
    p.add_argument('--seeds', default='0')
    p.add_argument('--scsamg_epochs', type=int, default=300)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--gpus', default='0')
    p.add_argument('--per_gpu', type=int, default=1)
    p.add_argument('--only', default='', help='run: comma list of chain names (default: every chain)')
    a = p.parse_args()
    {'make': cmd_make, 'run': cmd_run, 'list': cmd_list}[a.cmd](a)
