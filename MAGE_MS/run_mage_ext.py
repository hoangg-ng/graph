"""2026-12-08 (Jiwon): full-MAGE same-backbone comparison (run_robust.py with RB=mage) on more datasets.

The experiment definition is NOT copied: B, ENDS, FT, METHODS and DRAWS are read from run_robust.py itself (executed
with RB=mage up to its `def chains`), so the arguments are exactly Hoang's PEMS04/08 full-MAGE runs
(arm mage, --mask_unseen_all 1, seq_len 12, seed 0, holdout 0.2, draws 123/124/125, hist_ends 0..6, SC-SAMG 20 epochs,
Cini / EAC fine-tuning at evaluation). Only the dataset list and the output folder differ.

Runner (differs from run_robust.py only in bookkeeping):
  * every train / eval step is its own process; one result JSON per step, a step whose valid JSON exists is skipped;
  * claims record host + pid (a dead runner's claim is taken over); a failed step is listed in failed.txt, its claim is
    marked failed and `retry` makes only those chains runnable again (old claim kept as *.failed.<time>);
  * GPU memory guard: a step starts on a GPU only when (total - memory of processes that are not ours - the estimated
    need of our running steps) >= its estimated need; processes of other users / programs are never touched;
  * <out>.meta.json next to every output: wall time, GPU name / index, concurrent steps on that GPU, host, git commit.
Usage
  python run_mage_ext.py make  [--tag robust_mage_ext] [--datasets PEMS03,PEMS07] [--smoke]
  python run_mage_ext.py run   [--tag ...] --gpus 0,1,2,3 --per_gpu 2 [--only NAME,...] [--reserve 0:18500,2:18500]
  python run_mage_ext.py list  [--tag ...]
  python run_mage_ext.py retry [--tag ...]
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


def robust_defs():
    src = open(os.path.join(HERE, 'run_robust.py')).read()
    src = src[:src.index('\ndef chains')]
    old = os.environ.get('RB')
    os.environ['RB'] = 'mage'
    ns = {'__file__': os.path.join(HERE, 'run_robust.py')}
    try:
        exec(compile(src, 'run_robust.py', 'exec'), ns)
    finally:
        os.chdir(HERE)
        if old is None:
            os.environ.pop('RB')
        else:
            os.environ['RB'] = old
    assert ns['BB'] == 'mage' and '--mask_unseen_all' in ns['B']
    return ns


R = robust_defs()
B, ENDS, METHODS, DRAWS = R['B'], R['ENDS'], R['METHODS'], R['DRAWS']
# GPU memory need (MiB, as nvidia-smi reports it) per step: PEMS07 measured 6.0 GB (smoke), the others scaled from it and from
# Hoang's PEMS04 runs (peak allocated 1.5 GB, SC-SAMG 6.5 GB) by the number of sensors, with ~10 % margin
NEED = {('PEMS03', False): 3000, ('PEMS03', True): 10500, ('PEMS04', False): 3000, ('PEMS04', True): 10500,
        ('PEMS08', False): 3000, ('PEMS08', True): 10500, ('PEMS07', False): 6500, ('PEMS07', True): 23000}


def need_mb(ds, method):
    if method.startswith('stae_'):
        return STAE_NEED[ds]
    return NEED.get((ds, method == 'scsamg'), 23000)


def paths(tag):
    return dict(jobs=f'results/{tag}/jobs.json', claim=f'logs/{tag}/claim', logs=f'logs/{tag}', res=f'results/{tag}')


def valid(p):
    try:
        with open(p) as f:
            json.load(f)
        return True
    except Exception:
        return False


def make_chains_v2(a):
    """2026-12-10: full MAGE under protocol v2 = run_v2.py's chains (slim MAGE v2: data_v2, seen-only normalisation,
    target split, common history windows, phase-scoped node mixing, <= 300 epochs incl. SC-SAMG, --log_val_legacy
    diagnostic) with only the backbone changed: --arm lite -> --arm mage. No --mask_unseen_all: training / validation
    read seen sensors only, test every sensor (as slim v2); see streams.py / PROTOCOL_V2.md."""
    import run_v2
    ns = argparse.Namespace(groups='main,ablation,problem', datasets=a.datasets, draws='123,124,125', seeds='0',
                            scsamg_epochs=300, smoke=a.smoke, tag=a.tag)
    out = []
    for c in run_v2.make_chains(ns):
        if a.methods and c['method'] not in a.methods.split(','):
            continue
        for s_ in c['steps']:
            av = s_['argv']; i = av.index('--arm'); assert av[i + 1] == 'lite'; av[i + 1] = 'mage'
            assert '--mask_unseen_all' not in av
        c['need_mb'] = need_mb(c['dataset'], c['method'])
        out.append(c)
    out.sort(key=lambda c: (c['method'] != 'scsamg', -c['need_mb'], c['hold_seed']))
    return out


STAE_NEED = {'PEMS03': 8000, 'PEMS04': 8000, 'PEMS07': 22000, 'PEMS08': 5000}   # PEMS07: N x N attention, own GPU


def make_chains_stae(a):
    """2026-12-10: STAEformer (main's comparison: none / history encoder + episodes / encoder, full histories only) under
    protocol v2, others/stae_v2.py (one process trains and evaluates)."""
    out = []
    for h in (123, 124, 125):
        for ds in a.datasets.split(','):
            for cfg in ('none', 'enc', 'enc_full'):
                name = f'{ds}_stae_{cfg}_h{h}_s0'
                o = f'results/{a.tag}/{name}.json'
                smoke = ['--epochs', '1', '--max_batches', '10'] if a.smoke else []
                out.append(dict(name=name, dataset=ds, method=f'stae_{cfg}', hold_seed=h, need_mb=STAE_NEED[ds],
                                steps=[dict(kind='train', out=o, script='others/stae_v2.py',
                                            argv=['--dataset', ds, '--config', cfg, '--hold_seed', str(h), '--seed', '0']
                                            + smoke + ['--out', o])]))
    out.sort(key=lambda c: (-c['need_mb'], c['hold_seed']))
    return out


def make_chains(a):
    if a.proto == 'v2':
        return make_chains_v2(a)
    if a.proto == 'stae_v2':
        return make_chains_stae(a)
    out = []
    for h in DRAWS:
        for ds in a.datasets.split(','):
            for m in METHODS:
                idarg, evarg, _ = METHODS[m]
                base = ['--dataset', ds] + B + idarg + ['--hold_seed', str(h)]
                smoke = ['--epochs', '1'] if a.smoke else []
                tr, ck, ev = (f'results/{a.tag}/{ds}_{m}_h{h}.json', f'results/{a.tag}/ckpt/{ds}_{m}_h{h}.pt',
                              f'results/{a.tag}/{ds}_{m}_h{h}_eval.json')
                evx = list(evarg)
                if a.smoke and '--eval_finetune' in evx:
                    evx[evx.index('--eval_finetune') + 1] = '20'
                ends = ['--hist_ends', '0,1'] if a.smoke else ENDS
                out.append(dict(name=f'{ds}_{m}_h{h}', dataset=ds, method=m, hold_seed=h, need_mb=need_mb(ds, m), steps=[
                    dict(kind='train', out=tr, argv=base + smoke + ['--out', tr]),
                    dict(kind='eval', out=ev, argv=base + smoke + ['--eval_ckpt', ck, '--out', ev] + ends + evx)]))
    # long SC-SAMG chains first, then the big dataset first, draw 123 first
    out.sort(key=lambda c: (c['method'] != 'scsamg', -c['need_mb'], c['hold_seed']))
    return out


def cmd_make(a):
    P = paths(a.tag)
    os.makedirs(P['res'], exist_ok=True)
    old = json.load(open(P['jobs'])) if os.path.exists(P['jobs']) else dict(chains=[])
    names = {c['name'] for c in old['chains']}
    new = [c for c in make_chains(a) if c['name'] not in names]
    J = dict(tag=a.tag, robust_B=B, chains=old['chains'] + new)
    tmp = P['jobs'] + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(J, f, indent=1)
    os.replace(tmp, P['jobs'])
    print(f"{len(J['chains'])} chains ({len(new)} new) -> {P['jobs']}")


def _alive(info):
    if info.get('host') != socket.gethostname():
        return True
    try:
        os.kill(int(info['pid']), 0)
        return True
    except (OSError, ValueError, KeyError):
        return False


def gpu_state():
    """{index: (total, used_by_others)} with 'others' = compute processes not started by this runner."""
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.total', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.strip().splitlines()
    gpus = {}
    for line in q:
        i, uuid, tot = [x.strip() for x in line.split(',')]
        gpus[uuid] = [int(i), int(tot), 0]
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader,nounits'],
                          capture_output=True, text=True).stdout.strip().splitlines()
    for line in apps:
        try:
            pid, uuid, mem = [x.strip() for x in line.split(',')]
            if int(pid) not in OURS_PIDS and uuid in gpus:
                gpus[uuid][2] += int(mem)
        except ValueError:
            pass
    return {i: (tot, oth) for i, tot, oth in gpus.values()}


OURS_PIDS = set()
RESERVE = {}          # gpu -> MiB counted as used by others at least (--reserve 0:18500,2:18500)
RUNNING = {}          # gpu -> list of need_mb of our running steps


def claim(P, lock, gpu, only=None):
    with lock:
        J = json.load(open(P['jobs']))
        st = gpu_state()
        tot, oth = st[int(gpu)]
        oth = max(oth, RESERVE.get(int(gpu), 0))   # memory kept free for other programs even if they unload (e.g. ollama)
        free = tot - oth - sum(RUNNING.get(gpu, []))
        for c in J['chains']:
            if all(valid(s['out']) for s in c['steps']):
                continue
            if only and c['name'] not in only:
                continue
            if need_mb(c['dataset'], c['method']) > free:      # current NEED table, not the value stored at make time
                continue
            f = f"{P['claim']}/{c['name']}"
            if os.path.exists(f):
                try:
                    info = json.load(open(f))
                except Exception:
                    info = {}
                if info.get('failed') or _alive(info):
                    continue
                os.replace(f, f + f'.stale.{int(time.time())}')
            try:
                fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            with os.fdopen(fd, 'w') as fh:
                json.dump(dict(host=socket.gethostname(), pid=os.getpid(), gpu=gpu, time=time.time()), fh)
            c['need_mb'] = need_mb(c['dataset'], c['method'])
            RUNNING.setdefault(gpu, []).append(c['need_mb'])
            return c, False
        pending = any(not all(valid(s['out']) for s in c['steps']) and (not only or c['name'] in only)
                      and not os.path.exists(f"{P['claim']}/{c['name']}") for c in J['chains'])
        return None, pending


def say(gpu, *x):
    print(time.strftime('%m-%d %H:%M:%S ') + f'GPU {gpu} ' + ' '.join(map(str, x)), flush=True)


def git_info():
    def g(*c):
        return subprocess.run(['git', *c], cwd=HERE, capture_output=True, text=True).stdout.strip()
    return dict(commit=g('rev-parse', 'HEAD'), branch=g('rev-parse', '--abbrev-ref', 'HEAD'),
                dirty=bool(g('status', '--porcelain', '--untracked-files=no')))


def gpu_name(gpu):
    return subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=name,driver_version', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()


def worker(P, gpu, i, lock, only=None):
    time.sleep(10 * i)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED='0')
    while True:
        c, pending = claim(P, lock, gpu, only)
        if c is None:
            if not pending:
                return
            time.sleep(60)            # wait for memory (other runs) or for chains still claimed by other workers
            continue
        try:
            for s in c['steps']:
                if valid(s['out']):
                    continue
                if os.path.exists(s['out']):                   # unreadable JSON: keep it aside, run again
                    os.replace(s['out'], s['out'] + f'.corrupt.{int(time.time())}')
                log = f"{P['logs']}/{c['name']}_{s['kind']}.log"
                say(gpu, 'start', c['name'], s['kind'])
                meta = dict(name=c['name'], kind=s['kind'], argv=s['argv'], gpu_index=int(gpu), gpu=gpu_name(gpu),
                            host=socket.gethostname(), git=git_info(), python=PY, start=time.strftime('%F %T'),
                            concurrent_steps_on_gpu=len(RUNNING.get(gpu, [])))
                t0 = time.time()
                with open(log, 'w') as f:
                    f.write('$ ' + ' '.join([PY, s.get('script', 'train.py')] + s['argv']) + '\n'); f.flush()
                    p = subprocess.Popen([PY, s.get('script', 'train.py')] + s['argv'], cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
                    OURS_PIDS.add(p.pid)
                    rc = p.wait()
                    OURS_PIDS.discard(p.pid)
                ok = rc == 0 and valid(s['out'])
                meta.update(end=time.strftime('%F %T'), wall_s=time.time() - t0, rc=rc, ok=ok)
                with open(s['out'] + '.meta.json.tmp', 'w') as fh:
                    json.dump(meta, fh, indent=1)
                os.replace(s['out'] + '.meta.json.tmp', s['out'] + '.meta.json')
                say(gpu, 'done' if ok else f'FAILED rc={rc}', c['name'], s['kind'], f'{(time.time() - t0) / 60:.1f} min')
                if not ok:
                    with lock, open(f"{P['logs']}/failed.txt", 'a') as fh:
                        fh.write(f"{time.strftime('%F %T')} {c['name']} {s['kind']} rc={rc} log={log}\n")
                    with open(f"{P['claim']}/{c['name']}", 'w') as fh:
                        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), failed=True, step=s['kind']), fh)
                    break
        finally:
            with lock:
                RUNNING[gpu].remove(c['need_mb'])


def cmd_run(a):
    P = paths(a.tag)
    os.makedirs(P['claim'], exist_ok=True)
    lock = threading.Lock()
    only = set(a.only.split(',')) if a.only else None
    RESERVE.update({int(k): int(v) for k, v in (x.split(':') for x in a.reserve.split(',') if x)})
    T = [threading.Thread(target=worker, args=(P, g, i, lock, only)) for g in a.gpus.split(',') for i in range(a.per_gpu)]
    for t in T:
        t.start()
    for t in T:
        t.join()
    print('ALL DONE', flush=True)


def cmd_list(a):
    P = paths(a.tag)
    for c in json.load(open(P['jobs']))['chains']:
        st = ['done' if valid(s['out']) else 'todo' for s in c['steps']]
        cl = f"{P['claim']}/{c['name']}"
        flag = ''
        if os.path.exists(cl):
            info = json.load(open(cl))
            flag = ' FAILED' if info.get('failed') else f" (claimed, GPU {info.get('gpu')})"
        print(c['name'], ' '.join(f"{s['kind']}:{x}" for s, x in zip(c['steps'], st)) + flag)


def cmd_retry(a):
    P = paths(a.tag)
    n = 0
    for c in json.load(open(P['jobs']))['chains']:
        cl = f"{P['claim']}/{c['name']}"
        if os.path.exists(cl):
            try:
                info = json.load(open(cl))
            except Exception:
                continue
            if info.get('failed'):
                os.replace(cl, cl + f'.failed.{int(time.time())}'); n += 1
    print(n, 'failed chains made runnable again')


if __name__ == '__main__':
    os.chdir(HERE)
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['make', 'run', 'list', 'retry'])
    p.add_argument('--tag', default='robust_mage_ext')
    p.add_argument('--datasets', default='PEMS03,PEMS07')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--proto', default='v1', choices=['v1', 'v2', 'stae_v2'], help='make: v2 = slim MAGE v2 chains with --arm mage; stae_v2 = STAEformer v2')
    p.add_argument('--methods', default='', help='make --proto v2: comma list of run_v2.py method names')
    p.add_argument('--gpus', default='0')
    p.add_argument('--per_gpu', type=int, default=1)
    p.add_argument('--only', default='')
    p.add_argument('--reserve', default='', help='run: GPU:MiB,... memory treated as used by other programs at least')
    a = p.parse_args()
    {'make': cmd_make, 'run': cmd_run, 'list': cmd_list, 'retry': cmd_retry}[a.cmd](a)
