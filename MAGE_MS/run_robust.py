"""2026-12-02: Table 2 robustness. Every same-backbone method x 3 draws of the unseen sensors (--hold_seed 123 / 124 / 125,
20 % each) x 2 datasets; each trained model is evaluated with the k-day history ending 0..6 days before the end of
training (--hist_ends 0,...,6; 0 d / full do not depend on it). Seed 0 everywhere.

One process per GPU (thread workers, as batch_run.py). Workers pull chains (train, then eval) from
results/robust/jobs.json and claim each with an exclusive file in logs/robust/claim/, so several GPUs share one queue
and chains appended later (Cini et al., SC-SAMG) are picked up. A step whose output JSON exists is skipped. A worker
exits when nothing is left to claim and jobs.json has "final": true.
Usage: python run_robust.py make            (write jobs.json: methods ready now)
       python run_robust.py run GPU WORKERS (one per GPU; jobs as threads)
       python run_robust.py runp GPU WORKERS (jobs as separate processes, one CPU core each)"""
import json, os, sys, threading, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
# 2026-12-07: RB=mage -> the same comparison in full MAGE (graph experts, router; original init), with unseen sensors
# masked from every shared spatial state in training, validation and test (--mask_unseen_all 1)
BB = os.environ.get('RB', 'slim')
RD, LD = ('results/robust', 'logs/robust') if BB == 'slim' else (f'results/robust_{BB}', f'logs/robust_{BB}')
JOBS, CLAIM = f'{RD}/jobs.json', f'{LD}/claim'
B = ['--seq_len', '12', '--arm', 'lite' if BB == 'slim' else BB, '--seed', '0', '--tf32', '1', '--data_dir', 'data_w288',
     '--holdout', '0.2'] + ([] if BB == 'slim' else ['--mask_unseen_all', '1'])
ENDS = ['--hist_ends', '0,1,2,3,4,5,6']
FT = ['--eval_finetune', '1000', '--ft_lrs', '0.003,0.01,0.03']
METHODS = {   # name: (identity args, extra eval args, existing draw-123 checkpoint or None)
    'ours': (['--identity', 'hrel', '--id_window', '1', '--id_p0', '0.1', '--id_shrink', '1'], [], 'results/main12/ckpt/{ds}_ours_prior.pt'),
    'pca': (['--identity', 'wpca'], [], 'results/main12/ckpt/{ds}_pca.pt'),
    'scpt': (['--identity', 'scpt', '--unseen_days', '7'], [], None),     # retrained: checkpoint now keeps the encoder
    'eac': (['--identity', 'eac'], FT, 'results/samebb/ckpt/{ds}_eac.pt'),
    'cini': (['--identity', 'cini'], FT, None),
    # SC-SAMG: episodic FO-MAML training is ~30x slower per epoch (172 s); capped at 20 epochs, as in its own model (15)
    'scsamg': (['--identity', 'scsamg', '--epochs', '20'], ['--eval_days', '1,3,7,full'], None),
}
DRAWS, DSS = [123, 124, 125], ['PEMS04', 'PEMS08']


def chains(methods):
    out = []
    for h in DRAWS:
        for ds in DSS:
            for m in methods:
                idarg, evarg, ck0 = METHODS[m]
                base = ['--dataset', ds] + B + idarg + ['--hold_seed', str(h)]
                if BB != 'slim':
                    ck0 = None                            # everything trained afresh in the other backbone
                tr = f'{RD}/{ds}_{m}_h{h}.json'
                ck = ck0.format(ds=ds) if (h == 123 and ck0) else f'{RD}/ckpt/{ds}_{m}_h{h}.pt'
                steps = [] if (h == 123 and ck0) else [dict(out=tr, argv=base + ['--out', tr])]
                ev = f'{RD}/{ds}_{m}_h{h}_eval.json'
                steps.append(dict(out=ev, argv=base + ['--eval_ckpt', ck, '--out', ev] + ENDS + evarg))
                out.append(dict(name=f'{ds}_{m}_h{h}', steps=steps))
    out.sort(key=lambda c: (len(c['steps']), DRAWS.index(int(c['name'].split('_h')[-1]))))   # eval-only first; draw 123 first
    return out


if sys.argv[1] == 'make':
    os.makedirs(RD, exist_ok=True)
    old = json.load(open(JOBS)) if os.path.exists(JOBS) else dict(chains=[])
    names = {c['name'] for c in old['chains']}
    new = [c for c in chains(sys.argv[2].split(',') if len(sys.argv) > 2 else list(METHODS)) if c['name'] not in names]
    json.dump(dict(final=old.get('final', False), chains=old['chains'] + new), open(JOBS, 'w'), indent=1)
    print(len(old['chains']) + len(new), 'chains')
    sys.exit()

G, W = sys.argv[2], int(sys.argv[3])
PROC = sys.argv[1] == 'runp'   # 2026-12-02: each job in its own process (own CPU core); 'run' = threads in one process
os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=G)
os.makedirs(CLAIM, exist_ok=True)
if PROC:
    import subprocess
else:
    import train  # noqa: E402  (after CUDA_VISIBLE_DEVICES)


class ThreadStdout:
    def __init__(self, default):
        self.default, self.local = default, threading.local()

    def write(self, s):
        return getattr(self.local, 'f', self.default).write(s)

    def flush(self):
        getattr(self.local, 'f', self.default).flush()


out = ThreadStdout(sys.stdout)
sys.stdout = sys.stderr = out


def say(*a):
    out.default.write(time.strftime('%m-%d %H:%M ') + f'GPU {G} ' + ' '.join(map(str, a)) + '\n'); out.default.flush()


def claim():
    J = json.load(open(JOBS))
    for c in J['chains']:
        if all(os.path.exists(s['out']) for s in c['steps']):
            continue
        try:
            os.close(os.open(f"{CLAIM}/{c['name']}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return c, J['final']
        except FileExistsError:
            continue
    return None, J['final']


def worker(i):
    time.sleep(20 * i)
    while True:
        c, final = claim()
        if c is None:
            if final:
                return
            time.sleep(120); continue
        for s in c['steps']:
            if os.path.exists(s['out']):
                continue
            kind = 'eval' if '--eval_ckpt' in s['argv'] else 'train'
            say('start', c['name'], kind)
            with open(f"{LD}/{c['name']}_{kind}.log", 'w') as f:
                if PROC:
                    subprocess.run([sys.executable, 'train.py'] + s['argv'], stdout=f, stderr=subprocess.STDOUT)
                else:
                    out.local.f = f
                    try:
                        train.main(s['argv'])
                    except Exception:
                        traceback.print_exc(file=f)
                    f.flush()
            out.local.f = out.default
            ok = os.path.exists(s['out'])
            say('done' if ok else 'FAILED', c['name'], kind)
            if not ok:
                break


T = [threading.Thread(target=worker, args=(i,)) for i in range(W)]
for t in T:
    t.start()
for t in T:
    t.join()
say('ALL DONE')
