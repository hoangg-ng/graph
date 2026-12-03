"""2026-12-02: finish the main table (published unseen-sensor baselines that were stopped or broken), seed 0.
Waits until each GPU has less than FREE_MB memory in use, then runs its jobs as parallel streams. Every run saves a
checkpoint each epoch (others/bench_unseen.py --resume 1); a run that crashes (e.g. out of memory) is restarted from its
checkpoint up to RETRIES times. Results -> others/results/bench/<model>_<dataset>.json, logs -> logs/main12/.
Usage: python run_finish_main.py [gpu_a gpu_b]   (default 2 3)
       python run_finish_main.py --gpu G m:ds,m:ds [m:ds ...]   (custom streams on one GPU; each argument = one stream)"""
import os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
PY = os.path.abspath('.venv/bin/python')
CUSTOM = len(sys.argv) > 2 and sys.argv[1] == '--gpu'
GPUS = [int(sys.argv[2])] if CUSTOM else ([int(g) for g in sys.argv[1:3]] or [2, 3])
FREE_MB, RETRIES = int(os.environ.get('FREE_MB', 3000)), 6   # FREE_MB=100000: start now
EXTRA = {'scsamg': ['--epochs', '15']}                      # SC-SAMG: ~15 min / epoch, capped as before
STREAMS = {                                                  # one list = one sequential stream on that GPU
    GPUS[0]: [[('scsamg', 'PEMS04')], [('kits', 'PEMS04')], [('frigate', 'PEMS04')], [('ignnk', 'PEMS04')]],
    GPUS[-1]: [[('scsamg', 'PEMS08')], [('kits', 'PEMS08')], [('frigate', 'PEMS08')]],
}
if CUSTOM:
    STREAMS = {GPUS[0]: [[tuple(j.split(':')) for j in a.split(',')] for a in sys.argv[3:]]}
os.makedirs('logs/main12', exist_ok=True)


def say(*a):
    print(time.strftime('%m-%d %H:%M'), *a, flush=True)


def used_mb(g):
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', str(g)],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[-1])


def stream(g, jobs):
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g))
    for m, ds in jobs:
        res = f'others/results/bench/{m}_{ds}.json'
        for attempt in range(RETRIES):
            if os.path.exists(res):
                break
            log = f'logs/main12/bench_{m}_{ds}.log'
            with open(log, 'a') as f:
                f.write(f'=== attempt {attempt + 1} {time.strftime("%m-%d %H:%M")} GPU {g}\n')
            r = subprocess.run([PY, 'bench_unseen.py', '--model', f'ext:{m}', '--dataset', ds] + EXTRA.get(m, []),
                               cwd='others', env=env, stdout=open(log, 'a'), stderr=subprocess.STDOUT)
            say(f'GPU {g} {m} {ds} exit {r.returncode}')
            if r.returncode != 0:
                time.sleep(120)
        say(f'GPU {g} {m} {ds}', 'DONE' if os.path.exists(res) else 'FAILED')


def gpu(g):
    while used_mb(g) > FREE_MB:
        time.sleep(120)
    say(f'GPU {g} free, starting {sum(len(s) for s in STREAMS[g])} jobs')
    th = []
    for s in STREAMS[g]:
        th.append(threading.Thread(target=stream, args=(g, s))); th[-1].start(); time.sleep(30)
    for t in th:
        t.join()


say('waiting for GPUs', GPUS)
T = [threading.Thread(target=gpu, args=(g,)) for g in GPUS]
for t in T:
    t.start()
for t in T:
    t.join()
say('ALL DONE')
