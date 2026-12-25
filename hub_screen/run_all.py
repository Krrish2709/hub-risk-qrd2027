"""Run the whole version-5 pipeline inside ONE multi-core job (the cluster allows only 2-4 jobs per user).

Stages (each resumable from its checkpoints, so a job that hits its time limit can simply be resubmitted):
  1 screen      237 (frequency, hub) tasks in parallel
  1b collect    BH q-values, tiers, fit universe
  2 vecm        one NUTS fit per key, in parallel (daily keys first)
  3 msgarch     one MS-GARCH fit per usable key, in parallel
  4 collect     flat result files

  python run_all.py --workers 64 [--stages 1 1b 2 3 4] [--freq daily weekly monthly] [--part 0 --nparts 1]
--part/--nparts split stage 2 between two simultaneous jobs (keys with index % nparts == part).
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _init_worker():
    tmp = os.environ.get('TMPDIR', '/tmp')
    os.environ['PYTENSOR_FLAGS'] = f'base_compiledir={tmp}/pytensor_{os.getpid()}'
    os.environ['MPLCONFIGDIR'] = f'{tmp}/mpl_{os.getpid()}'
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'


def _screen(i):
    import s01_screen
    return s01_screen.run_task(i)


_PANELS = {}


def _vecm(row):
    import s02_vecm
    from common import load_levels
    f = row['frequency']
    if f not in _PANELS:
        _PANELS[f] = load_levels(f)
    try:
        return row['key'], s02_vecm.fit(row, _PANELS, save_posterior=True)['status']
    except Exception as e:  # never stop the pool
        return row['key'], 'pool_error: ' + repr(e)[:200]


def _msgarch(row):
    import s03_msgarch
    from common import load_levels
    f = row['frequency']
    if f not in _PANELS:
        _PANELS[f] = load_levels(f)
    try:
        return row['key'], s03_msgarch.fit_key(row, _PANELS[f])['status']
    except Exception as e:
        return row['key'], 'pool_error: ' + repr(e)[:200]


def pool_run(fn, items, workers, label, maxtasks=40):
    t0 = time.time()
    done = 0
    ctx = mp.get_context('fork')
    with ctx.Pool(workers, initializer=_init_worker, maxtasksperchild=maxtasks) as pool:
        for _ in pool.imap_unordered(fn, items, chunksize=1):
            done += 1
            if done % 25 == 0 or done == len(items):
                el = time.time() - t0
                print(f'[{label}] {done}/{len(items)}  {el / 60:.1f} min  eta {el / done * (len(items) - done) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    ap.add_argument('--stages', nargs='*', default=['1', '1b', '2', '3', '4'])
    ap.add_argument('--freq', nargs='*', default=['daily', 'weekly', 'monthly'])
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--nparts', type=int, default=1)
    a = ap.parse_args()
    import pandas as pd
    from common import RES
    py = sys.executable
    if '1' in a.stages:
        import s01_screen
        todo = [i for i, (f, h) in enumerate(s01_screen.tasks())
                if not (RES / 'screen/checkpoints' / f'{f}_{h.replace("/", "_")}.csv').exists()]
        pool_run(_screen, todo, a.workers, 'screen')
    if '1b' in a.stages:
        subprocess.run([py, os.path.join(HERE, 's01b_collect_screen.py')], check=True)
    if '2' in a.stages:
        c = pd.read_csv(RES / 'screen/fit_universe.csv.gz')
        c = c[c.frequency.isin(a.freq)]
        order = {'daily': 0, 'weekly': 1, 'monthly': 2}
        c = c.assign(_o=c.frequency.map(order)).sort_values(['_o', 'p']).reset_index(drop=True)
        c = c[c.index % a.nparts == a.part]
        todo = [r for r in c.to_dict('records') if not (RES / 'vecm' / f'{r["key"]}.json').exists()]
        # smoke test first: one fit in this process must not error
        if todo:
            print('smoke test on', todo[-1]['key'], flush=True)
            with mp.get_context('fork').Pool(1, initializer=_init_worker) as p1:   # keep PyMC out of the parent
                k, st = p1.apply(_vecm, (todo[-1],))
            print('smoke result', k, st, flush=True)
            if st not in ('fit_diagnostics_pass', 'fit_diagnostics_failed'):
                sys.exit('VECM smoke fit errored; stopping. See results/vecm/' + k + '.json')
            todo = todo[:-1]
        pool_run(_vecm, todo, a.workers, 'vecm', maxtasks=25)
    if '3' in a.stages:
        c = pd.read_csv(RES / 'screen/fit_universe.csv.gz')
        c = c[c.frequency.isin(a.freq)]
        todo = [r for r in c.to_dict('records') if (RES / 'vecm' / f'{r["key"]}.json').exists()
                and not (RES / 'msgarch/fits' / f'{r["key"]}.json').exists()]
        pool_run(_msgarch, todo, a.workers, 'msgarch')
    if '4' in a.stages:
        subprocess.run([py, os.path.join(HERE, 's04_collect.py')], check=True)
        (RES / 'PIPELINE_DONE').touch()
    print('finished stages', a.stages, flush=True)
