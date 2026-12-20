"""Development on the nine training experiments: always tested on an experiment group the model never saw. -> results/development.json"""
import json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import model as m
HERE = os.path.dirname(os.path.abspath(__file__))
D = dict(np.load(HERE + '/data/train.npz')); CH = [str(c) for c in D['ch']]; B = m.blocks(D['person'])


def run(a):
    """Leave-one-lab-group-out. kind: align | noalign | shuffled (ratings shuffled within person and laser power)."""
    name, kind = a; x = m.select(D['wave'], CH, m.SETS[name] or CH[:27]); y = D['y'].copy(); rng = np.random.default_rng(0)
    if kind == 'shuffled':
        for b in B:
            for p in np.unique(D['power'][b]): k = b[D['power'][b] == p]; y[k] = y[rng.permutation(k)]
    pred = np.full(len(y), np.nan)
    for G in m.GROUPS:
        tr = ~np.isin(D['exp'], G); mod = m.fit(x[tr], y[tr], D['person'][tr], D['exp'][tr], align=kind != 'noalign')
        for b in B:
            if D['exp'][b[0]] in G: pred[b] = m.predict(mod, x[b])
    r, s = [], []
    for b in B:
        b = b[m.K:]; r.append(m.partial_r(pred[b], y[b], D['power'][b], D['trial'][b].astype(float))); s.append(m.same_laser_auc(pred[b], y[b], D['power'][b]))
    return a, np.array(r), np.array(s), pred


if __name__ == '__main__':
    jobs = [(n, 'align') for n in m.SETS] + [('6 sensors', 'noalign'), ('6 sensors', 'shuffled')]; out = {}
    e = np.array([D['exp'][b[0]] for b in B])
    with ProcessPoolExecutor(5) as ex:
        for (n, k), r, s, pred in ex.map(run, jobs):
            out[f'{n} | {k}'] = dict(r=m.boot(r), same_laser=m.boot(s), by_experiment={int(i): round(float(np.nanmean(r[e == i])), 3) for i in np.unique(e) if np.isfinite(r[e == i]).any()})
            print(f'{n:15s} {k:9s} r {m.show(out[f"{n} | {k}"]["r"])}   same-laser {m.show(m.boot(s))}', flush=True)
            if (n, k) == ('6 sensors', 'align'): np.savez(HERE + '/data/dev_pred.npz', pred=pred, r=r)
    json.dump(out, open(HERE + '/results/development.json', 'w'), indent=1)
