"""Replays real recordings (OpenNeuro ds005285, CC0) through live.py with a model trained WITHOUT that lab. -> results/demo.json, and a check that live = offline."""
import json, os, sys, re
import numpy as np, torch, model as m, net
from live import Readout, NAMES
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '../experiments/02_pain')); torch.set_num_threads(4)
D = dict(np.load(HERE + '/data/train.npz')); CH = [str(c) for c in D['ch']]; x = m.select(D['wave'], CH, NAMES); ex, pe, y = D['exp'], D['person'], D['y']; B = m.blocks(pe); te = ex == 2
mod = m.fit(x[~te], y[~te], pe[~te], ex[~te]); ck = HERE + '/data/net_without_lab2.pt'
if not os.path.exists(ck):
    X = net.prepare(x, pe, mod); yc = np.concatenate([y[b] - y[b].mean() for b in B]); torch.save([net.train(X[~te], yc[~te], pe[~te], s, 'cpu')[0] for s in range(5)], ck)
S = torch.load(ck); P = [b for b in B if te[b[0]]]; off = {int(pe[b[0]]): net.apply(S, net.inputs(x[b], m.best_lag(m.unit(x[b][:m.K].mean(0)), mod['template']))) for b in P}
r = {int(pe[b[0]]): m.partial_r(off[int(pe[b[0]])][m.K:], y[b][m.K:], D['power'][b][m.K:], D['trial'][b][m.K:].astype(float)) for b in P}
who = sorted(r, key=r.get)[len(r) // 2]; print('people', len(r), 'group', m.show(m.boot(list(r.values()))), '| demo person = the median one:', who, 'score', round(r[who], 3))
import prep as old
f = next(f for _, e, f in old.files() if e == 2 and int(re.search(r'sub-0*(\d+)_', f)[1]) == who - 2000); g = old.load(f); ch = old.chans(g); k, _ = old.align(2, who - 2000, g)
E = np.fromfile(f[:-4] + '.fdt', '<f4').reshape(int(g('trials')), int(g('pnts')), int(g('nbchan'))).transpose(0, 2, 1)[:, [ch.index(c) for c in NAMES]]; fs = float(g('srate'))
R = k.R.to_numpy(float); Q = k.P.to_numpy(float); ok = np.isfinite(R) & (R >= 0) & (R <= 10) & (Q > 0); E, R, Q = E[ok], R[ok], Q[ok]
live = Readout(S, mod['template'], fs); out = []; ms = []
for i, e in enumerate(E):
    a = None; n0 = int(-float(g('xmin')) * fs); live.push(e[:, :n0]); live.mark_pulse()          # the recording arrives in 20 ms packets
    for j in range(n0, e.shape[1], 20): a = live.push(e[:, j:j + 20]) or a
    ms.append(a['ms']); w = e - e.mean(0); w = w[0 + 1] - w[[4, 5]].mean(0); out.append(dict(laser=float(Q[i]), pain=float(R[i]), state=a['state'], score=a.get('score'), rank=a.get('rank'), trace=[round(float(v), 1) for v in w[n0 - 200:n0 + 1000].reshape(-1, 10).mean(1)]))
s = np.array([o['score'] if o['score'] is not None else np.nan for o in out]); d = np.abs(s[m.K:] - off[who][m.K:]); print('live vs offline: largest difference', d.max(), '| compute per pulse ms: median %.1f max %.1f' % (np.median(ms), max(ms)), '| refused', sum(o['state'] == 'not sure' for o in out)); assert d.max() < 1e-2
json.dump(dict(source='OpenNeuro ds005285 (CC0)', person=who - 2000, score=round(float(r[who]), 3), group=m.boot(list(r.values())), pairs=round(float(m.same_laser_auc(s[m.K:], R[m.K:], Q[m.K:])), 3), compute_ms=round(float(np.median(ms)), 1), pulses=out), open(HERE + '/results/demo.json', 'w'))
