"""Development only: how strongly should a person's own rated pulses change the model? First half of a recording -> second half.
Training experiments with at least 80 pulses per person; the shared model never saw the person's lab. -> results/personal_development.json"""
import json, numpy as np, model as m
from develop import D, CH, B, HERE
x = m.select(D['wave'], CH, m.SETS['6 sensors']); GRID = [10. ** k for k in range(2, 8)]; R = {k: [] for k in ['shared'] + [f'own {g:.0e}' for g in GRID] + [f'other {g:.0e}' for g in GRID]}
for G in m.GROUPS:
    P = [b for b in B if D['exp'][b[0]] in G and len(b) >= 80]
    if not P: continue
    tr = ~np.isin(D['exp'], G); mod = m.fit(x[tr], D['y'][tr], D['person'][tr], D['exp'][tr]); print(G, len(P), 'people', 'penalty', mod['penalty'])
    for i, b in enumerate(P):
        q = P[(i + 1) % len(P)]; h, v = b[:len(b) // 2], b[len(b) // 2:]; hq = q[:len(q) // 2]
        def sc(w): s = m.predict(w, x[v])[m.K:]; u = v[m.K:]; return m.partial_r(s, D['y'][u], D['power'][u], D['trial'][u].astype(float))
        R['shared'].append(sc(mod))
        for g in GRID: R[f'own {g:.0e}'].append(sc(m.personalise(mod, x[h], D['y'][h], g))); R[f'other {g:.0e}'].append(sc(m.personalise(mod, x[hq], D['y'][hq], g)))
R = {k: np.array(v) for k, v in R.items()}; out = {k: dict(score=m.boot(v), gain=m.boot(v - R['shared'])) for k, v in R.items()}
for k, v in out.items(): print(f'{k:12s}', m.show(v['score']), ' gain', m.show(v['gain']))
json.dump(out, open(HERE + '/results/personal_development.json', 'w'), indent=1)
