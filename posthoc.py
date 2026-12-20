"""Checks thought of AFTER seeing the Munich result. They explain it; they do not count as tests. -> results/posthoc.json"""
import json, numpy as np, torch, model as m, net
import munich_test as T
f = T.load_model('6 sensors'); nets = torch.load(T.HERE + '/frozen/net.pt'); S = T.sessions([str(c) for c in np.load(T.HERE + '/frozen/linear.npz')['channels27']])
X = [m.select(s['wave'], s['ch'], T.S6) for s in S]; lab = m.best_lag(m.unit(np.mean([m.unit(x[:m.K].mean(0)) for x in X], 0)), f['template']); R = {}
for s, x in zip(S, X):
    y = np.load(f"{T.DATA}/labels/{s['stem']}.npz")['rating'] / 10; y[(y < 0) | (y > 10)] = np.nan; p, t = s['level'].astype(float), s['trial'].astype(float); v = (np.arange(len(y)) >= m.K) & np.isfinite(y); own = m.best_lag(m.unit(x[:m.K].mean(0)), f['template'])
    z = lambda a: (a - np.nanmean(a[v])) / np.nanstd(a[v]); sc = lambda a, e=(): m.partial_r(a[v], y[v], p[v], t[v], [q[v] for q in e]); pairs = lambda a: m.same_laser_auc(a[v], y[v], p[v])
    q = {k: net.apply(nets, net.inputs(x, l)) for k, l in (('own', own), ('lab', lab), ('zero', 0))}; base = s['skin'][:, :10].mean(1); skin = {k: s['skin'][:, 20:e].max(1) - base for k, e in (('1-8 s', 90), ('1-4 s', 50), ('1-3 s', 40))}
    r = {f'transformer, timing: {k}': sc(a) for k, a in q.items()} | {f'linear, timing: {k}': sc(m.predict(f, x, l)) for k, l in (('own', own), ('lab', lab), ('zero', 0))} | {f'skin {k}': sc(a) for k, a in skin.items()}
    for k in ('1-8 s', '1-4 s'): b = z(q['own']) + z(skin[k]); r |= {f'EEG + skin {k}': sc(b), f'pairs EEG + skin {k}': pairs(b), f'pairs skin {k}': pairs(skin[k])}
    r['EEG beyond skin 1-4 s'] = sc(q['own'], [skin['1-4 s']]); r['skin 1-4 s beyond EEG'] = sc(skin['1-4 s'], [q['own']]); r['pairs EEG'] = pairs(q['own'])
    for k, a in r.items(): R.setdefault(k, {}).setdefault(s['person'], []).append(a)
C = {k: np.array([np.nanmean(a) for a in d.values()]) for k, d in R.items()}; D = lambda a, b: m.boot(C[a] - C[b])
out = {k: m.boot(a) for k, a in C.items()} | {'transformer: own - zero': D('transformer, timing: own', 'transformer, timing: zero'), 'transformer: own - lab': D('transformer, timing: own', 'transformer, timing: lab'), 'linear: own - zero': D('linear, timing: own', 'linear, timing: zero'), 'linear: own - lab': D('linear, timing: own', 'linear, timing: lab'), 'EEG - skin 1-4 s': D('transformer, timing: own', 'skin 1-4 s'), 'EEG - skin 1-8 s': D('transformer, timing: own', 'skin 1-8 s'), 'EEG + skin 1-4 s, minus EEG': D('EEG + skin 1-4 s', 'transformer, timing: own')}
print('lab shift', lab * 10, 'ms'); [print(f'{k:32s}', m.show(a)) for k, a in out.items()]; json.dump(dict(lab_shift_ms=lab * 10, **out), open(T.HERE + '/results/posthoc.json', 'w'), indent=1)
