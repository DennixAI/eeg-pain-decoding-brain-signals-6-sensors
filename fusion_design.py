"""Choose the EEG + skin rule and the size of the next test, on Munich (already opened, so now design data). -> results/fusion_design.json"""
import json, numpy as np, torch, model as m, net
import munich_test as T
K = m.K; f = T.load_model('6 sensors'); nets = torch.load(T.HERE + '/frozen/net.pt'); S = T.sessions([str(c) for c in np.load(T.HERE + '/frozen/linear.npz')['channels27']])


def live_z(a, start=K):
    """Scale each pulse with the pulses up to and including it: nothing from the future, no ratings."""
    out = np.full(len(a), np.nan)
    for i in range(start, len(a)):
        h = a[:i + 1]; h = h[np.isfinite(h)]
        if len(h) >= 5 and np.isfinite(a[i]): out[i] = (a[i] - h.mean()) / (h.std() + 1e-9)
    return out


def live_scale(a, start=K, last=10 ** 6):
    """Only divide by the spread so far; the mean is left alone, because a moving mean adds its own slow drift."""
    out = np.full(len(a), np.nan)
    for i in range(start, len(a)):
        h = a[max(0, i + 1 - last):i + 1]; h = h[np.isfinite(h)]
        if len(h) >= 5 and np.isfinite(a[i]): out[i] = a[i] / (h.std() + 1e-9)
    return out


def first_z(a): h = a[:K]; return (a - np.nanmean(h)) / (np.nanstd(h) + 1e-9)


P = []
for s in S:
    x = m.select(s['wave'], s['ch'], T.S6); y = np.load(f"{T.DATA}/labels/{s['stem']}.npz")['rating'] / 10; y[(y < 0) | (y > 10)] = np.nan
    q = net.apply(nets, net.inputs(x, m.best_lag(m.unit(x[:K].mean(0)), f['template']))); k = s['skin']; base = k[:, :10].mean(1)
    P.append(dict(person=s['person'], stem=s['stem'], y=y, p=s['level'].astype(float), t=s['trial'].astype(float), q=np.asarray(q, float), skin=k[:, 20:50].max(1) - base))


def score(s, a, n=None, fn='r'):
    v = (np.arange(len(a)) >= K) & np.isfinite(s['y']) & (np.arange(len(a)) < (n or 10 ** 6))
    return m.partial_r(a[v], s['y'][v], s['p'][v], s['t'][v]) if fn == 'r' else m.same_laser_auc(a[v], s['y'][v], s['p'][v])


sq = lambda a: np.sign(a) * np.sqrt(np.abs(a))
RULES = {'EEG': lambda s: s['q'], 'skin': lambda s: s['skin']}
for w in (.5, .75, 1., 1.5, 2.): RULES[f'live, skin weight {w}'] = lambda s, w=w: live_z(s['q']) + w * live_z(s['skin'])
RULES |= {'live, spread only': lambda s: live_scale(s['q']) + live_scale(s['skin']), 'live, spread of last 20': lambda s: live_scale(s['q'], last=20) + live_scale(s['skin'], last=20), 'live, sqrt skin': lambda s: live_z(s['q']) + live_z(sq(s['skin'])), 'first 10 only': lambda s: first_z(s['q']) + first_z(s['skin'])}


def per_person(sess, rule, n=None, fn='r'):
    d = {}
    for s in sess: d.setdefault(s['person'], []).append(score(s, RULES[rule](s), n, fn))
    return {k: np.nanmean(v) if np.isfinite(v).any() else np.nan for k, v in d.items()}


out = {}
for r in RULES: out[r] = m.boot(list(per_person(P, r).values())); print(f'{r:26s}', m.show(out[r]))
R = 'live, spread only'; out['pairs: ' + R] = m.boot(list(per_person(P, R, fn='a').values())); print('same-laser pairs', m.show(out['pairs: ' + R]))

# how often would a smaller new study succeed, if people are like Munich's? one session each, n people drawn with replacement
print('\nchance that the lower bound clears 0 (one session per person)'); one = [s for s in P if s['stem'].find('ses-1') >= 0] or P; rng = np.random.default_rng(0); out['power'] = {}
col = {r: np.array(list(per_person(one, r).values())) for r in ('EEG', 'skin', R)}; print(len(one), 'first sessions')
ok = np.isfinite(sum(col.values())); col = {k: v[ok] for k, v in col.items()}
for name, d in (('both - EEG', col[R] - col['EEG']), ('both - skin', col[R] - col['skin']), ('EEG > 0.10', col['EEG'] - .10)):
    for n in (48, 99, 165):
        win = np.mean([(lambda a: a.mean() - 1.96 * a.std(ddof=1) / n ** .5 > 0)(d[rng.integers(0, len(d), n)]) for _ in range(4000)])
        out['power'][f'{name}, {n} people'] = round(float(win), 3); print(f'  {name:12s} n={n:3d}  effect {d.mean():+.3f}  sd {d.std():.3f}  success {win:.0%}')
# EEG once the skin response is removed, and what happens in people whose skin hardly responds
def beyond(s): v = (np.arange(len(s['y'])) >= K) & np.isfinite(s['y']); return m.partial_r(s['q'][v], s['y'][v], s['p'][v], s['t'][v], [s['skin'][v]])
b = np.array([beyond(s) for s in one]); b = b[np.isfinite(b)]; out['EEG beyond skin, first session'] = m.boot(b); print('\nEEG beyond skin', m.show(m.boot(b)), 'success at 48 people for lower bound > 0.05:', np.mean([(lambda a: a.mean() - 1.96 * a.std(ddof=1) / 48 ** .5 > .05)(b[rng.integers(0, len(b), 48)]) for _ in range(4000)]))
rise = np.array([np.nanmean(s['skin'][:K]) for s in P]); flat = rise < .05      # judged on the 10 unrated pulses only, so a device could do it
out['share of sessions with a flat skin signal'] = round(float(flat.mean()), 3); print('flat skin (first 10 pulses, mean rise below 0.05 uS):', out['share of sessions with a flat skin signal'])
for name, pick in (('flat skin', flat), ('normal skin', ~flat)):
    sub = [s for s, k in zip(P, pick) if k]
    for r in ('EEG', 'skin', R): out[f'{name}: {r}'] = m.boot(list(per_person(sub, r).values())); print(f'  {name:12s} {r:24s}', m.show(out[f'{name}: {r}']))
json.dump(out, open(T.HERE + '/results/fusion_design.json', 'w'), indent=1)
