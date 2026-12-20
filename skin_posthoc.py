"""After the test was opened: save its numbers (the first save crashed on a number format) and check slow drifts. Nothing here counts as a test. -> results/skin.json, skin_posthoc.json"""
import contextlib, io, json, numpy as np, skin_test as T, model as m
buf = io.StringIO()
with contextlib.redirect_stdout(buf): out = {s: T.test(s) for s in ('cue', 'alert')}
log = open(T.HERE + '/results/skin_log.txt').read().split('Traceback')[0].strip(); assert buf.getvalue().strip() == log, 'numbers differ from the log of the one test'
json.dump(out, open(T.HERE + '/results/skin.json', 'w'), indent=1, default=float); print('saved; identical to the log')
# Slow drift: if pain and signal only rise and fall together over minutes, the score should vanish once the neighbouring pulses are removed.
H = {}
for study in ('cue', 'alert'):
    R = {}
    for who, s in T.people(study).items():
        y = np.concatenate([np.load(f.replace('/eeg/', '/labels/'))['rating'] for f in s['files']]) / 10; y[(y < 0) | (y > 10)] = np.nan; g = T.signals(s); n = len(y)
        v = np.isfinite(y) & np.isfinite(s['level']) & np.isfinite(g['both']) & (np.arange(n) >= T.K); cell = s['level'] + (10 * s['cue'] if study == 'cue' else 0); t = s['trial'].astype(float); runs = [(s['run'] == r).astype(float) for r in np.unique(s['run'])[1:]]
        res = np.full(n, np.nan)                                    # rating with strength (and cue) averages removed
        for c in np.unique(cell[v]): i = v & (cell == c); res[i] = y[i] - y[i].mean()
        def near(a, k):                                             # mean of the k pulses before and k after, same run, without the pulse itself
            o = np.full(n, 0.)
            for i in range(n):
                j = [q for q in range(i - k, i + k + 1) if q != i and 0 <= q < n and s['run'][q] == s['run'][i] and np.isfinite(a[q])]; o[i] = np.mean(a[j]) if j else 0.
            return o
        sc = lambda a, extra=(): m.partial_r(a[v], y[v], cell[v], t[v], [e[v] for e in runs + list(extra)])
        for k in ('EEG', 'skin', 'both'):
            a = g[k]; R.setdefault(k, []).append(sc(a)); R.setdefault(k + ', drift removed', []).append(sc(a, [near(res, 3), t ** 2]))
        nxt = np.full(n, np.nan); nxt[:-1] = np.where(s['run'][1:] == s['run'][:-1], res[1:], np.nan); w = v & np.isfinite(nxt)
        R.setdefault('EEG against the NEXT pulse\'s rating', []).append(m.partial_r(g['EEG'][w], nxt[w], cell[w], t[w], [e[w] for e in runs]))
    H[study] = {k: m.boot(a) for k, a in R.items()}; print(study); [print(f'  {k:38s}', m.show(b)) for k, b in H[study].items()]
json.dump(H, open(T.HERE + '/results/skin_posthoc.json', 'w'), indent=1)
