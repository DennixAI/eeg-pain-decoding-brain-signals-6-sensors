"""The one test on Munich. Refuses to run unless PROTOCOL.md, the code and the frozen weights are committed, and refuses to run twice.

usage: munich_test.py quality      signals only, no ratings opened
       munich_test.py open         the test
"""
import glob, json, os, subprocess, sys
import numpy as np, model as m
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('MUNICH', HERE + '/data/munich'); RES = os.environ.get('MUNICH_OUT', HERE + '/results')
S6 = m.SETS['6 sensors']; REFUSE = 150.


def load_model(name):
    Z = np.load(HERE + '/frozen/linear.npz'); f = {k.split('|')[1]: Z[k] for k in Z.files if k.startswith(name + '|')}
    return dict(f, align=bool(f['align']))


def sessions(names27):
    out = []
    for p in sorted(glob.glob(DATA + '/eeg/*.npz')):
        z = np.load(p); stem = os.path.basename(p)[:-4]; ch = [str(c) for c in z['ch']]
        if set(names27) | {'FP1', 'FP2'} <= set(ch): out.append(dict(stem=stem, person=stem.split('_')[0], ses=stem.split('_')[1], ch=ch, **{k: z[k] for k in ('wave', 'ptp', 'skin', 'level', 'trial')}))
        else: print('missing sensor, dropped:', stem, set(names27) - set(ch))
    return out


def quality(S):
    f = load_model('6 sensors'); lag, ref, w = [], [], []
    for s in S:
        x = m.select(s['wave'], s['ch'], S6); lag.append(m.best_lag(m.unit(x[:m.K].mean(0)), f['template'])); ref.append((np.ptp(x, -1).max(1) > REFUSE).mean()); w.append(x.mean(0))
    G = np.mean(w, 0); t = np.arange(120) / 100 - .2; cz = G[S6.index('CZ')]
    print('people', len({s['person'] for s in S}), 'sessions', len(S), 'pulses', sum(len(s['level']) for s in S), 'unknown level', sum(int(np.isnan(s['level']).sum()) for s in S))
    print('average at Cz: low %.1f uV at %.2f s, high %.1f uV at %.2f s' % (cz[35:60].min(), t[35 + cz[35:60].argmin()], cz[35:80].max(), t[35 + cz[35:80].argmax()]))
    print('timing shift (10 ms steps): median', np.median(lag), 'quartiles', np.percentile(lag, [25, 75]), 'at the limit', np.mean(np.abs(lag) == m.MAXLAG).round(3)); print('refused pulses', np.mean(ref).round(3))


def test(S):
    import torch, net
    F = {n: load_model(n) for n in m.SETS}; F['6 sensors, no timing'] = load_model('6 sensors no timing'); n27 = [str(c) for c in np.load(HERE + '/frozen/linear.npz')['channels27']]; nets = torch.load(HERE + '/frozen/net.pt')
    rng = np.random.default_rng(0); rows, cache, trace = [], {}, {}
    for s in S:
        y = np.load(f"{DATA}/labels/{s['stem']}.npz")['rating'] / 10; assert len(y) == len(s['level']); y[(y < 0) | (y > 10)] = np.nan
        p, t = s['level'].astype(float), s['trial'].astype(float); v = np.arange(len(y)) >= m.K; v &= np.isfinite(y) & np.isfinite(p)
        if v.sum() < 20: print('too few pulses', s['stem']); continue
        x = m.select(s['wave'], s['ch'], S6); cache[s['person'], s['ses']] = (x, y, p, t, v); r = dict(person=s['person'], ses=s['ses'], n=int(v.sum()))
        score = lambda q, extra=(), w=v: m.partial_r(q[w], y[w], p[w], t[w], [e[w] for e in extra])
        pred = {n: m.predict(f, m.select(s['wave'], s['ch'], S6 if n.startswith('6 sensors') else m.SETS[n] or n27)) for n, f in F.items()}; r |= {n: score(a) for n, a in pred.items()}
        lag = m.best_lag(m.unit(x[:m.K].mean(0)), F['6 sensors']['template']); q = net.apply(nets, net.inputs(x, lag)); r['transformer'] = score(q)     # q: the main model, used for every control below
        sh = []
        for _ in range(20):
            ys = y.copy()
            for l in np.unique(p[v]): k = np.flatnonzero(v & (p == l)); ys[k] = y[rng.permutation(k)]
            sh.append(m.partial_r(q[v], ys[v], p[v], t[v]))
        r['shuffled'] = np.mean(sh)
        blink = np.log(s['ptp'][:, [s['ch'].index('FP1'), s['ch'].index('FP2')]].mean(1) + 1e-6); skin = s['skin'][:, 20:90].max(1) - s['skin'][:, :10].mean(1)
        r['beyond blinks'] = score(q, [blink]); r['skin alone'] = score(skin); r['beyond skin'] = score(q, [skin]); r['same-laser pairs'] = m.same_laser_auc(q[v], y[v], p[v])
        r['all pairs'] = m.same_laser_auc(q[v], y[v], np.zeros(v.sum())); r['rating vs laser'] = np.corrcoef(p[v], y[v])[0, 1] if y[v].std() else np.nan; r['score vs laser'] = np.corrcoef(p[v], q[v])[0, 1]
        ok = np.ptp(x, -1).max(1) <= REFUSE; r['refused'] = 1 - ok[v].mean(); r['accepted only'] = score(q, w=v & ok); r['lag'] = lag; trace[s['stem']] = dict(pred=q, y=y, level=p, ok=ok); rows.append(r)
    both = sorted({a for a, b in cache if b == 'ses-1'} & {a for a, b in cache if b == 'ses-2'}); f = F['6 sensors']; P = []
    for i, a in enumerate(both):
        x, y, p, t, v = cache[a, 'ses-2']; sc = lambda g: m.partial_r(m.predict(g, x)[v], y[v], p[v], t[v]); mine, other = (cache[b, 'ses-1'] for b in (a, both[(i + 1) % len(both)]))
        P.append([sc(f), sc(m.personalise(f, mine[0], mine[1], 1000.)), sc(m.personalise(f, other[0], other[1], 1000.))])
    P = np.array(P); ids = sorted({r['person'] for r in rows}); C = {k: np.array([np.nanmean([r[k] for r in rows if r['person'] == a] + [np.nan]) if any(np.isfinite(r[k]) for r in rows if r['person'] == a) else np.nan for a in ids]) for k in rows[0] if k not in ('person', 'ses')}
    M = {k: m.boot(a) for k, a in C.items()}; d = lambda a, b: m.boot(C[a] - C[b]); s1, s2 = (np.array([next((r['transformer'] for r in rows if r['person'] == a and r['ses'] == q), np.nan) for a in ids]) for q in ('ses-1', 'ses-2')); g = np.isfinite(s1 + s2)
    H = {'H1': M['transformer'], 'H2': d('6 sensors', '27 electrodes'), 'H3': d('6 sensors', '6 sensors, no timing'), 'H4': d('transformer', '6 sensors'), 'H5 own - shared': m.boot(P[:, 1] - P[:, 0]), 'H5 own - other': m.boot(P[:, 1] - P[:, 2])}
    V = {'H1': H['H1']['mean'] >= .10 and H['H1']['lo'] > .05, 'H2': H['H2']['lo'] > -.03, 'H3': H['H3']['lo'] > 0, 'H4': H['H4']['lo'] > 0, 'H5': H['H5 own - shared']['lo'] > 0 and H['H5 own - other']['lo'] > 0}
    out = dict(people=len(ids), sessions=len(rows), scored_pulses=sum(r['n'] for r in rows), claims=H, passed={k: bool(a) for k, a in V.items()}, scores=M, session1=m.boot(s1), session2=m.boot(s2), session1_vs_session2_r=round(float(np.corrcoef(s1[g], s2[g])[0, 1]), 3), people_positive=round(float((C['transformer'] > 0).mean()), 3), second_session=dict(shared=m.boot(P[:, 0]), own=m.boot(P[:, 1]), someone_else=m.boot(P[:, 2])))
    os.makedirs(RES, exist_ok=True); json.dump(out, open(RES + '/munich.json', 'w'), indent=1); json.dump(rows, open(RES + '/munich_sessions.json', 'w')); np.savez(DATA + '/trace.npz', **{f'{a}|{k}': v for a, t in trace.items() for k, v in t.items()})
    print('people', len(ids), 'sessions', len(rows)); [print(k, 'PASS' if V[k.split()[0]] else 'fail', m.show(a)) for k, a in H.items()]; [print(f'  {k:22s}', m.show(a)) for k, a in M.items()]; print({k: v for k, v in out.items() if k not in ('claims', 'scores')})


if __name__ == '__main__':
    n27 = [str(c) for c in np.load(HERE + '/frozen/linear.npz')['channels27']]; S = sessions(n27)
    if sys.argv[1] == 'quality': quality(S)
    elif 'MUNICH' in os.environ: test(S)                      # rehearsal on stand-in data
    else:
        flag = HERE + '/results/MUNICH_OPENED'; dirty = subprocess.run(['git', '-C', HERE, 'status', '--porcelain', '--untracked-files=all', '--', '*.py', 'PROTOCOL.md', 'frozen'], capture_output=True, text=True, check=True).stdout
        assert not dirty, 'commit first:\n' + dirty; assert not os.path.exists(flag), 'Munich was already opened'
        open(flag, 'w').write(subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout); test(S)
