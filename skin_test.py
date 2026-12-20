"""The one test of EEG + skin on new people (PROTOCOL_SKIN.md). Refuses to open ratings unless everything is committed, and refuses to run twice.

usage: skin_test.py quality      signals only, no ratings opened
       skin_test.py open         the test
       skin_test.py rehearse     same code on Munich session 1, which is already open
"""
import glob, json, os, subprocess, sys
import numpy as np, torch, model as m, net
from munich_test import load_model, HERE, REFUSE
DATA = HERE + '/data/skin'; S6 = m.SETS['6 sensors']; K = m.K; FLAT = .05
F = load_model('6 sensors'); NETS = torch.load(HERE + '/frozen/net.pt')


def scale(a):
    """Divide by the spread of all pulses so far (this one included). No ratings, nothing from the future."""
    out = np.full(len(a), np.nan)
    for i in range(K, len(a)):
        h = a[:i + 1]; h = h[np.isfinite(h)]
        if len(h) >= 5 and np.isfinite(a[i]): out[i] = a[i] / (h.std() + 1e-9)
    return out


def join(files):
    """One person's runs in order -> one long recording. Pulse number restarts in every run and the run is remembered."""
    Z = [np.load(f) for f in files]; ch = [str(c) for c in Z[0]['ch']]; assert all([str(c) for c in z['ch']] == ch for z in Z)
    d = {k: np.concatenate([z[k] for z in Z]) for k in ('wave', 'ptp', 'skin', 'level', 'cue', 'reaction', 'trial') if k in Z[0]}
    return dict(d, ch=ch, run=np.concatenate([[i] * len(z['level']) for i, z in enumerate(Z)]), files=files)


def people(study):
    if study == 'munich':
        P = {os.path.basename(f).split('_')[0]: join([f]) for f in sorted(glob.glob(HERE + '/data/munich/eeg/*ses-1*.npz'))}
        for s in P.values(): s['cue'] = s['reaction'] = np.full(len(s['level']), np.nan)
        return P
    G = {}
    for f in sorted(glob.glob(f'{DATA}/eeg/{study}_*.npz')): G.setdefault(os.path.basename(f).split('_')[1], []).append(f)
    return {k: join(v) for k, v in G.items()}


def signals(s):
    """Everything the device would output, before any rating is read."""
    x = m.select(s['wave'], s['ch'], S6); lag = m.best_lag(m.unit(x[:K].mean(0)), F['template']); k = s['skin']
    q = np.asarray(net.apply(NETS, net.inputs(x, lag)), float); skin = k[:, 20:50].max(1) - k[:, :10].mean(1); ok = np.ptp(x, -1).max(1) <= REFUSE
    return dict(EEG=q, skin=skin, both=scale(q) + scale(skin), linear=m.predict(F, x, lag), lag=lag, ok=ok, flat=bool(np.nanmean(skin[:K]) < FLAT), blink=np.log(s['ptp'][:, [s['ch'].index('FP1'), s['ch'].index('FP2')]].mean(1) + 1e-6), x=x)


def quality(study):
    P = people(study); Q = {k: signals(s) for k, s in P.items()}; w = np.mean([q['x'].mean(0) for q in Q.values()], 0)[1]; t = lambda i: i / 100 - .2; lag = [q['lag'] for q in Q.values()]
    print(f"\n{study}: people {len(P)}, pulses {sum(len(s['level']) for s in P.values())} (per person {min(len(s['level']) for s in P.values())}-{max(len(s['level']) for s in P.values())}), strength unknown {sum(int(np.isnan(s['level']).sum()) for s in P.values())}, skin missing {sum(int(np.isnan(q['skin']).sum()) for q in Q.values())}")
    print('  average at Cz: low %.1f uV at %.2f s, high %.1f uV at %.2f s' % (w[35:60].min(), t(35 + w[35:60].argmin()), w[35:80].max(), t(35 + w[35:80].argmax())), '| timing shift median', np.median(lag) * 10, 'ms, at the limit', np.mean(np.abs(lag) == m.MAXLAG).round(2))
    print('  refused pulses %.3f' % np.mean(np.concatenate([~q['ok'] for q in Q.values()])), '| flat skin: %.0f%%' % (100 * np.mean([q['flat'] for q in Q.values()])), '| median skin rise %.3f uS' % np.median([np.nanmean(q['skin']) for q in Q.values()]), '| dead six-sensor channels', [k for k, q in Q.items() if (q['x'].std((0, 2)) < .05).any()], '| reaction time median', np.nanmedian(np.concatenate([s['reaction'] for s in P.values()])).round(2) if study == 'alert' else 'n/a')


def test(study):
    P = people(study); rng = np.random.default_rng(0); rows, effect = {}, []
    for who, s in P.items():
        y = np.concatenate([np.load(f.replace('/eeg/', '/labels/'))['rating'] for f in s['files']]) / 10; assert len(y) == len(s['level']); y[(y < 0) | (y > 10)] = np.nan
        g = signals(s); both_ok = np.isfinite(y) & np.isfinite(s['level']) & np.isfinite(g['both']); v = both_ok & (np.arange(len(y)) >= K)      # the same pulses for every score
        if v.sum() < 20: print('too few pulses', who, int(v.sum())); continue
        cell = s['level'] + (10 * s['cue'] if study == 'cue' else 0); t = s['trial'].astype(float); runs = [(s['run'] == r).astype(float) for r in np.unique(s['run'])[1:]]
        r = lambda a, extra=(), w=v, yy=y: m.partial_r(a[w], yy[w], cell[w], t[w], [e[w] for e in runs + list(extra)]); pair = lambda a: m.same_laser_auc(a[v], y[v], cell[v])
        R = {k: r(g[k]) for k in ('EEG', 'skin', 'both', 'linear')} | {f'{k}: equal pairs': pair(g[k]) for k in ('EEG', 'skin', 'both')}
        R |= {'EEG beyond skin': r(g['EEG'], [g['skin']]), 'skin beyond EEG': r(g['skin'], [g['EEG']]), 'EEG beyond blinks': r(g['EEG'], [g['blink']]), 'EEG accepted only': r(g['EEG'], w=v & g['ok']), 'flat': g['flat'], 'n': int(v.sum())}
        if study == 'cue': R['EEG, cue not removed'] = m.partial_r(g['EEG'][v], y[v], s['level'][v], t[v], [e[v] for e in runs])
        if study == 'alert':
            rt = np.where((s['reaction'] > .1) & (s['reaction'] < 3), s['reaction'], np.nan); lr = np.log(rt); w = v & np.isfinite(rt)
            R |= {'reaction time alone (fast = high)': r(-lr, w=w), 'EEG, same pulses': r(g['EEG'], w=w), 'EEG beyond reaction time': r(g['EEG'], [lr], w=w), 'skin beyond reaction time': r(g['skin'], [lr], w=w), 'both beyond reaction time': r(g['both'], [lr], w=w)}
        sh = {k: [] for k in ('EEG', 'both')}
        for _ in range(20):
            ys = y.copy()
            for c in np.unique(cell[v]): i = np.flatnonzero(v & (cell == c)); ys[i] = y[rng.permutation(i)]
            for k in sh: sh[k].append(r(g[k], yy=ys))
        R |= {f'{k}, ratings shuffled': np.nanmean(a) for k, a in sh.items()}
        if study == 'cue':      # in units of each person's own pulse-to-pulse spread: what does the cue move, and what does the laser move?
            for k, a in (('rating', y), ('EEG', g['EEG']), ('skin', g['skin'])):
                a = a / a[v].std(); mean = lambda l, c: a[v & (s['level'] == l) & (s['cue'] == c)].mean(); R[f'cue effect on {k}'] = ((mean(1, 1) - mean(1, 0)) + (mean(2, 1) - mean(2, 0))) / 2; R[f'laser effect on {k}'] = ((mean(2, 0) - mean(1, 0)) + (mean(2, 1) - mean(1, 1))) / 2
        rows[who] = R
    C = {k: np.array([R[k] for R in rows.values()], float) for k in next(iter(rows.values()))}; B = {k: m.boot(a) for k, a in C.items() if k not in ('flat', 'n')}
    flat = C['flat'] > 0; B |= {'both - EEG': m.boot(C['both'] - C['EEG']), 'both - skin': m.boot(C['both'] - C['skin']), 'EEG - skin': m.boot(C['EEG'] - C['skin'])}
    for n, w in (('flat skin', flat), ('working skin', ~flat)):
        if w.sum() >= 5: B |= {f'{n}: {k}': m.boot(C[k][w]) for k in ('EEG', 'skin', 'both')} | {f'{n}: both - skin': m.boot((C['both'] - C['skin'])[w])}
    V = {'S1': B['EEG']['mean'] >= .10 and B['EEG']['lo'] > .05, 'S2': B['EEG beyond skin']['lo'] > .05, 'S3': B['both - EEG']['lo'] > 0, 'S4': B['both - skin']['lo'] > 0}
    print(f'\n{study}: people {len(rows)}, scored pulses {int(C["n"].sum())}, flat skin {int(flat.sum())}, people above zero (EEG) {np.mean(C["EEG"] > 0):.0%}'); print('  ', {k: 'PASS' if a else 'miss' for k, a in V.items()}); [print(f'  {k:36s}', m.show(a)) for k, a in B.items()]
    return dict(people=len(rows), scored_pulses=int(C['n'].sum()), flat_skin=int(flat.sum()), people_above_zero=round(float(np.mean(C['EEG'] > 0)), 3), passed={k: bool(a) for k, a in V.items()}, scores=B, per_person=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'quality': [quality(s) for s in ('cue', 'alert')]
    elif sys.argv[1] == 'rehearse': test('munich')
    elif sys.argv[1] == 'open':
        flag = HERE + '/results/SKIN_OPENED'; git = lambda *a: subprocess.run(['git', '-C', HERE, *a], capture_output=True, text=True, check=True).stdout
        mine = ['PROTOCOL_SKIN.md', 'skin_test.py', 'skin_extract.py', 'skin_index.json', 'signal_steps.py', 'model.py', 'net.py', 'munich_test.py', 'munich_extract.py', 'frozen']
        dirty = git('status', '--porcelain', '--untracked-files=all', '--', *mine); assert not dirty, 'commit first:\n' + dirty; assert all(git('ls-files', '--', f) for f in mine); assert not os.path.exists(flag), 'already opened'
        open(flag, 'w').write(git('rev-parse', 'HEAD')); out = {s: test(s) for s in ('cue', 'alert')}; json.dump(out, open(HERE + '/results/skin.json', 'w'), indent=1, default=float)
