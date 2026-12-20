"""Fill page.html with the saved results -> results/report.html. Wording lives in words.json; numbers come only from the result files."""
import json, os, sys
import model as m
HERE = os.path.dirname(os.path.abspath(__file__)); src = sys.argv[1] if len(sys.argv) > 1 else HERE + '/results'; out = sys.argv[2] if len(sys.argv) > 2 else HERE + '/results/report.html'
R = json.load(open(src + '/munich.json')); V = json.load(open(HERE + '/results/development.json')); P = json.load(open(HERE + '/results/posthoc.json')); W = json.load(open(HERE + '/words.json')); N = json.load(open(HERE + '/results/skin.json')); H, S = R['claims'], R['scores']
NOTE = [('H1', 'H1', 'Six sensors follow felt pain', 'Main claim. Link with the rating at equal laser strength.', .05), ('H2', 'H2', 'Six sensors are as good as 27', 'Six minus 27. May lose at most 0.03.', -.03), ('H3', 'H3', 'Lining up timing helps', 'Linear model with minus without it. The gain came from lining up the training labs, not from calibrating the new person.', 0),
        ('H4', 'H4', 'The transformer beats the simple model', 'Transformer minus linear model.', 0), ('H5', 'H5 own - shared', 'Your own data helps a month later', 'Own ratings added, minus the shared model.', 0)]
C = [dict(H[k], name=n, note=t, bar=b, ok=R['passed'][p]) for p, k, n, t, b in NOTE]
lo, hi = min(c['lo'] for c in C) - .03, max(c['hi'] for c in C) + .03
pc = lambda b: f"{100 * b['mean']:.0f}%"
B = [[f"{S['transformer']['mean']:.2f}", 'link with felt pain once laser strength is removed (0 = none, 1 = perfect)'], [pc(S['same-laser pairs']), 'of equal-strength pulse pairs: the more painful one ranked higher (chance is 50%)'], [pc(S['all pairs']), 'of all pulse pairs, laser strength included'], [f"{R['people']}", f"people, {R['sessions']} sessions, {R['scored_pulses']:,} scored pulses"]]
M = [dict(name=n, at=s or [], munich=S[n]['mean'], dev=V[n + ' | align']['r']['mean']) for n, s in m.SETS.items()]
trio = lambda a, b, c: [['Six EEG sensors', a], ['Finger skin sensor', b], ['Both together', c]]
SK = [dict(name=n, note=t, rows=[[k, v['mean'], v['lo'], v['hi']] for k, v in trio(*r)]) for n, t, r in (
    ('First test, 165 people', 'Where I noticed it', (P['transformer, timing: own'], P['skin 1-4 s'], P['EEG + skin 1-4 s'])),
    (f"New test, {N['cue']['people']} people", 'The one that decides', [N['cue']['scores'][k] for k in ('EEG', 'skin', 'both')]),
    (f"New back-up, {N['alert']['people']} people", 'People spoke early, which can disturb the skin', [N['alert']['scores'][k] for k in ('EEG', 'skin', 'both')]))]
CU = [[n] + [N['cue']['scores'][f'{e} effect on {k}']['mean'] for e in ('cue', 'laser')] for n, k in (('Their pain rating', 'rating'), ('Finger skin sensor', 'skin'), ('Brain score', 'EEG'))]
h = open(HERE + '/page.html').read(); fill = dict(W, TITLE=W['TITLE'], DEMO=json.load(open(HERE + '/results/demo.json')), CLAIMS=C, BIG=B, MAP=M, SKIN=SK, CUE=CU, LO=lo, HI=hi)
for k, v in fill.items():
    assert f'__{k}__' in h, k
    h = h.replace(f'__{k}__', v if isinstance(v, str) else json.dumps(v, separators=(',', ':')).replace('</', '<\\/'))
open(out, 'w').write(h); print(out, len(h))
