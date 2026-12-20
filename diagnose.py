"""Why is the score only modest? Architecture, training target or amount of data. Written AFTER the Munich test. -> diagnose.json

Every score is on the training experiments, with the tested lab held out. Munich is never scored here; it is only used as extra training data.
"""
import glob, json, os, sys, time
import numpy as np, torch, torch.nn as nn
import model as m, net

SMALL = net.Net                          # kept, because run() swaps net.Net for the design under test
GROUPS = [(2,), (4, 5), (6, 9), (7, 8)]; SEEDS = int(os.environ.get('SEEDS', 3)); IN = os.environ.get('IN', '/kaggle/input'); OUT = os.environ.get('OUT', '/kaggle/working')


class Transformer(nn.Module):
    def __init__(s, c, d, heads, layers):
        super().__init__(); s.conv = SMALL(c, d).conv; s.pos = nn.Parameter(torch.zeros(1, 19, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, .3, batch_first=True, norm_first=True), layers, enable_nested_tensor=False); s.out = nn.Sequential(nn.LayerNorm(d * 19), nn.Dropout(.4), nn.Linear(d * 19, 1))
    def forward(s, x): return s.out(s.enc(s.conv(x).transpose(1, 2) + s.pos).flatten(1))[:, 0]


class CNN(nn.Module):
    """The same convolutions, with two more convolutions instead of the transformer."""
    def __init__(s, c, d=32):
        super().__init__(); more = [l for _ in range(2) for l in (nn.Conv1d(d, d, 5, padding=2), nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(.3))]
        s.f = nn.Sequential(SMALL(c, d).conv, *more, nn.Flatten(), nn.Dropout(.4), nn.Linear(d * 19, 1))
    def forward(s, x): return s.f(x)[:, 0]


class EEGNet(nn.Module):
    """Lawhern et al. 2018, kernel lengths set for 1 s at 100 Hz."""
    def __init__(s, c, F=8, D=2):
        super().__init__(); q = F * D
        s.f = nn.Sequential(nn.Conv2d(1, F, (1, 51), padding=(0, 25), bias=False), nn.BatchNorm2d(F), nn.Conv2d(F, q, (c, 1), groups=F, bias=False), nn.BatchNorm2d(q), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(.25),
                            nn.Conv2d(q, q, (1, 9), padding=(0, 4), groups=q, bias=False), nn.Conv2d(q, q, 1, bias=False), nn.BatchNorm2d(q), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(.25), nn.Flatten(), nn.Linear(q * 6, 1))
    def forward(s, x): return s.f(x[:, None])[:, 0]


ARCH = dict(base=SMALL, big=lambda c: Transformer(c, 128, 8, 4), cnn=CNN, eegnet=EEGNet)


def load():
    D = dict(np.load(glob.glob(IN + '/**/train6.npz', recursive=True)[0])); cols = ('wave', 'y', 'person', 'exp', 'power', 'trial'); parts = [[D[k] for k in cols]]
    for i, p in enumerate(sorted(glob.glob(IN + '/**/eeg/sub-*.npz', recursive=True))):
        z = np.load(p); y = np.load(p.replace('/eeg/', '/labels/'))['rating'] / 10; l = z['level'].astype(float); ok = np.isfinite(y) & (y >= 0) & (y <= 10) & np.isfinite(l)
        if ok.sum() < 30: continue
        x = m.select(z['wave'], [str(c) for c in z['ch']], m.SETS['6 sensors']); n = ok.sum(); parts.append([x[ok], y[ok], np.full(n, 100000 + i), np.full(n, 10), l[ok], z['trial'][ok]])
    return {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(cols)}


def targets(D, B):
    """plain: rating minus the person's mean. beyond laser: laser strength and pulse number also removed. scaled: the same, then one spread per person."""
    T = {k: np.zeros(len(D['y'])) for k in ('plain', 'beyond laser', 'scaled')}
    for b in B:
        y = D['y'][b]; A = m.design(D['power'][b], D['trial'][b].astype(float)); r = y - A @ (np.linalg.pinv(A) @ y)
        T['plain'][b] = y - y.mean(); T['beyond laser'][b] = r; T['scaled'][b] = r / max(r.std(), .25)
    return T


def subset(person, exp, frac, rep):
    """Keep a share of the people in every experiment (nested: a smaller share is always part of a larger one)."""
    r = np.random.default_rng(100 + rep); keep = []
    for e in np.unique(exp): ids = r.permutation(np.unique(person[exp == e])); keep.append(ids[:max(2, round(frac * len(ids)))])
    return np.isin(person, np.concatenate(keep))


JOBS = [dict(name='base'), dict(name='beyond laser', target='beyond laser'), dict(name='scaled', target='scaled'), dict(name='big', arch='big'), dict(name='cnn', arch='cnn'), dict(name='eegnet', arch='eegnet'),
        dict(name='more data', munich=1), dict(name='more data + scaled', munich=1, target='scaled'), dict(name='more data + scaled + big', munich=1, target='scaled', arch='big'), dict(name='same labs', within=1)] + \
       [dict(name=f'{f} of people, draw {r}', frac=f, rep=r) for f in (.1, .25, .5) for r in (0, 1)]


def run(j, D, B, T, dev):
    x, y, pe, ex = D['wave'], T[j.get('target', 'plain')], D['person'], D['exp']; own = ex < 10; pred, lin = np.full(len(y), np.nan), np.full(len(y), np.nan); n = []
    if j.get('within'): ids = np.unique(pe[own]); f = dict(zip(ids, np.random.default_rng(0).permutation(len(ids)) % 5)); fold = np.array([f.get(p, -1) for p in pe]); folds = [fold == k for k in range(5)]
    else: folds = [np.isin(ex, G) for G in GROUPS]
    net.Net, keep = ARCH[j.get('arch', 'base')], net.Net
    try:
        for te in folds:
            tr = ~te & (own | bool(j.get('munich')))
            if 'frac' in j: i = np.flatnonzero(tr); tr = np.zeros(len(y), bool); tr[i[subset(pe[i], ex[i], j['frac'], j['rep'])]] = True
            mod = m.fit(x[tr], y[tr], pe[tr], ex[tr]); a, b = np.flatnonzero(tr), np.flatnonzero(te)
            S = [net.train(net.prepare(x[a], pe[a], mod), y[a], pe[a], s, dev)[0] for s in range(SEEDS)]; pred[b] = net.apply(S, net.prepare(x[b], pe[b], mod), dev); n.append(len(np.unique(pe[a])))
            for q in B:
                if te[q[0]]: lin[q] = m.predict(mod, x[q])
        size = sum(p.numel() for p in net.Net(x.shape[1]).parameters())
    finally: net.Net = keep
    O = [b for b in B if own[b[0]]]; sc = lambda p, g: [float(g(p, b[m.K:])) for b in O]
    r = lambda p, b: m.partial_r(p[b], D['y'][b], D['power'][b], D['trial'][b].astype(float)); pairs = lambda p, b: m.same_laser_auc(p[b], D['y'][b], D['power'][b])
    return dict(parameters=size, train_people=n, exp=[int(ex[b[0]]) for b in O], net=sc(pred, r), linear=sc(lin, r), net_pairs=sc(pred, pairs), linear_pairs=sc(lin, pairs))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'part':
        i = int(sys.argv[2]); D = load(); B = m.blocks(D['person']); T = targets(D, B); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('pulses', len(D['y']), 'Munich', (D['exp'] == 10).sum(), dev, flush=True); R = {}
        for j in JOBS[i::2][:int(os.environ.get('LIMIT', 99))]:
            t = time.time(); R[j['name']] = run(j, D, B, T, dev); json.dump(R, open(f'{OUT}/part{i}.json', 'w')); q = R[j['name']]; print(f"{j['name']:28s} net {np.nanmean(q['net']):.3f} linear {np.nanmean(q['linear']):.3f} params {q['parameters']} people {q['train_people']} {time.time() - t:.0f} s", flush=True)
    else:
        import subprocess
        P = [subprocess.Popen([sys.executable, __file__, 'part', str(i)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))) for i in (0, 1)]; codes = [p.wait() for p in P]; assert codes == [0, 0], codes
        json.dump({k: v for i in (0, 1) for k, v in json.load(open(f'{OUT}/part{i}.json')).items()}, open(OUT + '/diagnose.json', 'w'))
