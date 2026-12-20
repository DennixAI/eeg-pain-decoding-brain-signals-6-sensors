"""Training data: nine open laser-pain experiments (OpenNeuro). Trial matching checks are reused from experiments/02_pain. -> data/train.npz"""
import os, re, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '../experiments/02_pain')]
import prep as old
from signal_steps import pulse_wave, T0, T1
CH = old.COMMON + ['FP1', 'FP2']


def one(a):
    _, e, f = a
    s = int(re.search(r'sub-0*(\d+)_', f)[1]); g = old.load(f); k, why = old.align(e, s, g)
    if k is None: return e, s, why, None
    ch = old.chans(g); nb, nt, ne, fs = int(g('nbchan')), int(g('pnts')), int(g('trials')), float(g('srate'))
    X = np.fromfile(f[:-4] + '.fdt', '<f4')
    if X.size != nb * nt * ne: return e, s, 'size', None
    X = X.reshape(ne, nt, nb).transpose(0, 2, 1)
    # frontal sensors are only used for an eye-blink comparison; missing ones are stored as NaN
    X = np.stack([X[:, ch.index(c)] if c in ch else np.full((ne, nt), np.nan) for c in CH], 1).astype(float)
    i0 = int(round((T0 - float(g('xmin'))) * fs)); X = X[..., i0:i0 + int(round((T1 - T0) * fs))]
    assert i0 >= 0 and X.shape[-1] == int(round((T1 - T0) * fs))
    R, P = k.R.to_numpy(float), k.P.to_numpy(float)
    ok = np.isfinite(R) & (R >= 0) & (R <= 10) & (P > 0)
    X, k = X[ok], k[ok]
    if len(X) < 18: return e, s, 'few', None
    return e, s, 'ok', dict(wave=pulse_wave(X, fs).astype('f4'), ptp=np.ptp(X, -1).astype('f4'), y=k.R.to_numpy(float), power=k.P.to_numpy(float), trial=k.tr.to_numpy())


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(one, old.files(), chunksize=4))
    good = [r for r in res if r[3]]; n = [len(r[3]['y']) for r in good]
    np.savez(os.path.join(HERE, 'data/train.npz'), ch=CH, exp=np.repeat([r[0] for r in good], n), person=np.repeat([r[0] * 1000 + r[1] for r in good], n),
             **{k: np.concatenate([r[3][k] for r in good]) for k in ('wave', 'ptp', 'y', 'power', 'trial')})
    print('people', len(good), 'pulses', sum(n)); import collections; print(collections.Counter(r[2] for r in res))
