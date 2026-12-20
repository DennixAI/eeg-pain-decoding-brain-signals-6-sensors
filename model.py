"""The whole model: line up the timing from 10 unrated pulses, scale, then ridge regression."""
import numpy as np

K = 10                                   # unrated calibration pulses; they are never scored
MAXLAG = 12                              # timing search, +-120 ms in 10 ms steps
WELL_TIMED = (1, 3, 7, 8, 9)             # training experiments whose triggers agree; they set the reference waveform
GROUPS = [(1,), (2,), (3,), (4, 5), (6, 9), (7, 8)]   # experiments that share a lab stay together
SETS = {
    '27 electrodes': None,
    '6 sensors': ['FZ', 'CZ', 'PZ', 'OZ', 'T7', 'T8'],      # main setup, chosen on the training experiments
    '6 central': ['FZ', 'C3', 'CZ', 'C4', 'CP1', 'CP2'],
    '3 (Cz, T7, T8)': ['CZ', 'T7', 'T8'],
    '3 midline': ['FZ', 'CZ', 'PZ'],
    '2 (Cz, Pz)': ['CZ', 'PZ'],
    '6 back': ['P3', 'PZ', 'P4', 'O1', 'OZ', 'O2'],
    '6 spread': ['F3', 'F4', 'C3', 'C4', 'P3', 'P4'],
    '6 sides': ['F7', 'F8', 'T7', 'T8', 'P7', 'P8'],
}


def unit(m): return m / (np.linalg.norm(m) + 1e-9)


def shift(w, k):
    if k == 0: return w
    if k > 0: return np.concatenate([w[..., k:], np.repeat(w[..., -1:], k, -1)], -1)
    return np.concatenate([np.repeat(w[..., :1], -k, -1), w[..., :k]], -1)


def best_lag(mean_wave, template):
    return int(np.argmax([(shift(mean_wave, k) * template).sum() for k in range(-MAXLAG, MAXLAG + 1)])) - MAXLAG


def select(wave, channels, names):
    """Pick electrodes and re-reference them to their own average, so the lab's original reference does not matter."""
    x = wave[:, [channels.index(c) for c in names]]
    return x - x.mean(1, keepdims=True)


def features(x, lag):
    """x: one person's pulses in order. 20 bins of 50 ms per electrode; offset and one overall gain come from the first K pulses."""
    f = shift(x, lag)[..., 20:].reshape(len(x), x.shape[1], 20, 5).mean(-1).reshape(len(x), -1)
    return (f - f[:K].mean(0)) / (np.sqrt(f[:K].var(0).mean()) + 1e-6)


def blocks(person):
    """Indices of each person's pulses (the arrays are stored person by person, in pulse order)."""
    return [np.flatnonzero(person == p) for p in dict.fromkeys(person.tolist())]


def fit(x, y, person, exp, align=True):
    """Train on (pulses, electrodes, 120). Returns a small dict that can be saved."""
    B = blocks(person); e = [exp[b[0]] for b in B]; M = [unit(x[b[:K]].mean(0)) for b in B]
    T = np.mean([m for m, i in zip(M, e) if i in WELL_TIMED], 0); lag = [0] * len(B)
    if align:
        for _ in range(3):
            lag = [best_lag(m, T) for m in M]; T = np.mean([shift(m, k) for m, k in zip(M, lag)], 0)
    F = np.concatenate([features(x[b], k) for b, k in zip(B, lag)]).astype(float); order = np.concatenate(B)
    Y = np.concatenate([y[b] - y[b].mean() for b in B]); g = person[order]
    # penalty chosen by 4-fold cross-validation over training people
    people = np.unique(g); fold = dict(zip(people, np.random.default_rng(0).permutation(len(people)) % 4)); fold = np.array([fold[i] for i in g])
    grid = 10. ** np.arange(1, 8); err = np.zeros(len(grid))
    for i in range(4):
        a, v = fold != i, fold == i
        err += [((Y[v] - F[v] @ w) ** 2).sum() for w in ridge(F[a], Y[a], grid)]
    pen = grid[err.argmin()]
    return dict(w=ridge(F, Y, [pen])[0], template=T, penalty=pen, align=align)


def ridge(F, Y, grid):
    v, Q = np.linalg.eigh(F.T @ F); q = Q.T @ (F.T @ Y); v = np.maximum(v, 0)
    return [Q @ (q / (v + a)) for a in grid]


def predict(m, x, lag=None):
    """One person's pulses in order -> score per pulse (relative, not an absolute pain rating)."""
    if lag is None: lag = best_lag(unit(x[:K].mean(0)), m['template']) if m['align'] else 0
    return features(x, lag) @ m['w']


def personalise(m, x, y, strength, lag=None):
    """Nudge the shared weights towards one person, using that person's own RATED pulses (ratings on a 0-10 scale). Larger strength = smaller nudge."""
    if lag is None: lag = best_lag(unit(x[:K].mean(0)), m['template']) if m['align'] else 0
    ok = np.isfinite(y); F = features(x, lag)[ok]; F = F - F.mean(0); e = y[ok] - y[ok].mean() - F @ m['w']
    return dict(m, w=m['w'] + F.T @ np.linalg.solve(F @ F.T + strength * np.eye(len(F)), e))


# ---------------------------------------------------------------- scoring

def design(power, trial, extra=()):
    u = np.unique(power); c = [np.ones(len(power)), trial - trial.mean()]
    c += [(power == p).astype(float) for p in u[1:]] if len(u) <= 4 else [power - power.mean(), (power - power.mean()) ** 2]
    return np.stack(c + list(extra), 1)


def partial_r(pred, y, power, trial, extra=()):
    """Correlation of prediction and rating after removing laser power and pulse number from both."""
    ok = np.isfinite(pred) & np.isfinite(y)
    for e in extra: ok = ok & np.isfinite(e)
    pred, y, power, trial = pred[ok], y[ok], power[ok], trial[ok]
    if len(y) < 8 or y.std() == 0: return np.nan
    D = design(power, trial, [e[ok] for e in extra])
    if len(y) - np.linalg.matrix_rank(D) < 3: return np.nan
    P = np.linalg.pinv(D); a = y - D @ (P @ y); b = pred - D @ (P @ pred)
    return np.nan if a.std() < 1e-9 or b.std() < 1e-12 else float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def auc(high, s):
    from scipy.stats import rankdata
    n1 = high.sum(); n0 = len(high) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(s)[high].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def same_laser_auc(pred, y, power):
    """Of two pulses with the SAME laser power and different ratings: how often is the more painful one ranked higher? Ties in rating are not used."""
    win = tot = 0
    for p in np.unique(power):
        k = np.flatnonzero(power == p); dy = y[k][:, None] - y[k][None]; dp = pred[k][:, None] - pred[k][None]
        m = dy > 0; win += (dp[m] > 0).sum() + .5 * (dp[m] == 0).sum(); tot += m.sum()
    return win / tot if tot >= 10 else np.nan


def boot(v, n=5000, seed=1):
    """Mean over people and 95% interval from resampling people."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]; r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return dict(mean=round(float(v.mean()), 4), lo=round(float(np.percentile(m, 2.5)), 4), hi=round(float(np.percentile(m, 97.5)), 4), n=len(v))


def show(b): return f"{b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}] n={b['n']}"
