"""Live readout must equal the offline pipeline whatever the packet size, on one continuous simulated stream."""
import numpy as np, torch, model as m, net
from live import Readout
from signal_steps import pulse_wave, T0, T1
fs = 250; rng = np.random.default_rng(0); n = 25; X = np.cumsum(rng.normal(size=(6, fs * (n * 4 + 8))), 1) * .5; at = [fs * 4 * (i + 1) for i in range(n)]
Z = np.load('frozen/linear.npz'); T = Z['6 sensors|template']; S = torch.load('frozen/net.pt')
w = np.stack([pulse_wave(X[:, a + int(T0 * fs):a + int(T1 * fs)], fs) for a in at]).astype('f4'); w -= w.mean(1, keepdims=True); ref = net.apply(S, net.inputs(w, m.best_lag(m.unit(w[:m.K].mean(0)), T)))
for size in (1, 7, 25, 333):
    r = Readout(S, T, fs); out = []; i = 0; marks = list(at)
    while i < X.shape[1]:
        j = min(i + size, X.shape[1], marks[0] if marks else X.shape[1]); a = r.push(X[:, i:j]); i = j
        if a: out.append(a)
        if marks and i == marks[0]: r.mark_pulse(); marks.pop(0)
    d = max(abs(o['score'] - q) for o, q in zip(out[m.K:], ref[m.K:])); print('packet', size, 'answers', len(out), 'largest difference', d); assert len(out) == n and d < 1e-4
