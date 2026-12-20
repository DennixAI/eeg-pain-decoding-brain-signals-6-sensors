"""Live readout: push samples as they arrive, mark each pulse, get an answer 1.5 s later. Same maths as the offline test."""
import time
import numpy as np, torch, model as m, net
from signal_steps import pulse_wave, T0, T1

NAMES = m.SETS['6 sensors']; REFUSE = 150.


class Readout:
    def __init__(s, states, template, fs):
        s.fs, s.template = fs, template; s.nets = []
        for w in states: n = net.Net(6); n.load_state_dict(w); n.eval(); s.nets.append(n)
        s.buf = np.zeros((6, int(round((T1 - T0) * fs)))); s.due = None; s.first, s.past, s.cal = [], [], None

    def mark_pulse(s): s.due = int(round(T1 * s.fs))

    def push(s, x):
        """x: (6 sensors, new samples) in uV. Returns None, or a dict 1.5 s after a pulse."""
        out = None
        for part in ([x] if s.due is None or x.shape[1] <= s.due else [x[:, :s.due], x[:, s.due:]]):
            s.buf = np.concatenate([s.buf, part], 1)[:, -s.buf.shape[1]:]
            if s.due is not None:
                s.due -= part.shape[1]
                if s.due == 0: s.due = None; out = s.answer()
        return out

    def answer(s):
        t = time.perf_counter(); w = pulse_wave(s.buf, s.fs).astype('f4'); w = w - w.mean(0)
        if np.ptp(w, -1).max() > REFUSE: state = 'not sure'
        else: state = 'ok'
        if len(s.first) < m.K:
            s.first.append(w); state = f'calibrating {len(s.first)}/{m.K}'
            if len(s.first) == m.K:
                F = np.stack(s.first); lag = m.best_lag(m.unit(F.mean(0)), s.template); f = m.shift(F, lag)[..., 20:]; s.cal = lag, f.mean(0), np.sqrt(f.var(0).mean()) + 1e-6
            return dict(state=state, ms=1000 * (time.perf_counter() - t))
        lag, mu, sd = s.cal; x = torch.tensor(((m.shift(w, lag)[..., 20:] - mu) / sd)[None], dtype=torch.float32)
        with torch.no_grad(): score = float(np.mean([n(x).item() for n in s.nets]))
        rank = float(np.mean(np.array(s.past) < score)) if len(s.past) >= 5 else None
        if state == 'ok': s.past.append(score)
        return dict(state=state, score=score, rank=rank, shift_ms=lag * 10, ms=1000 * (time.perf_counter() - t))
