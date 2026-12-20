"""One function turns a pulse into model input. Training, the Munich test and the live demo all call it.

Input: the buffer from 1.0 s before to 1.5 s after a pulse. Nothing later is used, so an answer is ready 1.5 s after the pulse.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

T0, T1, OUT = -1.0, 1.5, 100            # buffer start/end in s; output rate in Hz
N = int(round((1.2) * OUT))             # 120 samples, -0.2 .. 1.0 s


def pulse_wave(x, fs):
    """x: (..., samples) covering T0..T1 at rate fs, in uV. Returns (..., 120) at 100 Hz, 1-30 Hz, baseline -0.5..0 s removed."""
    t = T0 + np.arange(x.shape[-1]) / fs
    y = sosfiltfilt(butter(4, [1, 30], 'band', fs=fs, output='sos'), x - x.mean(-1, keepdims=True), axis=-1)
    y = y - y[..., (t >= -.5) & (t < 0)].mean(-1, keepdims=True)
    edge = -0.2 + np.arange(N + 1) / OUT
    return np.stack([y[..., (t >= a - 1e-9) & (t < b - 1e-9)].mean(-1) for a, b in zip(edge[:-1], edge[1:])], -1)
