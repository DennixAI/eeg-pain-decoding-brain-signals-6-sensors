"""Runs on Kaggle (CPU). Streams the two EEG + skin pain studies from OSF one recording at a time and keeps only the seconds around each laser pulse.

Signals go to eeg/, ratings to labels/, so signal quality can be checked before any rating is opened. Same processing as munich_extract.py.
usage: skin_extract.py [--only cue_vp01_run-1,alert_vp40_run-1] [--workers 3]
"""
import argparse, json, os, re, shutil, socket, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from munich_extract import fetch
from signal_steps import pulse_wave, T0, T1
OUT, TMP = '/kaggle/working', '/tmp/skin'
KIND = {'INT_16': '<i2', 'INT_32': '<i4', 'IEEE_FLOAT_32': '<f4'}
# cue study: S1 low/expect low, S2 high/expect low, S3 high/expect high, S4 low/expect high -> (strength, cue)
CUE = {1: (1, 0), 2: (2, 0), 3: (2, 1), 4: (1, 1)}


def read(path): return open(path, encoding='utf-8', errors='replace').read()


def pulses(vmrk, study):
    """Marker file -> one row per laser pulse: sample, strength, cue (0/1, nan if none), reaction time in s, delay until the rating was typed, rating."""
    M = sorted([(int(p), a, d.strip()) for a, d, p in re.findall(r'^Mk\d+=([^,]*),([^,]*),(\d+)', vmrk, re.M)], key=lambda q: q[0]); out = []; code = None
    for sample, typ, txt in M:
        v = txt.replace(' ', '')
        if typ == 'Stimulus' and v in ('S1', 'S2', 'S3', 'S4'): code = int(v[1])
        elif typ == 'Laser':
            s, c = (CUE[code] if study == 'cue' else (code, np.nan)) if code else (np.nan, np.nan); out.append([sample - 1, s, c, np.nan, np.nan, np.nan]); code = None
        elif out and v == 'T3' and np.isnan(out[-1][3]): out[-1][3] = (sample - 1 - out[-1][0]) / 1000
        elif out and typ == 'Comment' and re.fullmatch(r'\d+([.,]\d+)?', v) and np.isnan(out[-1][5]): out[-1][4] = (sample - 1 - out[-1][0]) / 1000; out[-1][5] = float(v.replace(',', '.'))
    return np.array(out, float)


def session(folder, stem):
    h = read(f'{folder}/vhdr'); assert 'MULTIPLEXED' in h and re.search(r'SamplingInterval=1000\b', h), 'unexpected format'
    kind = KIND[re.search(r'BinaryFormat=(\w+)', h)[1]]; n = int(re.search(r'NumberOfChannels=(\d+)', h)[1]); info = h.split('[Channel Infos]')[1].split('\n[')[0]
    ch = [(q[1].upper(), float(q[2] or 1), q[3].strip()) for q in re.finditer(r'^Ch\d+=([^,\n]+),[^,\n]*,([\d.Ee+-]*),?([^\n\r,]*)', info, re.M)]; assert len(ch) == n, (len(ch), n)
    X = np.memmap(f'{folder}/eeg', kind, 'r').reshape(-1, n); P = pulses(read(f'{folder}/vmrk'), stem.split('_')[0]); names = [c[0] for c in ch]; gain = np.array([c[1] for c in ch])
    gsr = next(i for i, c in enumerate(names) if c.startswith('GSR')); eeg = [i for i, c in enumerate(names) if i != gsr and c not in ('NE', 'MA', 'EXT', 'ECG', 'LE', 'RE')]
    a, b = int(T0 * 1000), int(T1 * 1000); ok = (P[:, 0] + a >= 0) & (P[:, 0] + b <= len(X)); kept = np.flatnonzero(ok); P = P[ok]; wave, ptp, skin = [], [], []
    for s in P[:, 0].astype(int):
        x = (np.asarray(X[s + a:s + b], float) * gain)[:, eeg].T; wave.append(pulse_wave(x, 1000.)); ptp.append(np.ptp(x, -1))
        g = np.full(110, np.nan); z = np.asarray(X[max(s - 1000, 0):s + 10000, gsr], float) * gain[gsr]; z = z[:len(z) // 100 * 100].reshape(-1, 100).mean(1); g[:len(z)] = z; skin.append(g)
    f = lambda v: np.asarray(v).astype('f4')
    np.savez(f'{OUT}/eeg/{stem}.npz', ch=[names[i] for i in eeg], wave=f(wave), ptp=f(ptp), skin=f(skin), skin_unit=ch[gsr][2], level=P[:, 1], cue=P[:, 2], reaction=P[:, 3], rated_after=P[:, 4], trial=kept + 1)
    np.savez(f'{OUT}/labels/{stem}.npz', rating=P[:, 5]); return f'{len(P)} pulses, {int(np.isfinite(P[:, 1]).sum())} with strength, {int(np.isfinite(P[:, 5]).sum())} rated, {int(np.isfinite(P[:, 3]).sum())} with reaction time'


def recording(a):
    stem, files = a; t = time.time(); d = f'{TMP}/{stem}'; os.makedirs(d, exist_ok=True)
    try:
        for k in ('vmrk', 'vhdr', 'eeg'): fetch(files[k], f'{d}/{k}')
        t1 = time.time() - t; msg = f"{session(d, stem)}; {files['eeg']['size'] / 1e6:.0f} MB in {t1:.0f} s"
    except Exception as e: msg = 'FAILED ' + repr(e)
    finally: shutil.rmtree(d, ignore_errors=True)
    print(stem, msg, flush=True); return stem, msg


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--only', default=''); p.add_argument('--workers', type=int, default=3); a = p.parse_args()
    for d in (OUT + '/eeg', OUT + '/labels', TMP): os.makedirs(d, exist_ok=True)
    jobs = sorted(json.load(open('skin_index.json')).items()); jobs = [j for j in jobs if j[0] in a.only.split(',')] if a.only else jobs; print(len(jobs), 'recordings', flush=True)
    socket.gethostbyname('files.osf.io')          # stop at once if the job has no internet
    with ThreadPoolExecutor(a.workers) as ex: log = dict(ex.map(recording, jobs))
    json.dump(log, open(OUT + '/extract_log.json', 'w'), indent=1); print('failed:', [k for k, v in log.items() if v.startswith('FAILED')])
