"""Runs on Kaggle (CPU). Streams the public Munich pain recordings (OSF z2h86) one recording at a time, keeps only the seconds around each pulse, deletes the rest.

Signals go to eeg/, ratings to labels/, so signal quality can be checked before any rating is opened.
usage: munich_extract.py [--part 0/2] [--first 4]
"""
import argparse, hashlib, http.client, json, os, re, shutil, socket, time, urllib.request as u
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from signal_steps import pulse_wave, T0, T1
BASE = 'https://files.osf.io/v1/resources/{}/providers/osfstorage{}'
OUT, TMP = '/kaggle/working', '/tmp/munich'
DEMO = ['FZ', 'C3', 'CZ', 'C4', 'CP1', 'CP2', 'PZ', 'T7', 'T8', 'FP1', 'FP2']


def fetch(f, dest):
    """Download one file and verify its checksum; waits when the server says 'too many requests'."""
    for k in range(12):
        try:
            h = hashlib.sha256()
            with u.urlopen(u.Request(BASE.format(f['node'], f['path']), headers={'User-Agent': 'research-client'}), timeout=120) as r, open(dest, 'wb') as o:
                while c := r.read(1 << 22): o.write(c); h.update(c)
            if h.hexdigest() == f['sha256']: return
            raise OSError('checksum mismatch')
        except (OSError, http.client.HTTPException) as e:
            wait = float((getattr(e, 'headers', None) or {}).get('Retry-After') or 0) or min(30 * (k + 1), 300)
            print('retry', k, type(e).__name__, getattr(e, 'code', ''), 'wait', wait, flush=True); time.sleep(wait)
    raise RuntimeError('gave up')


def pulses(events):
    """Event table -> list of (laser sample, intensity 1-4, rating or nan), one per laser pulse."""
    rows = [l.rstrip('\n').split('\t') for l in events.splitlines()[1:]]; out = []; level = np.nan
    for _, _, sample, typ, val in rows:
        v = val.replace(' ', '')
        if typ == 'Stimulus' and v in ('S1', 'S2', 'S3', 'S4'): level = int(v[1])
        elif typ == 'Laser': out.append([int(sample) - 1, level, np.nan]); level = np.nan
        elif typ == 'Comment' and re.fullmatch(r'\d+([.,]\d+)?', v) and out and np.isnan(out[-1][2]): out[-1][2] = float(v.replace(',', '.'))
    return np.array(out, float)


def session(folder, stem):
    h = open(f'{folder}/{stem}_eeg.vhdr', encoding='utf-8', errors='replace').read()
    assert 'IEEE_FLOAT_32' in h and 'MULTIPLEXED' in h and re.search(r'SamplingInterval=1000\b', h), 'unexpected format'
    ch = [(m[1].upper(), float(m[2] or 1)) for m in re.finditer(r'^Ch\d+=([^,\n]+),[^,\n]*,([\d.]*),[^\n]*S?V?', h.split('[Channel Infos]')[1].split('[Coordinates]')[0], re.M)]
    n = int(re.search(r'NumberOfChannels=(\d+)', h)[1]); ch = ch[:n]; assert len(ch) == n
    X = np.memmap(f'{folder}/{stem}_eeg.eeg', '<f4', 'r').reshape(-1, n); P = pulses(open(f'{folder}/{stem}_events.tsv', encoding='utf-8').read())
    names = [c for c, _ in ch]; gain = np.array([g for _, g in ch]); gsr = next(i for i, c in enumerate(names) if c.startswith('GSR')); eeg = [i for i in range(n) if i != gsr]
    a, b = int(T0 * 1000), int(T1 * 1000); ok = (P[:, 0] + a >= 0) & (P[:, 0] + b <= len(X)); kept = np.flatnonzero(ok); P = P[ok]
    wave, ptp, demo, skin = [], [], [], []
    for s in P[:, 0].astype(int):
        x = (np.asarray(X[s + a:s + b], float) * gain)[:, eeg].T
        wave.append(pulse_wave(x, 1000.)); ptp.append(np.ptp(x, -1)); d = x[[[names[i] for i in eeg].index(c) for c in DEMO]]
        demo.append((d - d.mean(-1, keepdims=True)).reshape(len(DEMO), -1, 2).mean(-1))
        g = np.full(110, np.nan); z = np.asarray(X[max(s - 1000, 0):s + 10000, gsr], float) * gain[gsr]; z = z[:len(z) // 100 * 100].reshape(-1, 100).mean(1); g[:len(z)] = z; skin.append(g)
    f = lambda v, t: np.asarray(v).astype(t)
    np.savez(f'{OUT}/eeg/{stem}.npz', ch=[names[i] for i in eeg], wave=f(wave, 'f4'), ptp=f(ptp, 'f4'), demo=f(demo, 'f2'), demo_ch=DEMO, skin=f(skin, 'f4'), level=P[:, 1], trial=kept + 1)
    np.savez(f'{OUT}/labels/{stem}.npz', rating=P[:, 2])
    return len(P)


def recording(a):
    stem, files = a; t = time.time(); d = f'{TMP}/{stem}'; os.makedirs(d, exist_ok=True)
    try:
        for k in ('events.tsv', 'eeg.vhdr', 'eeg.eeg'): fetch(files[k], f'{d}/{stem}_{k}')
        t1 = time.time() - t; msg = f"{session(d, stem)} pulses; {files['eeg.eeg']['size'] / 1e6:.0f} MB in {t1:.0f} s"
    except Exception as e: msg = 'FAILED ' + repr(e)
    finally: shutil.rmtree(d, ignore_errors=True)
    print(stem, msg, flush=True); return stem, msg


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--part', default='0/1'); p.add_argument('--first', type=int, default=0); p.add_argument('--workers', type=int, default=3); a = p.parse_args()
    for d in (OUT + '/eeg', OUT + '/labels', TMP): os.makedirs(d, exist_ok=True)
    i, n = map(int, a.part.split('/')); jobs = sorted(json.load(open('munich_index.json')).items())[i::n]; jobs = jobs[:a.first] if a.first else jobs
    print(len(jobs), 'recordings', flush=True)
    socket.gethostbyname('files.osf.io')          # stop at once if the job has no internet
    with ThreadPoolExecutor(a.workers) as ex: log = dict(ex.map(recording, jobs))
    json.dump(log, open(f'{OUT}/extract_log_{i}.json', 'w'), indent=1)
