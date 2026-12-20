"""List the recordings of the two EEG + skin pain studies (OSF jw8rv and bsv86), one slow request at a time -> skin_index.json. Resumes if stopped."""
import json, os, re, time, urllib.request as u
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = HERE + '/data/skin_listing.json'
seen = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def ls(node, path='/'):
    key = node + path
    if key in seen: return seen[key]
    for k in range(10):
        try:
            d = json.load(u.urlopen(u.Request(f'https://files.osf.io/v1/resources/{node}/providers/osfstorage{path}?meta=', headers={'User-Agent': 'research-client'}), timeout=120))['data']; break
        except OSError as e:
            if k == 9: raise
            wait = 60 * (k + 1); print('wait', wait, getattr(e, 'code', e), flush=True); time.sleep(wait)
    seen[key] = [{q: f['attributes'].get(q) for q in ('kind', 'name', 'path', 'size')} | {'sha256': f['attributes']['extra'].get('hashes', {}).get('sha256')} for f in d]
    json.dump(seen, open(CACHE, 'w')); time.sleep(1.2); return seen[key]


files = {}; put = lambda stem, kind, node, f: files.setdefault(stem, {}).__setitem__(kind, dict(node=node, **{k: f[k] for k in ('path', 'size', 'sha256')}))
for f in ls('bsv86'):
    g = re.fullmatch(r'Exp_Mediation_Paradigm4_Control_vp(\d+)\.(eeg|vhdr|vmrk)', f['name'])
    if g: put(f'alert_vp{int(g[1]):02d}_run-1', g[2], 'bsv86', f)
data = next(f for f in ls('jw8rv') if f['name'] == 'data')
for sub in ls('jw8rv', data['path']):
    if sub['kind'] != 'folder' or not sub['name'].startswith('sub-'): continue
    for eeg in ls('jw8rv', sub['path']):
        if eeg['kind'] != 'folder' or eeg['name'] != 'eeg': continue
        for f in ls('jw8rv', eeg['path']):
            g = re.fullmatch(r'sub-(\d+)_task-cueing_run-(\d)_(eeg\.eeg|eeg\.vhdr|eeg\.vmrk)', f['name'])
            if g: put(f'cue_vp{g[1]}_run-{g[2]}', g[3].split('.')[1], 'jw8rv', f)
json.dump(dict(sorted(files.items())), open(HERE + '/skin_index.json', 'w'), indent=0)
for s in ('cue', 'alert'):
    r = [v for k, v in files.items() if k.startswith(s)]; print(s, 'recordings', len(r), 'people', len({k.split('_')[1] for k in files if k.startswith(s)}), 'complete', sum(len(v) == 3 for v in r), 'GB', round(sum(f['size'] for v in r for f in v.values()) / 1e9, 1))
