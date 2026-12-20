"""List the pain recordings of the public Munich dataset (OSF z2h86), one slow request at a time -> munich_index.json. Resumes if stopped."""
import json, os, time, urllib.request as u
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = HERE + '/data/munich_listing.json'
PARTS = {'sq2gv': '/67ceb9d6bf3262486cfd71bd/', 'xau2j': '/67cec930942665c9c5c9bcac/', 'ehnyr': '/67cf405564a7e7d56e227bfb/'}
seen = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def ls(node, path):
    if path in seen: return seen[path]
    for k in range(10):
        try:
            d = json.load(u.urlopen(u.Request(f'https://files.osf.io/v1/resources/{node}/providers/osfstorage{path}?meta=', headers={'User-Agent': 'research-client'}), timeout=60))['data']; break
        except OSError as e:
            if k == 9: raise
            wait = 60 * (k + 1); print('wait', wait, getattr(e, 'code', e), flush=True); time.sleep(wait)
    seen[path] = [{q: f['attributes'].get(q) for q in ('kind', 'name', 'path', 'size')} | {'sha256': f['attributes']['extra'].get('hashes', {}).get('sha256')} for f in d]
    json.dump(seen, open(CACHE, 'w')); time.sleep(1.2); return seen[path]


files = {}
for node, root in PARTS.items():
    for sub in ls(node, root):
        if sub['kind'] != 'folder' or not sub['name'].startswith('sub-'): continue
        for ses in ls(node, sub['path']):
            if ses['kind'] != 'folder': continue
            for eeg in ls(node, ses['path']):
                if eeg['kind'] != 'folder': continue
                for f in ls(node, eeg['path']):
                    if 'varPain' in f['name']:
                        stem, kind = f['name'].rsplit('_', 1); files.setdefault(stem, {})[kind] = dict(node=node, **{k: f[k] for k in ('path', 'size', 'sha256')})
    print(node, len(files), flush=True)
json.dump(dict(sorted(files.items())), open(HERE + '/munich_index.json', 'w'), indent=0)
print('recordings', len(files), 'GB', round(sum(f['size'] for r in files.values() for f in r.values()) / 1e9, 1))
