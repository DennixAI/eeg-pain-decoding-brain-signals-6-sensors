"""Compact conv + transformer on the same six sensors and the same calibration as the linear model (runs on a Kaggle T4).

Leave-one-lab-group-out on the training experiments, then one final fit on all of them, saved before the Munich test.
"""
import json, os, sys, time
import numpy as np, torch, torch.nn as nn
import model as m


class Net(nn.Module):
    def __init__(s, c, d=32):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(c, d, 11, padding=5), nn.BatchNorm1d(d), nn.GELU(), nn.Conv1d(d, d, 10, stride=5), nn.BatchNorm1d(d), nn.GELU())
        s.pos = nn.Parameter(torch.zeros(1, 19, d)); layer = nn.TransformerEncoderLayer(d, 4, 64, .3, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False); s.out = nn.Sequential(nn.LayerNorm(d * 19), nn.Dropout(.4), nn.Linear(d * 19, 1))
    def forward(s, x): return s.out(s.enc(s.conv(x).transpose(1, 2) + s.pos).flatten(1))[:, 0]


def inputs(x, lag):
    """Same timing shift, offset and gain as model.features, but keeps the 100 time samples."""
    w = m.shift(x, lag)[..., 20:]; return ((w - w[:m.K].mean(0)) / (np.sqrt(w[:m.K].var(0).mean()) + 1e-6)).astype('f4')


def prepare(x, person, mod): return np.concatenate([inputs(x[b], m.best_lag(m.unit(x[b][:m.K].mean(0)), mod['template'])) for b in m.blocks(person)])


def train(X, Y, person, seed, dev):
    torch.manual_seed(seed); r = np.random.default_rng(seed); ids = np.unique(person); val = np.isin(person, r.permutation(ids)[:len(ids) // 8])
    Xt, Yt = torch.tensor(X, device=dev), torch.tensor(Y, dtype=torch.float32, device=dev); a, v = np.flatnonzero(~val), torch.tensor(np.flatnonzero(val), device=dev)
    net = Net(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); best = (1e9, None); bad = 0
    for ep in range(60):
        net.train(); p = torch.tensor(r.permutation(a), device=dev)
        for i in p.split(256):
            if len(i) < 2: continue
            loss = ((net(Xt[i] + .1 * torch.randn_like(Xt[i])) - Yt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): e = ((net(Xt[v]) - Yt[v]) ** 2).mean().item()
        if e < best[0] - 1e-4: best = (e, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}); bad = 0
        else:
            bad += 1
            if bad >= 8: break
    return best[1], ep + 1


def apply(states, X, dev='cpu'):
    out = []
    for s in states:
        net = Net(X.shape[1]).to(dev); net.load_state_dict(s); net.eval()
        with torch.no_grad(): out.append(np.concatenate([net(t.to(dev)).cpu().numpy() for t in torch.tensor(X).split(2048)]))
    return np.mean(out, 0)


if __name__ == '__main__':
    import glob
    D = dict(np.load(glob.glob('/kaggle/input/**/train6.npz', recursive=True)[0])); dev = 'cuda'; x, y, pe, ex = D['wave'], D['y'], D['person'], D['exp']; B = m.blocks(pe)
    yc = np.concatenate([y[b] - y[b].mean() for b in B]); pred, lin = np.full(len(y), np.nan), np.full(len(y), np.nan); t = time.time()
    for G in m.GROUPS:
        te = np.isin(ex, G); mod = m.fit(x[~te], y[~te], pe[~te], ex[~te]); X = prepare(x, pe, mod)
        S, n = zip(*[train(X[~te], yc[~te], pe[~te], s, dev) for s in range(5)]); pred[te] = apply(S, X[te], dev)
        for b in B:
            if te[b[0]]: lin[b] = m.predict(mod, x[b])
        print('group', G, 'epochs', n, round(time.time() - t), 's', flush=True)
    def score(p): return np.array([m.partial_r(p[b[m.K:]], y[b[m.K:]], D['power'][b[m.K:]], D['trial'][b[m.K:]].astype(float)) for b in B])
    z = lambda p: p / p.std(); R = dict(linear=score(lin), transformer=score(pred), average=score(z(lin) + z(pred))); out = {k: m.boot(v) for k, v in R.items()}
    out['transformer minus linear'] = m.boot(R['transformer'] - R['linear']); out['average minus linear'] = m.boot(R['average'] - R['linear'])
    mod = m.fit(x, y, pe, ex); X = prepare(x, pe, mod); S = [train(X, yc, pe, s, dev)[0] for s in range(5)]; out['parameters'] = sum(p.numel() for p in Net(x.shape[1]).parameters())
    torch.save(S, '/kaggle/working/net.pt'); json.dump(out, open('/kaggle/working/network_development.json', 'w'), indent=1); print(json.dumps(out, indent=1))
