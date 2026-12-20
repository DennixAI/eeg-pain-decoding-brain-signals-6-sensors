"""Fit on all nine training experiments and save every weight the Munich test will use -> frozen/linear.npz"""
import os, numpy as np, model as m
HERE = os.path.dirname(os.path.abspath(__file__)); D = dict(np.load(HERE + '/data/train.npz')); CH = [str(c) for c in D['ch']]; out = {}
for name, s in m.SETS.items():
    for align in ((True, False) if name == '6 sensors' else (True,)):
        x = m.select(D['wave'], CH, s or CH[:27]); f = m.fit(x, D['y'], D['person'], D['exp'], align)
        for k, v in f.items(): out[f'{name}{"" if align else " no timing"}|{k}'] = v
        print(name, align, 'penalty', f['penalty'])
m27 = CH[:27]; np.savez(HERE + '/frozen/linear.npz', channels27=m27, **out)
