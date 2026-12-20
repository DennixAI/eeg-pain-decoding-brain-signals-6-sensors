"""Load the nine training experiments and match every brain recording to its rating. People whose records do not match are left out, not repaired.

Data: OpenNeuro ds005280, 284, 285, 286, 289, 291, 292, 293, 473 (CC0), folder derivatives/rerefer, plus the authors' rating tables in github_csv/.
"""
import collections, csv, glob, os, re
import numpy as np, pandas as pd, scipy.io as sio
R = os.environ.get('PAIN_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/pain'))
COMMON = 'C3 C4 CP1 CP2 CP5 CP6 CZ F3 F4 F7 F8 FC1 FC2 FC5 FC6 FZ O1 O2 OZ P3 P4 P7 P8 POZ PZ T7 T8'.split()      # the 27 electrodes present in all nine experiments
EX={'ds005284':(1,'26ByBiosemi'),'ds005285':(2,'29ByANT'),'ds005289':(3,'39ByBP'),'ds005286':(4,'30ByANT'),'ds005291':(5,'65ByANT'),'ds005293':(6,'95ByBP_'),'ds005292':(7,'142ByBiosemi'),'ds005280':(8,'223ByBP'),'ds005473':(9,'29ByBP')}
def val(x): return str(np.ravel(x)[0]).replace('condition ','').strip() if np.size(x) else ''
def load(f):
    m=sio.loadmat(f,squeeze_me=True,struct_as_record=False); E=m.get('EEG',None)
    return (lambda k:getattr(E,k)) if E is not None else (lambda k:m[k])
def badlist():
    pp=list(csv.reader(open(R+'/github_csv/all_experiments_preprocessing.csv',encoding='utf-8-sig'))); bad={}
    for e in range(9):
        j=[x.strip() for x in pp[1][4*e:4*e+4]].index('bad epoch')
        for r in pp[2:]:
            if re.fullmatch(r'\s*\d+(\.0)?\s*',r[4*e]): bad[(e+1,int(float(r[4*e])))]=sorted({int(x) for x in re.findall(r'\d+',r[4*e+j])})
    return bad
BAD=badlist()
CSV={e:(lambda c:c.set_axis(['ID','T','P','R']+list(c.columns[4:]),axis=1))(pd.read_csv(f'{R}/github_csv/participants_singletrial_{n}.csv',encoding='utf-8-sig')) for e,n in EX.values()}
def files(): return [(d,e,f) for d,(e,_) in EX.items() for f in sorted(glob.glob(f'{R}/{d}/derivatives/rerefer/*.set'))]
def align(e,s,g):
    ep=np.atleast_1d(g('epoch')); q=CSV[e][CSV[e].ID==s]; b=BAD.get((e,s),[])
    keep=~np.isin(np.arange(1,len(q)+1),b); k=q[keep]
    if len(k)!=len(ep): return None,'count'
    ty=[val(x.eventtype) for x in ep]
    if e in (2,6):
        mp=collections.defaultdict(set); mq=collections.defaultdict(set)
        for t,p in zip(ty,k.P): mp[t].add(p); mq[p].add(t)
        if any(len(v)>1 for v in mp.values()) or any(len(v)>1 for v in mq.values()) or len(mp)<2: return None,'marker'
    else:
        off=1 if e in (4,5) else 0
        ut=[val(u.type) for u in np.atleast_1d(g('urevent'))]; eu={int(np.ravel(x.eventurevent)[0])-off for x in ep}
        al=[i+1 for i,t in enumerate(ut) if t in set(ty)]
        if not eu<=set(al) or len(al)!=len(q) or [j+1 for j,i in enumerate(al) if i not in eu]!=b: return None,'eventlog'
    er=np.array([float(np.ravel(x.eventrating)[0]) if np.size(getattr(x,'eventrating',[])) else np.nan for x in ep])
    d=np.abs(k.R.to_numpy(float)-er); 
    if (d[np.isfinite(d)]>.051).any(): return None,'embedded'
    return k.assign(tr=np.arange(1,len(q)+1)[keep]),'ok'
def chans(g): return [str(c.labels).upper() for c in np.atleast_1d(g('chanlocs'))]
