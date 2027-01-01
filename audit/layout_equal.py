"""S757. Common-duration and actual-duration comparisons in native flash clocks.
Parallel files from the same recipient and layout are ordered by filename.
A single fold withholds both layouts' same-numbered files before any fit.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from panel_clock import (BASE,ROOT,tab,digest,signal,verify,rows,name,margin,train,save)
from evidence_rotation import split_max

OUT=BASE/'s757forecast'
LAYOUTS={'J':('RC','PB'),'I':('CB','PB'),'L':('RC','CB','CBCol'),'A':('RC','CB','RD')}
FORMS=['common','home','away','counts']


def roster(g):
    profiles=defaultdict(lambda:defaultdict(list))
    for r in rows(g):
        x=profiles[r['person']][r['phase'],r['condition']]
        r['ordinal']=len(x)
        x.append(r)
    tasks=[]
    for i,files in profiles.items():
        assert {c for phase,c in files}==set(LAYOUTS[g])
        assert len(files)==len(LAYOUTS[g])*2
        for key,z in files.items():
            assert len({r['sha256']for r in z})==len(z)
        tasks.append((g,i,dict(files)))
    return tasks


def sequence(g,only=None):
    return [a for _,_,d in roster(g)for k,x in d.items()for a in x if only in (None,a['phase'])]


def forecast(a,applied,heads,out,maximum=None):
    c=a['condition']
    h=applied['times']
    sel=applied['keep']
    if maximum is not None:
        sel=sel.copy()
        for j in h.trial:
            p=np.flatnonzero(sel&(applied['j']==j))
            assert len(p)>=maximum
            sel[p[maximum:]]=False
    u=applied['x'][sel]
    all_scores=np.stack([margin(model,u)for key,model in heads])
    m=applied['m'][sel];z=applied['j'][sel];times=applied['t'][sel]
    assert (times+154<=h.stop.values[z]).all()
    n=m.shape[-1]
    probability=[];nstep=[];decoded=[];deltas=[]
    for j in h.trial:
        take=z==j
        mask=m[take]
        s=all_scores[:,take]
        paths=(s[:,:,None]*mask).cumsum(axis=1)
        final=s@mask
        np.testing.assert_allclose(paths[:,-1],final,rtol=1.e-11,atol=1.e-10)
        deltas.append(abs(paths[:,-1]-final).max())
        x=np.concatenate([paths,mask.cumsum(0)[None,:,:]])
        p=split_max(x)
        # Preserve the probability at every supported budget.
        probability.append(p)
        decoded.append(split_max(np.r_[final,mask.sum(0)[None,:]]))
        nstep.append(len(mask))
    q=np.concatenate(probability,axis=1)
    final=q[:,np.cumsum(nstep)-1]
    mismatches=np.any(np.stack(decoded,axis=1)!=final,axis=-1).sum()
    save(name(a,out),decision=q,head=[k for k,_ in heads]+['counts'],
             margins=all_scores,keep=sel,positions=np.array(nstep))
    return dict(panel=a['panel'],condition=c,phase=a['phase'],files=1,commands=len(h),retained=len(u),
        shortest=min(nstep),longest=max(nstep),delta=max(deltas),disagreements=mismatches,
        choices=n,head_count=len(heads))


def both(z):
    """One common and one specialist head per condition, frozen for both arms."""
    return [('common',train([r for c,t in z.items()for r in t]))]+[(c,train(t))for c,t in z.items()]


def individual(job):
    g,i,d=job;assert g=='J'
    layouts=LAYOUTS[g]
    r=[]
    pieces={c:d['Train',c]for c in layouts}
    assert all(len(t)==5 for t in pieces.values())
    assert len(set(a['sha256']for t in d.values()for a in t))==sum(map(len,d.values()))
    for k in range(5):
        v={c:[signal(a,True)for j,a in enumerate(z)if j!=k]for c,z in pieces.items()}
        heads=both(v)
        for c,z in pieces.items():
            a=z[k]
            s=signal(a,False)
            assert np.all(s['times'].exposures==72)
            rec=forecast(a,s,heads,OUT)
            assert rec['shortest']==rec['longest']==68
            r.append(rec)
    v={c:[signal(a,True)for a in z]for c,z in pieces.items()}
    heads=both(v)
    for c in layouts:
        for a in d['Test',c]:r.append(forecast(a,signal(a,False),heads,OUT))
    return r


def seal(g='J',out=OUT,phase=None):
    return digest([name(a,out)for a in sequence(g,phase)])


def audit(num,g,d,out=OUT,phase=None):
    x=pd.DataFrame(d)
    v=x.groupby(['panel','condition','phase'],as_index=False).agg(dict(files='sum',commands='sum',
             retained='sum',shortest='min',longest='max',delta='max',disagreements='sum',
             choices='min',head_count='min'))
    assert v.disagreements.sum()==0
    tab(num,'fits_'+g,v.to_dict('records'))
    tab(num,'seal_'+g,[seal(g,out,phase)])
    print(v.to_string(index=False))


def main():
    verify('J')
    with ProcessPoolExecutor(3)as pool:
        r=[v for q in pool.map(individual,roster('J'))for v in q]
    assert len(r)==502
    audit(757,'J',r)


if __name__=='__main__':main()
