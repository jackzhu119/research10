"""S524. Compare blind components to separately archived acquisition keys."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from pooled_epochs import INP,OUT,KEY,ARMS,load,CHECK,digest


def seal():
    q=pd.read_csv(ROOT/'results/S524/seal.csv').set_index('view')
    for tag,path in [('inputs',INP.glob('*/*.npz')),('keys',KEY.glob('*.npz')),('calls',OUT.glob('*/*.npz'))]:
        if digest(list(path))!=q.loc[tag].to_dict():raise ValueError('sealed calls changed')


def physical(t,width):
    """Indices sorted by onset. Include every edge with at least 4 shared samples."""
    n=len(t)
    if np.any(np.diff(t)<=0):raise ValueError('strictly increasing sample labels required')
    out=[]
    for step in range(1,n):
        lag=t[step:]-t[:-step]
        ix=np.flatnonzero(lag<=width-4)
        if not len(ix):break
        out.append(np.stack([ix,ix+step,lag[ix]],axis=1))
    return np.concatenate(out) if out else np.empty((0,3),int)


def original(f,m):
    with np.load(KEY/f'{f:03d}.npz')as b:k=b[m]
    with np.load(OUT/m/f'{f:03d}.npz')as a:
        e=a['edges'].astype(int);g=a['group'];w=a['time']
    rank=np.argsort(k)
    np.testing.assert_array_equal(k[rank],np.arange(len(k)))
    e[:,:2]=k[e[:,:2]]
    return e,g[rank],w[rank]


def match(g,t,b,w):
    """A true packet must include every and only its own flashes."""
    sizes=np.bincount(b)
    total=multi=exact=multi_exact=ordered=timed=0
    for r in range(g.max(initial=-1)+1):
        ix=np.flatnonzero(g==r)
        if len(ix)==0:continue
        total+=1
        multi+=int(len(ix)>1)
        c=b[ix[0]]
        if not (np.all(b[ix]==c)and sizes[c]==len(ix)):continue
        exact+=1;multi_exact+=int(len(ix)>1)
        if np.any(w[ix]<0):continue
        ordered+=int(np.all(np.diff(w[ix])>0))
        timed+=int(np.array_equal(w[ix],t[ix]-t[ix[0]]))
    return dict(groups=total,nontrivial=multi,exact=exact,exact_multi=multi_exact,ordered=ordered,timed=timed,
               whole_partition=int(exact==total and total>0),whole_time=int(timed==total and total>0))


def assess(r):
    c=load('clock',r.file)
    t=c['t'][c['valid']];g=c['group'][c['valid']]
    expected=physical(t,240)
    assert (g[expected[:,0]]==g[expected[:,1]]).all()
    edges=set(map(tuple,expected))
    for name in ARMS:
        e,b,w=original(r.file,name)
        real=name in ('recorded','shared_noise')
        true=edges if real else set()
        common=len(true&set(map(tuple,e)))
        degree=np.bincount(b)
        yield dict(file=r.file,phase=r.phase,mode=r.mode,person=r.person,arm=name,nonempty=int(bool(len(t))),
                events=len(t),expected=len(true),matches=len(e),true=common,spurious=len(e)-common,
                missing=len(true)-common,duplicates=len(e)-len(set(map(tuple,e[:,:2]))),
                components=len(degree),linked=int((degree>=2).sum()),unresolved=(w<0).sum(),
                **match(g,t,b,w))


def run():
    seal()
    d=pd.read_csv(CHECK/'files.csv')
    q=pd.DataFrame([a for r in d.itertuples()for a in assess(r)])
    q.to_csv(OUT/'quality.csv.gz',index=False)
    rows=[]
    for arm,v in q.groupby('arm'):
        for phase,mode,u in [('all','both',v),*((a,b,p)for (a,b),p in v.groupby(['phase','mode']))]:
            rows.append(dict(arm=arm,phase=phase,mode=mode,people=u.person.nunique(),files=len(u),
                         **u.iloc[:,5:].sum().to_dict()))
    tab(524,'recovery',rows)
    print(pd.DataFrame(rows).query("phase=='all'").to_string(index=False))


if __name__=='__main__':run()
