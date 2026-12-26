"""S396. Antisymmetrizing within-candidate vs total lag correlations cancels self terms."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab,load_records,blocks
from appliance_eeg import idx,interval
from noise_pretraining import directed,features,D,weights,aggregate,argprob
from lag_designs import arrays
from bag_boundary import LAG

OUT=BASE/'s396out'


def split(F):
    o=(F-F[...,::-1])/2
    e=(F+F[...,::-1])/2
    return o,e


def check():
    rng=np.random.default_rng(396)
    data=[]
    for k in (4,6,12):
        d=D[min(k,6)]
        n=400
        m=2*d
        b=rng.normal(size=(k,n,12))*np.arange(1,k+1)[:,None,None]
        q=directed(b,m)
        o,e=split(q)
        s=np.stack([directed(a[None],m)[0]for a in b])
        c,v=split(directed(b[:,::-1],m))
        errors=[np.max(abs(o.sum(0))),np.max(abs(o+c)),np.max(abs(e-v)),
                np.max(abs(o-split(q-s)[0])),np.max(abs(split(s)[0]))]
        # Delta-basis deterministic white-noise moment, including coincident ends.
        for same in [0,1]:
            ids=np.r_[np.arange(k),np.arange(k)if not same else np.arange(k)[::-1]]
            delay=3;l=9;ticks=np.arange(len(ids))*delay
            src=np.eye(l+ticks[-1])
            mu=np.stack([src[ticks[ids==j,None]+np.arange(l)].sum(0)for j in range(k)])
            lags=directed(mu,delay)
            expectation=np.eye(k)[ids[0]]-np.eye(k)[ids[-1]]
            diff=(lags[:,0]-lags[:,-1])*len(src)
            assert np.max(np.abs(diff-expectation))<1e-11
            data.append(dict(k=k,coincident=same,trace_error=np.max(abs(diff-expectation)),
                        sumzero=errors[0],odd_reversal=errors[1],even_reversal=errors[2],
                        self_removed=errors[3],own_odd=errors[4]))
        assert max(errors)<1e-10
    tab(396,'algebra',data)


def heads(X,k,d):
    w,b=weights(k)
    a,c=split(w)
    assert X.shape[-1]==len(w)
    m=len(w)//2
    return dict(frozen=X@w,odd=X@a,even=X@c,single=X[...,m-d]-X[...,m+d])


def evaluate(g):
    data=load_records(BASE/'s281')
    pub=blocks(data,g,'Q')
    z=arrays(g)
    k=pub[0].k
    rng=np.random.default_rng(3960+list(LAG).index(g))
    out=[]
    def insert(f,name,x):
        y=f.cue-1;u=f.digits[0]-1;v=f.digits[-1]-1
        for method,score in heads(x,k,LAG[g]).items():
            p=argprob(score);r=argprob(-score)
            out.append(dict(g=g,view=name,key=f.stream,person=f.person,same=int(u==v),
                method=method,first=p[u],last_negative=r[v],last_positive=p[v],cue=p[y],
                reverse_command=r[y],margin=score[u]-score[v],energy=np.linalg.norm(score)))
    index={(a,b):i for i,(a,b,phase)in enumerate(zip(z['key'],z['view'],z['phase']))if phase=='Q'}
    for f in pub:
        for view in ['real','circular','independent','contiguous']:
            j=index[f.stream,view]
            assert z['cue'][j]==f.cue-1 and z['first'][j]==f.digits[0]-1 and z['last'][j]==f.digits[-1]-1
            insert(f,view,z['X'][j])
        with np.load(BASE/'s383features'/g/(f.stream+'.npz'))as a:S=a['sums'].astype(float)
        alt=np.stack([np.roll(x,rng.integers(len(x)),axis=0)for x in S])
        t=np.asarray(f.ticks)-f.ticks[0]
        s=np.arange(len(t))*LAG[g]
        ids=np.asarray(f.digits)-1
        src=rng.normal(size=(400+max(s[-1],t[-1]),31))
        for name,A in [('shift',alt),('noise',aggregate(src,t,ids)),('fixed',aggregate(src,s,ids)),
                       ('disjoint',rng.normal(size=S.shape)*np.sqrt(10.))]:
            insert(f,name,features(A)[0])
    d=pd.DataFrame(out)
    v=d[(d['view']=='real')&(d.method=='frozen')].set_index('key')
    source=pd.read_csv(BASE/'s390out'/(g+'.csv'))
    a=source[(source['view']=='real')&(source['shift']==0)].set_index('key')
    assert np.allclose(v.loc[a.index,'first'],a['first'])
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/(g+'.csv'),index=False)
    print(g,d.groupby(['view','method'])['first'].mean().unstack().round(4).to_string(),flush=True)


def summary():
    h=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in [*LCD,'BS']])
    scores=[];margins=[];contrasts=[]
    for code in [*LCD,'LCD','BS']:
        a=h[h.g.isin(LCD) if code=='LCD' else h.g==code]
        for (view,method),z in a.groupby(['view','method']):
            m=z.groupby(['g','person'])[['first','last_positive','last_negative','cue','reverse_command','margin']].mean()
            I=idx(code,m.index.get_level_values('g'),seed=396)
            for stat in m:
                scores.append(dict(g=code,view=view,method=method,stat=stat,people=len(m),blocks=len(z),
                         **interval(m[stat].to_numpy(),I)))
            for key,w in z.groupby('same'):
                r=w.groupby(['g','person'])[['first','cue','last_negative','last_positive','margin','energy']].mean()
                margins.append(dict(g=code,view=view,method=method,same=key,people=len(r),blocks=len(w),
                         **r.mean().to_dict()))
        for v,w in [('circular','independent'),('contiguous','independent'),('real','shift'),('noise','disjoint')]:
            for method,q in a.groupby('method'):
                p=q.pivot_table(index=['g','person'],columns='view',values='first')
                contrasts.append(dict(g=code,method=method,contrast=v+'_minus_'+w,
                      **interval((p[v]-p[w]).to_numpy(),idx(code,p.index.get_level_values('g'),seed=396))))
    tab(396,'scores',scores);tab(396,'strata',margins);tab(396,'contrasts',contrasts)


def external():
    rows=[]
    for g in ('EP','SP'):
        files=[p for p in (BASE/'s391out').glob(g+'-*.csv') if not p.name.startswith(g+'-00')]
        d=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
        z=d[d['view']!='unsupported']
        assert z.odd_first.notna().all()
        for v,u in z.groupby('view'):
            for name in ('odd_first','odd_last','even_first','even_last','odd_margin','odd_covered','even_covered'):
                t=u.groupby('person')[name].mean().dropna()
                rows.append(dict(g=g,view=v,stat=name,subjects=len(t),commands=u[name].count(),
                         **interval(t.to_numpy(),idx(g,[g]*len(t),seed=396))))
    tab(396,'external',rows)


if __name__=='__main__':
    for param in sys.argv[1:]:
        if param=='check':check()
        elif param=='summary':summary()
        elif param=='external':external()
        else:evaluate(param)
