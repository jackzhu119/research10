"""S408. Endpoint information after projecting out the common candidate waveform."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab,LCD,blocks,load_records
from bag_boundary import LAG,argprob,aggregate,preprocess
from donor_boundary import whiten
from lag_remainder import filter_mean,smooth
from appliance_eeg import idx,interval

OUT=BASE/'s408out'


def theory(ids):
    ids=np.array(ids)
    k=ids.max()+1
    n=np.bincount(ids)
    if not (n==n[0]).all():raise ValueError('unequal counts')
    end=np.eye(k)[ids[0]]+np.eye(k)[ids[-1]]
    self_link=np.bincount(ids[1:][ids[1:]==ids[:-1]],minlength=k)
    return self_link-(2*n-end)/k+(len(ids)-1)/k**2


def head(x,d):
    z=x-x.mean(0,keepdims=True)
    return (z[:,:-d]*z[:,d:]).mean((1,2))


def smoothhead(x,d,spatial=True):
    a=preprocess(x);a-=a.mean(0,keepdims=True)
    if spatial:a,_=whiten(a)
    return head(filter_mean(a,smooth(d)),d)


def analytic():
    data=[]
    for k in [4,6,12]:
        rng=np.random.default_rng(408+k)
        for scenario in ('same','different','self'):
            m=np.arange(k)
            ids=np.r_[m,np.roll(m,2),m[::-1]if scenario=='same'else m]
            if scenario=='self':ids=np.r_[m,m[::-1],m]
            ticks=np.arange(len(ids))*3
            I=np.eye(ticks[-1]+8)
            x=np.stack([I[ticks[ids==j,None]+np.arange(8)].sum(0)for j in range(k)])
            err=np.max(abs(head(x,3)*len(I)-theory(ids)))
            assert err<1e-10
            data.append(dict(k=k,scenario=scenario,trace_error=err,
                     self_links=int(np.sum(ids[:-1]==ids[1:])),same=int(ids[0]==ids[-1])))
    tab(408,'algebra',data)


def run(g):
    fs=blocks(load_records(BASE/'s281'),g,'Q')
    d=LAG[g]
    rows=[]
    rng=np.random.default_rng(4080+list(LAG).index(g))
    for f in fs:
        u=np.asarray(f.digits)-1
        a,b=u[0],u[-1];t=f.cue-1
        pos=np.asarray(f.ticks)-f.ticks[0];fixed=np.arange(len(u))*d
        X=rng.normal(size=(400+max(pos[-1],fixed[-1]),31))
        with np.load(BASE/'s383features'/g/(f.stream+'.npz'))as v:actual=v['sums'].astype(float)
        z=dict(real=actual,fixed=aggregate(X,fixed,u),clock=aggregate(X,pos,u),
             disjoint=rng.standard_normal(actual.shape)*np.sqrt(10))
        for v,w in z.items():
            for key,s in [('raw',head(w,d)),('smoothed',smoothhead(w,d,False)),('spatial',smoothhead(w,d))]:
                p=argprob(s)
                rows.append(dict(g=g,person=f.person,key=f.stream,view=v,model=key,same=int(a==b),
                    repeated=int(np.any(u[1:]==u[:-1])),first=p[a],last=p[b],either=p[np.unique([a,b])].sum(),
                    cue=p[t],chance=1/f.k,either_chance=(1+(a!=b))/f.k,margin=s[a]-s.mean()))
    OUT.mkdir(exist_ok=True)
    h=pd.DataFrame(rows)
    h.to_csv(OUT/(g+'.csv'),index=False)
    print(g,h[h.model=='spatial'].groupby('view')[['first','last','either','cue']].mean().round(4).to_string(),flush=True)


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in LAG],ignore_index=True)
    table=[];detail=[]
    for g in [*LAG,'LCD']:
        q=d[d.g.isin(LCD)if g=='LCD'else d.g==g]
        for (view,m),a in q.groupby(['view','model']):
            U=a.groupby(['g','person'])
            base=dict(g=g,view=view,model=m,blocks=len(a),subjects=U.ngroups,
                      self_link_blocks=a.repeated.sum(),coincident=a.same.sum())
            for stat in ['first','last','either','cue','margin','chance','either_chance']:
                v=U[stat].mean()
                table.append(dict(**base,stat=stat,**interval(v.to_numpy(),idx(g,v.index.get_level_values('g'),seed=408))))
            for s,h in a.groupby('same'):
                x=h.groupby(['g','person'])[['first','last','cue','either','either_chance']].mean()
                detail.append(dict(g=g,view=view,model=m,same=s,blocks=len(h),subjects=len(x),**x.mean().to_dict()))
    tab(408,'scores',table);tab(408,'endpoints',detail)


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='check':analytic()
        elif cmd=='summary':summary()
        else:run(cmd)
