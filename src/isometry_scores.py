"""S424 participant-held assessors and parity controls."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab,LCD
from paired_isometry import HOME,OUT,MODES,METHODS
from held_appliance import pool
from appliance_eeg import idx,interval,center,hit,regularized_direction
from erp_compact_transport import time_basis
from noise_pretraining import newton


def linear(real,y,fold):
    """Common post-baseline weights in ERP units after block scale normalization."""
    R=time_basis()[2]
    B=center(R@real.astype(float))
    q=B/np.sqrt((B**2).mean((1,2,3),keepdims=True))
    X=q.reshape(*q.shape[:2],-1)
    z=np.full(X.shape[:2],np.nan)
    mask=np.arange(q.shape[1])==y[:,None]
    for h in sorted(set(fold)):
        tr=fold!=h
        w=regularized_direction(X[tr],mask[tr])
        z[~tr]=X[~tr]@w
    assert np.all(np.isfinite(z))
    return z


def readout(A,y,fold):
    X=A.astype(float)
    scores=np.full(X.shape[:2],np.nan)
    for h in sorted(set(fold)):
        tr=fold!=h
        scale=np.sqrt((X[tr]*X[tr]).mean((0,1)))
        assert np.all(scale>0)
        w=newton(X[tr]/scale,y[tr])/scale
        scores[~tr]=X[~tr]@w
    assert np.all(np.isfinite(scores))
    return scores


def solve(g):
    OUT.mkdir(exist_ok=True,parents=True)
    fr,p,y,fold=pool(g)
    stats=[];X=[];Y=[];Z=[];valid=[]
    for j,f in enumerate(fr):
        with np.load(HOME/g/('%04d.npz'%j))as a:d=dict(a)
        assert d['index']==j and d['cue']==y[j]
        if d['feasible']:
            valid.append(j)
            X.append(d.pop('X'));Y.append(d.pop('real'))
            if 'scores'in d:Z.append(d.pop('scores'))
        stats.append(dict(tag=f.g,**{k:v.item()for k,v in d.items()}))
    s=pd.DataFrame(stats)
    s.to_csv(OUT/(g+'-checks.csv'),index=False)
    print(g,'paired',len(X),'/',len(fr),s[['orth_error','clock_error','anchor_gram_error']].max().round(13).to_dict(),flush=True)
    if not X:return
    ix=np.array(valid);X=np.stack(X);Y=np.stack(Y)
    first=s['first'].to_numpy()[ix];last=s['last'].to_numpy()[ix]
    y=y[ix];p=p[ix];fold=fold[ix]
    assert all(len(set(fold[p==who]))==1 for who in set(p))
    if Z:
        assert np.array_equal(y,first)
        Z=np.stack(Z)
    meta=dict(tag=s.tag.to_numpy()[ix],person=p,number=ix)
    rows=[]
    for j,key in enumerate(METHODS):
        cols={}
        good=np.isfinite(X[:,:,j]).all((1,2,3))
        # No imputation for the separate single-whitening comparison.
        if not good.any():continue
        meta0={k:v[good]for k,v in meta.items()}
        def add(m,t,obs,h):
            rows.append(pd.DataFrame(dict(**meta0,method=key,distribution=m,task=t,model=obs,hit=h)))
        add('real','cue','pooled',hit(linear(Y[good,j],y[good],fold[good]),y[good]))
        for i,m in enumerate(MODES):
            if len(Z):add(m,'cue','personal',hit(Z[good,i,j],y[good]))
            for t,target in [('first',first),('last',last)]:
                b=target[good]
                add(m,t,'quadratic',hit(readout(X[good,i,j],b,fold[good]),b))
        print(g,'fitted',key,flush=True)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(OUT/(g+'-predictions.csv'),index=False)
    if g=='LCD':
        ref=pd.read_csv(BASE/'s422out/scores.csv')
        check=[]
        for (method,m,t,obs),group in d.groupby(['method','distribution','task','model']):
            if method not in ('anchor','single')or obs=='pooled'or m=='mixed':continue
            v=ref[(ref['mode']==m)&(ref['target']==t)&(ref.observer==obs)].set_index('id')
            old=v.loc[group.number,'unmodified'if method=='anchor'else'all'].to_numpy()
            err=abs(old-group.hit.to_numpy())
            check.append(dict(method=method,distribution=m,task=t,model=obs,count=len(old),
                              error=err.max(),changed=(err>1.e-8).sum()))
        tab(424,'parity',check)
        assert all(v['changed']==0 for v in check),[v for v in check if v['changed']]


def summary(groups):
    out=[];eff=[];geom=[]
    for g in groups:
        d=pd.read_csv(OUT/(g+'-predictions.csv'))
        s=pd.read_csv(OUT/(g+'-checks.csv'))
        for tag in ([*LCD,g]if g=='LCD'else [g]):
            h=d if tag==g else d[d.tag==tag]
            b=s if tag==g else s[s.tag==tag]
            for name in b.columns.difference(['tag','cue','last','index','first']):
                v=b[name].dropna()
                geom.append(dict(g=tag,key=name,n=len(v),low=v.min(),median=v.median(),high=v.max(),mean=v.mean()))
            for (m,t,obs),df in h.groupby(['distribution','task','model']):
                a=df.pivot(index=['tag','person','number'],columns='method',values='hit')
                def collect(k,v):
                    w=v.dropna()
                    val=w.groupby(['tag','person']).mean()
                    ii=idx(tag,val.index.get_level_values('tag'),seed=424)
                    return dict(g=tag,distribution=m,task=t,model=obs,method=k,people=len(val),trials=len(w),
                                **interval(val.to_numpy(),ii))
                for k in a:
                    out.append(collect(k,a[k]))
                    for ref in ('anchor','single','paired'):
                        if ref not in a or k==ref:continue
                        eff.append(dict(**collect(k,a[k]-a[ref]),reference=ref))
    tab(424,'geometry',geom);tab(424,'utility',out);tab(424,'changes',eff)
    print(pd.DataFrame(out).query("g in ['LCD','BS']").pivot(index=['g','distribution','task','model'],
                             columns='method',values='estimate').round(4).to_string())


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:solve(g)
