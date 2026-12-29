"""S574-S575. Paired inference on persons. No stacking of sites, days or folds."""
import json,sys
from hashlib import sha256
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binomtest,rankdata
from rest_sources import BASE,ROOT,VIEWS,CHECK,digest,tab
from rest_blind import OUT,METHODS
from rest_mdm import MOTOR

DEST=BASE/'s575score'
B=10000
TOL=1.e-12


def holm(ps):
    p=np.array(ps)
    idx=np.argsort(p)
    ans=np.empty_like(p,dtype=float)
    ans[idx]=np.minimum(1.,np.maximum.accumulate(p[idx]*(len(p)-np.arange(len(p)))))
    return ans


@lru_cache(40)
def sample(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),B)


def assess(x,seed,draws=None):
    x=np.array(x)
    assert x.ndim==1 and np.isfinite(x).all()
    n=len(x)
    if draws is None:draws=sample(n,seed)@x/n
    lo,hi=np.quantile(draws,[.025,.975])
    a=int((x>TOL).sum());b=int((x< -TOL).sum())
    p=binomtest(a,a+b).pvalue if a+b else 1.
    return dict(n=n,mean=x.mean(),lo=lo,hi=hi,better=a,worse=b,tied=n-a-b,p_sign=p)


def true_metrics(y,s,base):
    pred=s>0
    l=1-pred[...,y==0].mean(-1)
    r=pred[...,y==1].mean(-1)
    ok=pred==y;orig=(base>0)==y
    ba=(l+r)/2
    return dict(ba=ba,lower=np.minimum(l,r),left=l,right=r,gap=abs(l-r),
        accuracy=ok.mean(-1),agree=(ok==orig).mean(-1),corrected=(ok&~orig).mean(-1),
        broken=(~ok&orig).mean(-1),bias=pred.mean(-1)-.5)


def auc(y,s):
    n=int(y.sum())
    return (rankdata(s,axis=-1)[...,y==1].sum(-1)-n*(n+1)/2)/(n*(len(y)-n))


def average(y,s,base,ax=-1):
    m={k:x.mean(axis=ax)for k,x in true_metrics(y,s,base).items()}
    np.testing.assert_allclose(m['lower'],m['ba']-.5*m['gap'],atol=1e-13)
    return m


def pairs(m):
    n=len(m)
    return (m.sum(1)-m.diagonal())/(n-1)


def donor_test(a,seed=574):
    """All mismatches per person and Monte Carlo randomization of the matching.

    For the cluster bootstrap, draw subject identities once for both roles.
    Another copy of the same identity is not an independent donor.
    """
    n=len(a)
    if n<3:raise ValueError('No matched comparison')
    d=a.diagonal()-pairs(a)
    w=sample(n,seed)
    out=a.copy()
    np.fill_diagonal(out,0.)
    counts=n-w
    den=np.where(counts>0,counts,1)
    # A bootstrap with only a single distinct person has no control donors.
    good=counts.min(1)>0
    draws=((a.diagonal()-w@out.T/den)*w).sum(1)[good]/n
    g=assess(d,seed,draws=draws)
    rng=np.random.default_rng([seed,n])
    # Fixed outcomes and fixed donor set. No Gaussian assumptions for a swap.
    expectation=a.mean()
    target=abs(a.diagonal().mean()-expectation)
    extreme=0
    for _ in range(100):
        ix=np.argsort(rng.random((1000,n)),axis=1)
        v=a[np.arange(n),ix].mean(1)
        extreme+=np.sum(abs(v-expectation)>=target-TOL)
    return {**g,'p_assign':(extreme+1)/100001,'boot_valid':len(draws)}


def read(k):
    meta=json.loads((CHECK/(k+'.json')).read_text())
    f=VIEWS/'labels'/(k+'.npz')
    if digest(f)!=meta['truth']:raise ValueError('Truth receipt')
    y=np.load(f)['y'].astype(int)
    with np.load(OUT/(k+'.npz'))as z:v={n:z[n]for n in z.files}
    assert set(y[~v['prefix']])=={0,1}
    return y,v


def roster(tag):
    seal=pd.read_csv(ROOT/f'results/S574/seal_{tag}.csv')
    for row in seal.itertuples():
        if row.dataset=='PhysioNet':keys=[f'phy-{p:03d}'for p in range(1,110)]
        elif row.dataset=='Stieger':keys=[f'stg-{p:02d}-{row.visit}'for p in range(1,63)]
        elif row.dataset=='Graz':
            keys=[f'graz-{p:02d}-{row.visit}'for p in range(1,10) if (p,row.visit)!=(4,1)]
        elif row.dataset in ('Cho','Dreyer'):
            keys=[f'{row.dataset.lower()}-{p:02d}' for p in range(1,1+dict(Cho=52,Dreyer=87)[row.dataset])]
        else:keys=[f'lee-{p:02d}-{row.visit}-{row.phase}'for p in range(1,55)]
        g=sha256(''.join(digest(OUT/(k+'.npz'))for k in keys).encode()).hexdigest()
        assert len(keys)==row.n and g==row.digest
        name=f'{row.dataset}{row.visit}_{row.phase}'
        if name.startswith(('Lee','Cho','Dreyer')):
            yield name+'_pilot',keys[:1]
            keys=keys[1:]
        yield name,keys


def rest_group(name,keys,data):
    n=len(data)
    donor=name.startswith('Lee2')
    previous=[]
    if donor:
        for k in keys:
            with np.load(OUT/(k.replace('-2-','-1-')+'.npz'))as z:
                previous.append({h:z[h]for h in ('full_rest','intact_rest')})
    donors={};records=[]
    for h in ['full','intact']:
        std='rest' if h+'_rest'in data[0][1]else 'pre'
        a=h+'_'+std
        pool=np.stack([d[a]for _,d in data])
        raw=[(std,pool)]
        if donor:raw.append(('previous',np.stack([d[h+'_rest']for d in previous])))
        for i,(y0,d)in enumerate(data):
            for support,take in [('after',~d['prefix']),('all',np.ones(len(y0),bool))]:
                if support=='all'and std=='pre':continue
                y=y0[take];z=d[h][:,take]
                values={'zero':np.zeros(5),std:d[a]}
                if h+'_closed'in d:values['closed']=d[h+'_closed']
                if support=='after':values.update(pre=d[h+'_pre'],task=d[h+'_task'])
                if donor:values['previous']=previous[i][h+'_rest']
                if n>1:
                    values['other_mean']=(pool.sum(0)-pool[i])/(n-1)
                rank=auc(y,z)
                b=dict(dataset=name,i=i,head=h,support=support,events=len(y))
                for method,shift in values.items():
                    s=z-shift[:,None]
                    np.testing.assert_allclose(auc(y,s),rank,atol=TOL)
                    m=average(y,s,z)
                    records.append(dict(**b,method=method,**m,auc=rank.mean()))
                if n>1:
                    for source,offset in raw:
                        stats=average(y,z[None,:,:]-offset[:,:,None],z)
                        row={k:((v.sum()-v[i])/(n-1))for k,v in stats.items()}
                        records.append(dict(**b,method='swap_'+source,**row,auc=rank.mean()))
                        if support=='after'and h=='full':
                            for met in ('lower','ba'):
                                donors.setdefault((source,met),[]).append(stats[met])
    return records,{k:np.array(x)for k,x in donors.items()}


def lost_group(name,data):
    rec=[]
    for i,(y,d)in enumerate(data):
        take=~d['prefix'];y=y[take];s=d['intact'][:,take]
        ref=d['intact_rest'if'intact_rest'in d else'intact_pre']
        ideal=s-ref[:,None]
        for ch in MOTOR:
            batch=np.stack([ideal]+[d[ch+'_'+m]for m in METHODS])
            vals=average(y,batch,ideal)
            vals['auc']=auc(y,batch).mean(-1)
            for j,m in enumerate(['intact']+METHODS):
                rec.append(dict(dataset=name,i=i,site=ch,method=m,events=len(y),
                            **{k:v[j]for k,v in vals.items()}))
    return rec


MAIN=['PhysioNet1_MI','Lee1_test']


def run(tag):
    DEST.mkdir(exist_ok=True,parents=True)
    absolute=[];effects=[];sites=[];summary=[];delta=[];trials=[]
    for name,keys in roster(tag):
        data=[read(k)for k in keys]
        a,m=rest_group(name,keys,data)
        u=pd.DataFrame(a)
        u.to_csv(DEST/f'rest-{name}.csv',index=False)
        c0=pd.DataFrame(lost_group(name,data))
        c0.to_csv(DEST/f'loss-{name}.csv',index=False)
        trials.append(dict(dataset=name,n=len(data),total=sum(len(y)for y,d in data),
            query=sum((~d['prefix']).sum()for y,d in data)))
        for (head,support),b in u.groupby(['head','support']):
            own='rest'if 'rest'in set(b.method)else'pre'
            temp={a:g.sort_values('i').reset_index()for a,g in b.groupby('method')}
            ix=dict(dataset=name,head=head,support=support)
            for method,g in temp.items():
                vals={k:g[k].mean()for k in ['ba','lower','left','right','accuracy','gap','auc','corrected','broken','bias']}
                absolute.append(dict(**ix,method=method,n=len(g),**vals))
            for method,g in temp.items():
                if method==own:continue
                for met in ('lower','ba','accuracy','gap','left','right'):
                    v=temp[own][met].values-g[met].values
                    params=assess(v,574)
                    if method=='swap_'+own and head=='full'and support=='after'and met in ('lower','ba'):
                        params=donor_test(m[own,met])
                        np.testing.assert_allclose(params['mean'],v.mean(),atol=TOL)
                        np.save(DEST/(name+'_'+met+'.npy'),m[own,met])
                    effects.append(dict(**ix,method=own,vs=method,metric=met,**params))
            if 'previous'in temp and head=='full' and support=='after'and len(data)>1:
                for met in ('lower','ba'):
                    effects.append(dict(**ix,method='previous',vs='swap_previous',metric=met,
                        **donor_test(m['previous',met])))
        cols=['ba','lower','left','right','accuracy','gap','auc','corrected','broken','agree','bias']
        pooled=c0.groupby(['i','method'],as_index=False)[cols].mean()
        for site,b in [('all',pooled),*c0.groupby('site')]:
            by={a:g.sort_values('i').reset_index()for a,g in b.groupby('method')}
            for method,g in by.items():
                sites.append(dict(dataset=name,site=site,method=method,n=len(g),
                             **{k:g[k].mean()for k in cols}))
            for method,g in by.items():
                if method=='conditional':continue
                for met in ('ba','agree','lower','auc','accuracy'):
                    v=by['conditional'][met].values-g[met].values
                    if site=='all':
                        delta.append(dict(dataset=name,vs=method,metric=met,**assess(v,575)))
                    elif method in ('spline','refit','intact')and met in ('ba','agree'):
                        summary.append(dict(dataset=name,site=site,vs=method,metric=met,**assess(v,575)))
        print(name,len(data),trials[-1]['query'],flush=True)
    for i,tb in [(574,dict(counts=trials,absolute=absolute,changes=effects)),
                 (575,dict(sites=sites,changes=delta,by_site=summary))]:
        for k,r in tb.items():tab(i,k+'_'+tag,r)


def conclude():
    for n in (574,575):
        t=pd.concat([pd.read_csv(ROOT/f'results/S{n}/changes_{j}.csv')for j in ('base','1')])
        t=t[t.dataset.isin(MAIN)].copy()
        if n==574:
            t=t[(t['head']=='full')&(t.support=='after')&(t['method']=='rest')&
                (t.metric=='lower')&t.vs.isin(['zero','swap_rest'])].copy()
        else:t=t[((t.vs=='spline')&(t.metric=='agree'))|((t.vs=='refit')&(t.metric=='ba'))].copy()
        assert len(t)==4
        t['holm']=holm(t.p_sign)
        if n==574:
            ix=t.p_assign.notna()
            t.loc[ix,'holm_assign']=holm(t.loc[ix,'p_assign'])
        tab(n,'primary',t)
        print(t[['dataset','vs','metric','mean','lo','hi','better','worse','holm']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='primary':conclude()
    else:run(sys.argv[1])
