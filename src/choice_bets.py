"""S237. Apply conditional probabilities only to the audit, never to fit a classifier."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from thapa_history import predicted,MODELS
from thapa_audit import trials
from thapa_native import ROOT,KEY
from thapa_classify import G,WINDOWS,lag_indices
from choice_types import law
from rank_evidence import midrank,log_average

LAWS=[('P0',0,False),('P1',1,False),('P2',2,False),('R0',0,True),('R1',1,True)]
TARGETS=[m+'_'+t for m in ['EEG31','EOG','ACC']for t in ['before','early','pre']]

def scores(base):
    h,q=predicted(trials(base))
    with np.load(base/'s236/primary.npz')as z:
        for k,a in dict(index=h.index,modalities=G,times=WINDOWS,y=h.y,person=h.person,previous=h.previous,
                        day=h.day,segment=h.segment).items():np.testing.assert_array_equal(z[k],a)
        v=z['scores']
    pairs=lag_indices(h)
    d={name:q[:,j]for j,name in enumerate(MODELS)}
    for lag,name in [(1,'last'),(2,'second_last')]:
        y=h['previous' if lag==1 else 'previous2'].values
        d[name]=np.where(y[:,None]>=0,np.eye(4)[y],np.nan)
    for m in ['EEG31','EOG','ACC']:
        for j,t in enumerate(WINDOWS):
            score=v[:,G.index(m),j]
            name=m+'_'+t
            d[name]=score
            prev=np.full_like(score,np.nan);prev[pairs]=score[pairs-1]
            d['old_'+name]=prev
    return h.reset_index(names='native'),list(d),np.stack(list(d.values()),axis=1)

def path(h,k,r,c=4):
    n=len(h);idx=h.reset_index(drop=True)
    if h.person.nunique()!=1:raise ValueError
    parts=[];summary=[];acc=0
    for _,g in idx.groupby(KEY+['segment'],sort=False):
        if not np.array_equal(g.index,acc+np.arange(len(g))) or np.any(np.diff(g.trial)!=1):raise ValueError
        acc+=len(g)
        d=law(g.y.to_numpy(),c,k,r)
        degrees=(d['p']>0).sum(1)
        summary.append(dict(n=len(g),conditioned=(~d['active']).sum(),one=(degrees==1).sum(),two=(degrees==2).sum(),
            three=(degrees==3).sum(),four=(degrees==4).sum(),opportunity=(degrees>1).sum(),bits=d.pop('bits'),
            wrong_prop=d['nonlocal_law'].sum(),forbidden=((d['p']==0)&(d['proportions']>0)).any(axis=1).sum(),
            forced=((degrees==1)&((d['proportions']>0).sum(1)>1)).sum()))
        parts.append(d)
    assert acc==n
    return {key:np.concatenate([d[key] for d in parts])for key in parts[0]},pd.DataFrame(summary)

def ranks(a):
    """Fractional midrank 0..1, inclusive. Center on .5 for all ties."""
    c=a.shape[-1]
    gap=a[...,None]-a[...,None,:]
    return .5+.5*np.sign(gap).sum(-1)/(c-1)

def bets(d,data,day):
    s=np.asarray(data);n,m,c=s.shape
    # The permutation before a given step depends on the observed prefix only.
    # Coordinates are then compared with the corresponding previous ranks.
    perm=d['order']
    v=np.take_along_axis(s,perm[:,None,:],axis=2)
    valid=d['active'][:,None]&np.isfinite(v).all(axis=-1)
    a=np.full_like(v,.5);b=a.copy()
    b[valid]=ranks(v[valid])
    groups=(1+np.max(d['context']))*np.asarray(day)+d['context']
    for j in range(m):
        sel=valid[:,j]
        if sel.any():a[sel,j]=midrank(v[sel,j],groups[sel])
    def gain(u):
        z=np.take_along_axis(u,d['symbol'][:,None,None],axis=2)[...,0]
        # Subtract before aggregating to keep every all-tied event exactly neutral.
        return ((z[:,:,None]-u)*d['p'][:,None,:]).sum(axis=-1)
    return np.stack([gain(a),gain(b)],axis=0)

def recorded(base):
    h,names,values=scores(base)
    people=[];streams=[];raw=[]
    for pid,g in h.groupby('person'):
        for model,k,r in LAWS:
            d,sz=path(g,k,r)
            streams.append(sz.assign(person=pid,law=model))
            a=bets(d,values[g.index],g.day.values)
            if model=='P1':assert not np.any(a[0,:,names.index('transition')])
            if r:assert not np.any(a[0,:,names.index('rank')])
            assert not np.any(a[:,:,names.index('uniform')])
            loge=log_average(a.transpose(0,2,1))
            n_active=(d['p']>0).sum(axis=-1)>1
            for j,style in enumerate(['current_context','within_trial']):
                people.append(pd.DataFrame(dict(person=pid,law=model,style=style,score=names,
                   n=len(g),opportunity=n_active.sum(),contributing=np.count_nonzero(a[j],axis=0),
                   d_all=a[j].mean(0),d_per_opportunity=a[j].sum(0)/max(1,n_active.sum()),loge=loge[j])))
            raw.append(pd.DataFrame(dict(native=g.native.values,person=pid,law=model,
                    symbol=d['symbol'],context=d['context'],active=d['active'],
                    p0=d['p'][:,0],p1=d['p'][:,1],p2=d['p'][:,2],p3=d['p'][:,3])))
    return pd.concat(people,ignore_index=True),pd.concat(streams,ignore_index=True),pd.concat(raw,ignore_index=True)

def evidence(v):
    z=v.loge.values
    s=logsumexp(z);n=len(z);loo=np.delete(z,np.argmax(z))
    assert n==v.person.nunique() and n>1
    return dict(people=n,log_mean_e=s-np.log(n),mean_e=np.exp(s-np.log(n)),median_log_e=np.median(z),
           over_one=(z>1e-12).sum(),max_share=np.exp(z.max()-s),remove_max_mean_e=np.exp(logsumexp(loo)-np.log(n-1)))
def aggregations(p):
    data=[]
    for (style,method),v in p.groupby(['style','score']):
        for law,a in v.groupby('law'):
            data.append(dict(style=style,score=method,law=law,**evidence(a),d_all=a.d_all.mean(),
                d_per_opportunity=a.d_per_opportunity.mean(),positive=(a.d_all>0).sum(),contributing=a.contributing.sum()))
        mn=v.loc[v.groupby('person').loge.idxmin()]
        data.append(dict(style=style,score=method,law='union',**evidence(mn)))
    return pd.DataFrame(data)
def main(base):
    pri=base/'s237';pri.mkdir(exist_ok=True)
    out=ROOT/'results/S237';out.mkdir(exist_ok=True)
    p,s,t=recorded(base)
    p.to_csv(pri/'people.csv',index=False);s.to_csv(pri/'streams.csv',index=False);t.to_csv(pri/'paths.csv.gz',index=False)
    h=s.drop(columns='person').groupby('law').sum()
    h['segments']=s.groupby('law').size()
    h['no_alternatives']=s.bits.eq(0).groupby(s.law).sum()
    h.to_csv(out/'support.csv')
    z=aggregations(p)
    z.to_csv(out/'summary.csv',index=False)
    x=z[(z.law=='union')&z.score.isin(TARGETS)&(z['style']=='current_context')].dropna(axis=1).copy()
    assert len(x)==len(TARGETS)==9
    x['adjusted_bound']=np.minimum(1,len(TARGETS)/x.mean_e)
    x.to_csv(out/'primary.csv',index=False)
    print(h.round(1).to_string());print(x.round(5).to_string(index=False))
    print(z[(z['style']=='current_context')&z.score.isin(TARGETS+['rank','transition','position','old_EEG31_pre','EEG31_move','ACC_move'])].pivot(
                 index='score',columns='law',values='log_mean_e').round(3).to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
