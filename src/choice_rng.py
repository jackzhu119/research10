"""S239. Causal prediction of human random generation and atmospheric controls.
Data CC BY 4.0 Angelike & Musch OSF xwzup and models OSF sygdu.
The authors' cycling feature is implemented independently. No original Stan
weights, test choices, participant characteristics or latencies in predictors.
"""
import sys
from pathlib import Path
from itertools import groupby
import hashlib
import numpy as np
import pandas as pd
from choice_logit import histories,fit,logp,tie_score
from thapa_history import smoothed
from stats_common import describe,holm
from thapa_native import ROOT

SPECS=dict(physical=[0,1],lag=[0,1,2],rank=[0,1,3],joint=[0,1,2,3],
           count=[0,1,2,3,4],saturated=[0,1,2,3,*range(5,14)])
CONTRASTS=[('lag','physical'),('rank','physical'),('joint','lag'),('joint','rank'),
           ('count','joint'),('saturated','joint'),('joint','uniform')]
def load(base):
    p=base/'research/human'
    sha=pd.read_csv(ROOT/'catalog/source_ChoiceRNG.csv')
    for record in sha.itertuples():
        f=p/record.node/record.file
        assert f.stat().st_size==record.size and hashlib.sha256(f.read_bytes()).hexdigest()==record.sha256
    d=pd.read_csv(p/'xwzup/data.csv',usecols=['number_choices','number_choices_latencies','seriousness_check'])
    def arr(k):return d[k].str.split(',',expand=True).astype(int).to_numpy()
    y=arr('number_choices')-1;lat=arr('number_choices_latencies')
    z=pd.read_csv(p/'xwzup/true_random_sequences.csv').to_numpy()-1
    assert y.shape==lat.shape==(851,200) and z.shape==(830,200)
    for a in (y,z):assert np.all(np.isin(a,np.arange(9)))
    def runlength(row):return max(len(list(v))for k,v in groupby(row))
    checks=dict(dice=np.arange(len(d))!=473,serious=d.seriousness_check.to_numpy()==1,
            nine=np.array([len(set(q))==9 for q in y]),no_run50=np.array([runlength(q)<50 for q in y]),
            median=np.median(lat,1)<2000)
    a=np.ones(len(y),bool);rows=[dict(stage='raw',kept=a.sum())]
    for k,h in checks.items():
        a&=h;rows.append(dict(stage=k,kept=a.sum()))
    assert a.sum()==len(z)
    groups={'human_all':(y,np.arange(1,1+len(y))),'human':(y[a],np.flatnonzero(a)+1),'atmospheric':(z,np.arange(1,1+len(z)))}
    duplicates=[dict(cohort=k,rows=len(x),unique=len(np.unique(x,axis=0)),
          joint_with_other=len(set(map(tuple,x))&set(map(tuple,z if k.startswith('human')else y))))for k,(x,_)in groups.items()]
    return groups,pd.DataFrame(rows),pd.DataFrame(duplicates)

def grid():
    j=np.arange(9)
    loc=np.column_stack((j%3,2-j//3))
    return np.linalg.norm(loc[None]-loc[:,None],axis=-1)
def design(y):
    """Protocol positions 2..200. Preserves true past across the train/test boundary."""
    lag,rnk,count,seen=histories(y,9)
    d=np.stack([np.eye(9)[y[:-1]],grid()[y[:-1]],np.log2(lag[1:]),rnk[1:]/8,
                count[1:]-count[1:].mean(1,keepdims=True)],axis=-1)
    x=np.concatenate([d,np.eye(9)[rnk[1:]]],axis=-1)
    # Rank histogram only: unseen options equally share all vacant rank columns.
    candidates=np.arange(9)[None,None,:]
    unvisited=count[1:,:,None]==0
    mix=(candidates>=seen[1:,None,None])/np.maximum(1,9-seen[1:,None,None])
    rank=np.where(unvisited,mix,x[...,5:])
    return x,rank

def grade(logq,y):
    p=np.exp(logq)
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-11,rtol=0.)
    ll=np.take_along_axis(logq,y[...,None],axis=-1)[...,0]
    hit=tie_score(logq,y)
    conf=p.max(axis=-1)
    brier=1+(p**2).sum(-1)-2*np.exp(ll)
    return dict(nats=ll.mean(-1)+np.log(9),accuracy=hit.mean(-1),confidence=conf.mean(-1),brier=brier.mean(-1))
def baselines(y,r,designs):
    train=np.arange(1,100);n=len(y)
    count=np.eye(9)[y[:,:100]].sum(1)
    marg=np.broadcast_to(smoothed(count)[:,None,:],(n,100,9))
    d=r[:,0:99][np.arange(n)[:,None],np.arange(99)[None,:],y[:,train]]
    v=smoothed(d.sum(1))
    rank_hist=(r[:,99:]*v[:,None,None,:]).sum(-1)
    oldest=designs[:,99:,:,2]
    return {'marginal':np.log(marg),'rank_hist':np.log(rank_hist),'uniform':np.full_like(marg,-np.log(9))},tie_score(oldest,y[:,100:]).mean(1)
def models(x,truth,rows,scope):
    n=len(rows)
    z={k:np.full((n,100,9),np.nan)for k in SPECS};fitrows=[]
    # In the personal fit the test data of an individual are never used to train.
    # In the cross-person fit no training row from the held fold is used.
    ids=rows if scope=='self' else rows%5
    for label in np.unique(ids):
        te=ids==label;tr=te if scope=='self' else ~te
        y=truth[tr,1:100].ravel()
        source=x[tr,:99].reshape(len(y),9,14)
        other=x[te,99:]
        for name,col in SPECS.items():
            a=source[...,col]
            beta,bound=fit(a,y)
            z[name][te]=logp(other[...,col],beta)
            fitrows.append(dict(model=name,scope=scope,fold=label,n=len(y),gap=bound,
                                **{'v'+str(j):b for j,b in zip(col,beta)}))
    return z,pd.DataFrame(fitrows)

def analyze(y,idx,name,personal=None):
    pairs=list(map(design,y))
    x=np.stack([z[0]for z in pairs]);r=np.stack([z[1]for z in pairs]);del pairs
    yte=y[:,100:];pieces=[];fits=[];row=[]
    base,old=baselines(y,r,x)
    for k,v in base.items():
        row.append(pd.DataFrame(dict(person=idx,method=k,**grade(v,yte))))
    row.append(pd.DataFrame(dict(person=idx,method='oldest',accuracy=old)))
    fixed=pd.concat(row,ignore_index=True)
    for scope in ['self','outside']:
        if scope=='self' and personal is not None:
            rows,fit0=personal
            pieces.append(rows[(rows.scope==scope)&rows.person.isin(idx)].copy())
            fits.append(fit0[(fit0.scope==scope)&fit0.fold.isin(idx)].copy())
            continue
        z,fit0=models(x,y,idx,scope)
        fits.append(fit0)
        for k,logq in z.items():
            pieces.append(pd.DataFrame(dict(person=idx,method=k,scope=scope,**grade(logq,yte))))
        pieces.append(fixed.assign(scope=scope))
    h=pd.concat(pieces,ignore_index=True).assign(cohort=name)
    f=pd.concat(fits,ignore_index=True).assign(cohort=name)
    tests=[]
    for scope,s in h.groupby('scope'):
        assert len(s)==len(idx)*10 and not s.duplicated(['person','method']).any()
        q=s.pivot(index='person',columns='method',values='nats')
        for a,b in CONTRASTS:
            v=(q[a]-q[b]).to_numpy()
            # Blocked allocation to avoid materializing a draws by people matrix.
            base0=describe(v,draws=2)
            rand=np.random.default_rng(12202026)
            m=np.concatenate([rand.choice(v,(1000,len(v))).mean(1)for _ in range(20)])
            base0['lo'],base0['hi']=np.percentile(m,[2.5,97.5])
            tests.append(dict(cohort=name,scope=scope,test=a+'-'+b,**base0))
    t=pd.DataFrame(tests)
    for k in ['p','sign_p']:t['holm_'+k]=holm(t[k].fillna(1))
    return h,f,t

def main(base):
    out=ROOT/'results/S239';out.mkdir(exist_ok=True)
    pri=base/'s239';pri.mkdir(exist_ok=True)
    groups,a,b=load(base);a.to_csv(out/'screen.csv',index=False);b.to_csv(out/'availability.csv',index=False)
    rows=[];est=[];res=[];personal=None
    for name,(y,idx)in groups.items():
        h,f,t=analyze(y,idx,name,personal if name=='human'else None)
        if name=='human_all':personal=(h,f)
        h.to_csv(pri/(name+'.csv'),index=False);f.to_csv(pri/(name+'_fits.csv'),index=False)
        rows.append(h);est.append(f);res.append(t)
    h=pd.concat(rows);f=pd.concat(est);t=pd.concat(res)
    t.to_csv(out/'tests.csv',index=False)
    s=h.groupby(['cohort','scope','method']).agg(rows=('person','size'),accuracy=('accuracy','mean'),nats=('nats','mean'),
              confidence=('confidence','mean'),brier=('brier','mean'))
    s.to_csv(out/'summary.csv')
    f.groupby(['cohort','scope','model']).agg(fits=('gap','size'),max_excess_per_trial=('gap','max'),
                  repeat=('v0','mean'),distance=('v1','mean'),log_lag=('v2','mean'),rank=('v3','mean'),count=('v4','mean')).to_csv(out/'fit.csv')
    print(a.to_string(index=False));print(b.to_string(index=False))
    print(s[['accuracy','nats']].unstack(['cohort','scope']).round(4).to_string())
    print(t[t.cohort=='human'][['scope','test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
