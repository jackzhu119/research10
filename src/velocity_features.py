"""Wang release signed affine residuals, independently held people and runs."""
from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from wang_full import file,source
from stieger_eeg import digest
from scalp import LABELS,triad
from wide_data import SMALL
from continuous_clock import signflip
from stats_common import describe,holm

def read(base,r):
    f=file(base,r.source)
    origin=base/'wang'/f.name
    for name in [origin,f]:
        d=json.loads(name.with_suffix('.json').read_text())
        assert d['sha256']==r.sha256 and d['derived']==digest(name)
    with np.load(f) as q,np.load(origin) as z:
        n=q['n']
        np.testing.assert_array_equal(n*40,z['duration'])
        assert q['channels'].tolist()==LABELS
        waves=np.split(q['central'],40*n.cumsum()[:-1])
        amps=np.split(q['amp'].astype(float),np.maximum(0,n-3).cumsum()[:-1])
        for i,(h,x,amp,pos) in enumerate(zip(n,waves,amps,z['xy'],strict=True)):
            if (r.person,r.visit,r.run,r.axis,i)==(2,4,1,'2D',0):continue
            path=np.vstack([np.zeros((1,pos.shape[-1])),pos[:h-1]])
            assert len(x)==40*h and len(amp)==max(0,h-3)
            yield i,x,amp,path

CENTRAL=['C3','C4']
TIME=[f'{v}_{k:+d}' for k in range(-4,5) if k for v in CENTRAL]
OCT=[f'{v}_hz{f}' for v in CENTRAL for f in [6,24]]
NONLINEAR=['sq3','sq4','prod','log3','log4']
COLS=LABELS+TIME+OCT+NONLINEAR+['fixed','reverse']
METHODS={'fixed':['fixed'],'central':CENTRAL,'scalp':LABELS,'timing':CENTRAL+TIME,
         'spectral':CENTRAL+OCT,'nonlinear':CENTRAL+NONLINEAR,'joint':COLS[:-2],'reverse':['reverse']}
SITES=SMALL[:2]

def features(x,amp,path,axis):
    n=len(path)
    support=np.arange(4,n-3-4)
    if len(support)<2:return
    v=np.diff(path[3:],axis=0)[support,1 if axis=='2Y' else 0]
    assert np.isfinite(v).all()
    y=v-v.mean()
    if not np.any(y):return
    y=y/np.sqrt(np.mean(y**2))
    c=amp[:,SITES]
    scale=np.sqrt(c[support].var(0).sum())
    if not scale>0:return
    a,b=c[support].T/scale
    # A nonzero clock shift has matched support at both ends. No bridging.
    delay=np.column_stack([c[support+k] for k in range(-4,5) if k])/scale
    z=np.ascontiguousarray(x.T,dtype='f')
    current=np.sqrt(triad(z,40*support[:,None]+np.arange(2)*len(x)))
    np.testing.assert_allclose(c[support],current[:,:,1],rtol=1.e-6)
    octave=current[:,:,[0,2]].reshape(len(a),-1)/scale
    fixed=b-a if axis in ('LR','2X') else -a-b
    w=np.column_stack([amp[support]/scale,delay,octave,a*a,b*b,a*b,np.log(a),np.log(b),fixed,fixed[::-1]])
    assert w.shape==(len(y),len(COLS)) and np.isfinite(w).all()
    return np.column_stack([w-w.mean(0),y])

def person(job):
    base,p=job
    table=pd.concat([source(True),source(False)])
    rows={};counts={}
    for r in table[(table.person==p)&(table.run>0)&(table.run%3!=1)].itertuples():
        for i,x,amp,path in read(base,r):
            for ax in (['2X','2Y'] if r.axis=='2D' else [r.axis]):
                key=(ax,p,2 if r.run%3==2 else 3)
                a=features(x,amp,path,ax)
                cnt=counts.setdefault(key,[0,0,0,0]);cnt[0]+=1
                if a is None:cnt[1]+=1;continue
                cnt[2]+=len(a);cnt[3]+=1
                rows.setdefault(key,[]).append(a)
    result={}
    for k,v in rows.items():
        z=np.concatenate(v)
        left=np.concatenate([a[:-1] for a in v])
        right=np.concatenate([a[1:] for a in v])
        # Normalization of residual autocorrelation uses only adjacent within-trial samples.
        result[k]=(z.T@z/len(z),left.T@right,(left.T@left+right.T@right)/2,counts[k],
                   z if k[2]==2 and p!=1 else None)
    return result

def fit(data,axis):
    import statsmodels.api as sm
    scores=[];beta=[];verify=[]
    for p in range(1,9):
        train=[data[axis,j,2] for j in range(1,9) if p!=j]
        m=np.mean([v[0] for v in train],axis=0)
        test,left,den,counts,_=data[axis,p,3]
        for key,names in METHODS.items():
            ix=np.array([COLS.index(u) for u in names])
            mat=m[np.ix_(ix,ix)]
            b,_,rank,s=np.linalg.lstsq(mat,m[ix,-1],rcond=None)
            c=np.zeros(len(COLS)+1);c[ix]=b;c[-1]=-1
            cond=np.sqrt(s.max()/s.min())
            assert rank==len(ix)
            if p==1:
                z=np.concatenate([a[-1][:,np.r_[ix,-1]]/np.sqrt(len(a[-1])) for a in train])
                check=sm.OLS(z[:,-1],z[:,:-1],hasconst=False,missing='raise').fit()
                np.testing.assert_allclose(b,check.params,atol=1.e-8,rtol=1.e-7)
                verify.append(dict(axis=axis,method=key,version=sm.__version__,observations=len(z),
                                   max_error=abs(b-check.params).max(),condition=check.condition_number))
            sse=c@test@c
            pred=c.copy();pred[-1]=0
            rho=(pred@test[:,-1])/np.sqrt(pred@test@pred*test[-1,-1])
            scores.append(dict(axis=axis,person=p,method=key,rank=rank,condition=cond,mse=sse,rho=rho,lag1=(c@left@c)/(c@den@c)))
            for label,value in zip(names,b,strict=True):beta.append(dict(axis=axis,person=p,method=key,feature=label,weight=value))
    return pd.DataFrame(scores),pd.DataFrame(beta),pd.DataFrame(verify)

def run(base,dest,n):
    with ProcessPoolExecutor(max_workers=n) as pool:
        data={k:v for d in pool.map(person,[(base,p) for p in range(1,9)]) for k,v in d.items()}
    coverage=pd.DataFrame([dict(axis=a,person=p,run=r,trials=v[3][0],excluded=v[3][1],frames=v[3][2],kept=v[3][3]) for (a,p,r),v in data.items()])
    scores,weights,checks=(pd.concat(g,ignore_index=True) for g in zip(*(fit(data,a) for a in ['LR','UD','2X','2Y']),strict=True))
    out=coverage.groupby(['axis','run'])[['trials','excluded','frames','kept']].sum().reset_index()
    agg=scores.groupby(['axis','method']).agg(mse=('mse','mean'),rho=('rho','mean'),lag1=('lag1','mean'),
            rank=('rank','min'),condition=('condition','max')).reset_index()
    coef=weights.groupby(['axis','method','feature']).weight.agg(['mean','min','max']).reset_index()
    tests=[]
    for ax,z in scores.groupby('axis'):
        g=z.pivot(index='person',columns='method',values='mse')
        for m in g.columns.drop('central'):
            x=g.central-g[m]
            tests.append(dict(axis=ax,method=m,primary=ax=='LR' and m in ['scalp','spectral','timing','nonlinear'],
                       exact=signflip(x),**describe(x)))
    e=pd.DataFrame(tests);assert e.primary.sum()==4
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'exact'])
    dest.mkdir(exist_ok=True,parents=True)
    for name,d in dict(support=out,models=agg,weights=coef,tests=e,independent=checks).items():
        d.to_csv(dest/(name+'.csv'),index=False)
    print(out.to_string(index=False))
    print(agg.pivot(index='method',columns='axis',values='mse').round(6).to_string())
    print(e.query('primary')[['method','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
    print(agg[agg.axis=='LR'].round(6).to_string(index=False))
    print(coef.query("axis=='LR' and method=='joint'").assign(size=lambda z:abs(z['mean'])).nlargest(12,'size').round(4).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
