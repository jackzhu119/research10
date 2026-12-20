"""S19. Estimate nuisance coupling on an idle axis, test on requested signs."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from stats_common import describe,holm
from stieger_eeg import rows,digest

def split():
    roster=set(rows())
    test=sorted(p for p,v in roster if v==8)
    train=sorted(set(range(1,63))-set(test))
    assert len(train)==21 and len(test)==41 and not set(train)&set(test)
    return train,test

def load(base,p,v,axis):
    parent=base/f'V{v:02d}'
    f=parent/f'S{p:02d}.npz';g=parent/f'S{p:02d}-audit.npz'
    h=json.loads(f.with_suffix('.json').read_text())
    b=json.loads(g.with_suffix('.json').read_text())
    assert h['name']==f'S{p}_Session_{v}.mat' and h['sha256_original']==b['sha256_original']
    assert h['sha256_cache']==digest(f) and b['aux_sha256']==digest(g)
    with np.load(f) as a,np.load(g) as audit:
        _,task,run,trial,y,u,end,flag=a['keys'].T
        z=audit['strict']
    signed=z[:,:,1]-z[:,:,0] if axis=='x' else -z[:,:,:2].sum(2)
    a,l,m,s=signed[:,1],signed[:,5],signed[:,4],signed[:,0]
    prior=np.r_[-1,np.where(np.diff(run)==0,y[:-1],-1)]
    ax=(y<=2) if axis=='x' else (y>=3)
    idle=(task==3)&~ax
    code=np.where(y%2,1,-1)
    attained=(u>0)&((u<=2) if axis=='x' else (u>=3))
    w=np.where(attained,np.where(u%2,1,-1),0)
    assert np.isfinite(np.c_[a,l,m,s]).all()
    return dict(run=run,y=y,prior=prior,code=code,idle=idle,active2d=(task==3)&ax,
                active1d=(task!=3)&ax,ok=(flag==0),w=w,A=a,L=l,M=m,shared=s)

def residual(x,cell):
    _,k=np.unique(cell,return_inverse=True)
    return x-(np.bincount(k,weights=x)/np.bincount(k))[k]

def contributions(d,mode):
    mask=d['idle'] if mode=='idle' else d['active2d']
    cell=d['run'][mask]
    if mode=='active':cell=cell*10+d['y'][mask]
    a,l,m,s=[residual(d[k][mask],cell) for k in ['A','L','M','shared']]
    return np.array([a@a,a@l,a@m,s@s,s@l,len(a)])

def fit(array):
    d=array.sum(0)
    return dict(late=d[1]/d[0],mean=(d[2]+d[1])/(2*d[0]),shared=d[4]/d[3],observations=int(d[5]))

def contrasts(d,mode,control='all'):
    mask=d[mode].copy()
    if control=='unmarked':mask &= d['ok']
    if control=='same_previous':mask &= d['prior']>0
    key=d['w'] if mode=='idle' else d['code']
    pairs=mask[:,None]&mask[None,:]&(key[:,None]>key[None,:])&(d['run'][:,None]==d['run'][None,:])
    if control=='same_previous':pairs &= d['prior'][:,None]==d['prior'][None,:]
    if mode=='idle':pairs &= d['y'][:,None]==d['y'][None,:]
    i,j=np.where(pairs)
    return i,j

def gain_at(l,a,slopes):
    # Compute all resampled AUC differences without a draws-by-pairs matrix.
    n=len(l)
    out=np.full(len(slopes),np.sign(l[a==0]).sum())
    for sign in (1,-1):
        idx=sign*a>0
        z=np.sort(l[idx]/a[idx])
        out+=sign*(len(z)-np.searchsorted(z,slopes,'left')-np.searchsorted(z,slopes,'right'))
    return 50*(out-np.sign(l).sum())/n

def bootstrap(train,pairs):
    rng=np.random.default_rng(12202026)
    tr=train[rng.integers(len(train),size=(20000,len(train)))].sum(axis=1)
    slopes=tr[:,1]/tr[:,0]
    n=len(pairs)
    samples=rng.integers(n,size=(len(slopes),n))
    scores=np.column_stack([gain_at(l,a,slopes) for l,a in pairs])
    avg=scores[np.arange(len(slopes))[:,None],samples].mean(1)
    truth=fit(train)['late']
    check=np.array([gain_at(l,a,np.array([truth]))[0] for l,a in pairs])
    brute=np.array([50*np.mean(np.sign(l-truth*a)-np.sign(l)) for l,a in pairs])
    np.testing.assert_allclose(check,brute,atol=1e-12)
    return dict(base=brute.mean(),resampled_mean=avg.mean(),lo=np.quantile(avg,.025),hi=np.quantile(avg,.975),
                slope_lo=np.quantile(slopes,.025),slope_hi=np.quantile(slopes,.975))
def score_visit(train,people,vis,axis):
    f=fit(train['idle']);with_label=fit(train['active'])
    estimates=[];boots=[]
    for mode in ['active1d','active2d','idle']:
        for control in ['all','same_previous','unmarked']:
            values=[];pairs=[]
            for d in people:
                i,j=contrasts(d,mode,control)
                if not len(i):continue
                a,l,m,s=[d[k][i]-d[k][j] for k in ['A','L','M','shared']]
                pairs.append((l,a))
                def auc(z):return np.sign(z).mean()*50+50
                raw=auc(l);corr=auc(l-f['late']*a);unit=auc(l-a)
                mean=(l+m)/2
                values.append(dict(raw=raw,corrected=corr,unit=unit,gain=corr-raw,vs_unit=corr-unit,
                            active_gain=auc(l-with_label['late']*a)-raw,
                            corrected_vs_active=corr-auc(l-with_label['late']*a),
                            mean_gain=auc(mean-f['mean']*a)-auc(mean),mean_raw=auc(mean),
                            shared_gain=auc(l-f['shared']*s)-raw))
            scores=pd.DataFrame(values)
            if len(scores)<2:continue
            totals=sum(len(l) for l,a in pairs)
            for col in scores:
                main=(vis==7 and control=='all' and mode!='idle' and col=='gain')
                null=50 if col in ['raw','corrected','unit','mean_raw'] else 0
                estimates.append(dict(visit=vis,axis=axis,mode=mode,control=control,metric=col,pairs=totals,
                         primary=main,null=null,**describe(scores[col],null=null)))
            if control=='all':
                bo=bootstrap(train['idle'],pairs)
                assert abs(bo['base']-scores.gain.mean())<1e-10
                boots.append(dict(visit=vis,axis=axis,mode=mode,n=len(scores),**bo))
    return estimates,boots

def analyze(base,dest,visits):
    training,tests=split()
    coef=[];est=[];boots=[]
    assert set(visits)<={6,7}
    for axis in 'xy':
        rows_=[load(base,p,5,axis) for p in training]
        tr={key:np.stack([contributions(d,key) for d in rows_]) for key in ['idle','active']}
        for key,array in tr.items():coef.append(dict(axis=axis,model=key,n=len(training),**fit(array)))
        for v in visits:
            people=[load(base,p,v,axis) for p in tests]
            estimates,draws=score_visit(tr,people,v,axis)
            est+=estimates;boots+=draws
    dest.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(est)
    if 7 in visits:
        assert df.primary.sum()==4
        df.loc[df.primary,'holm']=holm(df.loc[df.primary,'p'])
    df.to_csv(dest/'estimates.csv',index=False)
    pd.DataFrame(coef).to_csv(dest/'slopes.csv',index=False)
    pd.DataFrame(boots).to_csv(dest/'refit.csv',index=False)
    print(pd.DataFrame(coef).round(5).to_string(index=False))
    print(pd.DataFrame(boots).iloc[:,:8].round(5).to_string(index=False))
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]),list(map(int,sys.argv[3:])))
