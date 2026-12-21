from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from blind_energy import score,truth_scale
from unknown_order import fraction,all_starts
from stats_common import describe,holm
from mi_four import tangent
from mi_four_eval import loads
from order_generalize import read
from multisite_source import sha

def active(base):
    for name,path in [('HGD',base/'hgd/HGD'),('MI4',base/'s144/MI4')]:
        for p,v in loads(path):
            for d in ([1] if name=='HGD' else [1,2]):
                take=(v['split']=='test') if name=='HGD' else (v['day']==d)&(v['phase']=='feedback')
                yield name,p,d,1,{m:v[m][take] for m in ['task','pre','y']}
    for name in ['Sun','Graz','Damm']:
        b=read(base/'new'/(name+'Inputs'))
        for (study,p,d,r),v in b.items():
            if study=='Damm-S' or (r!=2 if name=='Damm' else d!=2):continue
            yield study,p,d,r,v

def masked(x,k):
    size=k*(len(x)//k-2)+k-1
    if size<=0:raise ValueError
    return np.stack([x[c:c+size] for c in range(k)])

def supervised(x,k):
    table=[]
    for v in x:
        slide=all_starts(v)
        n=(len(v)-k+1)//(2*k)
        table.append(slide[np.arange(k)[:,None]+2*k*np.arange(n)].sum(1).T)
    return np.stack(table)

def replay(base):
    m=base/'s156';index=pd.read_csv(m/'receipts.csv').set_index('file')
    for study,p,d,run,u in active(base):
        key=dict(study=study,person=p,day=d,run=run)
        k=5 if study=='Damm-R' else 4
        n=len(u['task'])
        x=tangent(u['task'],np.eye(13));t=tangent(u['pre'],np.eye(13))
        # Blind scores are fixed before evaluating labels and loading trained inputs.
        masks=masked(x,k);h=score(masks,k)
        a=score(masked(t,k),k)
        y=u['y']
        truth=truth_scale(x,y,k) if study!='Graz' else np.nan
        # In S155 day indexes fits, so Sun model 1 scores session 2.
        fit_id=1 if study=='Sun' else d
        f=m/f'{study}-{p:02}-{fit_id}-{run}.npz'
        assert sha(f)==index.loc[f.name].sha256
        with np.load(f) as v:
            np.testing.assert_array_equal(y,v['y'])
            z=supervised(masked(v['r']-.5*np.diag(v['g']),k),k)
        for method,data,offset in [('active',h,0),('pre',a,0),('pre_lagged',a,1),
                            ('trained',z[:,0],0),('iid',z[:,1],0)]:
            for c,w in enumerate(data):
                phase=(offset-c)%k
                acc=100*fraction(w,phase)
                yield dict(**key,n=n,length=masks.shape[1],k=k,crop=c,method=method,accuracy=acc,
                        excess=acc-100/k,contrast=w[phase],difference=w[phase]-np.delete(w,phase).mean(),
                        predicted_contrast=truth if method=='active' else np.nan)

def simulate(dest):
    gen=np.random.default_rng(1560121);rows=[]
    for k in [2,4,5]:
        # Independent packets, stationarity, or periodic change in noise.
        n=11*k;b=4000
        label=gen.random((b,11,k)).argsort(-1).reshape(b,n)
        scale=np.eye(k)-1./k
        noise=gen.normal(size=(b,n,k))
        ar=noise.copy();ar[:,1:]*=.6;ar=lfilter([1.],[1.,-.8],ar,axis=1)
        drift=np.arange(n)[None,:,None]//k
        changes=gen.normal(size=(b,11,k)).cumsum(axis=1).repeat(k,axis=1)
        for mode,x,theory in [('iid',noise,0),('ar',ar,0),('label',ar+scale[label],2./k),
               ('random_step',noise+changes,np.nan),('linear',noise+np.arange(n)[None,:,None]/k,0)]:
            s=score(x,k)
            rows.append(dict(scenario=mode,k=k,n=b,expected=theory,empirical=s[:,0].mean(),
                  se=s[:,0].std(ddof=1)/np.sqrt(b),accuracy=(s.argmax(1)==0).mean()))
    a=pd.DataFrame(rows);a.to_csv(dest/'simulation.csv',index=False)
    print(a.round(4).to_string(index=False))

def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    simulate(dest)
    t=pd.DataFrame(replay(base));t.to_csv(folder/'energy.csv',index=False)
    fields=['accuracy','excess','contrast','difference','predicted_contrast']
    z=t.groupby(['study','method','person'])[fields].mean().reset_index()
    q=z.groupby(['study','method'])[fields].mean()
    q['people']=z.groupby(['study','method']).size()
    q['length']=t.groupby(['study','method']).length.min()
    q.to_csv(dest/'scores.csv')
    print(q.accuracy.unstack(1).round(2).to_string())
    print(q.xs('active',level=1)[['contrast','predicted_contrast']].round(3))
    tests=[]
    for (study,method),g in z.groupby(['study','method']):
        for field in ['excess','difference','contrast']:
            primary=study in ('HGD','MI4','Sun') and method=='active' and field!='contrast'
            tests.append(dict(study=study,method=method,metric=field,primary=primary,**describe(g[field])))
    a=pd.DataFrame(tests);assert sum(a.primary)==6
    a['test']=np.where(np.isfinite(a.p),'t','sign')
    a.loc[a.primary,'holm']=holm(a.p.fillna(a.sign_p)[a.primary])
    a.loc[a.primary,'sign_holm']=holm(a.sign_p[a.primary])
    a.to_csv(dest/'effects.csv',index=False)
    print(a[a.primary][['study','metric','estimate','lo','hi','positive','holm','sign_holm']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
