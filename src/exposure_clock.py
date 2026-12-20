"""S22: chronological controller-state test on frozen EEG components.
No contemporaneous label, endpoint or cursor step is passed to the state.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from null_projection import split
from stats_common import describe,holm
from reconstruct import cache_record,components,FIRST,LAST
N=750
def expiry(x):
    assert len(x)>=1250
    # Fixed 5-second strips on either side of 15,30,45 seconds.
    return np.array([x[-n-125:-n].mean()-x[-n:-n+125].mean() for n in (375,750,1125)])
def support(k,z,ax):
    star=1 if ax=='x' else 2
    enabled=np.isin(k[:,1],[star,3])
    y=np.diff(z[:,:,star-1],axis=1)*4095
    return enabled,y

class State:
    def __init__(self,g,b,scale,sd,a):
        self.g=g;self.b=b;self.scale=scale;self.sd=sd;self.a=a
        self.history={};self.all=np.empty(0)
        self.residual_sum=0.;self.counter=0
    def append(self,prompt,raw,velocity):
        assert np.isfinite(raw).all() and len(raw)==len(velocity)
        self.history[prompt]=np.r_[self.history.get(prompt,[]),raw]
        self.all=np.r_[self.all,raw]
        keep=np.isfinite(velocity)
        self.residual_sum+=(velocity[keep]-self.g*raw[keep]).sum()
        self.counter+=keep.sum()
    def predict(self,x):
        window=[s[-N:] for s in self.history.values()]
        assert len(window)==self.a and self.counter
        mu=np.mean([s.mean() for s in window])
        sigma=np.sqrt(np.mean([np.square(s-mu).mean() for s in window]))
        return {'static':self.g*x+self.b,'balanced':self.g*(x-mu),
                'pooled':self.g*(x-self.all[-N:].mean()),
                'equal_capacity':self.g*(x-self.all[-N*self.a:].mean()),
                'historical':self.g*x+self.residual_sum/self.counter,
                'rescaled':self.g*(x-mu)*self.scale/sigma}

def run_block(k,raw,y,visit,p,axis,dim,block):
    runs=np.unique(k[:,2])
    assert len(runs)==3 and len(k)==75 and np.all(np.bincount(k[:,2])[runs]==25)
    assert np.all(np.diff(k[:,0])==1) and np.all(np.diff(k[:,2])>=0)
    ncls=2 if dim=='1d' else 4
    n=k[:,6]//40
    assert np.all((n>0)&(n<=LAST))
    cal=k[:,2]==runs[0]
    keep=(np.arange(LAST)<n[:,None])&np.isfinite(y)
    ok=keep&cal[:,None]
    assert np.all(np.isfinite(raw[keep]))
    def detrend(a):
        centered=np.where(ok,a,0).sum(1)/np.maximum(ok.sum(1),1)
        return (a-centered[:,None])[ok]
    u,v=detrend(raw),detrend(y)
    assert u@u>0
    g=(u@v)/(u@u)
    b=np.mean(y[ok]-g*raw[ok])
    sd=raw[ok].std()
    sy=y[ok].std()
    assert sd>0 and sy>0
    model=State(g,b,sd,sy,ncls)
    loss=[];checks=[]
    for j,r in enumerate(k):
        signal=raw[j,:n[j]]
        values=y[j,:n[j]]
        if not cal[j]:
            # Form all estimates before using trial labels or velocities.
            pred=model.predict(signal)
            tested_values=np.isfinite(values)
            ready=tested_values&(np.arange(n[j])<25)
            if ready.any():
                err={name:(values-a)[ready].mean() for name,a in pred.items()}
                info=dict(visit=visit,person=p,axis=axis,dim=dim,block=block,run=r[2],order=1 if r[2]==runs[1] else 2,
                      steps=int(ready.sum()),all_steps=int(tested_values.sum()))
                loss.append(dict(**info,**{name:v**2 for name,v in err.items()},
                            **{'all_'+name:np.square(values-a)[tested_values].sum() for name,a in pred.items()}))
                exposure=np.mean([t[-N:].mean() for t in model.history.values()])
                for goal,hist in model.history.items():
                    if len(hist)<1250:continue
                    cd=expiry(hist)/sd
                    checks.append(dict(**info,buffer=goal,R=err['static']/sy,
                        synthetic=-(exposure/sd),no_adaptation=0.,b15=cd[0],b30=cd[1],b45=cd[2]))
        model.append(r[4],signal,values)
    return loss,checks

def gather(base,visits,people):
    loss=[];checks=[]
    for v in visits:
        for p in people:
            k,q,z=cache_record(base,p,v)
            raw=components(q,'amplitude')[:,1-FIRST:,:]
            assert raw.shape==(len(k),151,2)
            for j,axis in enumerate('xy'):
                active,y=support(k,z,axis)
                for task,dim in [(j+1,'1d'),(3,'2d')]:
                    ns=np.unique(k[k[:,1]==task,2]);assert len(ns)==6
                    for b in [0,1]:
                        mask=np.isin(k[:,2],ns[b*3:b*3+3])
                        assert active[mask].all()
                        l,c=run_block(k[mask],raw[mask,:,j],y[mask],v,p,axis,dim,b)
                        loss+=l;checks+=c
    return pd.DataFrame(loss),pd.DataFrame(checks)

def report(loss,checks,out):
    rows=[];counts=[];absolute=[]
    for (axis,dim),a in loss.groupby(['axis','dim']):
        for name,t in [('all',a),('second',a[a.order==1]),('third',a[a.order==2])]+[(f'v{v}',s) for v,s in a.groupby('visit')]:
            counts.append(dict(axis=axis,dim=dim,subset=name,rows=len(t),people=t.person.nunique(),
                first_steps=t.steps.sum(),all_steps=t.all_steps.sum()))
            p=t.groupby('person').sum(numeric_only=True)
            for use in ['prefix','all_steps']:
                prefix='' if use=='prefix' else 'all_'
                for key in ['balanced','static','pooled','historical','equal_capacity','rescaled']:
                    actual=p[prefix+key]/(t.groupby('person').size() if use=='prefix' else p.all_steps)
                    absolute.append(dict(axis=axis,dim=dim,subset=name,window=use,model=key,n=len(actual),mean_mse=actual.mean(),median_mse=actual.median()))
                for model,bas in [('balanced','static'),('balanced','pooled'),('balanced','historical'),('balanced','equal_capacity'),('rescaled','static'),('rescaled','balanced')]:
                    val=100*(1-p[prefix+model]/p[prefix+bas])
                    pri=dim=='1d' and name=='all' and use=='prefix' and model=='balanced' and bas in ('static','pooled')
                    rows.append(dict(axis=axis,dim=dim,subset=name,metric=use+'_'+model+'_vs_'+bas,primary=pri,**describe(val)))
        h=checks[(checks.axis==axis)&(checks.dim==dim)].copy()
        if len(h)==0:continue
        key=['person','visit','run','buffer']
        cols=['R','synthetic','no_adaptation','b15','b30','b45']
        h=h[h.groupby(key).R.transform('size')>1]
        if h.person.nunique()<2:continue
        counts.append(dict(axis=axis,dim=dim,subset='expiry',rows=len(h),people=h.person.nunique()))
        y=h[cols]-h.groupby(key)[cols].transform('mean')
        y['interaction']=y.b30-(y.b15+y.b45)/2
        for r in ['R','synthetic','no_adaptation']:
            for c in ['b15','b30','b45','interaction']:
                score=(y[r]*y[c]).groupby(h.person).mean()
                rows.append(dict(axis=axis,dim=dim,subset='expiry',metric=r+'_'+c,primary=dim=='1d' and r=='R' and c=='interaction',**describe(score)))
    table=pd.DataFrame(rows)
    assert table.primary.sum()==6
    table.loc[table.primary,'holm']=holm(table.loc[table.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(counts).to_csv(out/'support.csv',index=False)
    pd.DataFrame(absolute).to_csv(out/'mse.csv',index=False)
    table.to_csv(out/'estimates.csv',index=False)
    print(table[table.primary|((table.dim=='1d')&(table.metric.isin(['synthetic_interaction','R_b30'])))][['axis','metric','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
def main(base,out,pilot=False):
    people=split()[0 if pilot else 1]
    visits=[5] if pilot else [6,7]
    s,c=gather(base,visits,people)
    report(s,c,out)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'pilot' in sys.argv[3:])
