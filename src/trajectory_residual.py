"""S33. First-run prediction error split by the law of total variance."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from truncated import trials
from terminal_order import MODELS
from external_eval import Stream
from stats_common import describe

MODEL=('raw','H','own','F','P')
def coefficients(v):
    # columns: N, mean x, mean y, within sums xx,xy,yy
    n,m,t,xx,xy,yy=v.T[:6]
    a=n@m/n.sum();b=n@t/n.sum()
    num=xy.sum()+n@((m-a)*(t-b));den=xx.sum()+n@(m-a)**2
    g=num/den
    return b-g*a,g

def segments(items,z):
    state=Stream('2D');res=[]
    for run,(events,paths) in enumerate(zip(items,z),1):
        bins=[]
        for t,(q,path) in enumerate(zip(events,paths)):
            x=q['raw'] if 'raw' in q else state.raw(q['amp'])
            x=x[4-q['first']:]
            assert len(x)==max(q['n']-3,0)
            if all(len(k)>0 for k in state.mem) and len(x)>=3:
                mu,sd=state.moments()
                vel=np.diff(path,axis=0)[3:]
                a=x[:-1,0]
                assert vel.shape==a.shape
                ix=[MODELS.index(k) for k in MODEL[1:]]
                center=np.vstack([np.zeros(2),mu[0,ix]])
                scale=np.vstack([np.ones(2),sd[0,ix]])
                est=(a[:,None,:]-center)/scale
                obs=np.broadcast_to(vel[:,None,:],est.shape)
                good=np.isfinite(obs)&np.isfinite(est)
                n=good.sum(0)
                if n.min()>=2:
                    mx=np.where(good,est,0).sum(0)/n
                    my=np.where(good,obs,0).sum(0)/n
                    X=np.where(good,est-mx,0);Y=np.where(good,obs-my,0)
                    bins.append(np.stack([n,mx,my,(X*X).sum(0),(X*Y).sum(0),(Y*Y).sum(0),
                                  center,scale,np.full(n.shape,t),np.full(n.shape,q['n'])],axis=-1))
            state.observe(q['y'],x)
        assert bins
        res.append(np.stack(bins))
    return res

def totals(a,b,g):
    n,x,y,xx,xy,yy=a.T[:6]
    s=n.sum()
    off=b+g*x-y
    center=(yy-2*g*xy+g*g*xx).sum()
    between=n@(off**2)
    rx=x-(n@x)/s;ry=y-(n@y)/s
    sx,sy,sxy=n@(rx*rx),n@(ry*ry),n@(rx*ry)
    # Direct uncentered least squares expansion as an independent identity.
    checks=(n@((b+g*x)**2)+g*g*xx.sum())+(n@(y**2)+yy.sum())-2*(n@((b+g*x)*y)+g*xy.sum())
    np.testing.assert_allclose(center+between,checks,atol=1e-4,rtol=1e-8)
    return dict(steps=s,events=len(y),same_sign=np.sum(np.sign(x*g+b)==np.sign(y)),intercept=b,gain=g,
                  center=center,between=between,run_shift=(n@off)**2/s,xx=xx.sum(),xy=xy.sum(),yy=yy.sum(),sx=sx,sy=sy,sxy=sxy,
                  net_abs=np.sum(abs(off)*n),observed=np.sum(n*y*y),negative_gain=int(g<0))
def empirical(measure):
    n,x,y,xx,xy,yy=measure[:,0].T[:6]
    g=np.sqrt(yy.sum()/xx.sum())
    # Equal-variance scale inferred within trial. The mean identity is diagnostic only.
    ref=x-y/g
    sd=np.sqrt(xx.sum()/n.sum())
    z=[]
    for j in range(1,len(MODEL)):
        pred=measure[:,j,6]
        u=(ref-(n@ref)/n.sum())/sd;v=(pred-(n@pred)/n.sum())/sd
        z.append(dict(model=MODEL[j],u2=n@(u*u),v2=n@(v*v),uv=n@(u*v),
               squares=n@((ref-pred)/sd)**2,n=n.sum(),trials=len(n),sequential=(u[:-1]@u[1:]),front=u[:-1]@u[:-1],back=u[1:]@u[1:]))
    return z

def report(a,f):
    keys=['dataset','axis','model','mode','run']
    sums=['center','between','run_shift','xx','xy','yy','sx','sy','sxy','net_abs','observed','negative_gain','steps','events','same_sign']
    c=a.groupby(keys+['person'])[sums].sum().reset_index()
    c['within_r']=c.xy/np.sqrt(c.xx*c.yy)
    c['between_r']=c.sxy/np.sqrt(c.sx*c.sy)
    c['R2']=1-(c.center+c.between)/(c.yy+c.observed)
    c['mean_R2']=1-c.between/c.observed
    c['mean_rmse']=np.sqrt(c.between/c.steps)
    c['center_rmse']=np.sqrt(c.center/c.steps)
    c['bias_part']=c.run_shift/c.between
    c['sign_pct']=100*c.same_sign/c.events
    c['sign_mae']=c.net_abs/c.steps
    b=c.groupby(keys)[['within_r','between_r','R2','mean_R2','mean_rmse','center_rmse','bias_part','sign_pct','sign_mae']].mean()
    b=b.join(c.groupby(keys)[['negative_gain','steps','events']].sum())
    b=b.join(a.groupby(keys)[['gain','intercept']].median())
    b.to_csv(f/'decomposition.csv')
    last=c[(c.run==3)&(c['mode']=='past')&c.model.isin(['raw','H','own','P'])]
    print(last.groupby(['dataset','axis','model'])[['within_r','between_r','mean_rmse','center_rmse','bias_part','sign_pct']].mean().round(3).to_string())
    return c

def run(base,dest):
    results=[];offsets=[]
    for dataset in ['Stieger','Wang']:
        for tag,runs,z in trials(base,dataset):
            data=segments(runs,z)
            for d,axis in enumerate('xy'):
                meta=dict(dataset=dataset,person=tag['person'],visit=tag['visit'],axis=axis)
                for r,q in enumerate(data,1):
                    for rec in empirical(q[:,:,d]):offsets.append(dict(**meta,run=r,**rec))
                    for j,m in enumerate(MODEL):
                        for fit in ['past','concurrent']:
                            if r==1 and fit=='past':continue
                            ref=data[0] if fit=='past' else q
                            b,g=coefficients(ref[:,j,d])
                            z0=totals(q[:,j,d],b,g)
                            results.append(dict(**meta,run=r,model=m,mode=fit,**z0))
        print(dataset,len(results),flush=True)
    dest.mkdir(exist_ok=True,parents=True)
    a=pd.DataFrame(results)
    c=report(a,dest)
    keys=['dataset','axis','model','run']
    t=pd.DataFrame(offsets).groupby(keys+['person']).sum(numeric_only=True).reset_index()
    t['r']=t.uv/np.sqrt(t.u2*t.v2)
    t['lag']=t.sequential/np.sqrt(t.front*t.back)
    t['empirical_sd']=np.sqrt(t.u2/t.n)
    t['reference_sd']=np.sqrt(t.v2/t.n)
    t['error']=np.sqrt(t.squares/t.n)
    s=t.groupby(keys)[['r','lag','empirical_sd','reference_sd','error']].mean()
    s.to_csv(dest/'offsets.csv')
    print(s.reset_index().query("run==3 and model in ['H','own','P']").round(3).to_string(index=False))
    stage=a.groupby(['dataset','visit','axis','model','mode','run']).agg(blocks=('person','size'),events=('events','sum'),steps=('steps','sum'),
                   median_gain=('gain','median'),median_intercept=('intercept','median'),negative_gain=('negative_gain','sum'),
                   bias_ss=('run_shift','sum'),center_ss=('center','sum'),mean_ss=('between','sum'))
    stage.to_csv(dest/'visit.csv')
    z=[]
    for (ds,axis,m),sub in c[(c.run==3)&(c['mode']=='past')].groupby(['dataset','axis','model']):
        for metric in ('between_r','mean_rmse','center_rmse','bias_part','sign_pct'):
            z.append(dict(dataset=ds,axis=axis,model=m,metric=metric,**describe(sub[metric].dropna())))
    pd.DataFrame(z).to_csv(dest/'dispersion.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
