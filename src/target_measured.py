"""S200. Sensitivity and sharp timing bounds in OpenNeuro ds005342."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from target_bounds import first,dual,recognize,widest,graph,matching
from sitstand import order
from stats_common import describe

def times(group):
    a=[]
    for k in [1,0]:
        g=group[group.motor==k].sort_values(['person','slot'])
        assert g.groupby('person').size().eq(15).all()
        a.append(np.where(g.out,g.output-g['sample'],np.inf).reshape(-1,15))
    return a

def bootstrap(x,y,d,draws=10000):
    """Resample whole people and refit the empirical optimum each time."""
    def gaps(u,v):
        grid=np.unique(u[np.isfinite(u)])
        q=np.stack([np.searchsorted(np.sort(a),grid,'right')-np.searchsorted(np.sort(b),grid-d,'right') for a,b in zip(u,v)])
        return np.maximum(0,(weights@q.astype(float)).max(1))
    weights=np.random.default_rng(200).multinomial(len(x),np.ones(len(x))/len(x),size=draws).astype(float)
    deficit=np.maximum(0,(gaps(x,y)+gaps(y,x))/x.size-1)
    return np.percentile(deficit,[2.5,97.5])

def evaluate(x,y,d=250,a=750):
    k,w=dual(x.ravel(),y.ravel(),d)
    assert graph(x.ravel(),y.ravel(),d)==k==x.size-len(matching(x.ravel(),y.ravel(),d)[0])
    assert dual(x.ravel(),y.ravel(),0)[0]==0
    assert k==0 or w is not None
    t=np.c_[x,y]
    f,l=first(t.ravel(),a,d)
    lo,hi=bootstrap(x,y,d)
    z=widest(x.ravel(),y.ravel())
    if np.isfinite(z):
        assert dual(x.ravel(),y.ravel(),z)[0]==0 and dual(x.ravel(),y.ravel(),z+1)[0]>0
    rows=[]
    for i,(u,v) in enumerate(zip(x,y)):
        j=np.arange(len(x))!=i
        _,wit=dual(x[j].ravel(),y[j].ravel(),d)
        m,r=recognize(u,v,d,wit)
        rows.append(dict(person=i+1,first_min=first(t[i],a,d)[0],completion=first(t[i],a,d)[1],
                 individual_tv=dual(u,v,d)[0]/len(u),individual_critical_s=widest(u,v)/250,
                 held_certificate=(m.mean()+r.mean())/2,
                 endpoint_motor=wit[0] if wit else np.nan,endpoint_idle=wit[1] if wit else np.nan))
    p=pd.DataFrame(rows)
    assert f<=.5+k/(2*x.size)+1.e-12
    result=dict(attempts=t.size,complete=np.isfinite(t).sum(),min_unrestricted=0,max_first=l,
        min_at_3plus1=f,min_tv_1=k/x.size,refit_lower=lo,refit_upper=hi,
        deficit=k,common=x.size-k,min_latent_ba=.5+k/(2*x.size),
        motor_upper_s=w[0]/250 if w else np.nan,idle_upper_s=w[1]/250 if w else np.nan,
        critical_s=z/250,held_certificate=p.held_certificate.mean(),
        person_first_upper_under_half=(p.completion<.5).sum(),
        person_first_lower_above_half=(p.first_min>.5).sum())
    return result,p

def run(source,log,dest):
    for p in [log,dest]:p.mkdir(exist_ok=True,parents=True)
    s=order(pd.read_csv(source/'markers.csv'))
    rows=[];details=[];effects=[]
    for k,g in s.groupby('posture'):
        r,z=evaluate(*times(g))
        rows.append(dict(posture=k,**r));details.append(z.assign(posture=k))
        for h in ['completion','first_min','held_certificate','individual_tv','individual_critical_s']:
            if not np.isfinite(z[h]).all():continue
            v=describe(z[h])
            effects.append(dict(posture=k,measure=h,**{key:v[key] for key in ('n','estimate','median','lo','hi','sd')}))
    pd.concat(details).to_csv(log/'held.csv',index=False)
    out=pd.DataFrame(rows);out.to_csv(dest/'bounds.csv',index=False)
    pd.DataFrame(effects).to_csv(dest/'people.csv',index=False)
    print(out.T.round(5).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
