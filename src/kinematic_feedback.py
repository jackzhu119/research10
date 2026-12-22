"""S273. Native interpolation-knot coincidences and an independent response anchor."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from kinematic_pre import ROOT,corrected

def forced(x):
    """Necessary bend under final nearest rounding only. Endpoints are untested.

    Use closed intervals including both possible endpoints even at ties. All
    arithmetic on the preimages is done in double precision. Here the only
    nonzero values in a linear segment lie on comparable scales. For widely
    separated exponents a sum may round to a tie, losing power conservatively.
    """
    x=np.asarray(x)
    if x.dtype!=np.float32 or x.ndim!=2 or not np.isfinite(x).all():raise ValueError
    with np.errstate(under='ignore'):
        lo=(np.nextafter(x,np.float32(-np.inf))+x.astype(float))/2
        hi=(np.nextafter(x,np.float32(np.inf))+x.astype(float))/2
    m=np.zeros(x.shape,bool)
    m[1:-1]=(lo[:-2]+lo[2:]>2*hi[1:-1])|(hi[:-2]+hi[2:]<2*lo[1:-1])
    return m

def coincidence(x):
    v=forced(x)
    y=v[:,5:].any(axis=1)
    a=np.flatnonzero(y[5:-5])+5
    z=dict(ticks=len(y)-10,target=len(a))
    for name,j,k in [('position',0,2),('velocity',2,4),('validity',4,5)]:
        h=v[:,j:k].any(1)
        z[name+'_total']=int(h[5:-5].sum())
        for l in (0,1,4):
            z[name+'_'+str(l)]=(h[a+l].sum()+h[a-l].sum())/2
    return z

def event_curves(x,points):
    """Twenty-five ticks per bin. Path increments end at the indexed tick."""
    ix=points[:,None]+np.arange(-500,500)
    if ix.min()<1 or ix.max()>=len(x):raise ValueError
    h=x[ix].astype(float)
    path=np.linalg.norm(h[:,:,:2]-x[ix-1,:2],axis=2)
    vel=h[:,:,2:4]
    signals={'speed':np.linalg.norm(vel,axis=2),'zero':(vel==0).all(2),
              'valid':(h[:,:,4]==1),'path_per_s':500*path}
    return {k:v.reshape(len(points),40,25).mean(2)for k,v in signals.items()}

def summaries(x,b,t,pid):
    assert len(x)==b[-1] and b[0]==0 and np.isfinite(x).all()
    knots=pd.DataFrame([dict(person=pid,block=j,**coincidence(x[l:r]))for j,(l,r)in enumerate(zip(b,b[1:]))])
    k=knots.drop(columns=['person','block']).sum()
    u=t[t.matched&~t.timeout]
    assert np.all(u.feedback!=0)
    a=u.end.to_numpy();c=u.end_shifted.to_numpy()
    np.testing.assert_array_equal(c,a+np.rint((u.lag+u.stop_lag)/2))
    start=b[u.block.values];end=b[u.block.values+1]
    ok1=(a-501>=start)&(a+500<=end)
    ok2=(c-501>=start)&(c+500<=end)
    ok=ok1&ok2
    record=dict(person=pid,legs=len(t),matched=t.matched.sum(),feedback=(~t.timeout).sum(),
                joint=len(u),event_cross=(~ok1).sum(),shifted_cross=(~ok2).sum(),used=ok.sum(),
                negative=(u.feedback[ok]<0).sum(),position_ticks=k.ticks,target_ticks=k.target)
    for name in ('position','velocity','validity'):
        record[name+'_total']=k[name+'_total']/k.ticks
        for l in (0,1,4):
            record[name+'_'+str(l)]=k[name+'_'+str(l)]/k.target
    q=[]
    for key,h in [('event',a),('shifted',c)]:
        curves=event_curves(x,h[ok])
        m={n:val.mean(axis=0)for n,val in curves.items()}
        q.append(pd.DataFrame(dict(person=pid,anchor=key,left_ms=50*np.arange(-20,20),**m)))
        for n,val in m.items():
            pre=val[10:20].mean();post=val[20:30].mean()
            record[n+'_'+key+'_pre']=pre;record[n+'_'+key+'_post']=post
            record[n+'_'+key]=(pre-post)*(-1 if n=='zero'else 1)
    return record,pd.concat(q),knots

def report(r,q,out):
    coverage=['legs','matched','feedback','joint','event_cross','shifted_cross','used','negative','position_ticks','target_ticks']
    f=[];p=[]
    for scope,use in [('held',r.person>1),('all',r.person>0)]:
        z=r[use].set_index('person')
        value=z.mean()
        value[coverage]=z[coverage].sum()
        value['people']=len(z)
        f.append(value.rename(scope))
        c=q[q.person.isin(z.index)].drop(columns='person').groupby(['anchor','left_ms']).mean().reset_index()
        p.append(c.assign(scope=scope))
        ch={f'{k}_same_minus_{s}':z[k+'_0']-z[k+'_'+str(s)]for k in ('position','velocity')for s in (1,4)}
        ch.update({k+'_shifted_minus_event':z[k+'_shifted']-z[k+'_event']for k in ['speed','zero']})
        assert len(ch)==6 and all(v.notna().all()for v in ch.values())
        result=corrected(ch)
        result.to_csv(out/(scope+'.csv'),index=False)
        if scope=='held':
            print(value.round(7).to_string())
            print(result[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    pd.concat(f,axis=1).to_csv(out/'coverage.csv')
    pd.concat(p).to_csv(out/'feedback.csv',index=False)
def main(base):
    d=base/'s273';d.mkdir(exist_ok=True)
    out=ROOT/'results/S273';out.mkdir(exist_ok=True)
    t=pd.read_csv(base/'s270check/links.csv')
    rows=[]
    for pid,g in t.groupby('person'):
        with np.load(base/f's270state/p{pid:03}.npz')as f:
            rows.append(summaries(f['external'],f['bounds'],g,pid))
    r,q,k=zip(*rows)
    h=pd.DataFrame(r);y=pd.concat(q)
    h.to_csv(d/'people.csv',index=False)
    y.to_csv(d/'curves.csv',index=False)
    pd.concat(k).to_csv(d/'knots.csv',index=False)
    report(h,y,out)
if __name__=='__main__':main(Path(sys.argv[1]))
