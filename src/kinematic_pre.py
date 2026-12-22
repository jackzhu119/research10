"""S271. Test repeated-order anticipation with sensor axes trained on other blocks."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from kinematic_design import ROOT
from thapa_history import corrected

def sensor(y,key):
    if y.shape[-1]!=71:raise ValueError
    if key=='EOG':return y[...,:4].astype(float)
    if key=='hand':return y[...,64:66].astype(float)
    if key=='display':return y[...,69:71].astype(float)
    if key=='scalp':
        x=y[...,9:64].astype(float)
        return x-x.mean(-1,keepdims=True)
    raise ValueError(key)
SENSORS=['EOG','hand','scalp','display']

def score(pre,post,block,direction):
    axes=np.full_like(pre,np.nan)
    for k in np.unique(block):
        # Axes only depend on post-cue displacement in OTHER blocks.
        fit=(block!=k)&np.isfinite(post).all(1)
        for j in [1,2]:
            a=post[fit&(direction==j)];b=post[fit&(direction==j+2)]
            if len(a) and len(b):
                h=(a.mean(0)-b.mean(0))*.5
                axes[(block==k)&(direction==j)]=h
                axes[(block==k)&(direction==j+2)]=-h
    d=(axes**2).sum(1)
    def projection(x):
        z=(x*axes).sum(1)
        u=np.divide(z,d,out=np.full(len(d),np.nan),where=d>0)
        return u,.5+.5*np.sign(u)
    return *projection(pre),*projection(post),d

def person(base,pid):
    b=base/'s270';v=pd.read_csv(b/f'p{pid:03}.csv')
    v['previous_ok']=(v.inward.shift(1)==1)&(v.block.shift(1)==v.block)&v.timeout.shift(1).eq(False)
    take=v.inward==0;t=v[take].reset_index(drop=True);ix=np.flatnonzero(take)
    t['rep']=t.run%3
    assert len(t)==480 and t.groupby(['block','slot']).dir.nunique().max()==1
    assert np.all(t['slot'].values==np.arange(480)%16)
    r=[]
    with np.load(b/f'p{pid:03}.npz')as f:
        for anchor in ['event','target','earlier']:
            early=f[anchor+'_early'][ix];late=f[anchor+'_late'][ix]
            alt='target'if anchor=='target'else 'event'
            z=f[alt+'_base'][ix];st=f[alt+'_stop'][ix];hand=f['hand_end'][ix]
            # The earlier-of-two pre-window sensitivity retains original event calibration.
            for key in SENSORS:
                p=sensor(late-early,key)
                h=sensor((hand if key=='hand'else st)-z,key)
                u,s,a,k,d=score(p,h,t.block.values,t.dir.values)
                r.append(t[['person','block','slot','rep','dir','previous_ok','centered_pre','valid','joint_guard']].assign(
                 anchor=anchor,sensor=key,projection=u,sign=s,post=a,post_sign=k,axis2=d))
                if anchor=='earlier' and key=='display':
                    # A persistent off-center start need not be a change.
                    if np.nanmax(np.abs(u[t.centered_pre]))>1.e-8:raise ArithmeticError('inspect display timing')
    return pd.concat(r,ignore_index=True)

def matched(g):
    ids=['person','block','slot']
    ix=g.set_index(ids+['rep'])
    a=ix[['projection','sign','post','post_sign','previous_ok','centered_pre','valid','joint_guard']].unstack('rep')
    def rows(t,k):
        for s,x in t.groupby(level='person'):
            d=dict(subset=k,person=s,slots=len(x))
            for m in ['projection','sign','post','post_sign']:
                h=x[m];u=h.mean().values
                d[m+'1'],d[m+'2'],d[m+'3']=u
                d[m]=.5*(u[1]+u[2])-u[0]
                d[m+'_median']=np.median(.5*(h[1]+h[2])-h[0])
            yield d
    q=a.dropna(subset=[(k,j)for k in ['projection','post'] for j in range(3)])
    primary=q[q.index.get_level_values('slot')>0]
    yield from rows(q,'all')
    yield from rows(primary,'primary')
    for k in ['previous_ok','centered_pre','valid','joint_guard']:
        yield from rows(primary[primary[k].all(1)],k)
def main(base):
    d=base/'s271';d.mkdir(exist_ok=True)
    out=ROOT/'results/S271';out.mkdir(exist_ok=True)
    a=pd.concat([person(base,pid)for pid in range(1,21)],ignore_index=True)
    a.to_csv(d/'slots.csv',index=False)
    v=pd.DataFrame([dict(anchor=k,sensor=m,**z)for (k,m),q in a.groupby(['anchor','sensor'])for z in matched(q)])
    v.to_csv(d/'people.csv',index=False)
    t=v.groupby(['anchor','subset','sensor'])
    w=t[[k for k in v if k not in ['anchor','subset','sensor','person','slots']]].mean()
    w['people']=t.person.nunique();w['N']=t.slots.sum()
    for m in ['projection','sign']:
        w[m+'_positive']=t[m].apply(lambda x:(x>1.e-14).sum())
    w.to_csv(out/'matched.csv')
    q=v[(v.anchor=='event')&(v.subset=='primary')&(v.sensor!='display')]
    ch={k+' '+h:z.set_index('person')[h]for k,z in q.groupby('sensor')for h in ['projection','sign']}
    assert len(ch)==6 and all(len(h)==20 for h in ch.values())
    c=corrected(ch);c.to_csv(out/'tests.csv',index=False)
    print(c[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(7).to_string(index=False))
    print(w.reset_index().query("subset in ('primary','centered_pre')")[['anchor','subset','sensor','N','projection1','projection2','projection3','projection','sign1','sign2','sign3','sign','post1','post_sign1']].round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
