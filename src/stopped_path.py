"""S39. Additive forecast alignment under observed stopping without a survivor filter."""
import sys
from pathlib import Path
from multiprocessing import Pool
from functools import partial
import numpy as np
import pandas as pd
from controller import MAPS,Replay
from axis_transfer import B
from stream_input import heldout,known,STRICT,STEP,ROOT
from stats_common import describe,holm

CUTS=np.array([0,4,25,50,151])
INTERVALS=['0_160','160_1000','1000_2000','2000_end','total','after160','after1000']
PAIR=np.array([(0,1),(1,2),(2,3),(3,4),(0,4),(1,4),(2,4)])
FORECAST=['D','Prior','D_minus_Prior','RawDelta','B','Probability']
RESP=['actual','replay','fixed_mean','shift']

def increments(values,indices):
    """Missing values are individually bounded in [-1,1]. Same-index cancellations exact."""
    i,j=PAIR.T
    missing=~np.isfinite(values)
    if missing.any():assert np.nanmax(np.abs(values),initial=0)<=1+1e-10
    x=np.where(missing,0.,values)
    center=x[j]-x[i]
    radius=(missing[j].astype(int)+missing[i])*(indices[j]!=indices[i])
    complete=radius==0
    np.testing.assert_allclose(center[:4].sum(),center[4],atol=1e-12)
    return center,radius,complete

def actual(base,meta,cmd,edge,n):
    if meta['dataset']=='Forenzo':return
    with np.load(base/'knots'/('V%02d/S%02d.npz'%(meta['visit'],meta['person']))) as d:
        k=d['keys'];ids=np.split(np.flatnonzero(k[:,1]==3),2)[meta['block']-1]
        np.testing.assert_array_equal(k[ids,4:7],np.c_[cmd,edge,n*40])
        a=d['points'][ids]
    assert np.nanmax(a)<=1 and np.nanmin(a)>=0
    return 2*(a-0.5)

def block(item,base,beta):
    meta,a,y,u,n,start=item
    observed=actual(base,meta,y,u,n)
    mapping,mode=known(meta)
    mat=np.array(MAPS[mapping])[:,:a.shape[-1]].T
    state=Replay(2);last={};radii=[];test=start+25
    estimands=[];axis=[];support=[];counts=[]
    for i,cmd in enumerate(y):
        z=a[i,STRICT].mean(0)@mat
        if i>=start:
            r=state.references()[mode]
            mu=r[0];sd=np.sqrt(r[1]-mu**2)
            if i==start:m0=mu.copy()
        if i>=test:
            j=int(cmd<=2)
            prev=last[cmd][j]
            d=(z[j]-mu[j])/sd[j]
            e=(prev-mu[j])/sd[j]
            b=((a[i,B].mean(0)@mat)[j]-mu[j])/sd[j]
            sign=np.array([np.sign(d),np.sign(e),np.sign(d)-np.sign(e),np.sign(z[j]-prev),np.sign(b),np.tanh(beta*np.arcsinh(d)/2)])
            assert np.isfinite(sign).all()
        # Only after the signs are available can trial length or path enter the alignment.
        x=a[i,STEP:STEP+n[i]]@mat
        if start<=i<test and n[i]<151:
            radii.append(abs(((x-mu)/sd).sum(axis=0)).max())
        if i==test:
            scale=np.median(radii) if radii else np.nan
        if i>=test:
            idx=np.minimum(CUTS,n[i])
            positions={}
            if observed is not None:positions['actual']=observed[i,idx,j]
            if radii:
                live=np.r_[0,((x[:,j]-mu[j])/sd[j]).cumsum()][idx]/scale
                raw=np.r_[0,((x[:,j]-m0[j])/sd[j]).cumsum()][idx]/scale
                shift=idx*(m0[j]-mu[j])/sd[j]/scale
                np.testing.assert_allclose(live,raw+shift,rtol=1e-10,atol=2e-11)
                positions.update(replay=live,fixed_mean=raw,shift=shift)
            axis.append(j);counts.append(n[i]);series=[];flags=[]
            for k in RESP:
                if k not in positions:
                    series.append(np.full((4,len(FORECAST),len(PAIR)),np.nan))
                    flags.append(np.zeros(len(PAIR),bool));continue
                delta,bound,complete=increments(positions[k],idx)
                v=sign[:,None]*delta*100
                r=abs(sign[:,None])*bound*100
                series.append(np.stack([v,v-r,v+r,np.where(complete,v,np.nan)]))
                flags.append(complete)
            estimands.append(np.stack(series));support.append(np.stack(flags))
        last[cmd]=z;state.observe(cmd,x)
    return meta,np.array(axis),np.array(counts),np.stack(estimands),np.stack(support),len(radii)

def collect(data,dest):
    grouped={};coverage=[]
    for meta,j,n,x,c,nearly in data:
        assert len(n)==25
        ds=meta['dataset'];p=meta['person']
        for axis,m in [('both',np.ones(len(n),bool)),('x',j==0),('y',j==1)]:
            for r,kind in enumerate(RESP):
                if (kind=='actual' and ds=='Forenzo') or (kind!='actual' and not nearly):continue
                g=grouped.setdefault((ds,axis,kind),{})
                v=x[m,r]
                if p not in g:g[p]=np.zeros((2,*x.shape[2:]))
                g[p][0]+=np.nansum(v,axis=0);g[p][1]+=np.isfinite(v).sum(0)
                for k,(a,b) in enumerate(PAIR):
                    coverage.append(dict(dataset=ds,axis=axis,kind=kind,segment=INTERVALS[k],events=m.sum(),
                        stopped_prior=sum(n[m]<=CUTS[a]),stopped_within=sum((n[m]>CUTS[a])&(n[m]<=CUTS[b])),
                        complete=c[m,r,k].sum()))
    result=[];limits=[]
    for (ds,axis,kind),people in grouped.items():
        x=np.stack(list(people.values()))
        assert np.all(x[:,1]>0)
        means=x[:,0]/x[:,1]
        for a,name in enumerate(FORECAST):
            for t,interval in enumerate(INTERVALS):
                key=dict(dataset=ds,axis=axis,kind=kind,sign=name,segment=interval)
                main=axis=='both' and (ds,kind) in [('early','actual'),('Forenzo','replay')] and name=='D_minus_Prior' and t>=4
                est=means[:,0,a,t]
                result.append(dict(**key,primary=main,**describe(est)))
                if kind=='actual':
                    lower=describe(means[:,1,a,t]);upper=describe(means[:,2,a,t])
                    limits.append(dict(**key,mid=est.mean(),minimum=lower['estimate'],maximum=upper['estimate'],
                                lo_min=lower['lo'],hi_min=lower['hi'],lo_max=upper['lo'],hi_max=upper['hi'],
                                complete_only=means[:,3,a,t].mean()))
    d=pd.DataFrame(result)
    assert d.primary.sum()==6
    d.loc[d.primary,'holm']=holm(d.loc[d.primary,'p'])
    d.to_csv(dest/'alignment.csv',index=False)
    pd.DataFrame(limits).to_csv(dest/'bounds.csv',index=False)
    c=pd.DataFrame(coverage).groupby(['dataset','axis','kind','segment'],as_index=False).sum()
    c.to_csv(dest/'coverage.csv',index=False)
    print(d[d.primary][['dataset','segment','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    beta=pd.read_csv(ROOT/'results/S38/coefficients.csv').set_index('model').loc['Joint','drive']
    with Pool(workers) as pool:
        collect(pool.imap(partial(block,base=base,beta=beta),heldout(base)),dest)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
