"""S40. Align units and supports, then audit the unbounded replay independently."""
from pathlib import Path
import sys
from functools import partial
from multiprocessing import Pool
import numpy as np
import pandas as pd
from controller import MAPS
from stream_input import STEP,STRICT,ROOT,known,heldout
from terminal_order import MODELS,reference_moments
from stopped_path import CUTS,PAIR,INTERVALS,actual
from stats_common import describe

def project(a):
    return a/np.maximum(1.,abs(a).max(axis=-1,keepdims=True))

def block(item,base):
    meta,a,y,u,n,start=item
    obs=actual(base,meta,y,u,n)
    if obs is not None:
        with np.load(base/'knots'/('V%02d/S%02d.npz'%(meta['visit'],meta['person']))) as q:
            k=q['keys'];ix=np.split(np.flatnonzero(k[:,1]==3),2)[meta['block']-1]
            flags=k[ix,-1]
    mapping,mode=known(meta)
    mat=np.array(MAPS[mapping])[:,:a.shape[-1]].T
    powers=a@mat
    xs=[x[STEP:STEP+t] for x,t in zip(powers,n)]
    mean,sd=reference_moments(n,y,np.concatenate(xs)[:,None,:],start)
    mu=mean[:,MODELS.index(mode)];sigma=sd[:,MODELS.index(mode)]
    cum=[np.vstack([np.zeros(2),((x-m)/s).cumsum(axis=0)]) for x,m,s in zip(xs[start:],mu,sigma,strict=True)]
    valid=np.flatnonzero(n[start:start+25]<151)
    assert len(valid)
    scale=np.median([abs(cum[i][-1]).max() for i in valid])
    outer=1.
    if obs is not None:
        ids=valid+start
        available=obs[ids,n[ids]]
        available=available[np.isfinite(available).all(1)]
        assert len(available)>0
        outer=np.median(abs(available).max(axis=1))
    prep=powers[:,STRICT].mean(1)
    reports=[];details=[]
    for i in range(start+25,len(n)):
        k=i-start
        j=int(y[i]<=2)
        h=np.flatnonzero(y[:i]==y[i])[-1]
        factor=np.sign(prep[i,j]-mu[k,j])-np.sign(prep[h,j]-mu[k,j])
        idx=np.minimum(CUTS,n[i])
        r=cum[k][idx]/scale*outer
        limited=project(r)
        assert np.array_equal(np.sign(r),np.sign(limited))
        assert np.array_equal(abs(r).argmax(1),abs(limited).argmax(1))
        actual_xy=obs[i,idx] if obs is not None else np.full((len(idx),2),np.nan)
        tag=dict(**meta,slot=k-24,reached=bool(u[i]),flag=int(flags[i]) if obs is not None else -1)
        maxr=abs(r[-1]).max()
        details.append(dict(**tag,n=n[i],model_scale=scale,measured_scale=outer,
             replay_radius=maxr,peak=abs(cum[k]).max()/scale*outer,
             true_radius=abs(actual_xy[-1]).max(),missing=not np.isfinite(actual_xy[-1]).all(),
             component_missing=not np.isfinite(actual_xy[-1,j]),exceeds=maxr>1))
        for label,(l,g) in zip(INTERVALS,PAIR,strict=True):
            same=idx[l]==idx[g]
            ok=same or np.isfinite(actual_xy[[l,g],j]).all()
            joint=same or np.isfinite(actual_xy[[l,g]]).all()
            measured=np.nan_to_num(actual_xy[[l,g],j])@np.array([-1.,1.])
            val=r[g,j]-r[l,j]
            clipped=limited[g,j]-limited[l,j]
            weight=100*factor
            reports.append(dict(**tag,segment=label,full=val*weight,bounded=clipped*weight,
                     overshoot=(val-clipped)*weight,observed=measured*weight,common=joint,
                     miss_component=not ok,original=val*weight/outer,
                     gap=weight*(val-measured),gap_bounded=weight*(clipped-measured),
                     mae=abs(val-measured)*100,mae_bounded=abs(clipped-measured)*100))
    return details,reports

def summarize(detail,records,dest):
    stock=[];results=[];sensitivity=[];proof=[]
    validation=pd.read_csv(ROOT/'results/S39/alignment.csv').query('axis=="both" and sign=="D_minus_Prior"')
    for ds,q in detail.groupby('dataset'):
        sections=[('all',np.ones(len(q),bool)),('reached',q.reached),('timeout',~q.reached)]
        if ds!='Forenzo':
            sections.extend([('common',~q['missing']),('missing',q['missing']),('flagged',q.flag==1),('unflagged',q.flag==0)])
        for group,m in sections:
            g=q[m]
            key=dict(dataset=ds,subset=group,events=len(g),outside=g.exceeds.sum(),
                     joint_missing=g['missing'].sum() if ds!='Forenzo' else np.nan,
                     missing_axis=g.component_missing.sum() if ds!='Forenzo' else np.nan)
            for col in ['model_scale','measured_scale','replay_radius','true_radius','peak']:
                a=g[col].dropna()
                if len(a):
                    stock.append(dict(**key,quantity=col,n=len(a),mean=a.mean(),q01=a.quantile(.01),median=a.median(),
                                q90=a.quantile(.90),q99=a.quantile(.99),q999=a.quantile(.999),maximum=a.max()))
    for (ds,label),g in records.groupby(['dataset','segment']):
        key=dict(dataset=ds,segment=label)
        v=g.groupby('person').mean(numeric_only=True)
        for k,source in [('replay','original'),('actual','observed')]:
            if ds=='Forenzo' and k=='actual':continue
            prior=validation.query('dataset==@ds and segment==@label and kind==@k').iloc[0].estimate
            new=v[source].mean()
            np.testing.assert_allclose(new,prior,atol=1e-8)
            proof.append(dict(**key,kind=k,s39=prior,independent=new,difference=new-prior))
        scopes=[('all',np.ones(len(g),bool)),('reached',g.reached),('timeout',~g.reached)]
        if ds!='Forenzo':
            scopes.extend([('common',g.common),('missing',~g.common),('flagged',g.flag==1),('unflagged',g.flag==0)])
        for group,m in scopes:
            cols=['full','bounded','overshoot']
            if ds!='Forenzo':
                cols+=['observed']
                if group=='common':cols+=['gap','gap_bounded','mae','mae_bounded']
            contrib=g[cols].mul(np.asarray(m).astype(float),axis=0).groupby(g.person).mean()
            np.testing.assert_allclose(contrib.full-contrib.bounded,contrib.overshoot,atol=1e-9)
            for col in cols:
                results.append(dict(**key,subset=group,metric=col,events=int(sum(m)),**describe(contrib[col])))
        for col in ('full','bounded','overshoot'):
            w=g[col]/g.groupby('person').person.transform('size')/g.person.nunique()
            z=w.groupby([g.person,g.visit,g.task,g.block]).sum()
            sensitivity.append(dict(**key,metric=col,total=w.sum(),largest_abs_event=w.abs().max(),
                           largest_abs_block=z.abs().max(),min_event=w.min(),max_event=w.max(),
                           min_block=z.min(),max_block=z.max()))
    for file,rows in [('radii',stock),('components',results),('influence',sensitivity),('recheck',proof)]:
        pd.DataFrame(rows).to_csv(dest/(file+'.csv'),index=False)
    x=pd.DataFrame(results).query('subset=="all" and segment in ("total","after1000")')
    print(x.pivot(index=['dataset','segment'],columns='metric',values='estimate').round(4).to_string())

def run(base,dest,jobs):
    dest.mkdir(exist_ok=True,parents=True)
    details=[];records=[]
    with Pool(jobs) as pool:
        for a,b in pool.imap(partial(block,base=base),heldout(base)):
            details.extend(a);records.extend(b)
    summarize(pd.DataFrame(details),pd.DataFrame(records),dest)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
