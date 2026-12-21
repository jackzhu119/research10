"""S133. Compare symbolic and displayed equivalence, audit S132 numerics."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
import numpy as np
import pandas as pd
from last_pair_eval import native,solve,shipments,diagnostics,grade,tasks,grouped
from startup_moments import Buffer,location_scale
from weight_class import weights,compatible

def view(position,interpolate):
    d=np.floor(position)
    if not interpolate:return d
    t=np.flatnonzero(np.r_[True,np.diff(d)!=0])
    return np.interp(np.arange(len(d)),t,d[t],right=np.nan)

def draw(x,reference,unit,interpolate,obs):
    mu,sd=reference
    inc=unit*((x-mu)/sd)
    p=2047.5;u=np.float32(.5);real=[];single=[]
    for v in inc:
        p=min(3890.25,max(204.75,p+v));real.append(p)
        u=np.float32(min(.95,max(.05,float(u)+v/4095.)));single.append(u)
    real=np.array(real[:len(obs)])
    single=np.array(single[:len(obs)],np.float32)
    displayed=real.astype(np.float32)
    frames=dict(original=real,final32=displayed,state32=single*4095.)
    for model,r in frames.items():
        expected=view(r,interpolate)
        good=np.isclose(obs,expected,atol=1e-6 if interpolate else 0.,rtol=0.,equal_nan=True)
        j=np.nonzero(~good)[0]
        first=int(j[0]) if len(j) else -1
        record=dict(model=model,traces=1,ticks=len(obs),mismatch=len(j),invalid=int(len(j)>0),
                    fractional=0,missing=0,integer=0,delta_one=0,other=0,near=np.nan,abs_change=np.nan)
        if len(j):
            y=obs[first];z=expected[first]
            ij=np.isfinite(y) and abs(y-np.rint(y))<=1e-6
            iz=np.isfinite(z) and z==np.rint(z)
            if not (np.isfinite(y) and np.isfinite(z)):record.update(missing=1)
            elif ij and iz:
                change=abs(np.rint(y)-z)
                record.update(integer=1,delta_one=int(change==1),other=int(change!=1),
                              near=abs(real[first]-np.rint(real[first])),abs_change=change)
            else:record.update(fractional=1)
        yield record

def unit(job):
    root,ds,p=job
    assignment=[];checked=[];traces=[]
    for axis,x,obs,L,step,interp,y in shipments(root,ds,p):
        raw,m,_=solve(x,obs,L,step,interp,screen=False)
        n,phase,code=diagnostics(x,y,L)
        tags=dict(key=axis,person=p,phase=phase)
        scores=grade(code,n,m[code],raw)
        checked.extend(dict(**tags,**z) for z in scores)
        h=Buffer(L)
        for k in range(n):h.update(int(y[k])+1,x[k])
        for j in range(2):
            for record in draw(x[n+j],location_scale(h.mean()[1]),step,interp,obs[j]):
                if record['model']=='original':
                    assert record['invalid']==1-scores[j]['covered'],(tags,record,scores[j])
                traces.append(dict(**tags,**record))
            h.update(int(y[n+j])+1,x[n+j])
        lengths=list(map(len,x[:-1]))
        weight=weights(lengths,code,L)
        symbolic=compatible(lengths,L,*weight)
        forced=((1<<n)-1)^symbolic.mixed
        assert symbolic.count>0 and (code&forced)==symbolic.common
        count,f,v=raw['joint']
        row=dict(**tags,records=1,covered=scores[-1]['covered'],n=n,one=int(symbolic.count==1),ideal=forced.bit_count(),
                  size=symbolic.count,entropy=np.log2(symbolic.count),unresolved=symbolic.mixed.bit_count())
        if row['covered']:
            row.update(missed_count=int(symbolic.count>count),outside=(f&~forced).bit_count(),digital=f.bit_count(),
                       extra=np.log2(count)-row['entropy'],same=int(count==symbolic.count),digitized=int(count==1),
                       more=forced.bit_count()-f.bit_count())
        assignment.append(row)
    return assignment,checked,traces

def report(t,keys):
    g=t.groupby(keys)
    s=g[['records','covered','n','one','ideal','unresolved']].sum()
    s['mean_log2']=g.entropy.mean();s['median_size']=g['size'].median()
    return s

def run(root,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:frames=list(pool.map(unit,tasks(root)))
    t,u,v=[pd.DataFrame(sum(q,[])) for q in zip(*frames,strict=True)]
    source=Path(__file__).resolve().parents[1]/'results/S132'
    for cols,name in [(['key','view'],'orientation'),(['key','phase','view'],'occupancy')]:
        w=grouped(u,cols).reset_index()
        old=pd.read_csv(source/(name+'.csv'))
        pd.testing.assert_frame_equal(w,old,check_dtype=False,rtol=1e-12,atol=1e-12)
    dest.mkdir(exist_ok=True,parents=True)
    keys=['key','phase']
    a=report(t,keys);a.to_csv(dest/'symbolic.csv')
    g=t[t.covered>0].groupby(keys)
    b=g[['records','ideal','one','digital','digitized','missed_count','outside','more','same']].sum().astype(int)
    b['ideal_log2']=g.entropy.mean();b['extra_log2']=g.extra.mean()
    b.to_csv(dest/'nested.csv')
    z=v.groupby(['key','model'])
    q=z[['traces','ticks','mismatch','invalid','fractional','missing','integer','delta_one','other']].sum()
    q['median_boundary_distance']=z.near.median();q['max_boundary_distance']=z.near.max();q['max_shift']=z.abs_change.max()
    q.to_csv(dest/'precision.csv')
    print(a.round(2).to_string());print(b.round(3).to_string());print(q.round(6).to_string())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
