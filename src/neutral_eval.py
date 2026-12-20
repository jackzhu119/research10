"""S98. Single-episode replays with bounds for events longer than the available recording."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from public_files import rows
from repr_blocks import stieger
from marked_eval import identify
from physical_replay import INITIAL_GAIN
from neutral_start import Relative
from contact import Contact
from scalp import PRE
from stats_common import describe,holm

METHODS=('cold','shift','axis_z','common','relative','negate')
LANDMARKS=(24,25,26)
MAT=np.array([[-1.,-1.],[1.,-1.]])
def choices(base,active):
    b=base@MAT;x=active@MAT
    change=x-b.mean(0)
    out={'cold':x*INITIAL_GAIN,'shift':change*INITIAL_GAIN}
    sd=b.std(0)
    if np.min(sd)>0:out['axis_z']=change/sd
    scale=np.sqrt(base.var(0).sum())
    if scale>0:out['common']=change/scale
    try:fit=Relative.fit(base)
    except ValueError:return out,None
    out['relative']=fit.control(active)
    out['negate']=-out['relative']
    return out,fit

def certificate(ref):
    n=ref.ticks()
    assert n<=ref.worst_ticks() and ref.worst_ticks()==81
    for j in range(1,5):
        x=ref.constant_input(j)
        assert ((x>=0)&(x<=2*np.array(ref.means))).all()
        q=Contact(feedback=1.5)
        v=ref.control(x)
        for h in range(n):
            result=q.push(v)
            if result is not None:break
        if result!=j or q.tick!=n:raise AssertionError((n,result,q.tick))
    return n

def advance(active,dim,landmarks=LANDMARKS,cap=151):
    """No request, end code, future input or actual horizon passed to Contact."""
    m=Contact(dimension=dim,feedback=1.5,cap=cap)
    early={}
    if active is not None:
        for step in active:
            y=m.push(step[-dim:])
            if m.tick in landmarks and y is None:
                sides=np.array([[x,-x] for x in m.state]).ravel()
                loc=sides==sides.max()
                early[m.tick]=loc/loc.sum()
            if y is not None:break
    for n in landmarks:
        if n not in early and m.result is not None and m.tick<=n:
            early[n]=(np.arange(1,dim*2+1)==m.result).astype(float)
    return early,m.result,m.tick

def quantities(b,i,ref,active):
    y,u=b.command[i],b.actual[i]
    vs,fit=choices(ref,active)
    n=certificate(fit) if fit else None
    tags=dict(dataset=b.dataset,person=b.person,visit=b.visit,group=b.group,axis=b.axis,task=b.task,order=i+1,
        goal=y,observed=u,active=b.n[i],trial=1,hit=int(y==u),witness=n)
    for name in METHODS:
        early,code,tick=advance(vs.get(name),b.dim,cap=b.cap)
        q=dict(**tags,method=name,valid=int(name in vs),closed=int(code is not None),hit_lower=int(code==y),
             hit_upper=int(code is None or code==y),other=int(code is not None and code!=0 and code!=y),
             timeout=int(code==0),exact=int(code==u and tick==b.n[i]))
        for k in LANDMARKS:
            z=early.get(k)
            q.update({f'lower{k}':z[y-1] if z is not None else 0.,f'upper{k}':z[y-1] if z is not None else 1.,
                      f'tie{k}':int(z is not None and (z>0).sum()>1)})
        yield q

def person(job):
    base,overlay,p=job
    samples=rows();v=None
    result=[]
    for b in stieger(base,p,overlay):
        if b.axis=='LR':continue
        if b.visit!=v:
            v=b.visit
            f=overlay/Path(samples[p,v]['name']).with_suffix('.npz').name
            with np.load(base/f'spectral/V{v:02d}/S{p:02d}.npz') as z:
                keys=z['keys']
                B=np.sqrt(z['power'][:,PRE[0]-int(z['first']),:2])
            if f.exists():
                with np.load(f) as q:B=q['baseline']
        h=identify(b,keys)
        np.testing.assert_allclose(B[h].mean(1),b.pre[:,0,0,1,:2],atol=1.e-6,rtol=1.e-6)
        n=1 if b.dim==1 else int(np.flatnonzero(b.command<=2)[0])+1
        for i in range(n):
            x=np.sqrt(b.steps[i][:,1,:2].astype(float))
            result.extend(quantities(b,i,B[h[i]],x))
    return pd.DataFrame(result)
def groups(t):
    for axis,z in t.groupby('axis'):
        yield axis,'all',z
        if axis=='2D':
            yield axis,'first',z[z.order==1]
            yield axis,'horizontal',z[z.goal<=2]
            yield axis,'vertical',z[z.goal>=3]
def summarize(t):
    summary=[];choices=[];tests=[];coverage=[]
    for axis,sub,z in groups(t):
        tag=dict(axis=axis,subset=sub)
        native=z[z.method=='relative']
        coverage.append(dict(**tag,people=native.person.nunique(),events=len(native),
           short=(native.active<25).sum(),valid=native.valid.sum(),witness_min=native.witness.min(),
           median=native.witness.median(),q95=native.witness.quantile(.95),max_ticks=native.witness.max()))
        for name,q in z.groupby('method'):
            tab=q.groupby('person')
            normal=q[q.active>=25].groupby('person').lower25.mean()
            v={k:100*tab[k].mean().mean() for k in ['lower24','lower25','lower26','upper25','hit_lower','hit_upper','hit']}
            summary.append(dict(**tag,method=name,n=len(q),valid=q.valid.sum(),unknown25=int((q.upper25-q.lower25).sum()),
                  tie25=q.tie25.sum(),**v,supported25=100*normal.mean(),late_known=q.closed.sum(),
                  late_hits=q.hit_lower.sum(),late_other=q.other.sum(),late_timeout=q.timeout.sum(),recorded_hits=q.hit.sum()))
            if sub=='all':
                fields=['trial','valid','hit','closed','hit_lower','hit_upper','other','timeout','lower25','upper25']
                choices.append(q.groupby('goal')[fields].sum().reset_index().assign(axis=axis,method=name))
        values=z.groupby(['person','method']).mean(numeric_only=True).unstack()
        for name in ('cold','shift','axis_z','common','negate'):
            for term,a,b in [('1s','lower25','upper25'),('contact','hit_lower','hit_upper')]:
                low=100*(values[a,'relative']-values[b,name])
                high=100*(values[b,'relative']-values[a,name])
                main=sub=='all' and name in ('cold','axis_z') and term=='1s'
                tests.append(dict(**tag,control=name,term=term,primary=main,upper_bound=high.mean(),**describe(low)))
        baseline=values['hit','relative']
        tests.append(dict(**tag,control='observed',term='contact',primary=False,
                    upper_bound=100*(values['hit_upper','relative']-baseline).mean(),
                    **describe(100*(values['hit_lower','relative']-baseline))))
    g=pd.DataFrame(tests)
    assert g.primary.sum()==4
    g.loc[g.primary,'holm']=holm(g.loc[g.primary,'p'])
    return dict(scores=pd.DataFrame(summary),changes=g,coverage=pd.DataFrame(coverage),by_goal=pd.concat(choices,ignore_index=True))

def run(base,overlay,dest,j):
    with ProcessPoolExecutor(max_workers=j) as pool:
        records=list(pool.map(person,[(base,overlay,p) for p in range(1,63)]))
    t=pd.concat(records,ignore_index=True)
    assert len(t)==3188*len(METHODS)
    out=summarize(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,z in out.items():z.to_csv(dest/(k+'.csv'),index=False)
    print(out['coverage'].to_string(index=False))
    print(out['scores'].query("subset=='all'")[['axis','method','n','lower25','upper25','supported25','hit_lower','hit_upper','hit','late_hits','late_known']].round(3).to_string(index=False))
    print(out['changes'].query("primary")[['axis','control','estimate','upper_bound','lo','hi','holm']].round(5).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
