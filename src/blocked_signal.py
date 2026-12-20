"""S91. Signal discrimination on physically blocked movements, without filling censored scores."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from repr_blocks import stieger
from exit_balance import paths
from stats_common import describe,holm

def rank_bounds(pos,neg):
    """Sharp concordance bounds if missing scores can have arbitrary rank."""
    x=np.asarray(pos,float);y=np.asarray(neg,float)
    n=len(x)*len(y)
    if not n:raise ValueError('Both classes required')
    a=x[np.isfinite(x)];b=y[np.isfinite(y)]
    value=a[:,None]-b
    observed=value.size
    wins=(value>0).sum()+.5*(value==0).sum()
    return np.array([wins/n,(wins+n-observed)/n,wins/observed if observed else np.nan,observed,n])

def scores(before,late,active,orientation):
    """Only the first two physical site amplitudes are needed."""
    matrix=np.array([[-1.,1.],[-1.,-1.]])
    out={}
    for key,amp in [('B',before),('D',late),('A',active)]:
        u,v=matrix@amp
        out[key]=[u,v][orientation]
        out[key+'_other']=[v,u][orientation]
        out[key+'_ratio']=(matrix@np.log(amp/before))[orientation]
    return out

def unit(job):
    base,p,*correction=job
    rows=[]
    for b in stieger(base,p,*correction):
        if b.axis=='LR':continue
        y=int(b.axis=='UD')
        i=0 if y else int(np.flatnonzero(b.command<=2)[0])
        if not y:assert np.all(b.command[:i]>2) and b.actual[i] in (0,4)
        # Axis 1 in pre is amplitude vs power and axis 2 is detrending method.
        before,_,late=b.pre[i,:,0,1,:2].astype(float)
        raw=np.sqrt(b.steps[i][:25,1,:2].astype(float))
        valid=len(raw)==25
        early=raw.mean(0) if valid else np.full(2,np.nan)
        values=scores(before,late,early,y)
        obs=paths(base,b,True)[i]
        k=obs[25,0] if valid else np.nan
        rows.append(dict(person=p,visit=b.visit,axis=b.axis,group=b.group,order=i+1,positive=b.command[i]==1,
             prefix=tuple(b.command[:i].tolist()),available=valid,registered=k,**values))
    return pd.DataFrame(rows)

MEASURES=['B','D','A','B_other','D_other','A_other','D_ratio','A_ratio','registered']
def levels(t):
    yield 'all',t
    yield 'v1_4',t[t.visit<=4]
    yield 'v5_11',t[t.visit>=5]
    if (t.axis=='2D').all():
        yield 'first_slot',t[t.order==1]
        yield 'after_vertical',t[t.order>1]
def ranks(t):
    coverage=[];summary=[];tests=[]
    for axis,z in t.groupby('axis'):
        for lab,q in levels(z):
            tag=dict(axis=axis,subset=lab)
            u=q.registered
            sign=2*q.positive.astype(float)-1
            valid=q.registered.notna()
            match=(np.sign(u)*sign).where(valid)
            balanced=[]
            rows=[]
            for p,d in q.groupby('person'):
                if not (d.positive.any() and not d.positive.all()):continue
                pos=d[d.positive];neg=d[~d.positive]
                rows.append([rank_bounds(pos[k],neg[k]) for k in MEASURES])
                if pos.registered.notna().any() and neg.registered.notna().any():
                    a=pos.registered.dropna();b=neg.registered.dropna()
                    balanced.append(.5*((a>0).mean()+(b<0).mean())+.25*((a==0).mean()+(b==0).mean()))
            coverage.append(dict(**tag,people=q.person.nunique(),paired_people=len(rows),events=len(q),
                 available=q.available.sum(),positive=q.positive.sum(),negative=(~q.positive).sum(),
                 observed=valid.sum(),aligned=(match>0).sum(),opposite=(match<0).sum(),ties=(match==0).sum(),
                 balanced_people=len(balanced),balanced_alignment=100*np.mean(balanced)))
            all_ranks=np.array(rows)
            for k,array in zip(MEASURES,all_ranks.transpose(1,0,2),strict=True):
                lo,hi,scored,n,total=array.T
                r=describe(100*lo,null=50.)
                summary.append(dict(**tag,score=k,pairs=int(total.sum()),measured=int(n.sum()),
                    upper=100*hi.mean(),available=100*np.nanmean(scored),**r))
                if k in ('D','A'):
                    tests.append(dict(**tag,score=k,primary=lab=='all',**describe(100*(lo-all_ranks[:,0,0]))))
    e=pd.DataFrame(tests);assert e.primary.sum()==4
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'p'])
    return dict(coverage=pd.DataFrame(coverage),scores=pd.DataFrame(summary),changes=e)
def run(base,dest,j,correction=None):
    with ProcessPoolExecutor(max_workers=j) as pool:
        t=pd.concat(pool.map(unit,[(base,p,correction) for p in range(1,63)]),ignore_index=True)
    assert len(t)==2392 and not t.duplicated(['person','visit','group','axis']).any()
    out=ranks(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,z in out.items():z.to_csv(dest/(k+'.csv'),index=False)
    print(out['coverage'].query("subset=='all'").round(3).to_string(index=False))
    print(out['scores'].query("subset=='all'")[['axis','score','n','estimate','lo','hi','upper','available','positive']].round(3).to_string(index=False))
    print(out['changes'].query("primary")[['axis','score','estimate','lo','hi','positive','p','holm']].to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
