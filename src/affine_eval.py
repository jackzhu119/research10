"""S103. First contact as an unsigned sensor of the empty-buffer affine."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from physical_replay import replay,INITIAL_GAIN
from repr_blocks import forenzo
from contact import Contact
from contact_fast import batch
from affine_cells import constraints,solve,compatible

def openings(base):
    rows=[];parts=[]
    for p in range(1,26):
        for b in forenzo(base,p):
            if b.axis!='2D':continue
            m=replay(b)
            mask=b.run==1
            parts.append(dict(person=p,task=b.task,part='odd' if p%2 else 'even',trials=mask.sum(),
                exact=((m.prediction[:,0]==b.actual)&(m.prediction[:,1]==b.n)&mask).sum()))
            x=np.split(m.z,b.n.cumsum()[:-1])
            for i in np.flatnonzero(m.empty[:,1]&mask):
                u=x[i][:,0]
                y=m.active.x[i][:,1]
                path=[];value=0.
                for z in u:
                    value=min(.45,max(-.45,value+(.5*.04/1.5)*z))
                    path.append(value)
                regions=constraints(len(rows),y,path)
                rows.append(dict(person=p,task=b.task,visit=b.visit,slot=i+1,part='odd' if p%2 else 'even',
                    opening_x=m.empty[i,0],n=b.n[i],actual=b.actual[i],x=u,y=y,pred=m.prediction[i],
                    regions=regions,supported=bool(regions)))
    return pd.DataFrame(rows),pd.DataFrame(parts)

def fit(g):
    # Fit from region inequalities alone, ignoring targets, recorded coordinates and outcomes.
    a=g[g.part=='odd']
    regs=[q for r in a.regions for q in r]
    return dict(fit=len(a),included=a.supported.sum(),**solve(regs))

def forecast(row,mu,sd):
    z=np.column_stack([row.x,(row.y-mu)/sd])
    side,tick=batch(z,[len(z)],feedback=1.5)[0]
    sim=Contact(2,feedback=1.5)
    for w in z:
        code=sim.push(w)
        if code is not None:break
    assert (side,tick)==((-1,-1) if code is None else (code,sim.tick))
    if row.regions:
        ok=any(compatible(a,mu,sd) for a in row.regions)
        if (tick==row.n)!=ok:
            # A closed physical contact can lie exactly on the excluded boundary.
            if not tick==row.n or ok:raise ValueError('Region contradiction')
            raise ValueError('Equality-only observation')
    return side,tick

def evaluate(t,params):
    out=[]
    for r in t.itertuples():
        key=r.task
        individual=params[key]
        for model,(mu,sd) in [('cold',(0.,1./INITIAL_GAIN)),('estimated',individual),
                              ('reverse',(-individual[0],individual[1])),('MIOSA2',params['MIOSA2'])]:
            side,tick=forecast(r,mu,sd)
            if model=='cold':assert (side,tick)==tuple(r.pred)
            out.append(dict(person=r.person,visit=r.visit,slot=r.slot,task=key,part=r.part,model=model,
               opening_x=r.opening_x,eligible=r.supported,events=1,timing=int(tick==r.n),edge=int(side==r.actual),
               exact=int((side,tick)==(r.actual,r.n)),up=int(side==3),recorded_up=int(r.actual==3),
               down=int(side==4),recorded_down=int(r.actual==4),unresolved=int(tick<0)))
    return pd.DataFrame(out)

def run(base,tmp,dest):
    t,allrows=openings(base)
    records=[];params={}
    for task,g in t.groupby('task'):
        rec=fit(g[['regions','part','supported']])
        params[task]=(rec['mu'],rec['sd'])
        records.append(dict(task=task,**rec))
    model=pd.DataFrame(records)
    print(model.to_string(index=False),flush=True)
    v=evaluate(t,params)
    tmp.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    v.to_csv(tmp/'affine.csv.gz',index=False)
    model.to_csv(dest/'calibration.csv',index=False)
    fields=['events','timing','edge','exact','up','recorded_up','down','recorded_down','unresolved']
    for name,cols in [('opening',['part','task','model']),('geometry',['part','task','model','opening_x','eligible'])]:
        group=v.groupby(cols)
        group[fields].sum().join(group.person.nunique().rename('people')).reset_index().to_csv(dest/(name+'.csv'),index=False)
    basecounts=allrows.groupby(['part','task'])[['trials','exact']].sum()
    p=v.groupby(['part','task','model']).exact.sum().unstack('model')
    for model in p:basecounts[model]=basecounts.exact+p[model]-p.cold
    assert (basecounts.cold==basecounts.exact).all()
    basecounts.drop(columns='exact').reset_index().to_csv(dest/'whole_run.csv',index=False)
    print(v[v.part=='even'].groupby(['task','model'])[fields[:6]].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
