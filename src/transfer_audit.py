"""S88. Blindly link live packets by printed initial states and test raw-sample transfer."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,hashlib
import numpy as np
import pandas as pd
from shin_source import parse,source
from shin_signal import packets
from shin_validation import setup,settings,jobs
from history_transfer import from_trials,parameters,predecessors,transition

def extract(job):
    p,key,raw,h=job
    assert hashlib.sha256(raw).hexdigest()==h
    d=parse(raw);setup(d)
    width,T=settings(d);m=int(width/.128)
    x=packets(d.signal,d.begin,d.end)
    start=np.array([float(d.params['Normalizer'+name][1]) for name in ('Offsets','Gains')])
    end=parameters(from_trials(m,d.command,x))
    return p,key,h,d,x,m,T,start,end
def unit(job):
    path,p=job
    source={};data={}
    for a in jobs(path,[p]):
        h=a[3];source[a[1]]=h
        if h not in data:data[h]=extract(a)[3:]
    pred=predecessors({k:v[-1] for k,v in data.items()},{k:v[-2] for k,v in data.items()})
    phase='development' if p<3 else 'subsequent'
    records=[];trans=[];rows=[]
    parents={source['NT24']:source['NT0'],source['NT48']:source['NT24']}
    for name,z in pred.items():
        group='linked' if name in parents else 'other'
        records.append(dict(phase=phase,kind=group,candidates=len(pred)-1,nonzero=int(data[name][-2][1]!=0),
           unique=int(len(z)==1),unmatched=int(not z),ambiguous=int(len(z)>1),correct=int(len(z)==1 and parents.get(name)==z[0]),
           nominal_among=int(parents.get(name) in z),matched=len(z)))
    for k,old in [('NT24','NT0'),('NT48','NT24')]:
        d,x,m,T,first,end=data[source[k]]
        a,prev,m0,*_=data[source[old]]
        assert m==m0
        decision,out=transition(a,prev,d,x,m,T,first)
        tags=dict(person=p,phase=phase,program=k,previous_open=bool(a.edge[-1]<0),current_open=bool(d.edge[-1]<0))
        paired=pred[source[k]]
        test=[v for v in out if v['chosen'] and v['stage']=='exposed']
        by={j:sum(v['violations'] for v in out if v['stage']=='exposed' and v['method']==j)
            for j in ['fresh','carry']}
        trans.append(dict(**tags,predecessors=len(paired),nominal=source[old] in paired,decision=decision,
            second_steps=next(v['interior'] for v in out if v['stage']=='calibration'),
            exposed_tested=len(test),exposed_steps=sum(v['interior'] for v in test),
            exposed_violations=sum(v['violations'] for v in test),fresh_violations=by['fresh'],carry_violations=by['carry']))
        rows.extend(dict(**tags,decision=decision,**row) for row in out)
    return records,trans,rows

def summarize(t):
    out=[]
    for (phase,stage),x in t.groupby(['phase','stage']):
        z=pd.concat([x,x[x.chosen].assign(method='selected')],ignore_index=True)
        for (decision,program),q in [(('all','both'),z)]+list(z.groupby(['decision','program'])):
            for method,a in q.groupby('method'):
                w=a.groupby('person')[['interior','error','violations','eligible','exact']].sum()
                out.append(dict(phase=phase,stage=stage,decision=decision,program=program,method=method,people=len(w),
                    events=len(a),interior=a.interior.sum(),violations=a.violations.sum(),worst=a.peak.max(),
                    compatible_trials=((a.violations==0)&(a.interior>0)).sum(),no_interior=(a.interior==0).sum(),
                    avg_person_mae=(w.error/w.interior.replace(0,np.nan)).mean(),pooled_mae=a.error.sum()/a.interior.sum()
                    if a.interior.sum() else np.nan,closed=a.eligible.sum(),exact=a.exact.sum()))
    return pd.DataFrame(out)
def run(folder,dest,threads):
    path,_=source(folder)
    with ProcessPoolExecutor(max_workers=threads) as pool:
        res=list(pool.map(unit,[(path,p) for p in range(1,11)]))
    rec,links,t=[pd.DataFrame(sum(part,[])) for part in zip(*res,strict=True)]
    assert len(rec)==101 and len(links)==20
    r=rec.groupby(['phase','kind']).sum().reset_index()
    r['sources']=r.unique+r.unmatched+r.ambiguous
    main=summarize(t)
    dest.mkdir(exist_ok=True,parents=True)
    for k,v in [('fingerprints',r),('links',links),('verification',main)]:v.to_csv(dest/(k+'.csv'),index=False)
    print(r.to_string(index=False))
    print(links[['person','program','nominal','decision','second_steps','exposed_steps','exposed_violations','fresh_violations','carry_violations']].to_string(index=False))
    print(main.query("phase=='subsequent' and decision=='all'").drop(columns=['phase','decision','program']).round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
