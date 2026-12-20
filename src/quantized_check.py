"""S81. Header intersection is computed only after anonymous moment and gain profiling."""
import sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from shin_source import source,parse
from shin_signal import packets
from shin_validation import jobs,setup,settings
from quantized_memory import profile

def inspect(job):
    p,k,raw,h=job
    if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('Source changed')
    d=parse(raw)
    x=packets(d.signal,d.begin,d.end)
    steps,possible=profile(x,d.command,d.positions)
    # Header metadata only for the following comparison.
    setup(d)
    width,t=settings(d);age=int(width/.128);g=2047.5*.128/t
    out=[]
    for mode,q in possible.items():
        ok=q.mask();values=q.allowed()
        tail=bool(ok[-1])
        count=len(values)
        exact=len(values)==1 and not tail
        agreement=q.contains(age,g)
        gain=(float(q.lower[ok].min()),float(q.upper[ok].max())) if count else (np.nan,np.nan)
        out.append(dict(phase='pilot' if p<=2 else 'held',person=p,program=k,method=mode,steps=steps,
           config_seconds=width,config_blocks=age,config_gain=g,tail_from=q.tail(),
           structurally_censored=age>=q.tail(),class_count=count,has_infinite_tail=tail,feasible=q.format(),
           first=min(values) if count else np.nan,single=exact,single_correct=exact and age==values[0],
           includes_age=q.mask()[min(age,q.tail())-2],includes_pair=agreement,
           gain_floor=gain[0],gain_ceiling=gain[1],relative_span=(gain[1]-gain[0])/g))
    return out

def run(folder,dest,n):
    path,_=source(folder)
    batch=(j for j in jobs(path) if j[1][:2] in ['BW','CV'])
    with ProcessPoolExecutor(max_workers=n) as pool:a=pd.DataFrame([q for rows in pool.map(inspect,batch) for q in rows])
    assert len(a)==240
    a['nonempty']=a.class_count>0
    by=['phase','method','structurally_censored']
    s=a.groupby(by).agg(files=('program','size'),steps=('steps','sum'),nonempty=('nonempty','sum'),
        unique=('single','sum'),unique_correct=('single_correct','sum'),has_tail=('has_infinite_tail','sum'),
        includes_length=('includes_age','sum'),includes_pair=('includes_pair','sum'),median_gain_span=('relative_span','median'),
        max_gain_span=('relative_span','max')).reset_index()
    dest.mkdir(exist_ok=True,parents=True)
    a.to_csv(dest/'certificates.csv',index=False)
    s.to_csv(dest/'checks.csv',index=False)
    print(s.to_string(index=False))
    print(a.query("method=='pending' and phase=='held'").groupby(['program','config_seconds']).agg(
          files=('steps','size'),estimates=('feasible',lambda a:' | '.join(sorted(set(a))))).to_string())
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
