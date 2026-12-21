"""S115. Live device scores. Physical timings and observed motions are separated."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import pandas as pd
from device_order import antecedents,Trace,infer,score
from state_graph import Stream
from shin_source import source
from shin_validation import jobs
from transfer_audit import extract
from stats_common import describe,holm

def unit(job):
    path,p=job
    data={};names={};motion={}
    for z in jobs(path,[p]):
        h=z[3]
        names.setdefault(h,[]).append(z[1])
        if h in data:continue
        _,_,_,d,x,m,T,start,_=extract(z)
        data[h]=Stream(m,T,start,d.command,x,d.edge[-1]<0)
        motion[h]=d.positions
    out=[]
    for h,s in data.items():
        prior=antecedents({k:v for k,v in data.items() if k!=h},s.initial,s.m)
        assert len(s.command)-int(s.truncated)>=11 and len(prior)>0
        observed=Trace(s.command[:2].copy(),s.packets[:11],s.m,s.feedback,s.initial,motion[h][:11])
        prog=sorted(names[h])[0]
        tag=dict(person=p,program=prog,kind='cold' if s.initial[1]==0 else 'linked',states=len(prior),
            duration=s.feedback,capacity=s.m)
        pred={key:infer(replace(observed,positions=None) if key=='T' else observed,prior,key) for key in ('T','M','J')}
        for t,m,j in zip(*[v[1] for v in pred.values()],strict=True):
            assert j<=t&m
        for key,(v,sets) in pred.items():
            out.extend(dict(**tag,channel=key,**r) for r in score(v,sets,s.command[2:10]))
    return out

def run(folder,tmp,dest,workers):
    path,_=source(folder)
    with ProcessPoolExecutor(workers) as pool:
        r=pd.DataFrame([z for person in pool.map(unit,[(path,p) for p in range(1,11)]) for z in person])
    assert len(r)==101*9
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    r.to_csv(tmp/'device_order.csv.gz',index=False)
    fields=['events','correct','mass','singleton','error','supported','truth_supported','final_orders','unique','true_order']
    keys=['kind','channel','lag']
    for key,label in [(keys,'all'),(keys+['program','duration','capacity'],'protocol')]:
        b=r.groupby(key)
        s=b[fields].sum().join(b.person.nunique().rename('people')).join(b.size().rename('runs'))
        x=r.groupby(key+['person'])[fields].sum()
        for k in fields[1:7]:s['macro_'+k]=(100*x[k]/x.events).groupby(level=key).mean()
        s=s.reset_index()
        s.to_csv(dest/(label+'.csv'),index=False)
        if label=='all':print(s[['kind','channel','lag','runs','macro_correct','macro_singleton','error','unique','true_order']].round(3).to_string(index=False))
    effects=[]
    for (ch,lag),a in r.query("kind=='cold' & channel!='J' & lag!='now'").groupby(['channel','lag']):
        u=a.groupby('person')[['correct','events']].sum()
        effects.append(dict(channel=ch,lag=lag,**describe(100*u.correct/u.events-50.)))
    p=pd.DataFrame(effects);p['holm_sign']=holm(p.sign_p)
    p.to_csv(dest/'primary.csv',index=False)
    print(p[['channel','lag','n','estimate','lo','hi','positive','holm_sign']].round(4).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
