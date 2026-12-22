"""S174. Match one flipped write to actual histories and S173 all-order estimates."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from paired_feedback_eval import complete_records
from direct_blocks import forenzo_index
from precision_eval import sequences
from address_effect import assess,FIELDS
from reference_race import compiled
from stats_common import describe,holm

def streams(root,ds,p):
    if ds=='Forenzo':
        t=forenzo_index()
        for v in sequences(None,root/'Forenzo-Direct/fer107',t[(t.person==p)&(t.axis!='2D')],False):
            a=v.projected('C')
            z=np.flatnonzero(a.run==1)
            assert np.array_equal(z,np.arange(len(z)))
            yield v.task,v.axis,[a.x[k][:,0] for k in z],750,54.6 if v.cap==151 else 36.4,a.command[z]-1,v.actual[z],v.cap
    else:
        for a,x,_,L,g,y,edge,cap in complete_records(root,ds,p):
            yield 'MI',a,x,L,g,y,edge,cap

def unit(job):
    root,ds,p=job
    out=[]
    for idx,(task,axis,*v) in enumerate(streams(root,ds,p)):
        key=ds+'-'+task+'-'+axis
        out.extend(dict(key=key,axis=axis,primary=int(task=='MI'),source=ds,person=p,run=idx,**r) for r in assess(*v))
    return out

def summarize(t,ref,dest):
    dest.mkdir(exist_ok=True,parents=True)
    z=pd.read_csv(ref/'real.csv')
    keys=['person','run','axis','pair','slot']
    old=t[t.source!='Forenzo'].merge(z[keys+['movement','shift','sign_shift']],on=keys,validate='one_to_one')
    assert len(old)==len(z)==len(t[t.source!='Forenzo'])
    np.testing.assert_array_equal(old.initial,old.movement)
    old['older']=old['shift']-old.delta;old['older_sign']=old.sign_shift-old.direction
    old.groupby(['axis','slot','person'])[['shift','delta','older','sign_shift','direction','older_sign']].mean().groupby(
        ['axis','slot']).mean().to_csv(dest/'earlier.csv')
    fields=['switch','location','scale','prior_velocity','velocity','target_loc','target_scale',
            'delta','direction','race','exact','matched','empty_term',*FIELDS]
    for keys,fn in [(['key','slot'],'all'),(['key','slot','switch'],'transitions'),(['key','slot','phase'],'phase')]:
        g=t.groupby(keys+['person'])[fields if fn!='transitions' else fields[1:]].mean()
        v=g.groupby(keys).mean().join(t.groupby(keys).agg(people=('person','nunique'),n=('person','size')))
        v.to_csv(dest/(fn+'.csv'))
        if fn=='all':print(v.xs('second',level='slot')[['switch','location','scale','velocity','race','exact',*FIELDS,'n']].round(4).to_string())
    e=[]
    for k,z in t[t.primary.eq(1)].groupby('key'):
        a=z[z.slot=='second'].groupby('person')[['location','race']].mean()
        for name,v in a.items():e.append(dict(key=k,family='main',measure=name,**describe(v)))
        b=z[z.slot=='first'].groupby(['person','switch']).velocity.mean().unstack().dropna()
        e.append(dict(key=k,family='transition',measure='repeat_switch',**describe(b[0]-b[1])))
    e=pd.DataFrame(e)
    assert len(e)==15
    for k,u in [('p','holm'),('sign_p','sign_holm')]:e[u]=e.groupby('family')[k].transform(holm)
    e.to_csv(dest/'effects.csv',index=False)
    print(e[['key','measure','n','estimate','lo','hi','positive','holm','sign_holm']].round(6).to_string(index=False))

def run(root,log,dest,workers):
    compiled()
    jobs=[(root/'restore',ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True);t.to_csv(log/'effects.csv',index=False)
    summarize(t,root/'s173',dest)

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
