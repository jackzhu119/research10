"""S173. Contrast an actual address with every virtual order, using recorded prefixes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from reference_race import compiled,grade
from paired_feedback import native
from paired_feedback_eval import complete_records
from digital_partitions import library
from stats_common import describe,holm

def unit(job):
    root,ds,p=job
    return [dict(person=p,run=idx,**v) for idx,row in enumerate(complete_records(root,ds,p)) for v in grade(*row)]

def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    t['read_shift']=t.real-t.virtual_truth
    q=t.groupby(['axis','slot','person'])[list(t.columns[5:])].mean()
    a=q.groupby(['axis','slot']).mean()
    a.to_csv(dest/'scores.csv')
    s=t.groupby(['axis','slot'])
    c=s[['match','contact_known','contact_match','contact_correct','factual_known']].sum()
    c['trials']=s.size();c['people']=s.person.nunique()
    c.to_csv(dest/'coverage.csv')
    assert c.trials.sum()==2*(13156*2+907)
    e=[]
    for k,z in q.xs('second',level='slot').groupby(level=0):
        for field in ['shift','sign_shift','race','read_shift']:
            e.append(dict(axis=k,test=field,**describe(z[field])))
    e=pd.DataFrame(e);e['holm']=holm(e.p);e['sign_holm']=holm(e.sign_p)
    e.to_csv(dest/'effects.csv',index=False)
    print(c.to_string())
    print(a[['movement','virtual','accuracy','virtual_accuracy','race','benefit_lower','benefit_upper','real',
             'virtual_truth','virtual_write','real_strict','virtual_strict_truth','virtual_strict_write']].round(5).to_string())
    print(e[['axis','test','estimate','lo','hi','positive','holm','sign_holm']].to_string(index=False))

def run(root,log,dest,workers):
    native();compiled();library()
    jobs=[(root,ds,p) for ds,n in [('Stieger',62),('Shin',10)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for records in pool.map(unit,jobs) for r in records])
    log.mkdir(exist_ok=True,parents=True);t.to_csv(log/'real.csv',index=False)
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
