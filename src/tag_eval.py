"""S191. Treat order identity and an evoked response as distinct endpoints."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from tag_evidence import REGIONS,WINDOWS,HARMONICS,OMIT
from order_generalize import read
from stats_common import describe,holm
from quota import winners

def records(folder):
    for (_,p,d,r),x in read(folder).items():
        y=x['y'];m=int(x['mode']);i=np.arange(len(y))
        np.testing.assert_array_equal(np.bincount(y),np.full(4,5))
        for region in REGIONS:
            for window in WINDOWS:
                for basis in HARMONICS:
                    z=x[f'{region}_{window}_{basis}']
                    actual=z[i,y]
                    yield pd.DataFrame(dict(person=p,run=r,mode=m,region=region,window=window,
                        basis=basis,position=i+1,y=y,hit=winners(z)[i,y],match=actual,
                        gap=actual-(z.sum(1)-actual)/3))
def run(folder,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    t=pd.concat(records(folder),ignore_index=True)
    t.to_csv(log/'tag.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    scores=[];effects=[];fields=['hit','match','gap']
    group=['mode','basis','region','window']
    for sample,v in [('primary',t[~t.person.isin(OMIT)]),('all',t)]:
        q=v.groupby(group+['person'])[fields].mean()
        s=q.groupby(group).mean().join(v.groupby(group).agg(n=('hit','size'),people=('person','nunique'))).reset_index()
        scores.append(s.assign(sample=sample))
        if sample!='primary':continue
        for m in [1,2]:
            a=q.loc[m,'joint'].hit.unstack(['region','window'])
            u=a.posterior.action
            for control,b in [('chance',.25),('before',a.posterior.before),('central',a.central.action)]:
                effects.append(dict(mode=m,against=control,**describe(u-b)))
    s=pd.concat(scores,ignore_index=True)
    s.to_csv(dest/'scores.csv',index=False)
    e=pd.DataFrame(effects);assert len(e)==6
    for c in ['p','sign_p']:e['holm_'+c]=holm(e[c])
    e.to_csv(dest/'effects.csv',index=False)
    print(s.query("basis=='joint' and sample=='primary'").round(5).to_string(index=False))
    print(e[['mode','against','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(8).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
