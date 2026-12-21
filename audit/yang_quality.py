"""S142. Post-hoc sensor equality and hardware end-code quality audit. No eligibility changes."""
import sys
from pathlib import Path
from cross_site import all_subjects
import pandas as pd
import numpy as np

def check(root,dest):
    rows=[]
    q=pd.read_csv(root/'Yang-Check'/'anchors.csv').set_index(['arm','person','visit'])
    for ds,p,v in all_subjects(root/'derived'/'Common135'):
        for d in [1,2,3]:
            a=int(ds[-1]);m=q.loc[(a,p,d)]
            with np.load(root/'Yang-Check'/f'C{a}-{p:03}-{d}.npz') as data:
                raw=data['x']
                sat=np.isin(raw,[-8388608,8388607])
            w=v['wave'][v['visit']==d]
            duplicated=sum((w[:,j]==w[:,k]).all(1) for j,k in [(0,1),(0,2),(1,2)])
            rows.append(dict(dataset=ds,saturated=int(sat.any()),visits=1,anchors_at_limit=sat.sum(),
                             match=m.match,identical_channel_pairs=duplicated.sum(),
                             trials_any_duplicate=(duplicated>0).sum(),trials=len(w)))
    z=pd.DataFrame(rows)
    g=z.groupby(['dataset','saturated'])
    r=g[['visits','anchors_at_limit','identical_channel_pairs','trials_any_duplicate','trials']].sum()
    r['minimum_file']=g.match.min()
    r.to_csv(dest/'sensors.csv');print(r.to_string())
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
