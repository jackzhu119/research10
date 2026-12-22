"""Within-condition, within-run normalized rank association."""
import numpy as np
import pandas as pd

def correlations(data,keys,pairs):
    cols=sorted(set(c for pair in pairs.values()for c in pair))
    if not np.isfinite(data[cols]).all().all():raise ValueError('Nonfinite values')
    g=data.groupby(keys,sort=False)
    r=g[cols].rank(method='average',pct=False)
    r=r.sub((g[cols[0]].transform('size')+1)/2,axis=0)
    def score(u,a,b):
        x,y=u[a].values,u[b].values
        denom=np.linalg.norm(x)*np.linalg.norm(y)
        return x.dot(y)/denom if denom>0 else np.nan
    rows=[]
    for p,u in r.groupby(data.person):
        rows.append(dict(person=p,n=len(u),**{k:score(u,*pair)for k,pair in pairs.items()}))
    return pd.DataFrame(rows)
