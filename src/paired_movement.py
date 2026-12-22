"""S233. Matched pair estimates shared across external cohorts."""
import numpy as np
import pandas as pd

def adjacent(data,keys,time):
    if data.duplicated(keys+[time]).any():raise ValueError('Repeated row identifiers')
    u=data.sort_values(keys+[time]).reset_index(drop=True)
    order=u.groupby(keys,sort=False).cumcount()
    j=np.where(order%2==1)[0]
    a=u.loc[j-1].reset_index(drop=True);b=u.loc[j].reset_index(drop=True)
    if not a[keys].equals(b[keys]) or not np.all(a[time]<b[time]):raise ValueError('Invalid pairing')
    return a,b

def predict(first,second,outcome,cols,sign=-1):
    if not np.isfinite(first[cols+[outcome]]).all().all() or not np.isfinite(second[cols+[outcome]]).all().all():
        raise ValueError('Missing quantity in a pair')
    z=second[cols]-first[cols]
    delta=second[outcome]-first[outcome]
    product=z.mul(sign*delta,axis=0)
    return .5+.5*np.sign(product)
