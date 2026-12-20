"""Exact nonparametric S11 bounds by run, explicitly enumerating donor assignments."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from stats_common import describe
from orthogonal import R

def bound_run(y,u,x,axis):
    plus,minus=(1,2) if axis=='x' else (3,4)
    ok=~np.isin(y,[plus,minus])
    w=(u==plus).astype(int)-(u==minus).astype(int)
    slots=np.flatnonzero(ok[:-1]&ok[1:])
    matrix=np.zeros((len(y),len(y)))
    for i in slots:
        j=i+1
        matrix[i,j]+=1
        donors=(y==y[i])[:,None]&(y==y[j])[None,:]
        np.fill_diagonal(donors,False)
        matrix[donors]-=1/donors.sum()
    assert np.all(np.diag(matrix)==0)
    missing=np.flatnonzero(ok&~np.isfinite(x))
    q=np.tile(np.nan_to_num(x),(2**len(missing),1))
    if len(missing):
        q[:,missing]=list(product([-1.,1.],repeat=len(missing)))
    vals=q@matrix
    motion=(vals*q).sum(axis=1)
    side=vals@w
    return np.array([len(slots),len(missing),motion.min(),motion.max(),side.min(),side.max()])
def evaluate(df,out):
    result=[]
    for c in 'xy':
        a=np.zeros((df.person.max(),6))
        for (p,v,r),d in df.groupby(R):
            assert len(d)==25 and np.all(np.diff(d.native_index)==1)
            a[p-1]+=bound_run(d.Y.values,d.U.values,d[c].values,c)
        for j,key in enumerate(['motion_min','motion_max','side_min','side_max'],2):
            x=a[a[:,0]>0]
            result.append(dict(axis=c,measure=key,scheduled_pairs=int(x[:,0].sum()),
                          relevant_missing=int(x[:,1].sum()),**describe(100*x[:,j]/x[:,0])))
    table=pd.DataFrame(result)
    table.to_csv(out/'bounds.csv',index=False)
    print(table.iloc[:,:8].round(4).to_string(index=False))
if __name__=='__main__':
    evaluate(pd.read_csv(sys.argv[1],float_precision='round_trip'),Path(sys.argv[2]))
