"""S293b. Refit S292b only on common recorded leads of the source cohort."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from spell_blind import make,source,project,oid,latent,proportions,line_fit
COMMON='Fz Cz P3 Pz P4'.split()
def anchor():
    y=np.zeros((7,len(COMMON)))
    y[2:5,2:]=1/9
    return y.ravel()
def fit(base):
    d=base/'s293fits';d.mkdir(exist_ok=True)
    book=make(base);ids,tags,x=source(base,'spell17',book,sites=COMMON)
    people=np.array([p for p,v,i in ids])
    f=np.isin(people,np.unique(people)[:7])
    ref=anchor()
    C,w,n,r=line_fit(x,tags,f,book,ref)
    w['llp']=proportions(x,np.stack([book[k].g for k in tags]))[0]
    a=project(x,tags,book);cov=oid(a)
    B=np.stack([book[k].code for k in tags])
    w['em'],meta=latent(B.transpose(0,2,1)@a,np.sum(B**2,axis=1),cov,w['anatomy'])
    w.update(fixed=ref,negative=-w['full'])
    np.savez_compressed(d/'fit.npz',**w,covariance=cov)
    stats=[]
    for z in n:
        m=r[z['model']]
        s=pd.Series(m).groupby(people[~f]).sum()
        stats.append(dict(**z,**meta,n_orient=len(s),positive_people=int((s>0).sum()),
            loo_match=int((np.sign(m.sum()-s)==np.sign(m.sum())).sum())))
    t=pd.DataFrame(stats)
    print(t.round(5).to_string(index=False))
    t.to_csv(d/'calibration.csv',index=False)
if __name__=='__main__':fit(Path(sys.argv[1]))
