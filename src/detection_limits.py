"""Paired standardized sensitivity with family-wise t intervals, no post-hoc power."""
import numpy as np
from scipy.stats import t
from scipy.special import roots_genlaguerre,ndtr
from scipy.optimize import brentq

def mde(n,power,alpha):
    if n<2 or not (alpha<power<1):raise ValueError('Need paired observations, alpha and larger target power')
    crit=t.isf(alpha/2,n-1)
    # Integrate conditional normal tails over the independent chi-square denominator.
    x,weight=roots_genlaguerre(96,(n-1)/2-1)
    weight=weight/weight.sum()
    cut=crit*np.sqrt(2*x/(n-1))
    def objective(d):
        nc=d*np.sqrt(n)
        return weight@(ndtr(-cut-nc)+ndtr(nc-cut))-power
    right=1/np.sqrt(n)
    while objective(right)<0:right*=2
    return brentq(objective,0,right)

def sensitivity(frame,study):
    family=frame.loc[frame.primary]
    size=len(family)
    out=[]
    for _,row in family.iterrows():
        n=int(row.n)
        q=t.isf(.025/size,n-1)*row.sd/np.sqrt(n)
        tag=dict(study=study,contrast=row['contrast'],n=n,family=size,estimate=row.estimate,sd=row.sd,
                 simultaneous_lo=row.estimate-q,simultaneous_hi=row.estimate+q)
        for mode,alpha in [('nominal',.05),('first_Holm',.05/size)]:
            for p in [.8,.9]:
                d=mde(n,p,alpha)
                out.append(dict(**tag,mode=mode,alpha=alpha,power_target=p,paired_dz=d))
    return out
