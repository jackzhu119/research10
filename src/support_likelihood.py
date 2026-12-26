"""S294c. Fixed-noise Gaussian competitors with or without profiled salience.

Trial means are taken out within each view. For one participant panel,
let P_j=posterior mean frequency across trials, e_j the one-hot vector,
u the uniform vector, and h the current response. The maximizer of the
expected complete-data likelihood over additive item offsets in each
repeat is that repeat's empirical item mean minus (P_j-u_j) h.
For double-centered data summed over r repeats, write X_tj.
The next E step uses
    l_tj = X_tj' w + r (P_j-u_j) h'w,   w=C^{-1}h.
The choice-independent log likelihood penalty per trial is
   .5 r h'w (1-1/K+||P-u||^2) .
After posterior update q, h_new is sum_{tj} q_tj X_tj divided by
sum_panels r T (1-||new P||^2). With no nuisance adjustment after
centering, keep P=u everywhere except q. This is a model comparison,
not a likelihood for arbitrary correlated windows.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.special import softmax,logsumexp
from support_fit import prepare,line,covariance,load,GROUPS
from support_test import picks,answers,outcome

def fit(X,C,initial,r,profile=True,iterations=200):
    """Training panels of the same T and K, shape panel x T x K x d."""
    n,t,k,p=X.shape
    P=np.full((n,k),1./k)
    def calculate(w,P):
        z=P-1./k
        energy=r*(w@C@w)
        scores=X@w+energy*z[:,None,:]
        pen=.5*energy*(1-1./k+(z*z).sum(1))
        v=logsumexp(scores,axis=2)-np.log(k)-pen[:,None]
        return scores,v.mean()
    F=la.cho_factor(C)
    w=initial/np.sqrt(initial@C@initial)
    s,l=calculate(w,P)
    history=[l];converged=False
    for _ in range(iterations):
        q=softmax(s,axis=-1)
        if profile:P=q.mean(1)
        den=t*r*(1-(P*P).sum(1)).sum()
        if den<=0:raise ArithmeticError('singular likelihood')
        h=np.einsum('nti,ntip->p',q,X)/den
        w=la.cho_solve(F,h)
        s,l=calculate(w,P)
        if history[-1]-l>1.e-8:raise ArithmeticError((l,history[-1]))
        history.append(l)
        if abs(history[-2]-l)<1.e-10*(1+abs(l)):
            converged=True;break
    return w,np.array(history),converged

def estimate(D):
    C=covariance(D)
    v=line(D)[0]
    n=D[0].panels[0].shape[1]
    # Here K=6 or 36 is implicit in the number of Cartesian axes.
    k=6 if len(D[0].panels)==2 else 36
    z=np.stack([x[:,2:].sum(1).reshape(-1,k,len(v))for d in D for x in d.panels])
    return train_models(z,C,v,n-2)
def train_models(x,C,v,r):
    W={};stats=[]
    for name,offset in [('em_profile',True),('em_center',False)]:
        a,g,c=fit(x,C,v,r,offset);b,u,h=fit(x,C,-v,r,offset)
        W[name]=a if g[-1]>=u[-1]else b
        stats.append(dict(model=name,likelihood=max(g[-1],u[-1]),difference=abs(g[-1]-u[-1]),
               cosine=a@C@b/np.sqrt((a@C@a)*(b@C@b)),
               converged=int(c if g[-1]>=u[-1]else h),either_stopped=int(not(c and h)),
               updates=max(len(g),len(u))-1))
    return W,stats
def run(base):
    d=base/'s294c';d.mkdir(exist_ok=True)
    rows=[];summary=[]
    for tag in GROUPS:
        a=load(base,tag);q={k:prepare(t)for k,t in a.items()}
        table={}
        for k,item in a.items():
            w,s=estimate([j for i,j in q.items()if i!=k])
            np.savez_compressed(d/f'{tag}-{k}.npz',**w)
            for label,v in w.items():
                table[k,label]=picks(item,v)
                table[k,label+'_single']=picks(item,v,False)
            for r in s:summary.append(dict(tag=tag,person=k,**r))
        y=answers(base,tag,a)
        for (k,model),(f,r)in table.items():
            u,t,j=outcome(f,r,y[k])
            rows.append(dict(tag=tag,person=k,model=model,accuracy=u.mean(),axis=t.mean()))
    t=pd.DataFrame(rows)
    meta=pd.DataFrame(summary)
    meta.to_csv(d/'EM.csv',index=False)
    t.to_csv(d/'scores.csv',index=False)
    w=pd.read_csv(base/'s294out/summaries.csv.gz')
    u=pd.concat([w[w.model.isin(['cross','raw','same','single','supervised'])],t])
    out=Path(__file__).resolve().parents[1]/'results/S294'
    m=u.groupby(['tag','model']).agg(people=('person','size'),accuracy=('accuracy','mean'),axis_accuracy=('axis','mean'))
    m.to_csv(out/'likelihood.csv')
    print(m.accuracy.unstack(0).round(5).to_string())
    g=meta.groupby(['tag','model']).agg(records=('person','size'),converged=('converged','sum'),both_opposite=('cosine',lambda x:int((x<0).sum())),
         median_abs_gap=('difference','median'),max_steps=('updates','max'))
    g.to_csv(out/'convergence.csv');print(g.round(5).to_string())
if __name__=='__main__':run(Path(sys.argv[1]))
