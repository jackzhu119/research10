"""Independent scalar and matrix arithmetic for S709 and S710.
No production scoring, unpacking, radius or matrix routine is invoked.
"""
from concurrent.futures import ProcessPoolExecutor
import sys,json,math
import mpmath as mp
import pandas as pd,numpy as np
from rounding_inputs import (BASE,ROOT,tab,digest,select,file,models,verify,NEW)
from pathlib import Path

M=mp.mpf


def dec(z):
    n,d=float(z).as_integer_ratio()
    return M(n)/d


def spacing(v,kind):
    m,e=(10,-14)if kind=='float16'else(23,-126)
    a=abs(v)
    if a>=mp.ldexp(M(1),e):
        f,t=mp.frexp(a)
        assert M('.5')<=f<1
        e=t-1
    return mp.ldexp(M(1),e-m-1)


def matrix(x):
    return mp.matrix([[dec(y)for y in a]for a in x])


def transpose_sum(x):
    return (x+x.T)/2


def tr(x):return mp.fsum(x[j,j]for j in range(x.rows))
def fro(x):return mp.sqrt(mp.fsum(w*w for w in x))
def logchange(u):
    assert 0<=u<1
    return -2*mp.log1p(-u)


def decode(raw,d,head):
    if head=='csp':
        return mp.matrix([raw[i:i+d]for i in range(0,4*d,d)]),raw[4*d:-1],raw[-1]
    H=mp.matrix(d);j=0
    for k in range(d):
        for t in range(k,d):H[k,t]=H[t,k]=raw[j];j+=1
    return H,raw[j:-1],raw[-1]


def vector(z):
    return [z[i,j]*(mp.sqrt(2)if i!=j else 1)for i in range(z.rows)for j in range(i,z.cols)]


def compute(raw,x,head,precision=None):
    d=x.shape[0]
    V=transpose_sum(matrix(x));V/=tr(V)
    a=[dec(w)for w in raw]
    H,w,b=decode(a,d,head)
    if head=='tangent':V=(9*V+mp.eye(d)/d)/10
    A=H*V*H.T
    if head=='tangent':
        eig,Q=mp.eigsy(A)
        assert min(eig)>max(M('1e-12'),tr(A)/d*M('1e-7'))
        z=vector(Q*mp.diag([mp.log(t)for t in eig])*Q.T)
    else:
        z=[mp.log(A[i,i]/tr(A))for i in range(4)]
    assert len(z)==len(w)
    score=mp.fdot(w,z)+b
    if precision is None:return score
    R,r,s=decode([spacing(t,precision)for t in a],d,head)
    e=mp.eigsy(V,eigvals_only=True)
    assert min(e)>0
    scale=mp.sqrt(max(e))
    if head=='tangent':
        u=fro(R)*scale/mp.sqrt(min(eig))
        high=mp.sqrt(max(eig))+fro(R)*scale
        assert mp.sqrt(min(eig))-fro(R)*scale>mp.sqrt(max(M('1e-12'),high**2*M('1e-7')))
        gap=logchange(u)
    else:
        us=[fro(R[i,:])*scale/mp.sqrt(A[i,i])for i in range(4)]
        full=fro(R)*scale/mp.sqrt(tr(A))
        gap=fro([logchange(t)+logchange(full)for t in us])
    bound=s+fro(r)*fro(z)+(fro(w)+fro(r))*gap
    return score,bound


def calculate(raw,rounded,x,head,p,digits,new):
    with mp.workdps(digits):
        full=compute(raw,x,head)
        a,u=compute(rounded,x,head,p)
        if new:
            from directional_independent import recompute
            u=min(u,recompute(rounded,x,head,p))
        return full,a,u


def one(arg):
    ((job,p,i,j),reasons),new=arg
    g,k,h,m=job
    bank,names,x=models(job)
    weights=bank.coefficients(names[i])
    rounded=weights.astype(p)
    a=calculate(weights,rounded,x[i,j],h,p,70,new)
    b=calculate(weights,rounded,x[i,j],h,p,100,new)
    full,s,rad=b
    with mp.workdps(110):
        rel=max(abs(t-u)/(1+abs(u))for t,u in zip(a,b))
        assert rel<M('1e-55')and abs(full-s)<=rad
        assert tuple(t>0 for t in a)==tuple(t>0 for t in b)
        assert (abs(a[1])>a[2])==(abs(s)>rad)
        with np.load(file(job))as archive:
            reference=archive[p+'_original'][i,j];stored=archive[p+'_score'][i,j];env=archive[p+'_bound'][i,j]
        if new:
            with np.load(file(job,NEW))as archive:env=archive[p+'_bound'][i,j]
        assert (reference>0)==(full>0)and (stored>0)==(s>0)
        assert (abs(stored)>env)==(abs(s)>rad)
        error=max(abs(dec(reference)-full),abs(dec(stored)-s))
        log=dict(dataset=g,head=h,missing=m,precision=p,selected=1,changed=int((s>0)!=(full>0)),
                 unknown32=int(abs(s)<=rad and p=='float32'),smallest=int('score'in reasons),closest_gap=int('gap'in reasons),
                 sign_disagree=0,stability_disagree=0,exceed=0,max_discrepancy=float(rel),
                 max_software_error=float(error),max_bound_delta=float(abs(dec(env)-rad)),
                 worst_fraction=float(abs(full-s)/rad),min_abs_margin=float(abs(s)),min_gap=float(abs(abs(s)-rad)))
        assert bool(log['changed'])==('changed'in reasons)or new
        private=dict(**log,token=k,layout=i,trial=j,precise=[mp.nstr(v,90)for v in b],reasons=reasons)
        return log,private


def main(new=False):
    verify()
    if new:
        confirm=digest(list(NEW.glob('*.npz')))
        assert confirm==pd.read_csv(ROOT/'results/S710/seal.csv').iloc[0].to_dict()
    ids=select(new)
    with ProcessPoolExecutor(4)as p:
        result=list(p.map(one,[(job,new)for job in ids]))
    stage=710 if new else 709
    out=BASE/f's{stage}precision';out.mkdir(exist_ok=True)
    path=out/'checks.json'
    path.write_text(json.dumps([v for _,v in result],allow_nan=False))
    frame=pd.DataFrame([u for u,_ in result])
    keys=['dataset','head','missing','precision']
    g=frame.groupby(keys)
    cols={z:'max'if z.startswith(('max','worst'))else'min'if z.startswith('min_')else'sum'
          for z in frame if z not in keys}
    table=g.agg(cols).reset_index()
    assert len(table)==24 and (table.smallest==1).all()and (table.closest_gap==1).all()
    if not new:assert frame.changed.sum()==149 and frame.unknown32.sum()==2
    tab(stage,'precision',table)
    tab(stage,'precision_seal',[dict(mpmath=mp.__version__,**digest([path]))])
    print(frame[['selected','changed','unknown32','sign_disagree','stability_disagree','exceed']].sum().to_dict())
    print(frame[['max_discrepancy','max_software_error','max_bound_delta','worst_fraction']].max().to_dict())


if __name__=='__main__':main('new'in sys.argv)
