"""S178. Endpoint-free target and exact contribution of zero placeholders.

For a probability measure consisting of weighted raw samples and mass w
at zero, a common translation c of all recorded samples gives
mu'=mu+(1-w)c, E2'=E2+2*c*mu+(1-w)c^2. Thus
var'-var = 2*w*c*mu + w*(1-w)*c^2. In particular the instantaneous
standardized input has numerator x-mu+w*c, even if the *same* translation
was applied to the new sample. This concerns the input of the normalizer.
It is not a DC translation of the original EEG ahead of spectral features.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from stats_common import describe,holm
from native_signal import History,DEFAULT
from marginal_reference import Marginal
from phase_balanced import PhaseBalanced
from address_effect_eval import streams
from paired_feedback import prefixes,native

def moment(q):return np.array([q[0].mean(),np.mean(q[0]**2+q[1]**2)])
def observe(h):
    a=[np.array(z) for z in h.samples if len(z)]
    m=0.;w=0.;pending=0.
    for q in a:
        m+=q.mean()/len(a)
        if len(q)<h.length:
            w+=1/(len(a)*len(q));pending+=q[-1]/(len(a)*len(q))
    return m-pending,m,w

def trace(x,y,L,c=1.):
    a=Marginal(2,L,DEFAULT[:1]);a2=Marginal(2,L,DEFAULT[:1])
    b=PhaseBalanced(L,DEFAULT[:1]);h=History(length=L);h2=History(length=L)
    total=np.zeros(1,dtype=int);past=[];maximum=0
    for i in range(0,len(x)//2*2-2,2):
        u,v=x[i:i+2];p,q=len(u),len(v)
        maximum+=max(p,q)
        for z,k in zip((u,v),y[i:i+2],strict=True):
            h.observe(int(k),z);h2.observe(int(k),z+c)
            a.consume(z[:,None]);a2.consume(z[:,None]+c);b.consume(z[:,None])
        past.extend([u,v])
        n=len(total);total=np.concatenate([total+p,total+q])
        z=np.repeat([u[-1],v[-1]],n)
        w=(total<L)/total
        A=a.moments()[0]
        # Full prefix enumeration and exact marginal over one free sign.
        control=moment(prefixes(past,L))
        error=np.max(abs(control-A)/(1+abs(A)))
        assert error<1e-9
        missing=w.mean()
        B=A+np.array([np.mean(z*w),np.mean(z*z*w)])
        shifted=a2.moments()[0]
        shift=check_origin(A,shifted,missing,c)
        clean=shifted+np.array([np.mean((z+c)*w),np.mean((z+c)**2*w)])
        clean_error=check_origin(B,clean,0,c)
        real,unmasked,r=observe(h)
        m1,s=h.affine();m2,s2=h2.affine()
        assert abs(m1-real)<1e-10
        ref_error=check_origin(np.array([m1,s**2+m1*m1]),np.array([m2,s2**2+m2*m2]),r,c)
        keep=np.concatenate(past)[-2*L:]
        C=keep.mean();T=left=len(keep)
        D=0.;correlation=0.
        for j in range(i,-1,-2):
            z,f=past[j:j+2]
            d=min(left,len(z)+len(f))
            D+=d*(z.mean()+f.mean())/(2*T)
            correlation+=(len(z)-len(f))*(z.mean()-f.mean())/(2*T)
            left-=d
            if not left:break
        E=b.moments()[0,0]
        if maximum<=L:
            assert abs(C-D-correlation)<1e-10 and abs(E-D)<1e-10
        values=dict(A=A[0],B=B[0],C=C,D=D,E=E,native=real,unmasked=unmasked)
        yield dict(pair=i//2+2,no_eviction=int(maximum<=L),missing=missing,real_missing=r,max_error=max(
            ref_error,clean_error,shift,error),**values)

def check_origin(a,b,w,c):
    m,z=a;t,d=b
    v=z-m*m
    new=d-t*t
    assert np.isfinite([m,z,t,d,v,new]).all()
    errors=[t-m-(1-w)*c,d-z-2*c*m-(1-w)*c*c,new-v-2*w*c*m-w*(1-w)*c*c]
    err=max(abs(r) for r in errors)/(1+abs(d)+abs(z))
    if err>1e-9:raise ArithmeticError('Common shift check failed')
    return err

def unit(job):
    root,ds,p=job;out=[]
    for idx,(task,axis,x,L,_,y,*_) in enumerate(streams(root,ds,p)):
        if task!='MI':continue
        for z in trace(x,y,L):
            i=2*(z['pair']-1)
            out.append(dict(key=ds+'-'+task+'-'+axis,person=p,run=idx,**z,
                midpoint=(x[i].mean()+x[i+1].mean())/2,first=(x[i][0]+x[i+1][0])/2))
    return out

def summarize(t,source,dest):
    dest.mkdir(exist_ok=True,parents=True)
    keys=['key','person','run','pair']
    v=pd.read_csv(source/'estimates.csv.gz')
    w=v[(v.slot=='first')&v.method.isin(['marginal','native','proposed','uniform'])].pivot(index=keys,columns='method',values='mu')
    u=t.set_index(keys).sort_index()
    assert w.index.equals(u.index)
    np.testing.assert_allclose(w[['marginal','native','uniform','proposed']],u[['A','native','D','E']],rtol=1e-10,atol=1e-10)
    t['AB']=t.A-t.B;t['BC']=t.B-t.C;t['CD']=t.C-t.D;t['DE']=t.D-t.E
    g=t.groupby(['key','no_eviction'])
    g[['A','AB','BC','CD','DE','missing','real_missing']].mean().join(g.size().rename('n')).join(
        g.max_error.max()).to_csv(dest/'structural.csv')
    out=[]
    for target in ['midpoint','first']:
        names=['A','B','C','D','E','native','unmasked']
        err=abs(t[names].sub(t[target],axis=0))
        for key,s in err.groupby([t.key,t.person]).mean().groupby('key'):
            weight=2/(s.A+s.E)
            stack=[]
            for a,b in [('A','E'),('A','B'),('B','C'),('C','D'),('D','E'),('native','unmasked')]:
                v=(s[a]-s[b])*weight
                if a+b!='nativeunmasked':stack.append(v)
                primary=key.endswith('UD') and (a+b in ('AB','CD') or (target=='first' and a+b=='AE'))
                out.append(dict(key=key,target=target,pair=a+'-'+b,primary=primary,**describe(v)))
            np.testing.assert_allclose(stack[0],sum(stack[1:]),atol=1e-12)
    e=pd.DataFrame(out);p=e.primary
    assert p.sum()==10
    e.loc[p,'holm']=holm(e.p[p]);e.loc[p,'sign_holm']=holm(e.sign_p[p])
    e.to_csv(dest/'effects.csv',index=False)
    print(e[p|e.pair.eq('A-E')][['key','target','pair','estimate','lo','hi','positive','holm','sign_holm']].round(6).to_string(index=False))
    print('max origin error',t.max_error.max())

def run(root,log,dest,workers):
    native()
    jobs=[(root/'restore',ds,p) for ds,n in [('Stieger',62),('Shin',10),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:t=pd.DataFrame([r for rows in pool.map(unit,jobs) for r in rows])
    log.mkdir(exist_ok=True,parents=True);t.to_csv(log/'center.csv',index=False)
    summarize(t,root/'s177',dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
