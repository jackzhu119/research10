"""S172. Exact causal classes for a random-order, stop-dependent observer.

For fixed potential drives x, let V be the paired write order with first
orientation named, Y the independent paired test orders. If V=Y the
observer sees a deterministic transcript D(x,Y), including every stop.
If V is a fresh independent draw with the same law, D(x,V) has exactly
the original pushforward distribution, but is independent of test Y.
In particular the entire joint distribution of clocks and all supported
observations is matched. Target success is not a label-free observable.

For a prefix P just before the second first-update integer d, the current
pair orientation B is fair given P. Total new information about assignment
history A and B is H(d|P). This splits as 1-H(B|d,P) and I(A;d|P,B).
No assumption of Gaussian drives, independence of samples or independence
of past durations is needed. No feedback from the virtual device to a
human is simulated. The control statement is for exogenous inputs.
"""
from functools import lru_cache
from pathlib import Path
import ctypes,subprocess,tempfile
import numpy as np
from digital_partitions import refine,score
from native_signal import History,DEFAULT,simulate

@lru_cache(maxsize=1)
def engine():
    with tempfile.TemporaryDirectory() as dn:
        dst=Path(dn)/'tree.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
            str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ctypes.CDLL(str(dst)).simulate_orders
    ptr=lambda d:np.ctypeslib.ndpointer(d,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*4+[ptr(np.float64),ptr(np.int32)]
    f.restype=ctypes.c_int
    return f

def tree(packets,L=750,stop=True):
    x=np.ascontiguousarray(packets,dtype=np.float64)
    if (x.ndim!=2 or len(x)%2 or not 4<=len(x)<=40 or not 1<=x.shape[1]<=4095
        or not 2<=L<=2**26 or not np.isfinite(x).all()):raise ValueError('Invalid potential inputs')
    m=len(x)//2
    out=np.empty((8,(1<<m)-1),np.int32)
    if engine()(m,x.shape[1],L,int(stop),x,out):raise ArithmeticError('Unusable variance')
    if not stop:out[[2,6]]=-1 # contact is not computed in this arm
    return [out[:,(1<<j)-1:(1<<(j+1))-1] for j in range(m)]

def reference(x,order,L=750,stop=True):
    h=History(length=L);out=[]
    if len(x)!=2*len(order) or order[0]!=0:raise ValueError('Unanchored')
    for i,a in enumerate(x):
        mu,sd=h.affine()
        bad=int(not np.isfinite(sd))
        if bad:mu,sd=DEFAULT[0]
        d=int(np.floor(2047.5+np.clip(54.6*(a[0]-mu)/sd,-1842.75,1842.75)))
        if stop:edge,n=simulate(a[:,None],np.array([[mu,sd]]),len(a))
        else:edge,n=-1,len(a)
        out.extend([n,d,edge,bad])
        h.observe(int(order[i//2])^(i%2),a[:n])
    return np.asarray(out).reshape(len(order),8)

def audit(tree,x,code,L=750,stop=True):
    m=len(tree)
    order=[0]+[(code>>j)&1 for j in range(m-1)]
    expected=reference(x,order,L,stop)
    y=np.stack([row[:,code%(1<<j)] for j,row in enumerate(tree)])
    np.testing.assert_array_equal(y,expected)

def current_info(q):
    """One minus conditional entropy of the newest bit, in bits."""
    a,b=np.split(q,2)
    k=int(q.max())+1
    w=np.bincount(a,minlength=k);v=np.bincount(b,minlength=k)
    def phi(n):
        z=n[n>0]
        return z@np.log2(z)
    return 1-(phi(w+v)-phi(w)-phi(v))/len(q)

def views(rows,stop=True):
    clock=history=both=np.zeros(1,np.int32)
    for j,z in enumerate(rows[1:],1):
        h=1<<(j-1)
        assert z.shape==(8,2*h) and np.array_equal(z[:4,:h],z[:4,h:])
        n,d,e,r=z[:4,:h];m,f,g,s=z[4:]
        # Before the present integer only information on older orders can be available.
        prior=np.tile(refine(clock,n),2)
        pre=np.tile(refine(history,n),2)
        earlier=np.tile(refine(refine(both,n),d),2)
        current=refine(prior,f)
        open_only=refine(pre,f)
        full=refine(earlier,f)
        retro=refine(open_only,m)
        if stop:
            first_hit=(e>0).mean()
            named=float(((g[:h]==2).sum()+(g[h:]==1).sum())/(2*h))
            second_hit=(g>0).mean()
            statistics=dict(ticks_first=n.mean(),ticks_second=m.mean(),contact_first=first_hit,
                contact_second=second_hit,correct_first=first_hit/2,correct_second=named,
                random_second=second_hit/2,invalid_first=r.mean(),invalid_second=s.mean())
        else:statistics={}
        for key,a,b in [('durations',prior,prior),('current',current,prior),('open',open_only,pre),
                        ('both',full,earlier),('retro',retro,open_only)]:
            info=score(a)
            inc=info['bits']-score(b)['bits']
            target=current_info(a)
            delta=target if key!='retro' else target-current_info(b)
            remainder=inc-delta
            if key=='durations':assert info['hard']==info['mode']==.5 and abs(target)<1e-9
            if min(inc,delta,remainder)<-1e-9:raise ArithmeticError('Negative mutual information')
            yield dict(probe=j+1,view=key,**info,target=target,increment=inc,new_target=delta,
                       extra_past=remainder,**statistics)
        clock=refine(prior,m)
        history=retro
        both=refine(full,m)

def product_check(levels):
    """Literal product measure. Small-tree cross-check of conditional independence."""
    from collections import Counter
    m=len(levels)
    if not 2<=m<=9:raise ValueError('Small tree required')
    n=1<<(m-1)
    original=[tuple(v for j,z in enumerate(levels) for v in z[:,i%(1<<j)]) for i in range(n)]
    a=Counter(original)
    joint=Counter((y,d) for y in range(n) for d in original)
    b=Counter()
    for (y,d),count in joint.items():
        assert count==a[d]
        b[d]+=count
    assert len(joint)==n*len(a) and all(b[d]==n*freq for d,freq in a.items())
    return n,len(a),len(joint)
