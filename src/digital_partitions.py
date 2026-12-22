"""S169. Exact partitions under an equiprobable, global-flip reduced sign prior."""
from functools import lru_cache
from pathlib import Path
import ctypes,subprocess,tempfile
import numpy as np
from paired_feedback import prefixes,first_images
from native_signal import History

@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as dn:
        dst=Path(dn)/'refine.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
            str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        lib=ctypes.CDLL(str(dst))
    ptr=lambda d:np.ctypeslib.ndpointer(d,flags='C_CONTIGUOUS')
    lib.refine.argtypes=[ctypes.c_int]+[ptr(np.int32)]*3
    lib.stats.argtypes=[ctypes.c_int,ptr(np.int32),ptr(np.float64)]
    lib.stats.restype=lib.refine.restype=ctypes.c_int
    return lib

def check(x,minimum=1):
    if (x.ndim!=1 or not minimum<=len(x)<=2**20 or len(x)&(len(x)-1) or x.dtype!=np.int32 or
        not x.flags['C_CONTIGUOUS']):raise ValueError('Need a complete binary tree level in int32')

def refine(q,y):
    check(q);check(y)
    if len(q)!=len(y):raise ValueError('Different support')
    r=np.empty_like(q)
    if library().refine(len(q),q,y,r)<1:raise ValueError('Invalid history/display')
    return r

def score(q):
    check(q,2)
    out=np.empty(6)
    if library().stats(len(q),q,out):raise ValueError('Invalid class')
    return dict(zip(('bits','forced','unique','hard','mode','classes'),out,strict=True))

def disagreement(y):
    w=np.bincount(y).astype(float)/len(y)
    return 1-w@w

def partition(x,L,gain,probe,matched=False):
    """No human labels. At each j use exactly the data available at the current tick."""
    if len(x)%2 or len(probe)*2!=len(x) or not np.isin(probe,[0,1]).all():raise ValueError('Expect paired data')
    oracle=History(length=L)
    for k in range(2):oracle.observe(int(probe[0])^k,x[k])
    closed=opened=both=np.zeros(1,np.int32)
    code=0
    for j in range(1,len(probe)):
        i=2*j
        images=[];delta=[]
        for k in (i,i+1):
            if k%2:code+=int(probe[j]^probe[0])<<(j-1)
            states=prefixes(x[:k],L)
            y=first_images(states,x[k][0],gain).astype(np.int32)
            mu,sd=oracle.affine()
            z=2047.5+gain*(x[k][0]-mu)/sd
            if y[code]!=int(np.floor(np.clip(z,204.75,3890.25))):raise ArithmeticError('Literal display mismatch')
            np.testing.assert_allclose(states[:2,code],[mu,sd],rtol=1e-10,atol=1e-10)
            oracle.observe(int(probe[j])^(k%2),x[k])
            images.append(y);delta.append(disagreement(y))
        c,o=images
        if matched and (c.max()!=c.min()):raise ArithmeticError('Matched boundary should be invariant')
        closed=np.tile(refine(closed,c),2)
        both=refine(np.tile(refine(both,c),2),o)
        opened=refine(np.tile(opened,2),o)
        rows={k:score(r) for k,r in dict(closed=closed,open=opened,both=both).items()}
        if rows['closed']['hard']!=.5 or rows['closed']['mode']!=.5:raise AssertionError('Anticipation')
        if matched and (rows['closed']['bits']!=0 or rows['open']!=rows['both']):raise AssertionError('Broken control')
        for k,r in rows.items():
            if rows['both']['bits']+1e-9<r['bits'] or rows['both']['hard']<r['hard']:raise AssertionError('Invalid refinement')
            yield dict(probe=j+1,view=k,**r,closed_change=delta[0],open_change=delta[1])

def crossover(p,task,M=18):
    if M%2:raise ValueError('Need a multiple of four packets')
    gen=np.random.default_rng([169,int(p),int(task=='ME')])
    coin=gen.integers(2,size=M//2)*2-1
    probe=gen.integers(2,size=M)
    for name,a in [('matched',[-1,-1,1,1]),('crossed',[-1,1,1,-1])]:
        for order in (1,-1):
            yield name,order,99+order*np.outer(coin,a).ravel(),probe
    yield 'constant',0,np.full(2*M,99),probe
