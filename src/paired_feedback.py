"""S168. Blind enumeration with a causal cut at the first feedback integer."""
from functools import lru_cache
from pathlib import Path
import subprocess,ctypes,tempfile
import numpy as np

@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as dn:
        dst=Path(dn)/'feedback.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',
            str(Path(__file__).with_suffix('.cpp')),'-o',str(dst)],check=True)
        f=ctypes.CDLL(str(dst)).feedback
    ptr=lambda d:np.ctypeslib.ndpointer(d,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*2+[ptr(np.int64)]+[ptr(np.float64)]*4
    f.restype=ctypes.c_int
    return f

def prefixes(past,cap):
    """Moments and signed mean contrasts of all complete pairs, with optional pending write."""
    n=len(past)
    if not (2<=n<=45 and 2<=cap<=2**30 and int(cap)==cap):raise ValueError('Invalid prefix or capacity')
    lens=np.array(list(map(len,past)),np.int64)
    data=np.ascontiguousarray(np.concatenate(past),dtype=np.float64)
    if data.ndim!=1 or (lens<1).any() or (lens>2**30).any() or not np.isfinite(data).all():
        raise ValueError('Expected finite scalar packets')
    out=np.empty((3,1<<((n-1)//2)))
    if native()(n,int(cap),lens,data,*out) or not np.isfinite(out).all():raise ArithmeticError('Singular history')
    return out

def first_images(states,sample,gain):
    if np.ndim(sample) or not np.isfinite(sample) or not gain>0:raise ValueError('Expected first scalar')
    mu,sigma=states[:2]
    return np.floor(np.clip(2047.5+gain*(sample-mu)/sigma,204.75,3890.25))

def consistent(image,integer):
    if np.ndim(integer) or not np.isfinite(integer):raise ValueError('Expected displayed scalar')
    return abs(image-integer)<1.e-6

class Reader:
    """No labels, durations of the open second, or future data in this interface."""
    def __init__(self,calibration,cap,gain):
        if len(calibration)!=2:raise ValueError('Require one complete pair')
        self.past=[np.array(v,float) for v in calibration]
        self.cap,self.gain=cap,gain
        self.open_only=np.ones(1,bool);self.both=self.open_only.copy()
        self.waiting=False
    def observe(self,completed,closed_integer,sample,integer):
        if self.waiting:raise RuntimeError('Finish the previous pair first')
        first=np.array(completed,float)
        a=prefixes(self.past,self.cap)
        closed=consistent(first_images(a,first[0],self.gain),closed_integer)
        self.past.append(first)
        states=prefixes(self.past,self.cap)
        current=consistent(first_images(states,sample,self.gain),integer)
        self.open_only=np.tile(self.open_only,2)&current
        self.both=np.tile(self.both&closed,2)&current
        self.waiting=True
        return dict(current=current,open=self.open_only,both=self.both),states[2]
    def finish(self,completed):
        if not self.waiting:raise RuntimeError('No open pair')
        self.past.append(np.array(completed,float));self.waiting=False

def votes(mask,tilt,anchor):
    """Return vote for named second as +1 or -1. Zero splits a tie or abstains."""
    if int(anchor) not in (0,1) or len(mask)%2 or tilt.shape!=mask.shape:raise ValueError('Invalid vote')
    n=int(mask.sum())
    if not n:return 0,0,0
    # Canonical first command of this pair is 0 in lower half, 1 in upper half.
    # The second command is the opposite, with sign +1 representing name 0.
    j=len(mask)//2
    edge=(n-2*int(mask[:j].sum()))*(1-2*int(anchor))
    hard=int(np.sign(edge)) if abs(edge)==n else 0
    align=np.sign(tilt[j:][mask[j:]]).sum()-np.sign(tilt[:j][mask[:j]]).sum()
    return hard,int(np.sign(edge)),int(np.sign(align))
