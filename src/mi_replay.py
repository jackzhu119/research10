"""S592. Portable offline motor-imagery replay with NumPy and SciPy.

This is for research, not medical use, live control or fault detection.
Use original physical channels with a common reference. The fault must be
identified externally. A smaller array with the failed sensor absent is
mandatory for compensation. Calibrate before loss. No test labels are read.

The accompanying aggregate weights were adapted from Forenzo & He (2023),
EEG-BCI Dataset for Motor Imagery and Overt Spatial Attention EEG-BCI
Control, doi:10.1184/R1/23677098.v1, CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/. The derived parameters
are five fixed training folds, not vendor or author endorsements.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.signal import butter, sosfilt, sosfilt_zi

SEVEN='FC1 FC2 C3 CZ C4 CP1 CP2'.split()
WIDE='FC3 FC1 FC2 FC4 C3 C1 CZ C2 C4 CP3 CP1 CPZ CP2 CP4'.split()


def finite(x):
    a=np.asarray(x)
    if a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError('Need finite real sensor values')
    return np.asarray(a,dtype=float)


def order(names,expected):
    s=[str(n).strip().upper() for n in names]
    if len(s)!=len(expected) or set(s)!=set(expected):
        raise ValueError('Expected exactly these physical leads: '+' '.join(expected))
    return [s.index(k)for k in expected]


def pack(a):
    n=a.shape[-1]
    if a.shape[-2:]!=(n,n) or not np.allclose(a,a.swapaxes(-1,-2),rtol=1e-10,atol=1e-10):
        raise ValueError('Symmetric matrices required')
    i,j=np.triu_indices(n)
    return a[...,i,j].copy()


def unpack(v,d):
    p=finite(v)
    i,j=np.triu_indices(d)
    if p.shape[-1]!=len(i):raise ValueError('Invalid matrix width')
    a=np.zeros((*p.shape[:-1],d,d))
    a[...,i,j]=a[...,j,i]=p
    return a


def norm(c):
    t=c.trace(axis1=-2,axis2=-1)
    if not np.all(t>0) or not np.isfinite(t).all():raise ValueError('No contrast power')
    return c/t[...,None,None]


def covariance(x):
    """A batch of already filtered, complete 1-second intervals."""
    a=finite(x)
    if a.ndim!=3 or a.shape[0]<1 or a.shape[1] not in (6,7,14) or a.shape[2]<8:
        raise ValueError('Expected windows x channels x samples')
    z=helmert(a.shape[1])@(a-a.mean(-1,keepdims=True))
    return norm(z@z.swapaxes(-1,-2))


class Stream:
    """Causal run-wise preprocessing. New instance for each discontinuous run.

    Push non-overlapping chunks in acquisition order. At 1 kHz the output
    starts at input tick 0 and is downsampled to 200 Hz. Restrict creates
    a new stream with only surviving channels and their own filter states.
    """
    def __init__(self,names,fs):
        self.names=[str(k).strip().upper() for k in names]
        if len(set(self.names))!=len(self.names) or len(self.names)<2:
            raise ValueError('Distinct sensor names required')
        if not np.isfinite(fs) or int(fs)!=fs or int(fs)<=80:
            raise ValueError('Integer sample rate above 80 Hz required')
        self.fs=int(fs)
        self.stride=5 if fs==1000 else 1
        self.rate=self.fs//self.stride
        self.h=[butter(4,b,fs=f,btype='bandpass',output='sos')
                for b,f in [((1.,40.),fs),((8.,30.),self.rate)]]
        self.state=[None,None];self.count=0

    def restrict(self,keep):
        b=Stream(keep,self.fs)
        ix=[self.names.index(k)for k in b.names]
        b.count=self.count
        b.state=[None if x is None else x[:,ix,:].copy()for x in self.state]
        return b

    def stage(self,x,j):
        zi=self.state[j]
        if zi is None:zi=sosfilt_zi(self.h[j])[:,None,:]*x[None,:,:1]
        y,self.state[j]=sosfilt(self.h[j],x,axis=-1,zi=zi)
        return y

    def push(self,raw):
        x=finite(raw)
        if x.ndim!=2 or x.shape[0]!=len(self.names)or not x.shape[1]:
            raise ValueError('Supply channels by positive samples')
        first=(-self.count)%self.stride
        z=self.stage(x,0)[:,first::self.stride]
        self.count+=x.shape[-1]
        return self.stage(z,1)if z.shape[-1]else z


def rest(raw,names,fs,expected=SEVEN):
    w=Stream(expected,fs)
    x=np.asarray(raw)
    ix=order(names,expected)
    if x.ndim!=2 or x.shape[0]!=len(ix) or x.shape[1]<21*w.fs:
        raise ValueError('Need 21 seconds of independent pre-task quiet recording')
    v=w.push(x[ix,:21*w.fs])[:,w.rate:]
    return covariance(v.reshape(len(ix),20,w.rate).transpose(1,0,2))


def epochs(raw,names,fs,expected=SEVEN):
    """Independent epochs [-2s,+1s) relative to a known cue.

    For continuous recordings use Stream instead. These initial states
    correspond to independently filtered segments, e.g. OpenBMI replay.
    """
    x=finite(raw);ix=order(names,expected)
    w=Stream(expected,fs)
    if x.ndim!=3 or not len(x)or x.shape[1:]!=(len(ix),3*w.fs):
        raise ValueError('Need n x physical sites x 3 seconds')
    a=x[:,ix,:]
    for j,h in enumerate(w.h):
        zi=sosfilt_zi(h)[:,None,None,:]*a[None,...,:1]
        a=sosfilt(h,a,axis=-1,zi=zi)[0]
        if j==0:a=a[...,::w.stride]
    return covariance(a[...,-w.rate:])


def check(c,d,n=None):
    a=finite(c)
    if a.ndim!=3 or a.shape[1:]!=(d,d)or len(a)<1 or (n is not None and len(a)!=n):
        raise ValueError('Incorrect number or shape of covariance matrices')
    if not np.allclose(a,a.swapaxes(-1,-2),atol=1e-10,rtol=1e-10) or np.min(np.linalg.eigvalsh(a))< -1e-9:
        raise ValueError('Covariances must be symmetric positive semidefinite')
    return norm(a)


class Head:
    def __init__(self,tri,scale,d):
        if d not in (6,13):raise ValueError('Choose 7 or 14 sites')
        self.d=d
        self.names=SEVEN if d==6 else WIDE
        self.inv=unpack(tri,d);self.scale=finite(scale).copy()
        if self.inv.shape!=(5,2,d,d)or self.scale.shape!=(5,)or np.min(self.scale)<=0:
            raise ValueError('Five fold weights required')
        if np.min(np.linalg.eigvalsh(self.inv))<=0:raise ValueError('Non-SPD templates')

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False)as a:
            head=cls(a['tri'],a['scale'],int(a['d'].item()))
            if list(a['channels'])!=head.names:raise ValueError('Weight order mismatch')
            return head

    def raw(self,c):
        z=.9*c+.1*np.eye(self.d)/self.d
        b=self.inv[:,:,None,:,:]
        dist=np.square(np.log(np.maximum(np.linalg.eigvalsh(b@z@b),1.e-12))).sum(-1)
        return (dist[:,0]-dist[:,1])/self.scale[:,None]


def branch(q,site):
    """A rank-one missing contrast derived from one shared precision.

    In coordinates O=[P,e'] (row stacking), let O Q O' have bottom
    diagonal alpha and off-diagonal v. Then conditional variance is
    1/alpha, coefficient -v'/alpha, and observed precision the Schur
    complement. No inversion after a fault and no weights for its mask.
    """
    j=SEVEN.index(site);h=helmert(7)
    p=helmert(6)@np.delete(h.T,j,axis=0)
    e=h[:,j]/np.linalg.norm(h[:,j])
    alpha=e@q@e;v=p@q@e
    if alpha<=0:raise ValueError('Invalid conditional variance')
    b=p.T-np.outer(e,v)/alpha
    a=p@q@p.T-np.outer(v,v)/alpha
    return p,b,a,np.outer(e,e)/alpha


def lift(z,b,a,r):
    tau=np.einsum('ij,...ji->...',a,z)/5.
    return norm(b@z@b.T+tau[...,None,None]*r)


class Replay:
    """Freeze a visit once. Only a common precision and offsets are retained."""
    def __init__(self,head,bias,q=None,offset=None):
        self.head=head;self.bias=finite(bias).copy()
        if self.bias.shape!=(5,):raise ValueError('Five bias terms required')
        if (q is None)!=(offset is None):raise ValueError('Incomplete history summary')
        self.q=None;self.offset=None
        if q is not None:
            self.q=unpack(q,6)
            self.offset=finite(offset).copy()
            if self.q.shape!=(6,6)or head.d!=6 or self.offset.shape!=(7,5) or np.min(np.linalg.eigvalsh(self.q))<=0:
                raise ValueError('Invalid loss state')

    @classmethod
    def prepare(cls,head,quiet,prefix=None,*,rest_ready=False):
        """Prepare one state with an explicit choice of loss calibration.

        With rest_ready=True, simulate removal using only the *same* 20
        intact quiet windows as for bias (S606). With a separate prefix
        use 20 intact command windows instead (S583). Both require all
        seven leads at calibration. Without either, only intact replay
        is available. Neither mode uses hand labels.
        """
        if rest_ready:
            if prefix is not None:raise ValueError('Choose either quiet or task history')
            if head.d!=6:raise ValueError('Rest-only loss support requires all seven sites')
            prefix=quiet
        z=check(quiet,head.d,20)
        bias=head.raw(z).sum(1)/52.
        if prefix is None:return cls(head,bias)
        if head.d!=6:raise ValueError('Loss adaptation applies to the seven-site model')
        c=check(prefix,6,20)
        ref=c.mean(0)
        if np.linalg.matrix_rank(ref)!=6:raise ValueError('Singular intact reference')
        q=np.linalg.inv(ref);q=(q+q.T)/2
        target=head.raw(c)
        offsets=[]
        for site in SEVEN:
            p,b,a,r=branch(q,site)
            masked=norm(p@c@p.T)
            delta=(head.raw(lift(masked,b,a,r))-target).mean(1)
            offsets.append(bias+delta)
        return cls(head,bias,pack(q),np.array(offsets))

    def activate(self,missing=None):
        if missing is None:return Active(self.head,self.bias,self.head.names,None)
        if self.q is None:raise ValueError('First calibrate a loss-ready state using quiet or task history')
        site=str(missing).upper()
        if site not in SEVEN:raise ValueError('Unknown sensor')
        return Active(self.head,self.offset[SEVEN.index(site)],[n for n in SEVEN if n!=site],
                      branch(self.q,site)[1:])

    def save(self,path):
        out=dict(tri=pack(self.head.inv),scale=self.head.scale,d=self.head.d,
                 channels=self.head.names,bias=self.bias)
        if self.q is not None:out.update(q=pack(self.q),offset=self.offset)
        with Path(path).open('xb')as f:np.savez_compressed(f,**out)

    @classmethod
    def load(cls,path):
        h=Head.load(path)
        with np.load(path,allow_pickle=False)as z:
            return cls(h,z['bias'],z.get('q'),z.get('offset'))


class Active:
    def __init__(self,head,bias,names,parts):
        self.head=head;self.bias=bias.copy();self.names=list(names);self.parts=parts

    def scores(self,c):
        z=check(c,len(self.names)-1)
        if self.parts is not None:z=lift(z,*self.parts)
        return self.head.raw(z)-self.bias[:,None]

    def predict(self,c):
        return self.scores(c).mean(0)


def main():
    p=argparse.ArgumentParser(description='Offline, fixed-fold replay for pre-segmented recordings')
    q=p.add_subparsers(dest='action',required=True)
    t=q.add_parser('prepare',help='quiet + optional intact history to personal state')
    t.add_argument('weights');t.add_argument('data');t.add_argument('state')
    t.add_argument('--rest-ready',action='store_true',
                   help='use only 21 intact seconds for all seven losses; omit history')
    u=q.add_parser('predict',help='state + physical epochs without a missing electrode')
    u.add_argument('state');u.add_argument('data')
    u.add_argument('--missing',help='known single lost lead')
    args=p.parse_args()
    with np.load(args.data,allow_pickle=False)as z:
        ch=z['names'].tolist();fs=z['fs'].item()
        if args.action=='prepare':
            h=Head.load(args.weights)
            quiet=rest(z['rest'],ch,fs,h.names)
            x=epochs(z['history'],ch,fs,h.names) if 'history'in z else None
            model=Replay.prepare(h,quiet,x,rest_ready=args.rest_ready)
            model.save(args.state)
            a=model.bias.mean()
            print(json.dumps(dict(sites=len(ch),ready_for_loss=model.q is not None,
              loss_calibration='quiet' if args.rest_ready else 'task' if x is not None else 'none',
              mean_bias=a,predicted_weaker='left'if a>0 else 'right'if a<0 else 'tie')))
        else:
            view=Replay.load(args.state).activate(args.missing)
            score=view.predict(epochs(z['epochs'],ch,fs,view.names))
            print(json.dumps(dict(margin=score.tolist(),hand=np.where(score>0,'right','left').tolist())))


if __name__=='__main__':main()
