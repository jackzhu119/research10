"""Precompile all seven single-loss alternatives from earlier calibration.

Input: trace-normalizable per-trial Helmert scatter on the measured channels.
Matrix shape, channel order and loss are explicit. Fitting requires historical
labels. Saved per-site models and references remain private. There is no
channel-quality detector in this implementation. Do not infer which site was
lost from event labels or replayed scores.
"""
from dataclasses import dataclass
from io import BytesIO
import numpy as np
from rest_mdm import subset,measured,MOTOR,normalize,power,invroot
from personal_quiet import load_cov,tangent
from power_state import HEADS,Fitted,powers,features,validate

CHANNELS=tuple(MOTOR)
TAGS=tuple(tuple(s for s in CHANNELS if s!=k)for k in CHANNELS)
WIDTH={'csp':25,'tangent':31}
I,J=np.triu_indices(5)
VERSION='S676.1'


def symmetry(data):
    r=np.zeros((5,5),float)
    r[I,J]=data
    r[J,I]=data
    if np.linalg.eigvalsh(r).min()<=0:raise ValueError('Non-positive reference')
    return r


def pack(head):
    b=head.head
    if head.kind=='tangent':return np.r_[b.root[I,J],b.weight,b.bias]
    return np.r_[b.f.ravel(),b.coef,b.bias]


def ordered(sites):
    if isinstance(sites,(str,bytes))or tuple(sites)not in TAGS:
        raise ValueError('Missing-site configuration or electrode order mismatch')
    return TAGS.index(tuple(sites))


@dataclass(frozen=True)
class Bank:
    kind:str
    coefficients:np.ndarray
    anchor:np.ndarray|None=None

    def __post_init__(self):
        a=self.coefficients
        if (self.kind not in WIDTH or not isinstance(a,np.ndarray)or
            a.shape!=(7,WIDTH[self.kind])or a.dtype not in (np.dtype('float64'),np.dtype('float32'))or
            not np.isfinite(a).all()):raise ValueError('Invalid fallback coefficients')
        for r in a:
            if self.kind=='tangent':symmetry(r[:15])
            elif np.linalg.matrix_rank(r[:20].reshape(4,5).astype(float))!=4:
                raise ValueError('Invalid CSP filters')
        if self.anchor is not None:
            m=self.anchor
            if (not isinstance(m,np.ndarray)or m.shape!=(7,15)or m.dtype!=a.dtype or
                not np.isfinite(m).all()):raise ValueError('Invalid alignment state')
            for row in m:
                q=symmetry(row)
                if abs(np.trace(q)-1)>1.e-6:raise ValueError('Invalid anchor trace')
            m.setflags(write=False)
        a.setflags(write=False)

    @classmethod
    def fit(cls,x,y,sites,kind,quiet=None):
        """All masks from one historic seven-electrode scatter sequence.

        The personal tangent and CSP fits are independent of quiet. A valid
        unused reference may therefore replace it when alignment is disabled.
        """
        if tuple(sites)!=CHANNELS or kind not in WIDTH:raise ValueError('Fit requires the original ordered montage')
        x=normalize(validate(x,6));y=np.asarray(y)
        if (y.dtype.kind not in 'biu'or y.shape!=(len(x),)or not np.isin(y,[0,1]).all()or
            np.bincount(y.astype(int),minlength=2).min()<2):
            raise ValueError('Need labelled calibration trials of both classes')
        if quiet is not None:quiet=normalize(validate(quiet,6,20))
        w=[];a=[]
        for tags in TAGS:
            p=subset(CHANNELS,tags)
            data=measured(x,p)
            if quiet is None:
                q=np.broadcast_to(np.eye(5)/5,(20,5,5))
            else:
                q=measured(quiet,p)
                a.append(load_cov(q,20).mean(0)[I,J])
            w.append(pack(Fitted(data,y,q,kind)))
        return cls(kind,np.array(w),np.array(a)if a else None)

    def compact(self,aligned=False,single=False):
        """Return a bank with the requested storage precision. Compute in float64."""
        if aligned and self.anchor is None:raise ValueError('No earlier quiet reference')
        dtype=np.float32 if single else np.float64
        return Bank(self.kind,self.coefficients.astype(dtype),self.anchor.astype(dtype)if aligned else None)

    def score(self,x,sites,quiet=None):
        j=ordered(sites)
        v=normalize(validate(x,5))
        if self.kind=='tangent':v=load_cov(v)
        if quiet is not None:
            if self.anchor is None:raise ValueError('Alignment requires earlier quiet')
            q=load_cov(normalize(validate(quiet,5,20)),20).mean(0)
            b=power(symmetry(self.anchor[j]),np.sqrt)@invroot(q)
            v=b@v@b.T
        w=self.coefficients[j].astype(float)
        if self.kind=='csp':out=features(powers(v,w[:20].reshape(4,5)))@w[20:24]+w[-1]
        else:out=tangent(v,symmetry(w[:15]))@w[15:30]+w[-1]
        if not np.isfinite(out).all():raise ArithmeticError('Nonfinite fallback output')
        return out

    def serialize(self):
        buf=BytesIO()
        arrays=dict(version=VERSION,sites=TAGS,kind=self.kind,coefficients=self.coefficients)
        if self.anchor is not None:arrays['anchor']=self.anchor
        np.savez(buf,**arrays)
        return buf.getvalue()

    @classmethod
    def restore(cls,payload):
        with np.load(BytesIO(payload),allow_pickle=False)as a:
            need={'version','sites','kind','coefficients'}
            if set(a.files)not in (need,need|{'anchor'})or len(a.files)!=len(set(a.files)):
                raise ValueError('Unexpected bank fields')
            if a['version'].item()!=VERSION or not np.array_equal(a['sites'],TAGS):
                raise ValueError('Bad version or site order')
            return cls(a['kind'].item(),a['coefficients'],a['anchor']if 'anchor'in a.files else None)
