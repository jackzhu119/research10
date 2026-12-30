"""Compile personal, raw known-mask heads for ordered subsets of a montage.

One historic labelled calibration is needed. Training data are not serialized.
Every retained set has its own refit. No inference of which channels failed.
The input to score() is a stack of Helmert contrast scatters computed with
only the supplied retained channels, in the exact named order.
"""
from dataclasses import dataclass
from io import BytesIO
import numpy as np
from power_state import Fitted,validate,features,powers
from personal_quiet import tangent,load_cov
from rest_mdm import subset,measured,normalize

VERSION='S704.1'
PRECISIONS=(np.dtype('float16'),np.dtype('float32'),np.dtype('float64'))


def as_names(names):
    if isinstance(names,(str,bytes)):raise ValueError('Supply an ordered list of site names')
    names=tuple(names)
    if (len(names)<5 or any(not isinstance(s,str)or not s.strip()or s.strip()!=s
                            or '\x00'in s for s in names)or len(set(names))!=len(names)):
        raise ValueError('Need at least five distinct electrode names')
    return names


def width(kind,d):
    if kind=='csp':return 4*d+5
    if kind=='tangent':return d*(d+1)+1
    raise ValueError('Choose csp or tangent')


def symmetric(row,d):
    a=np.zeros((d,d))
    i,j=np.triu_indices(d)
    a[i,j]=row
    a[j,i]=row
    return a


def pack(fitted):
    m=fitted.head
    if fitted.kind=='tangent':
        return np.r_[m.root[np.triu_indices(fitted.n)],m.weight,m.bias]
    return np.r_[m.f.ravel(),m.coef,m.bias]


def unpack(kind,d,v):
    a=np.asarray(v,float)
    if a.shape!=(width(kind,d),)or not np.isfinite(a).all():raise ValueError('Invalid packed vector')
    if kind=='tangent':
        t=d*(d+1)//2
        return symmetric(a[:t],d),a[t:-1],float(a[-1])
    return a[:4*d].reshape(4,d),a[4*d:-1],float(a[-1])


def layouts(sites,sets):
    src=as_names(sites)
    arms=tuple(as_names(s)for s in sets)
    if not arms or len(set(arms))!=len(arms):raise ValueError('Need unique retained sets')
    for tags in arms:
        if len(tags)>=len(src)or tags!=tuple(t for t in src if t in tags):
            raise ValueError('Retained sites must be proper ordered subsequences')
    return src,arms


@dataclass(frozen=True)
class MaskBank:
    kind:str
    sites:tuple
    retained:tuple
    packed:np.ndarray

    def __post_init__(self):
        src,arms=layouts(self.sites,self.retained)
        object.__setattr__(self,'sites',src)
        object.__setattr__(self,'retained',arms)
        bounds=np.r_[0,np.cumsum([width(self.kind,len(s)-1)for s in arms])]
        a=np.asarray(self.packed)
        if a.ndim!=1 or a.dtype not in PRECISIONS or len(a)!=bounds[-1]or not np.isfinite(a).all():
            raise ValueError('Unexpected packed data')
        object.__setattr__(self,'packed',a.copy())
        self.packed.setflags(write=False)
        self._validate(bounds)
        bounds.setflags(write=False)
        object.__setattr__(self,'_bounds',bounds)

    def _validate(self,bounds):
        for i,tags in enumerate(self.retained):
            f,_,_=unpack(self.kind,len(tags)-1,self.packed[bounds[i]:bounds[i+1]])
            if self.kind=='csp':
                if np.linalg.matrix_rank(f)!=4:raise ValueError('Degenerate CSP filters')
            elif np.linalg.eigvalsh(f).min()<=0:raise ValueError('Non-positive tangent map')

    @classmethod
    def fit(cls,x,y,sites,sets,kind):
        src,arms=layouts(sites,sets)
        width(kind,len(src)-1)
        v=normalize(validate(x,len(src)-1))
        y=np.asarray(y)
        if (y.shape!=(len(v),)or y.dtype.kind not in 'biu'or not np.isin(y,[0,1]).all()
                or np.bincount(y.astype(int),minlength=2).min()<2):
            raise ValueError('Need binary historic labels and both classes')
        terms=[]
        for tags in arms:
            d=len(tags)-1
            z=measured(v,subset(src,tags))
            # Fitted uses quiet only for its optional alignment. It does not
            # enter the supervised raw classifier or its packed coefficients.
            unused=np.broadcast_to(np.eye(d)/d,(20,d,d))
            terms.append(pack(Fitted(z,y,unused,kind)))
        return cls(kind,src,arms,np.concatenate(terms))

    def coefficients(self,sites):
        s=as_names(sites)
        if s not in self.retained:raise ValueError('Missing configuration or wrong electrode order')
        j=self.retained.index(s)
        return self.packed[self._bounds[j]:self._bounds[j+1]]

    def compact(self,dtype=np.float32):
        kind=np.dtype(dtype)
        if self.packed.dtype!=np.dtype('float64')or kind not in PRECISIONS[:2]:
            raise ValueError('Always round directly from binary64 to binary16 or binary32')
        with np.errstate(over='raise'):
            return MaskBank(self.kind,self.sites,self.retained,self.packed.astype(kind))

    def score(self,x,sites):
        s=as_names(sites);d=len(s)-1
        mat,w,b=unpack(self.kind,d,self.coefficients(s))
        v=normalize(validate(x,d))
        feat=(tangent(load_cov(v),mat)if self.kind=='tangent'else features(powers(v,mat)))
        r=feat@w+b
        if not np.isfinite(r).all():raise ArithmeticError('Nonfinite raw scores')
        return r

    def serialize(self):
        a=BytesIO()
        mask=np.array([[n in t for n in self.sites]for t in self.retained],bool)
        np.savez(a,version=VERSION,kind=self.kind,sites=self.sites,mask=mask,packed=self.packed)
        return a.getvalue()

    @classmethod
    def restore(cls,blob):
        fields={'version','kind','sites','mask','packed'}
        with np.load(BytesIO(blob),allow_pickle=False)as a:
            if set(a.files)!=fields or len(a.files)!=len(fields)or a['version'].item()!=VERSION:
                raise ValueError('Unsupported bank')
            src=as_names(a['sites'].tolist());mask=a['mask']
            if mask.dtype.kind!='b'or mask.ndim!=2 or mask.shape[1]!=len(src):
                raise ValueError('Invalid retained-site table')
            keep=tuple(tuple(n for n,k in zip(src,r)if k)for r in mask)
            return cls(a['kind'].item(),src,keep,a['packed'])
