"""S712. Refinable packets for one fixed layout.

Independent round-to-nearest from the same finite binary64 source is required.
For a nonnegative half h, all possible nonnegative magnitudes rounding to h
are between adjacent half midpoints (endpoints conservatively included).
Even the zero and overflow-side midpoints are exactly representable as
binary32 values. Rounding directly to binary32 is monotone and fixes those
endpoints. Magnitude bit patterns are contiguous ordered integers. Hence
the exact binary32 vector can be stored as a single mixed-radix rank within
the product of the closed cells. Preserve the inherited sign including -0.
This is lossless refinement to binary32, not to the original binary64.
The type octet is included in lengths. One trusted source and one version
of a named mask are assumed; IDs, integrity and transport are external.
"""
from math import prod
import numpy as np
from portable_masks import MaskBank,as_names,width,unpack
from directional_margin import matrix_bound,scalar_bound,directional
from rounding_margin import change,radius
from rest_mdm import normalize
from personal_quiet import tangent,load_cov
from power_state import powers,features,validate


def ranges(half):
    h=np.asarray(half)
    if h.ndim!=1 or not len(h)or h.dtype!=np.float16 or not np.isfinite(h).all():
        raise ValueError('A finite binary16 vector is required')
    a=np.abs(h).astype(float)
    j=np.abs(h).view(np.uint16)
    prev=(j-(j!=0).astype(np.uint16)).view(np.float16).astype(float)
    nxt=(j+np.uint16(1)).view(np.float16).astype(float)
    low=(a+prev)/2
    high=(a+np.minimum(nxt,65536.))/2
    # Both midpoints have <=12 significant bits and are in binary32 range.
    L=low.astype(np.float32).view(np.uint32).astype(np.int64)
    U=high.astype(np.float32).view(np.uint32).astype(np.int64)
    return L,U


def length(L,U):
    size=prod(map(int,U-L+1))
    return size,((size-1).bit_length()+7)//8


def tail(half,fp32):
    low,high=ranges(half)
    b=np.asarray(fp32)
    if (b.shape!=low.shape or b.dtype!=np.float32 or not np.isfinite(b).all()
        or np.any(np.signbit(b)!=np.signbit(half))):
        raise ValueError('Require the same signs and finite directly rounded binary32')
    u=np.abs(b).view(np.uint32).astype(np.int64)
    if (u<low).any()or (u>high).any():raise ValueError('Outside the binary16 rounding cells')
    rank=0
    for base,i in zip(high-low+1,u-low):
        rank=rank*int(base)+int(i)
    return rank.to_bytes(length(low,high)[1],'big')


def refine(half,suffix):
    low,high=ranges(half)
    total,count=length(low,high)
    if len(suffix)!=count:raise ValueError('Incorrect number of refinement bytes')
    z=int.from_bytes(suffix,'big')
    if z>=total:raise ValueError('Unassigned refinement code')
    out=np.empty(len(low),np.uint32)
    for j in range(len(low)-1,-1,-1):
        z,digit=divmod(z,int(high[j]-low[j])+1)
        out[j]=int(low[j])+digit
    out|=np.signbit(half).astype(np.uint32)<<31
    return out.view(np.float32)


def parts(full,mode='cell'):
    a=np.asarray(full)
    if a.ndim!=1 or not len(a)or a.dtype!=np.float64 or not np.isfinite(a).all():
        raise ValueError('Provide one original finite binary64 coefficient vector')
    with np.errstate(over='raise'):
        z=a.astype(np.float32)
    one=b'F'+z.astype('<f4').tobytes()
    if mode=='full':return one,None
    if mode=='prefix':
        u=z.view(np.uint32)
        return b'P'+(u>>16).astype('<u2').tobytes(),b'L'+u.astype('<u2').tobytes()
    if mode!='cell':raise ValueError('Choose full, cell or prefix')
    with np.errstate(over='ignore'):
        x=a.astype(np.float16)
    if not np.isfinite(x).all():return one,None
    patch=tail(x,z)
    if len(patch)>x.nbytes:return one,None
    return b'H'+x.astype('<f2').tobytes(),b'R'+patch


def read(packet,patch=None):
    mode=packet[:1]
    if len(packet)<3 or len(packet)%2!=1:raise ValueError('Bad packet size')
    if mode==b'F'and patch is None:
        a=np.frombuffer(packet[1:],'<f4').astype(np.float32)
    elif mode==b'H':
        x=np.frombuffer(packet[1:],'<f2').astype(np.float16)
        if patch is not None and patch[:1]!=b'R':raise ValueError('Need a cell refinement')
        a=x if patch is None else refine(x,patch[1:])
    elif mode==b'P':
        u=np.frombuffer(packet[1:],'<u2').astype(np.uint32)<<16
        if patch is not None:
            if patch[:1]!=b'L'or len(patch)!=len(packet):raise ValueError('Need a low half')
            u|=np.frombuffer(patch[1:],'<u2').astype(np.uint32)
        else:
            u|=np.uint32(32768)
        a=u.view(np.float32)
    else:raise ValueError('Unknown kind or unnecessary second message')
    if not np.isfinite(a).all():raise ValueError('Nonfinite decoded weights')
    return a


def packets(source,kept,mode='cell'):
    """Source-side check. An invalid direct half layout bypasses stage one."""
    names=as_names(kept)
    a=source.coefficients(names)
    first,last=parts(a,mode)
    if first[:1]==b'H':
        try:MaskBank(source.kind,source.sites,(names,),read(first))
        except (ValueError,np.linalg.LinAlgError):return parts(a,'full')
    return first,last


def prefix_bound(kind,packed,x,sites):
    """High-half of binary32 only. Each coordinate is at code 32768.
    All 65536 neighbors in this bin have the same sign and exponent.
    Distance <=32768 grid intervals plus half a binary32 spacing to
    allow for direct rounding of the source. Includes subnormals.
    """
    d=len(as_names(sites))-1
    if packed.dtype!=np.float32 or ((packed.view(np.uint32)&65535)!=32768).any():
        raise ValueError('Invalid high-half centers')
    h,w,b=unpack(kind,d,packed)
    r,rw,rb=unpack(kind,d,65537.*radius(packed))
    v=normalize(validate(x,d))
    if kind=='tangent':v=load_cov(v)
    sym=.5*(v+v.swapaxes(-1,-2));eig=np.linalg.eigvalsh(sym)
    scale=np.sqrt(eig[:,-1])
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        if kind=='tangent':
            feat=tangent(v,h)
            a=h@sym@h.T
            evals=np.linalg.eigvalsh(.5*(a+a.swapaxes(-1,-2)))
            error=np.linalg.norm(r)*scale
            floor=np.maximum(1.e-12,1.e-7*(np.sqrt(evals[:,-1])+error)**2)
            low=np.sqrt(np.maximum(evals[:,0],0.))
            gap=np.where(low>error+np.sqrt(floor),change(error,low),np.inf)
            extra=matrix_bound(h,sym,w,r,rw,scale)
        else:
            raw=powers(v,h);feat=features(raw)
            singles=change(scale[:,None]*np.linalg.norm(r,axis=1),np.sqrt(raw))
            total=change(scale*np.linalg.norm(r),np.sqrt(raw.sum(1)))
            gap=np.linalg.norm(singles+total[:,None],axis=1)
            extra=scalar_bound(h,sym,w,r,rw)
        old=rb+np.linalg.norm(rw)*np.linalg.norm(feat,axis=1)+(np.linalg.norm(w)+np.linalg.norm(rw))*gap
        new=rb+np.abs(feat)@rw+extra
        limit=np.fmin(old,new)
        limit=np.where((eig[:,0]>=0)&np.isfinite(limit)&(limit>=0),limit,np.inf)
    score=feat@w+b
    if not np.isfinite(score).all():raise ArithmeticError('Invalid midpoint score')
    return score,limit,np.abs(score)>limit


def evaluate(kind,sites,kept,packet,x,patch=None):
    """Receiver-side evaluation for a known, ordered mask. Use trusted matching packets."""
    names=as_names(kept)
    a=read(packet,patch)
    if len(a)!=width(kind,len(names)-1):raise ValueError('Wrong coefficient count')
    MaskBank(kind,sites,(names,),a)
    fn=prefix_bound if packet[:1]==b'P'and patch is None else directional
    return fn(kind,a,x,names)
