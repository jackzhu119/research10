"""S96. Independent sensor identification from a single raw cold-start movement.

The inverse is retrospective because registered coordinates can be interpolated.
Endpoint labels, task prompts and marked-channel indicators are not inputs.
"""
import numpy as np
from rekernel import burg

K=54.6*.05*np.sqrt(1000./3.)
NEIGHBORS={'C3':('C1','C5','FC3','CP3'),'C4':('C2','C6','FC4','CP4')}

def candidates(names,center):
    names=list(names);other=NEIGHBORS[center]
    if len(set(names))!=len(names) or any(x not in names for x in (center,*other)):
        raise ValueError('Missing or duplicate nominal input')
    native=np.zeros(len(names))
    native[names.index(center)]=1.
    native[[names.index(k) for k in other]]=-.25
    opts=[native];codes=['native']
    available=[s for s in names if s!=center and s not in other]
    for k in other:
        c=native.copy();c[names.index(k)]=0.
        opts.append(c);codes.append(k+'->omit')
        for v in available:
            u=c.copy();u[names.index(v)]=-.25
            opts.append(u);codes.append(k+'->'+v)
    return np.array(opts),codes

def separate(positions):
    """Use half a bin per measured coordinate as the midpoint of its rounding interval."""
    q=np.asarray(positions,float)
    if q.ndim!=2 or q.shape[1]!=2:raise ValueError('Need two position columns')
    x,y=(q+.5).T
    return np.column_stack([(4095.-x-y)/2.,(x-y)/2.])

def select(wave,positions,names):
    a=np.asarray(wave)
    positions=np.asarray(positions,float)
    if a.shape!=(len(names),120+len(positions)*40):raise ValueError('Input clocks disagree')
    if not np.isfinite(a).all():raise ValueError('Need finite inputs')
    usable=np.flatnonzero(np.isfinite(positions[:-1]).all(1))
    if not len(usable):raise ValueError('No paired preterminal coordinates')
    if not np.array_equal(usable,np.arange(len(usable))):raise ValueError('Missing internal knots')
    target=separate(positions[usable])
    rev=target[-1]-np.vstack([target[-2::-1],np.zeros(2)])
    out=[];weights=[[],[]];s=len(usable)
    sub=np.ascontiguousarray(a[:,:120+40*s],dtype=float)
    for j,center in enumerate(NEIGHBORS):
        W,codes=candidates(names,center)
        x=np.ascontiguousarray(W@sub,dtype='f')
        idx=np.arange(len(W))[:,None]*x.shape[1]+40*np.arange(s)
        band=burg(x,idx,1)
        if not (np.isfinite(band)&(band>0)).all():raise ValueError('Degenerate spatial candidate')
        cumulative=K*np.cumsum(np.sqrt(band),axis=1)
        for k,z in enumerate((target,rev)):
            e=cumulative-z[:,j]
            mse=(e*e).mean(1)
            order=np.argsort(mse,kind='stable')
            h=order[0];weights[k].append(W[h])
            out.append(dict(center=center,reverse=bool(k),usable=s,candidates=len(W),choice=codes[h],
                rmse=np.sqrt(mse[h]),runner_up=codes[order[1]],runner_rmse=np.sqrt(mse[order[1]]),
                native_rmse=np.sqrt(mse[0]),ties=int((mse==mse[h]).sum())))
    return np.asarray(weights),out
