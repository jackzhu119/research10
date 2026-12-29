"""Withheld-row audit. No query labels are passed to the split scorer.
Rows from one spelling command may be located by a separate estimator.
A link from a test row to a command is useful only when it also exposes
labeled training rows from that command and the flash masks are available.
"""
import numpy as np
from role_exposure import solve,simple,incidence


def addresses(group,clock,a,width,certified):
    """Map anonymous rows to within-group ranks, never using a role."""
    a=incidence(a);n=len(a)
    g=np.asarray(group);t=np.asarray(clock)
    if not certified:return []
    if g.shape!=(n,)or t.shape!=(n,)or n%width or width%6:raise ValueError('shape')
    ids,counts=np.unique(g,return_counts=True)
    if ids.min()<0 or np.any(counts!=width):return []
    idx=np.lexsort((t,g)).reshape(-1,width)
    keep=[]
    for z in idx:
        if np.any(np.diff(t[z])<=0):continue
        if width==180:
            # Won randomizes ALL twelve flashes in each repetition. Membership,
            # not event position, separates the two six-way partitions.
            # Keep each repetition intact, reorder event indices along with masks.
            m=np.arange(36)
            grid=np.vstack([m[None,:]//6==np.arange(6)[:,None],
                            m[None,:]%6==np.arange(6)[:,None]])
            match=(a[z,None,:]==grid[None,:,:]).all(2)
            if not (match.sum(1)==1).all():continue
            item=match.argmax(1).reshape(-1,12)
            if not np.all(np.sort(item,axis=1)==np.arange(12)):continue
            z=np.take_along_axis(z.reshape(-1,12),item.argsort(axis=1),axis=1).ravel()
        u=a[z]
        if not np.all(u.reshape(-1,6,a.shape[1]).sum(1)==1):continue
        if not (u.sum(1)==6).all():continue
        keep.append(z)
    return keep


def exposed(a,groups,held,training):
    """Each label is a non-test role in row index order, never a full command."""
    a=incidence(a);held=np.asarray(held);n=len(a)
    r=np.asarray(training)
    if held.dtype!=bool or held.shape!=(n,):raise ValueError('fold shape')
    if r.shape!=(np.count_nonzero(~held),)or not np.isin(r,[0,1]).all():
        raise ValueError('only training label bits')
    seen=np.full(n,-1,'i1')
    seen[~held]=r
    # Outputs have positions for held rows only. K candidates denotes no access.
    result={k:np.full(n,-1,'i1')for k in ('same','quota','code')}
    result.update(size=np.full(n,a.shape[1],'i2'),covered=np.zeros(n,bool),
                  contradictory=np.zeros(n,bool))
    assigned=np.zeros(n,bool)
    for z in groups:
        if assigned[z].any() or len(np.unique(z))!=len(z):raise ValueError('reused row')
        assigned[z]=True
        u=held[z];mask=~u
        if not u.any():continue
        query=z[u];rows=a[z];visible=seen[z[mask]]
        b,c=solve(rows,mask,visible)
        if not len(c):
            result['contradictory'][query]=True
            continue
        direct,quota=simple(rows,mask,visible,6)
        for which in (direct,quota):
            ok=which>=0
            if (which[ok]!=b[ok]).any():raise ArithmeticError('inconsistent certificate')
        result['size'][query]=len(c)
        result['covered'][query]=True
        result['same'][query]=direct[u];result['quota'][query]=quota[u];result['code'][query]=b[u]
    return {k:v[held]for k,v in result.items()}


def crossfit(a,groups,folds,read_training):
    """Callback is invoked only for non-test row indices of the current fold."""
    n=len(a)
    if np.shape(folds)!=(n,)or set(folds)!=set(range(5)):raise ValueError('five folds')
    result={}
    for f in range(5):
        held=folds==f
        r=exposed(a,groups,held,read_training(np.flatnonzero(~held)))
        for k,v in r.items():
            if k not in result:result[k]=np.empty(n,dtype=v.dtype)
            result[k][held]=v
    return result


def same_pairs(scores,roles,folds,forced):
    """Compare within the same original command and held fold.
    Return per-command counts, including ties at half credit. Joint order
    is positive certificate > unforced EEG order > negative certificate.
    """
    scores=np.asarray(scores);roles=np.asarray(roles);folds=np.asarray(folds)
    z=np.asarray(forced)
    if scores.ndim!=2 or scores.shape!=roles.shape or scores.shape!=folds.shape or z.shape!=scores.shape:
        raise ValueError('shape')
    if not np.isin(roles,[0,1]).all()or not np.isin(z,[-1,0,1]).all()or not np.isfinite(scores).all():
        raise ValueError('invalid vote')
    out=[]
    for s,y,f,r in zip(scores,roles,folds,z):
        p=np.flatnonzero(y)
        q=np.flatnonzero(y==0)
        i,k=np.where(f[p,None]==f[q])
        i=p[i];k=q[k]
        raw=(s[i]>s[k]).astype(float)+.5*(s[i]==s[k])
        lev=np.where(r==-1,1,2*r).astype(int)
        side=(lev[i]>lev[k]).astype(float)+.5*(lev[i]==lev[k])
        combo=np.where(lev[i]==lev[k],raw,side)
        # Recheck by direct rank ordering with unique value ranks inside bands.
        local=np.unique(s,return_inverse=True)[1].ravel()
        ordered=(len(s)+1)*lev+local
        chk=(ordered[i]>ordered[k]).astype(float)+.5*(ordered[i]==ordered[k])
        np.testing.assert_array_equal(chk,combo)
        out.append((len(i),raw.sum(),side.sum(),combo.sum(),(combo>raw).sum(),
                    (combo<raw).sum(),(lev[i]!=lev[k]).sum(),
                    len(set(range(5)).difference(set(f[i])))))
    keys='pairs eeg_hits forced_hits joint_hits repaired damaged determined empty'.split()
    return dict(zip(keys,np.asarray(out).T))
