"""Whole-command AUC audit when flash sizes vary. NumPy only.

The columns are the eligible physical keys, the rows actual flashes. Do not
apply before splitting whole commands (see display_audit). For each pair
i, j let a = mass on keys in i but not j, b = mass in j but not i under
a prespecified key prior. To balance orientations a*u = b*v, the closest
weights to one in a*(u-1)^2 + b*(v-1)^2 are u=2*b/(a+b), v=2*a/(a+b).
This follows by differentiating after substitution for the common mass.
If one orientation is impossible, the other must have weight zero. Weights
are bounded by two. The effective mass on either side is 2*a*b/(a+b).
Hence the ratio of expected hits to expected weighted pairs is exactly
half for any fixed ordering independent of the target under this prior.

No prior protects against every text script. Within-size AUC is a second
audit, invariant to arbitrary *ordering of the sizes* as long as all ranks
within each size are preserved, even for particular fixed prompts.
Return additive hits and pair mass, not averages of per-command ratios.
Never use option-specific weight changes for selecting keys.
"""
import argparse,json
import numpy as np
from role_exposure import incidence

METHODS=('original','balanced','same_size')


def orientations(design,prior=None):
    x=incidence(design).astype(float)
    if prior is None:p=np.ones(x.shape[1])
    else:
        p=np.asarray(prior)
        if p.dtype.kind not in 'fiu'or p.shape!=(x.shape[1],)or not np.isfinite(p).all()or (p<0).any()or not p.max()>0:
            raise ValueError('Nonnegative finite masses for all keys required')
        p=p.astype(float)/p.max()
    a=(x*p)@(1.-x).T
    den=a+a.T
    w=np.divide(2*a.T,den,out=np.zeros_like(a),where=den>0)
    # A zero for orientation i+ j- means this observed pair has no
    # counter-orientation under the prior, or neither is possible.
    return a,w


def evaluate(design,scores,prior=None):
    """scores has shape (models, flashes). All-key arrays share the
    method axis original, balanced, same_size. Hits: (methods, models,
    keys), mass and retained pairs: (methods, keys). Exposure to labels
    on another row of this command invalidates the null model.
    """
    x=incidence(design).astype(float)
    s=np.asarray(scores)
    if s.ndim!=2 or len(s)==0 or s.shape[1]!=len(x)or s.dtype.kind not in 'fiu'or not np.isfinite(s).all():
        raise ValueError('Finite model by flash scores required')
    n,k=x.shape
    a,w=orientations(x,prior)
    count=x.sum(1)
    same=count[:,None]==count[None,:]
    win=(s[:,:,None]>s[:,None,:]).astype(float)+.5*(s[:,:,None]==s[:,None,:])
    def credit(m):
        return ((m@(1.-x))*x).sum(-2)
    orig=x.sum(0)*(n-x.sum(0))
    pairs=np.stack([orig,credit(w>0),credit(same)])
    mass=np.stack([orig,credit(w),pairs[2]])
    hits=np.stack([credit(win),credit(win*w),credit(win*same)])
    if np.any(hits>mass[:,None,:]+1.e-8)or (hits<0).any():
        raise ArithmeticError('Invalid weighted comparisons')
    return dict(hits=hits,mass=mass,retained=pairs.astype(np.int64))


def report(design,scores,answers,prior=None):
    """One recording with equally many rows per command. Pooled by pairs.
    design: commands x flashes x keys. scores: commands x models x flashes.
    answers: length-commands integer key indexes, zero-based. One optional
    common prior for all commands, never estimated from these answers.
    """
    x,s,y=map(np.asarray,(design,scores,answers))
    if x.ndim!=3 or not len(x)or s.ndim!=3 or len(s)!=len(x)or y.shape!=(len(x),)or y.dtype.kind not in 'ui':
        raise ValueError('Check input shapes')
    if np.any((y<0)|(y>=x.shape[2])):raise ValueError('Key out of range')
    hs=[];ms=[];rs=[]
    for u,b,t in zip(x,s,y):
        z=evaluate(u,b,prior)
        if prior is not None and np.asarray(prior)[t]<=0:
            raise ValueError('Observed key has zero prior mass')
        hs.append(z['hits'][:,:,t]);ms.append(z['mass'][:,t]);rs.append(z['retained'][:,t])
    out={}
    for i,name in enumerate(METHODS):
        m=np.sum(ms,axis=0)[i]
        out[name]=dict(commands=len(y),unsupported=int((np.stack(ms)[:,i]==0).sum()),
            pairs=int(np.sum(rs,axis=0)[i]),mass=float(m),
            auc=None if not m else (np.sum(hs,axis=0)[i]/m).tolist())
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Offline same-command comparison after fixing predictions. See report() for NPZ shapes.')
    p.add_argument('input')
    with np.load(p.parse_args().input,allow_pickle=False)as z:
        if not {'design','scores','answers'}<=set(z)or set(z)-{'design','scores','answers','prior'}:
            raise ValueError('Need design, scores, answers and optionally prior')
        result=report(**dict(z))
    print(json.dumps(result,allow_nan=False,indent=2))
