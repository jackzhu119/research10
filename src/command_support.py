"""Matched-command audit after freezing a decoder. Does a protocol have
the label differences needed to distinguish a response from the same
ballot for everybody at each ordinal? One input per study and condition.
Never fit scores, choose parameters or adjust EEG using the test answers.

person, phase, position: length N, integer or Unicode. Within each person
the (phase,position) key is unique, consistent across people and uncompressed.
target: N integer indices from zero. design: binary N x F x K in presentation
order. Optional ballot: N x K choice weights, each row sums to one. Use
one-hot decisions, or divide mass uniformly among winners. No raw EEG needed.
"""
import argparse,json
from itertools import combinations
import numpy as np


def ids(v,n):
    a=np.asarray(v)
    if a.shape!=(n,)or a.dtype.kind not in 'iuU' or (a.dtype.kind=='U' and np.any(a=='')):
        raise ValueError('Require one integer or Unicode identifier per command')
    return np.unique(a,return_inverse=True)[1]


def validate(person,phase,position,target,design,predictions):
    a=np.asarray(design)
    if a.ndim!=3 or min(a.shape)<1 or a.shape[2]<2 or a.dtype.kind not in 'bifu' or not np.isin(a,[0,1]).all():
        raise ValueError('design must be N x F x K binary membership, K >= 2')
    n,f,k=a.shape
    u,r,t=[ids(v,n)for v in (person,phase,position)]
    occ=a.sum(-1)
    if not (occ>0).all():raise ValueError('Empty display')
    if len(np.unique(u))<2:raise ValueError('At least two distinct people')
    if len(np.unique(np.stack([u,r,t],1),axis=0))!=n:
        raise ValueError('Duplicate phase/position for one person')
    y=np.asarray(target)
    if y.shape!=(n,)or y.dtype.kind not in 'iu' or y.min()<0 or y.max()>=k:
        raise ValueError('Require one candidate index from 0 to K-1 per command')
    votes={'first':a[:,0,:]/occ[:,0,None]}
    for name,p in predictions.items():
        z=np.asarray(p)
        if name=='first' or not isinstance(name,str) or not name:
            raise ValueError('Invalid ballot name')
        if z.shape!=(n,k) or z.dtype.kind not in 'biuf' or not np.isfinite(z).all() or z.min()<0:
            raise ValueError('Invalid ballots')
        if not np.allclose(z.sum(-1),1,atol=1.e-8,rtol=0):raise ValueError('Each ballot must sum to 1')
        votes[name]=z/z.sum(-1,keepdims=True)
    mean_row=(a[np.arange(n),:,y]/occ).mean(1)
    return u,r,t,y.astype(int),a[:,0],mean_row,votes


def contrasts(p,i,j,a,b):
    """Per pair raw, exchanged and difference. Identical predictions or
    same cues give exactly zero difference even under arbitrary ties.
    """
    own=(p[i,a]+p[j,b])*.5
    cross=(p[i,b]+p[j,a])*.5
    d=own-cross
    if (abs(d)>(a!=b)+1.e-12).any():raise ArithmeticError('Pair support exceeded')
    return dict(own=own.mean(),cross=cross.mean(),excess=d.mean())


def audit(person,phase,position,target,design,predictions=None):
    u,r,t,y,first,origin,votes=validate(person,phase,position,target,design,
                                       {} if predictions is None else predictions)
    people=np.unique(u)
    records=[{(r[v],t[v]):v for v in np.flatnonzero(u==s)}for s in people]
    matched={name:np.zeros(len(y),bool)for name in ['position','same_first']}
    rows={name:[]for name in matched}
    for i,j in combinations(range(len(people)),2):
        common=sorted(records[i].keys()&records[j].keys())
        if not common:continue
        ai,aj=[np.array([records[h][key]for key in common])for h in [i,j]]
        same=(first[ai]==first[aj]).all(1)
        for group,ok in [('position',np.ones_like(same)),('same_first',same)]:
            if not ok.any():continue
            p,q=ai[ok],aj[ok]
            matched[group][p]=matched[group][q]=True
            a,b=y[p],y[q]
            disagree=int((a!=b).sum())
            v=dict(i=i,j=j,pairs=len(p),discordant=disagree,
                   support=disagree/len(p),copy=1.-disagree/len(p))
            if group=='position':
                # Independent rotations on the shared slots of each phase.
                # No claim about responses under a changed display.
                agreement=0.
                for s in np.unique(r[p]):
                    z=r[p]==s
                    agreement+=(np.bincount(a[z],minlength=first.shape[1])@
                                np.bincount(b[z],minlength=first.shape[1]))/z.sum()
                v['rotated_support']=1-agreement/len(p)
                v['uniform_row']=.5*(origin[p].mean()+origin[q].mean())
            for tag,score in votes.items():
                for h,x in contrasts(score,p,q,a,b).items():v[tag+'_'+h]=float(x)
            rows[group].append(v)
    ans=dict(persons=len(people),commands=len(u),options=first.shape[1],
             note='Matching audit of frozen decisions. Support limits comparisons; the contrast is not an estimate of neural contribution.')
    for name,values in rows.items():
        use=matched[name]
        data=dict(records=int(use.sum()),people=len(np.unique(u[use])),
                  people_pairs=len(values),pairs=sum(x['pairs'] for x in values),
                  discordant=sum(x['discordant'] for x in values))
        if values:
            data['means']={h:float(np.mean([x[h]for x in values]))for h in values[0]
                           if h not in ('i','j','pairs','discordant')}
        else:data['means']=None
        ans[name]=data
    return ans,rows


def report(person,phase,position,target,design,ballot=None):
    return audit(person,phase,position,target,design,
                 {} if ballot is None else {'ballot':ballot})[0]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    args=p.parse_args()
    with np.load(args.input,allow_pickle=False)as f:
        if not {'person','phase','position','design','target'}<=set(f) or set(f)-{
          'person','phase','position','design','target','ballot'}:raise ValueError('Unexpected NPZ fields')
        ans=report(**dict(f))
    print(json.dumps(ans,allow_nan=False,indent=2))
