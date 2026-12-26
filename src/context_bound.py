"""S312. Identify a nuisance-robust part of the fixed covariance.

Data on m items in two views have means Z+D_r B_r. D_r indicates the
context of each observation. The arbitrary context shifts B_r can be
different. One observation per item per view. Projectors act only on
items; each original measurement is one vector across all features.

With both exact means available, any two admissible Z differ column by
column by vectors in col(D_1) intersect col(D_2). View each item as an
edge between its two context vertices. Ambiguity is precisely one
shift per connected component including parallel edges. Thus the joint
contrast space has dimension m-c. Its projection of Z minimizes the
centered Gram in PSD order: all missing shifts can be set to zero, or
chosen independently modulo a global shift. The missing positive part
can have any rank <=c-1 subject to feature dimension. This gives a
sharp clean lower bound even without identified individual levels.
An additional unpaired item with no constraints can be set to the
overall center, preserving sharpness at the larger normalization.

A contrast computable separately in EACH view must annihilate both
D_r. After changing signs of the second set of columns, [D1 D2] is
a graph incidence matrix, rank v-c, with v active vertices. The common
contrast space has dimension m-v+c. Let U have orthonormal rows in
that cycle space. U(Z+D_r B_r)=UZ in both views. Then
Z'U'UZ / n <= Z'P Z / n in PSD order for P the centering projector
on n>=m items after embedding U by zero columns for unpaired items.
Every elementary coefficient is monotone on PSD matrices by eigenvalue
monotonicity. Cross coefficients from UX, UY estimate those of this
smaller matrix by Cauchy-Binet for independent errors across cells.
In general this projection need not give the sharp joint bound. It
does if the partitions coincide. The graph does not assert minimum
variance or the impossibility of other unbiased estimators outside
the class requiring separately reconstructed contrasts. No observed
sample estimate is itself guaranteed to lower-bound the actual signal.
"""
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import helmert
from math import comb
import numpy as np

def _index(v):
    return np.unique(np.asarray(v),axis=0,return_inverse=True)[1].ravel()

def spaces(i,j):
    """Return graph counts and independent row blocks of a common basis."""
    a=_index(i);b=_index(j)
    m=len(a)
    if not m or len(b)!=m:raise ValueError('no edges or shape')
    x=int(a.max())+1;b=b+x
    v=int(b.max())+1
    e=coo_matrix((np.ones(m),(a,b)),shape=(v,v)).tocsr()
    c,comp=connected_components(e,directed=False)
    group=comp[a]
    assert np.array_equal(group,comp[b])
    blocks=[]
    sizes=np.bincount(group)
    vertex=np.bincount(comp)
    for h in np.where(sizes>=vertex)[0]:
        w=np.flatnonzero(group==h)
        r=len(w)-int(vertex[h])+1
        if vertex[h]==2:U=None  # a single parallel bundle, center it directly
        else:
            p,q=_index(a[w]),_index(b[w])
            M=np.column_stack([np.eye(1+p.max())[p],np.eye(1+q.max())[q]])
            A,s,V=np.linalg.svd(M.T,full_matrices=True)
            U=V[-r:]
            assert np.max(np.abs(U@M))<1e-8
        blocks.append((w,U,r))
    assert sum(r for _,_,r in blocks)==m-v+c
    meta=dict(items=m,vertices=v,first_levels=x,second_levels=v-x,components=c,
          joint=m-c,common=m-v+c,active=len(blocks),
          largest=max((r for _,_,r in blocks),default=0),largest_component=int(sizes.max()),
          paired_edges=e.nnz,eligible_edges=sum(len(w)for w,_,_ in blocks))
    return meta,blocks

def compact(blocks,n):
    r=sum(v for _,_,v in blocks)
    Q=np.zeros((r,n));i=0
    for w,u,t in blocks:
        Q[i:i+t,w]=helmert(len(w)) if u is None else u
        i+=t
    return Q

def project(x,blocks):
    """Redundant centered coordinates for parallel bundles preserve the Gram."""
    q=[]
    for w,u,_ in blocks:
        z=x[w]
        q.append(z-z.mean(0) if u is None else u@z)
    return np.vstack(q) if q else np.empty((0,x.shape[1]))

def geometry(x,y,blocks,n):
    if not blocks:return dict(trace=0.,area=0.,tracex=0.,tracey=0.)
    a=project(x,blocks);b=project(y,blocks)
    assert a.shape==b.shape
    d=np.sqrt(n*a.shape[1])
    a/=d;b/=d
    g=a@b.T if len(a)<a.shape[1]else a.T@b
    t=g.trace();q=np.einsum('ij,ji->',g,g)
    return dict(trace=t,area=(t*t-q)/2,tracex=np.einsum('ij,ij->',a,a),tracey=np.einsum('ij,ij->',b,b))

CONTEXTS={'none':(), 'past':(-1,), 'history':(-1,-2), 'future':(1,), 'both':(-1,1)}
def context(label,ix,terms):
    if not terms:return np.zeros(len(ix),int)
    a=[]
    for lag in terms:
        t=ix+lag
        z=label[np.clip(t,0,len(label)-1)].copy()
        missing=(t<0)|(t>=len(label))
        z[missing]=-ix[missing]-1
        a.append(z)
    return np.column_stack(a)
def scores(label,index,y,n):
    m=index.shape[1]
    assert index.shape==(2,m)and np.unique(index).size==index.size
    assert np.array_equal(label[index[0]],label[index[1]])
    x=np.asarray(y[index[0]],float);w=np.asarray(y[index[1]],float)
    out=[]
    for name,lags in CONTEXTS.items():
        a,b=[context(label,v,lags)for v in index]
        z,blocks=spaces(a,b);r=z['common']
        meta=geometry(x,w,blocks,n)
        if name=='none':base=meta.copy()
        blank=0
        if name=='past':
            sel=((a==n+1)&(b==n+1)).reshape(-1)
            blank=max(0,int(sel.sum())-1)
        d=dict(context=name,**z,**meta,gray_rank=blank if name=='past'else np.nan,
              expected_trace_share=r/(m-1),expected_area_share=comb(r,2)/comb(m-1,2),
              trace_share=meta['trace']/base['trace']if base['trace']else np.nan,
              area_share=meta['area']/base['area']if base['area']else np.nan,
              per_contrast=meta['trace']*n/r if r else np.nan,
              per_pair=meta['area']*n*n/comb(r,2) if r>=2 else np.nan)
        if r<=1:assert abs(meta['area'])<1e-9
        out.append(d)
    return out
def run(group,j,label,y,base):
    from pandas import DataFrame,read_csv
    if group!='images2800':raise ValueError(group)
    d=base/f's308-{group}-{j:02}'
    with np.load(d/'sequence.npz',allow_pickle=False)as a:
        assert np.array_equal(label,a['label'])
        rows=scores(label,a['index'],y,2800)
    h=read_csv(d/'summary.csv').iloc[0]
    np.testing.assert_allclose([rows[0]['trace'],rows[0]['area']],
        [h['trace']*h.n/2800,h.area2*(h.n/2800)**2],rtol=2e-6,atol=1e-13)
    dst=base/f's312-{group}-{j:02}';dst.mkdir(exist_ok=True)
    df=DataFrame(rows)
    print(df[['context','joint','common','gray_rank','trace_share','area_share','per_contrast']].round(6).to_string(index=False))
    df.to_csv(dst/'bounds.csv',index=False)
if __name__=='__main__':
    from measure_layout import mouse,BASE
    import sys
    j=int(sys.argv[1])
    run('images2800',j,*mouse('images2800',j),BASE)

