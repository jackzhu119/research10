"""S321. Separate the number of downstream inputs from retained repetitions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from single_display import CORE,VIS,ROOT
from orient_fit import sample,split,inputs
from share_fit import splits,sign_all
from competition_fit import CODES,whiten,lead,em
from orientation import Lmat
M=np.eye(5)[CODES].reshape(len(CODES),25)
L=Lmat(5)
def summarize(cells,q,mode):
    if min(map(len,cells))<q:return None
    if mode=='pair':
        sel=[0,-1]if q==2 else [0,1,2]
        return np.stack([v[sel]for v in cells])
    if mode=='packed':
        return np.stack([[v[j::q].mean(0)for j in range(q)]for v in cells])
    raise ValueError(mode)
def bank(train,mode):
    c=[inputs(v)for v in train.values()]
    X=np.stack([summarize(u,2,mode)for u in c])
    sign=[summarize(u,3,mode)for u in c]
    available=np.array([i is not None for i in sign])
    sign=[u if u is not None else np.zeros((25,2,X.shape[-1]))for u in sign]
    assert X.shape[1:3]==(25,2)
    return X,sign,available

def moment(X):
    """Exactly two exported views. Their cross product corrects the noise."""
    n,m,h,d=X.shape
    if m!=25 or h!=2:raise ValueError('wrong dimensions')
    Q=X[:,:,0].transpose(0,2,1)@(L@X[:,:,1])
    R=X-X.mean(2,keepdims=True)
    H=L@X.sum(2)
    return (Q+Q.transpose(0,2,1))*.5,R.reshape(n,m*h,d),M@H
def fit(B,a):
    Q,R,H=[u[a]for u in B];W,C=whiten(R)
    Y=W@Q@W.T
    U=Y/np.linalg.norm(Y,axis=(1,2),keepdims=True)
    ordinary=lead(Y.mean(0));unit=lead(U.mean(0))
    # Exactly 2 occurrences in each of the 25 cells, assignment energy 8.
    V=W/np.sqrt(2)
    latent,logs=em(H@V.T,np.full(H.shape[:2],8.),unit)
    return dict(mean=W.T@ordinary,normalized=W.T@unit,em=V.T@latent),logs

def sources(core,pursue):
    a,b,c=split(pursue,VIS)
    held={k:pursue[k]for k in c}
    new={k:pursue[k]for k in a+b}
    assert not set(new)&set(held)
    groups=[v for v in splits(core)if v[0]!='leave']
    yield 'core',core,groups,[('pursue',held)]
    r=np.random.default_rng(321663)
    groups=[]
    for k in range(64):
        h=r.permutation(len(new))[:40]
        groups.append(('random',2*k,h[:20],h[20:]))
        groups.append(('random',2*k+1,h[20:],h[:20]))
    yield 'pursue',new,groups,[('pursue',held),('core',core)]
def assemble(rows,groups,view):
    X,sg,available=bank(rows,view)
    B=moment(X)
    v=[];info=[];sel=[]
    for group,j,a,b in groups:
        assert not set(a)&set(b)
        filters,meta=fit(B,a)
        for name,w in filters.items():
            info.append(dict(assay=group,sample=j,method=name,
               sign_donors=int(available[b].sum()),**(meta if name=='em'else {})))
            sel.append(np.isin(np.arange(len(rows)),b))
            v.append(w)
    t=pd.DataFrame(info)
    V=np.stack(v,axis=1)
    z=sign_all(sg,V)
    assert np.array_equal(np.isfinite(z).all(1),available)
    choice=np.sign(np.nansum(np.where(np.array(sel).T,z,np.nan),0))
    assert np.all(choice!=0.)
    t['sign']=choice
    return t,V*np.where(t.method=='em',1.,choice)

def forecast(rows,W,view):
    # No count or time enters the map after the means are formed.
    responses=np.stack([np.stack([v.mean(0)for v in inputs(a,view)])for a in rows.values()])
    score=(L@responses)@W
    v=M@score
    best=v.argmax(1);d=score.reshape(len(rows),5,5,-1)
    assert np.max((v==v.max(1,keepdims=True)).sum(1))==1
    assert np.max((d==d.max(2,keepdims=True)).sum(2))==1
    return dict(assignment=CODES[best].astype('i1'),separate=d.argmax(2).transpose(0,2,1).astype('i1'),
         reverse=CODES[v.argmin(1)].astype('i1'))

def run(base):
    d=base/'s321';d.mkdir(exist_ok=True)
    core=sample(base,CORE);pursue=sample(base,VIS)
    for tag,rows,groups,target in sources(core,pursue):
        for kind in ['pair','packed']:
            t,W=assemble(rows,groups,kind)
            t.to_csv(d/f'{tag}-{kind}.csv',index=False)
            np.savez_compressed(d/f'{tag}-{kind}.npz',W=W,line=np.stack([x[2] for x in groups]),
                    orientation=np.stack([x[3]for x in groups]),ids=list(rows))
            for name,data in target:
                for view in ['post','pre']:
                    pred=forecast(data,W,view)
                    np.savez_compressed(d/f'{tag}-{kind}-{name}-{view}.npz',ids=list(data),**pred)
            print(tag,kind,len(groups),t.converged.eq(True).sum(),flush=True)

def evaluate(base):
    from single_test import ground,target
    d=base/'s321'
    assert len(list(d.glob('*-post.npz')))==len(list(d.glob('*-pre.npz')))==6
    allq=[];checks=[]
    for name,k in [('core',CORE),('pursue',VIS)]:
        labels=ground(base,k);records=sample(base,k)
        for f in sorted(d.glob(f'*-{name}-*.npz')):
            tag,kind,_,view=f.stem.split('-')
            t=pd.read_csv(d/f'{tag}-{kind}.csv')
            with np.load(f,allow_pickle=False)as a:
                wanted=np.stack([target(records[s],labels[s][1])for s in a['ids']])
                for h in ['assignment','separate','reverse']:
                    ok=a[h]==wanted[:,None,:]
                    t[h]=ok.mean((0,2))
                    if h=='assignment':t['all_blocks']=ok.all(-1).mean(0)
            allq.append(t.assign(source=tag,inputs=kind,hold=name,records=len(wanted),view=view))
    z=pd.concat(allq)
    z.to_csv(d/'evaluation.csv',index=False)
    dst=ROOT/'results/S321';dst.mkdir(exist_ok=True)
    z=z[z.assay=='random']
    s=z.groupby(['source','hold','view','inputs','method']).agg(records=('records','min'),
        splits=('sample','size'),accuracy=('assignment','mean'),median=('assignment','median'),
        minimum=('assignment','min'),q10=('assignment',lambda v:v.quantile(.1)),
        independent=('separate','mean'),reverse=('reverse','mean'),joint=('all_blocks','mean')).reset_index()
    s.to_csv(dst/'scores.csv',index=False)
    ems=z[(z.method=='em')&(z.view=='post')].copy()
    ems['ok']=ems.converged.astype(str).str.lower()=='true'
    ems.groupby(['source','hold','inputs']).agg(n=('ok','size'),converged=('ok','sum'),
                  maximum=('iterations','max')).to_csv(dst/'convergence.csv')
    print(s[s.view=='post'][['source','hold','inputs','method','accuracy','minimum','independent','joint']].round(5).to_string(index=False))
    print('pre',s[s.view=='pre'].accuracy.agg(['min','max']).to_dict())
if __name__=='__main__':
    if sys.argv[2]=='fit':run(Path(sys.argv[1]))
    elif sys.argv[2]=='score':evaluate(Path(sys.argv[1]))
    else:raise ValueError('mode')

