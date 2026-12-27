"""S479. Independent quota audit including locked block-end predictions.

Only the primary (two examples) protocol is scored. The visit-level scalar in
S478 is unnecessary for an argmax. No later EEG or display enters a locked call.
"""
import functools
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from first_order import BASE,tab
from oddball_design import CORE,VIS,view
from single_response import data
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust
from rotation_decomposition import save

STORE=BASE/'s478out'
OUT=BASE/'s479out'
ASSIGN=np.asarray(list(permutations(range(5))))
NAMES={CORE:'CORE',VIS:'PURSUE'}


def design_vote(mask):
    """Counts of constrained injective maps, without enumerating assignments."""
    a=np.asarray(mask)
    if a.dtype.kind!='b' or a.ndim!=2 or not 0<len(a)<=a.shape[1]<=16:
        raise ValueError('expected 1..16 choices with one available row per decision')
    n,k=a.shape
    @functools.lru_cache(None)
    def visit(i,used):
        if i==n:return 1
        return sum(visit(i+1,used|1<<j)for j in range(k)if a[i,j]and not used>>j&1)
    total=visit(0,0)
    if total==0:raise ValueError('quota graph rules out every instruction')
    edges=np.zeros((n,k),dtype=np.int64)
    ways={0:1}
    for i in range(n):
        after={}
        for u,w in ways.items():
            for j in range(k):
                if a[i,j]and not (u>>j)&1:
                    v=u|1<<j
                    edges[i,j]+=w*visit(i+1,v)
                    after[v]=after.get(v,0)+w
        ways=after
    assert sum(ways.values())==total and np.all(edges.sum(1)==total)
    return edges/total,total


def optimum(z,mask,tol=1e-10):
    """Assignment plus uniqueness test by forbidding each chosen edge in turn."""
    a=np.asarray(z,dtype=float)
    if (a.ndim!=2 or mask.shape!=a.shape or mask.dtype.kind!='b'
            or not len(a) or len(a)>a.shape[1] or not np.isfinite(a).all()):
        raise ValueError('valid score/mask pair required')
    cost=np.where(mask,-a,np.inf)
    row,y=linear_sum_assignment(cost)
    best=cost[row,y].sum()
    winner=np.zeros_like(a)
    winner[row,y]=1
    alt=cost.copy()
    for i,j in enumerate(y):
        alt[i,j]=np.inf
        try:
            u,v=linear_sum_assignment(alt)
        except ValueError:
            alt[i,j]=cost[i,j]
            continue
        alt[i,j]=cost[i,j]
        if cost[u,v].sum()<=best+tol:
            if a.shape[1]>7:raise ValueError('large tied design')
            w=np.asarray(list(permutations(range(a.shape[1]),len(a))))
            cost_all=cost[np.arange(len(a)),w].sum(1)
            return np.eye(a.shape[1])[w[cost_all<=best+tol]].mean(0)
    return winner


def cell(x):
    w=x[:,:7,:16].astype('float64')
    f=w-w.sum(2,keepdims=True)/16.
    v=f.reshape(len(x),-1)
    scale=np.linalg.norm(v)/np.sqrt(v.size)
    if not np.isfinite(scale)or scale<=0:raise ValueError('bad EEG')
    return v,scale


def firsttwo(a,code,w):
    """This is called separately within each block, with no later data."""
    if a.shape[0]!=40 or len(code)!=40:raise ValueError('missing items')
    ids=np.stack([np.nonzero(code==j)[0][:2]for j in range(5)])
    if ids.shape!=(5,2):raise ValueError('lack two examples per letter')
    z=(a[ids]@w).mean(1)
    return z


def observed(k):
    """Independent event selection from BIDS. Tens digits kept in the evaluator."""
    out={}
    for _,key,t in view(BASE,k):
        if k==CORE:t=t.loc[t.trial_type.eq('stimulus')]
        vals=pd.to_numeric(t.value,errors='coerce').to_numpy(float)
        ok=np.isin(vals,[10*i+j for i in range(1,6)for j in range(1,6)])
        codes=vals[ok].astype(int)
        if len(codes)!=200 and not(k==VIS and len(codes)==210):continue
        times=t.onset.to_numpy(float)[ok][-200:]
        assert np.all(np.diff(times)>0)
        assert set(np.argsort(np.diff(times))[-4:])=={39,79,119,159}
        items=codes[-200:].reshape(5,40)
        y=items//10-1
        assert np.all(y==y[:,0,None])and len(set(y.ravel()))==5
        who=key.split('/')[0]
        assert who not in out
        out[who]=items%10-1,y[:,0]
    return out


def refit(k):
    """Analytic OAS covariance in a separate implementation."""
    rows=observed(k)
    raw={'post':[],'pre':[]}
    y=[]
    for key,t in data(BASE,k):
        if key not in rows:continue
        l,u=rows[key]
        np.testing.assert_array_equal(l,t['letters'])
        y.extend((l==u[:,None]).ravel())
        for era in raw:
            v,b=cell(t[era])
            raw[era].append(v/b)
    y=np.asarray(y)
    result={}
    for era,j in raw.items():
        v=np.vstack(j)
        mu0=v[~y].mean(0);mu1=v[y].mean(0)
        centered=v-np.where(y[:,None],mu1,mu0)
        n,d=v.shape
        cov=centered.T@centered/n
        m=np.trace(cov)/d
        a=np.square(cov).sum()/(d*d)
        r=min(1.,(a+m*m)/((n+1)*(a-m*m/d)))
        C=(1-r)*cov+r*m*np.eye(d)
        w=np.linalg.solve(C,mu1-mu0)
        result[era]=w/np.linalg.norm(w)
    return result


def three(z,b,m):
    allok=np.ones_like(m)
    u,size=design_vote(m)
    return dict(count=u,neural=optimum(z,allok),joint=optimum(z,m),
                pre=optimum(b,allok),joint_pre=optimum(b,m)),size


def calls(z,b,counts,mode):
    n,k=counts.shape
    if mode not in ('block','prefix','full'):raise ValueError('bad mode')
    check=counts==8
    if mode=='full':
        p,_=three(z,b,check)
        return p
    result={}
    for j in range(n):
        s=slice(0 if mode=='prefix'else j,j+1)
        values,_=three(z[s],b[s],check[s])
        for name,v in values.items():result.setdefault(name,[]).append(v[-1])
    return {h:np.stack(u)for h,u in result.items()}


def placebo(z,m):
    unrestricted=np.ones_like(m)
    ans=[]
    for perm in ASSIGN:
        w=z[:,perm]
        a=optimum(w,unrestricted)
        ans.append([a,optimum(w,m)if not m.all()else a])
    return np.mean(ans,axis=0)


def execute(k):
    tag=NAMES[k]
    opposite=VIS if k==CORE else CORE
    w=refit(opposite)
    dif=[]
    with np.load(STORE/(tag+'_training.npz'))as a:
        for era in w:
            e=np.max(np.abs(a[era]-w[era]))
            dif.append(e)
            np.testing.assert_allclose(a[era],w[era],atol=1.e-9,rtol=0)
    rows=observed(k)
    results=[];private={};error=[];blocks=[]
    with np.load(STORE/(tag+'_blind.npz'))as p:
        for j,(key,t)in enumerate(data(BASE,k)):
            if key not in rows:continue
            code,y=rows[key]
            np.testing.assert_array_equal(code,t['letters'])
            assert str(p[str(j)+'_subject'])==key
            counts=(code[:,:,None]==np.arange(5)).sum(1)
            scores={}
            for era in w:
                a,_=cell(t[era])
                scores[era]=np.stack([firsttwo(v,l,w[era])for v,l in
                                       zip(a.reshape(5,40,-1),code)])
            z=scores['post'];b=scores['pre']
            private[str(j)+'_key']=np.asarray(key)
            for mode in ['block','prefix','full']:
                votes=calls(z,b,counts,mode)
                if mode=='full':
                    x,h=placebo(z,counts==8)
                    votes.update(placebo_neural=x,placebo_joint=h)
                    for name,a in votes.items():
                        P=p[str(j)+'_two_'+name]
                        marg=np.einsum('i,ijk->jk',P,np.eye(5)[ASSIGN])
                        err=np.max(np.abs(marg-a))
                        assert err<1.e-10,(mode,name,err)
                        error.append(err)
                post=votes['count']
                ii,jj=linear_sum_assignment(np.where(counts==8,post,np.inf))
                meta=dict(task=tag,person=key,mode=mode)
                u={name:v[np.arange(5),y]for name,v in votes.items()}
                if k==VIS:
                    assert np.array_equal(votes['joint'],votes['neural'])
                    np.testing.assert_allclose(post,.2)
                private[str(j)+'_'+mode]=np.stack(list(votes.values()))
                results.append(dict(**meta,**{name:a.mean()for name,a in u.items()},
                     forced=int((np.count_nonzero(post,axis=1)==1).sum()),
                     floor=post[ii,jj].mean()))
                for number in range(5):
                    blocks.append(dict(**meta,block=number+1,**{name:a[number]for name,a in u.items()}))
    assert len(rows)==(40 if k==CORE else 264)
    save(OUT/(tag+'_decisions.npz'),**private)
    audit=dict(task=tag,people=len(rows),blocks=5*len(rows),checks=len(error),
        placebo_routings=120*len(rows),max_direction_error=max(dif),max_vote_error=max(error))
    return pd.DataFrame(results),pd.DataFrame(blocks),audit


def report():
    OUT.mkdir(exist_ok=True,parents=True)
    dataframes,blocks,checks=zip(*(execute(k)for k in (CORE,VIS)))
    data=pd.concat(dataframes,ignore_index=True)
    data.to_csv(OUT/'people.csv.gz',index=False)
    raw=pd.concat(blocks,ignore_index=True)
    raw.to_csv(OUT/'blocks.csv.gz',index=False)
    tab(479,'checks',checks)
    tab(479,'position',raw.drop(columns=['person']).groupby(['task','mode','block']).mean().reset_index())
    rows=[];primary=[];effects=[]
    for (task,mode),a in data.groupby(['task','mode']):
        n=len(a)
        I=idx(task,np.zeros(n),seed=479)
        com=dict(task=task,mode=mode,people=n,blocks=5*n)
        for key in ['count','neural','joint','pre','joint_pre','floor']:
            rows.append(dict(**com,metric=key,forced=a.forced.sum(),**interval(a[key].to_numpy(),I)))
        for A,B in [('joint','neural'),('neural','pre'),('joint','count')]:
            x=(a[A]-a[B]).to_numpy()
            pos,neg,p=sign_test(x)
            record=dict(**com,left=A,right=B,pos=pos,neg=neg,p=p,**interval(x,I))
            effects.append(record)
            if mode=='block'and ((task=='CORE'and A=='joint'and B=='neural')or
                                    (task=='PURSUE'and B=='pre')):
                primary.append(dict(record))
    assert len(primary)==2
    for t,v in zip(primary,adjust([r['p']for r in primary])):t['holm']=v
    tab(479,'effects',effects);tab(479,'primary',primary);tab(479,'scores',rows)
    print(pd.DataFrame(primary).to_string(index=False))


if __name__=='__main__':report()
