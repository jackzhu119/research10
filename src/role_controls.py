"""S404-405. The role assigned by a surrogate construction can itself be detectable.
Singleton arms enumerate every isolated identity, including noncue identities.
Balanced arms never take a cue as input to their role generator.
"""
import sys
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.fft import rfft,irfft,next_fast_len
from first_order import BASE,LCD,tab
from candidate_mixing import people,margins
from bag_boundary import LAG,aggregate,preprocess
from appliance_eeg import center,hit,idx,interval,bits
from lag_remainder import filter_mean,smooth
from noise_pretraining import D,weights,features
from antisymmetric_lag import split

OUT=BASE/'s404out'


def mixes(n,k,rng,repeats=8):
    """Return donor unit for each candidate, zero based; no cue input."""
    uniform=np.tile(np.arange(n)[:,None],(1,k))
    result={'coherent':uniform}
    roles={}
    if n>=2:
        i,j=np.where(~np.eye(n,dtype=bool))
        u=np.tile(np.arange(k),len(i))
        Q=np.repeat(j,k)[:,None]+np.zeros(k,int)[None,:]
        Q[np.arange(len(Q)),u]=np.repeat(i,k)
        result['singleton']=Q
        roles['singleton']=u
    if n>=k:
        a=[]
        for r in range(repeats):
            b=rng.permutation(n)
            delta=rng.permutation(n)[:k]
            a.append(b[(np.arange(n)[:,None]+delta)%n])
        result['distinct']=np.concatenate(a)
        if k==4:
            # All 3 unordered partitions and all ordered pairs of blocks.
            a=np.array([[1,1,0,0],[1,0,1,0],[1,0,0,1]],bool)
            result['two_pairs']=np.where(a[None,:,:],i[:,None,None],j[:,None,None]).reshape(-1,k)
    for name,h in result.items():
        assert np.array_equal(np.sort(h,axis=0),np.repeat(uniform,len(h)//n,axis=0)),name
    return result,roles


def batched(raw,assign,d):
    """Factor linear filtering out of the per-mix whitening and signed correlation.
    Return centered directed lag profiles and a training-free raw missing-link score.
    """
    n,k,t,c=raw.shape
    x=raw.reshape(n*k,t,c)
    g=preprocess(x)
    C=(g.transpose(0,2,1)@g)/t
    a=x[:,:-d].reshape(n*k,-1);b=x[:,d:].reshape(n*k,-1)
    R=-(a@b.T)/a.shape[1]
    R=R+R.T
    np.fill_diagonal(R,0.)
    h=filter_mean(g,smooth(D[k]))
    L=h.shape[1];fft=next_fast_len(2*L-1)
    F=rfft(h,fft,axis=1)
    lag=np.arange(-2*D[k],2*D[k]+1)
    profiles=[];links=[]
    for j in range(0,len(assign),32):
        M=assign[j:j+32]*k+np.arange(k)
        G=C[M].mean(1)
        l,V=np.linalg.eigh(G)
        good=l>np.finfo(float).eps*c*l[:,-1:]
        ranks=good.sum(1)
        assert (ranks>=1).all()
        inv=np.divide(1.,l,out=np.zeros_like(l),where=good)
        P=(V*inv[:,None])@V.transpose(0,2,1)
        X=F[M]
        spectrum=np.einsum('bklc,blc->bkl',np.conj(X),X.sum(1)@P)
        r=irfft(spectrum,fft,axis=2)[:,:,lag]/(L-np.abs(lag))/ranks[:,None,None]
        profiles.append(r-r.mean(1,keepdims=True))
        links.append(center(R[M[:,:,None],M[:,None,:]].sum(2)))
    return np.concatenate(profiles),np.concatenate(links)


def checked(raw,H,d):
    k=raw.shape[1]
    z,l=batched(raw,H,d)
    # Direct implementation on coherent and non-coherent rows, plus permutation check.
    probes=sorted(set([0,len(H)//2,len(H)-1]))
    vals=[]
    for j in probes:
        a=raw[H[j],np.arange(k)]
        f,_=features(a)
        p,_=features(a[::-1])
        assert np.allclose(p[::-1],f,atol=1e-5,rtol=1e-5)
        vals.append(np.max(abs(z[j]-f)))
        x=a[:,:-d];y=a[:,d:]
        u=-np.sum(x*(y.sum(0)-y)+y*(x.sum(0)-x),axis=(1,2))/(x.shape[1]*x.shape[2])
        assert np.allclose(l[j],center(u),atol=1e-7)
    # Use direct evaluation in the rare event of an ill-conditioned factorization.
    fallback=max(vals)>1e-7
    if fallback:z=np.stack([features(raw[q,np.arange(k)])[0]for q in H])
    return z,l,max(vals),int(fallback)


def arrays(F,g,p,view):
    if view=='real':
        w=[]
        for f in F:
            with np.load(BASE/'s383features'/g/(f.stream+'.npz'))as a:w.append(a['sums'].astype(float))
        return np.stack(w)
    rng=np.random.default_rng([404,list(LAG).index(g),int(p)])
    x=[]
    for f in F:
        t=np.asarray(f.ticks)-f.ticks[0]
        s=LAG[g]*np.arange(len(t))
        a=rng.standard_normal((max(t[-1],s[-1])+400,31))
        ids=np.asarray(f.digits)-1
        if view=='clock':Z=aggregate(a,t,ids)
        elif view=='fixed':Z=aggregate(a,s,ids)
        elif view=='disjoint':Z=np.sqrt(10)*rng.standard_normal((f.k,400,31))
        else:raise ValueError(view)
        x.append(Z)
    return np.stack(x)


def exact_degree(ids):
    """Expected *unscaled* cross-links for unit continuous white data at one step.
    If two appearances coincide by ID, self-links must not count in this statistic.
    """
    a=np.asarray(ids)
    u=a[:-1]!=a[1:]
    return np.bincount(np.r_[a[:-1][u],a[1:][u]],minlength=int(a.max())+1)


def heads(F,link,k):
    w=weights(k)[0];o,e=split(w)
    return dict(frozen=F@w,odd=F@o,even=F@e,neighbors=link)


def singleton(g,p,fr,view):
    x=arrays(fr,g,p,view);k=x.shape[1]
    y=np.array([f.cue-1 for f in fr])
    res=[]
    for cue in np.unique(y):
        j=np.flatnonzero(y==cue)
        n=len(j)
        if n<2:continue
        a,b=mixes(n,k,np.random.default_rng(404))
        sel=a['singleton'];u=b['singleton']
        z,l,err,fallback=checked(x[j],sel,LAG[g])
        pred=heads(z,l,k)
        for method,h in pred.items():
            q=hit(h,np.full(len(h),cue))
            role=hit(h,u)
            marg=(h[np.arange(len(h)),u]-h.mean(1))*k/(k-1)
            m=margins(h,cue)
            for condition,I in [('all',np.ones(len(u),bool)),('target',u==cue),('other',u!=cue)]:
                res.append(dict(g=g,person=p,view=view,condition=condition,method=method,
                     cue=cue,n=n,k=k,versions=I.sum(),error=err,fallback=fallback,
                     isolated=role[I].mean(),role_margin=marg[I].mean(),
                     command=q[I].mean(),margin=m[I].mean()))
    return res


def mixed(g,p,fr,view,G=None):
    x=arrays(fr,g,p,view);k=x.shape[1]
    y=np.array([f.cue-1 for f in fr])
    res=[]
    if G is not None:
        P=str(p)+'_'
        with np.load(BASE/'s378out'/g/('%02d.npz'%p))as v:
            ids=np.array([list(v['key']).index(f.stream)for f in fr])
            assert np.array_equal(v['answer'][ids],y)
    rng=np.random.default_rng([405,list(LAG).index(g),int(p)])
    for cue in np.unique(y):
        J=np.flatnonzero(y==cue);n=len(J)
        if n<k:continue
        a,_=mixes(n,k,rng)
        for condition,H in a.items():
            if condition=='singleton':continue
            F,l,err,fallback=checked(x[J],H,LAG[g])
            pred=heads(F,l,k)
            calibrated=[]
            if G is not None:
                def lift(name):
                    return G[P+name][ids[J]][H,np.arange(k)]
                pred['eeg']=lift('frozen_real_eeg')
                calibrated.append('eeg')
                for kind,A in [('empirical',F),('frozen',pred['frozen'][...,None]),
                               ('odd',pred['odd'][...,None]),('even',pred['even'][...,None])]:
                    coef=G[P+kind+'_w'];s=G[P+kind+'_s']
                    signal=lift(kind+'_real_zero_lag')
                    o=signal+(A/s)@coef[1:]
                    pred['joint_'+kind]=o;calibrated.append('joint_'+kind)
                    if condition=='coherent':assert np.allclose(o,lift(kind+'_real_joint'),rtol=1e-5,atol=1e-5)
            for name,score in pred.items():
                y0=np.full(len(score),cue)
                q=hit(score,y0)
                if condition=='coherent':
                    reindex=np.roll(np.arange(len(score)),1)
                    assert np.isclose(hit(score[reindex],y0).mean(),q.mean())
                res.append(dict(g=g,person=p,view=view,condition=condition,method=name,
                    cue=cue,n=n,k=k,versions=len(H),error=err,fallback=fallback,
                    command=q.mean(),margin=margins(score,cue).mean(),
                    loss=bits(score,y0).mean()if name in calibrated else np.nan))
    return res


def process(g,num):
    v=['real','clock','disjoint']+(['fixed']if num==404 else [])
    OUT.mkdir(exist_ok=True)
    G=None
    if num==405 and g in LCD:
        with np.load(BASE/'s397out'/(g+'.npz'))as a:G=dict(a)
    for p,fr in people(g):
        path=OUT/('%d-%s-%02d.csv'%(num,g,p))
        if path.is_file():continue
        rows=[]
        for view in v:
            if num==404:rows.extend(singleton(g,p,fr,view))
            else:rows.extend(mixed(g,p,fr,view,G if view=='real'else None))
        if not rows:assert num==405 and all(np.bincount([f.cue for f in fr])[1:]<fr[0].k)
        temp=path.with_suffix('.part')
        df=pd.DataFrame(rows)if rows else pd.DataFrame(columns=['g','person','view','condition','method','n','cue','k','versions','error','fallback','command','margin','loss'])
        df.to_csv(temp,index=False)
        temp.replace(path)
    print(num,g,'complete',flush=True)


def summary(num):
    files=sorted(OUT.glob(str(num)+'-*.csv'))
    if len(files)!=74:raise ValueError(('coverage',len(files)))
    d=pd.concat([pd.read_csv(p)for p in files],ignore_index=True)
    results=[];paired=[];qa=[]
    for g in [*LAG,'LCD']:
        z=d[d.g.isin(LCD)if g=='LCD'else d.g==g]
        stats=['isolated','role_margin','command','margin'] if num==404 else ['command','margin','loss']
        for v,a in z.groupby('view'):
            t=a.drop_duplicates(['g','person','cue','condition'])
            qa.append(dict(g=g,view=v,people=t.groupby(['g','person']).ngroups,
                blocks=t.drop_duplicates(['g','person','cue']).n.sum(),max_error=t.error.max(),
                groups_recomputed=t.fallback.sum(),checks=len(t)))
            for stat in stats:
                q=a.dropna(subset=[stat])
                if q.empty:continue
                base=dict(g=g,view=v,stat=stat)
                h=q.groupby(['g','person','method','condition'])
                b=(q[stat]*q.n).groupby([q.g,q.person,q.method,q.condition]).sum()/h.n.sum()
                B=b.unstack(['method','condition'])
                assert B.notna().all().all()
                I=idx(g,B.index.get_level_values('g'),seed=num)
                for m,c in B.columns:
                    meta=dict(**base,method=m,condition=c,subjects=len(B))
                    u=q[(q.condition==c)&(q.method==m)]
                    results.append(dict(**meta,blocks=u.n.sum(),versions=u.versions.sum(),
                             **interval(B[m,c].to_numpy(),I)))
                    if num==404:
                        if c!='target':continue
                        ref='other'
                    else:
                        if c=='coherent':continue
                        ref='coherent'
                    delta=B[m,c]-B[m,ref]
                    if num==405 and m=='eeg'and stat=='margin':assert np.allclose(delta,0,atol=1e-7)
                    paired.append(dict(**meta,contrast=c+'_minus_'+ref,**interval(delta.to_numpy(),I)))
                    if m.startswith('joint_'):
                        sub=delta-(B['eeg',c]-B['eeg',ref])
                        paired.append(dict(**meta,contrast=c+'_minus_'+ref+'_net_eeg',**interval(sub.to_numpy(),I)))
    tab(num,'scores',results)
    tab(num,'paired',paired)
    tab(num,'checks',qa)
    q=pd.DataFrame(results)
    if num==404:
        print(q.query("g in ['LCD','BS'] and condition=='all' and stat=='isolated'").pivot(
                    index=['g','view'],columns='method',values='estimate').round(5).to_string())
    else:print(q.query("g in ['LCD','BS'] and view=='real' and stat=='command'").pivot(
                    index=['g','method'],columns='condition',values='estimate').round(5).to_string())


if __name__=='__main__':
    num=int(sys.argv[1])
    assert num in (404,405)
    for g in sys.argv[2:]:
        if g=='summary':summary(num)
        else:process(g,num)
