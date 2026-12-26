"""S430. Exact aggregation over distinct matched repetitions of a physical choice."""
from itertools import combinations,product
from math import comb
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import idx,interval
from real_composition import episodes,partitions
from unordered_choices import encode
from learn_composition import load,OUT as FIT,FEATURES
from composition_scores import sign_test

OUT=BASE/'s430out'
NAMES=list(product(('local','transfer'),('uniform','half'),FEATURES))
BUDGETS=(1,3,5)


def replay(g,start):
    b,F=load(g)
    scores={}
    for tag in sorted(b.tag.unique()):
        for scope in ('local','transfer'):
            with np.load(FIT/(scope+'-'+tag+'.npz'))as a:
                fit=dict(a)
            test=fit['test']-start
            d=b.iloc[test]
            assert d.test.all()and d.with_train.all()and set(d.tag)=={tag}
            X=F[test].astype(float);X-=X.mean(1,keepdims=True);X/=fit['scale']
            for policy in ('uniform','half'):
                for model,ix in FEATURES.items():
                    k=policy+'_'+model
                    z=fit[k+'_score']
                    np.testing.assert_allclose(z,X[:,:,ix]@fit[k],rtol=1.e-9,atol=1.e-9)
                    for j,s in zip(test,z):scores.setdefault(int(j),{})[scope,policy,model]=s
    rng=np.random.default_rng([428,ord(g[0]),len(g)])
    pos=0;tested=0
    for i,(tag,person,session,test,M,X,ok,cue,status,pilot)in enumerate(episodes(g)):
        if status!='usable'or not 0<=cue<M.shape[1]:continue
        group=partitions(M)
        if group is None:continue
        axes,code=group
        if set(map(len,axes))!={6}:continue
        width=sum(map(len,axes))
        block=[];flags=[];labels=[];masks=None
        for j in range(0,len(M)-width+1,width):
            r=slice(j,j+width)
            if len(np.unique(code[r]))!=width or not ok[r].all():continue
            p=rng.permutation(width)
            x=X[r][p];z=rng.normal(size=x.shape)
            if not test or pos not in scores:
                pos+=len(axes);continue
            W=encode(x,z).astype('float32')
            row=[];first=[];true=[];table=[]
            for h,ax in enumerate(axes):
                a=np.flatnonzero(np.isin(code[r][p],ax))
                m=b.iloc[pos]
                assert m.command==i and m.axis==h and m.rep==j//width
                np.testing.assert_array_equal(F[pos],W[a])
                u=np.argsort(code[r][p[a]])
                assert np.array_equal(code[r][p[a[u]]],ax)
                table.append(M[r][p[a[u]]])
                assert M[r][p[a[m.y]],cue]
                first.append(int(M[r][np.min(p[a]),cue]))
                assert first[-1]==int(m.slot==0)
                true.append(int(np.where(table[-1][:,cue])[0][0]))
                q=np.stack([scores[pos][key]for key in NAMES])
                row.append(q[:,u])
                pos+=1;tested+=1
            if masks is None:masks=np.stack(table)
            else:np.testing.assert_array_equal(masks,np.stack(table))
            block.append(np.stack(row));flags.append(first);labels.append(true)
        if not block:continue
        assert len(set(map(tuple,labels)))==1
        A=np.stack(block)
        y=np.array(labels[0])
        # Verify all masks cover the asserted physical cue. For a complete
        # product partition an argmax across symbols factorizes into axes.
        assert np.all(masks[np.arange(len(y)),y,cue])
        full=A.sum(0)
        direct=np.einsum('apk,akc->pc',full,masks.astype(float))
        d=direct.max(1,keepdims=True)-direct<1.e-10
        score=d[:,cue]/d.sum(1)
        np.testing.assert_allclose(choice(full[None],y)[0],score)
        yield dict(tag=tag,person=person,command=i,pilot=pilot,axes=len(y),
                   k=M.shape[1],n=len(A)),A,np.array(flags),y
    assert pos==len(b)and tested==len(scores)


def choice(totals,y):
    """R x axis x model x options -> expected correct command under uniform ties."""
    q=np.abs(totals-totals.max(-1,keepdims=True))<1e-10
    z=np.take_along_axis(q,y[None,:,None,None],axis=3)[...,0]
    return np.prod(z/q.sum(-1),axis=1)


def subsets(A,F,y,m):
    n,H=len(A),len(y)
    counts=np.zeros((H,m+1),int)
    means=np.zeros((H,m+1,len(NAMES)))
    # Enumerate sets, never ordered tuples, never duplicate the same waveform.
    all_idx=np.fromiter((j for u in combinations(range(n),m)for j in u),dtype=int,count=comb(n,m)*m).reshape(-1,m)
    total=np.zeros(len(NAMES))
    for start in range(0,len(all_idx),2048):
        ix=all_idx[start:start+2048]
        c=F[ix].sum(1)
        score=choice(A[ix].sum(1),y)
        total+=score.sum(0)
        for h in range(H):
            for j in range(m+1):
                mask=c[:,h]==j
                counts[h,j]+=mask.sum()
                means[h,j]+=score[mask].sum(0)
    for h in range(H):
        num=int(F[:,h].sum())
        ref=[comb(num,j)*comb(n-num,m-j) for j in range(m+1)]
        np.testing.assert_array_equal(counts[h],ref)
    assert (counts.sum(1)==comb(n,m)).all()
    means/=np.maximum(1,counts[:,:,None])
    return counts,means,total/len(all_idx)


def mixture(counts,means,alpha):
    target=(counts.shape[1]-1)*alpha
    a,b=int(np.floor(target)),int(np.ceil(target))
    sel=(counts[:,a]>0)&(counts[:,b]>0)
    return sel,means[:,a]*(1-(target-a))+means[:,b]*(target-a)


def evaluate(groups):
    rec=[];coverage=[];start=0
    OUT.mkdir(exist_ok=True)
    for g in groups:
        for meta,A,F,y in replay(g,start):
            def add(m,s,v,w):
                rec.append(dict(**meta,m=m,subset=s,test=v,**{'m%d'%i:t for i,t in enumerate(w)}))
            add(0,'all','native',choice(A.sum(0,keepdims=True),y)[0])
            for m in BUDGETS:
                if m>len(A):
                    coverage.append(dict(**meta,m=m,axes_used=0,eligible=0,sets=0))
                    continue
                counts,means,total=subsets(A,F,y,m)
                su,u=mixture(counts,means,1/6)
                sh,h=mixture(counts,means,1/2)
                valid=su&sh
                c=int(valid.sum())
                coverage.append(dict(**meta,m=m,axes_used=c,eligible=int(c>0),sets=counts[0].sum()))
                add(m,'all','prefix',choice(A[:m].sum(0,keepdims=True),y)[0])
                add(m,'all','all_sets',total)
                if not c:continue
                for subset in (['matched','all_axes']if valid.all() else ['matched']):
                    add(m,subset,'half',h[valid].mean(0))
                    add(m,subset,'uniform',u[valid].mean(0))
                    add(m,subset,'all_sets',total)
                    add(m,subset,'shift',(h[valid]-u[valid]).mean(0))
        start+=len(pd.read_csv(BASE/'s428features'/(g+'-records.csv')))
        print(g,'evaluated',len(coverage),flush=True)
    pd.DataFrame(rec).to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'counts.csv',index=False)


def report():
    d=pd.read_csv(OUT/'scores.csv',dtype={'person':str})
    c=pd.read_csv(OUT/'counts.csv',dtype={'person':str})
    audit=[]
    for (tag,m),h in c.groupby(['tag','m']):
        audit.append(dict(group=tag,m=m,commands=len(h),people=h.person.nunique(),supported=h.eligible.sum(),
            supported_people=h.person[h.eligible==1].nunique(),all_axes=int((h.axes_used==h['axes']).sum()),
            total_axes=h['axes'].sum(),used_axes=h.axes_used.sum(),sets=h.sets.sum(),k=h.k.iloc[0]))
    tab(430,'coverage',audit)
    out=[];effects=[]
    for (tag,m,subset,policy),h in d.groupby(['tag','m','subset','test']):
        a=h.groupby('person')[['m%d'%i for i in range(len(NAMES))]].mean()
        q=idx(tag,[tag]*len(a),seed=430)
        meta=dict(group=tag,k=h.k.iloc[0],m=m,subset=subset,test=policy,people=len(a),commands=len(h))
        a.columns=pd.MultiIndex.from_tuples(NAMES)
        for key,v in a.items():
            scope,train,model=key
            out.append(dict(**meta,scope=scope,train=train,model=model,**interval(v.to_numpy(),q)))
        def add(scope,train,model,v):
            x=v.to_numpy()
            p,n,s=sign_test(x)
            effects.append(dict(**meta,scope=scope,train=train,model=model,pos=p,neg=n,p=s,**interval(x,q)))
        for scope in ('local','transfer'):
            for model in ('joint','negative','interactions'):
                g={t:a[scope,t,model]-a[scope,t,'erp']for t in ('uniform','half')}
                for t,x in g.items():add(scope,t,model,x)
                add(scope,'contrast',model,g['half']-g['uniform'])
    e=pd.DataFrame(effects);e['holm']=np.nan
    r=e.query("scope=='local' and train=='contrast' and model=='joint' and m==3 and subset=='matched' and test=='shift'").sort_values('p')
    assert len(r)==4
    e.loc[r.index,'holm']=np.minimum(1,np.maximum.accumulate(r.p.to_numpy()*np.arange(len(r),0,-1)))
    tab(430,'scores',out);tab(430,'effects',e.to_dict('records'))
    print(pd.DataFrame(audit).to_string(index=False))
    print(e[e.holm.notna()].round(5).to_string(index=False))
    print(e.query("scope=='local' and train=='half' and model=='joint' and (subset=='matched' or m==0)").pivot(
                   index=['group','m'],columns='test',values='estimate').round(4).to_string())


if __name__=='__main__':
    if sys.argv[1]!='summary':evaluate(sys.argv[1:])
    report()
