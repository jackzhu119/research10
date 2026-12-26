"""S380, S382, S395. Native household choices and orthogonal flash groups.
Keep labels in a separate scoring view. Held-person ordinal reference sees *only*
other test answers, and is never called a stimulus-only observer.
"""
from pathlib import Path
import re,sys
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from first_order import BASE,tab
from marker_masks import VIEWS,pmf
from timing_transfer import groups
from external_readout import Choice,fit
from appliance_eeg import idx,interval
from script_transfer import adjust

OUT=BASE/'s395out'


def raw(g):
    files=[p for p in sorted(VIEWS.glob(g+'-??/receipt.csv')) if not p.parent.name.endswith('-00')]
    pool=[(f.parent,u)for f in files for u in pd.read_csv(f).itertuples()]
    pos=Counter()
    assert len({u.sha256 for p,u in pool})==len(pool)
    for p,u in sorted(pool,key=lambda t:t[1].source):
        if g=='EP':
            v=re.fullmatch(r'subject(\d+)/session(\d+)/[^/]+\.mat',u.source)
            person,session=map(int,v.groups());kind=g
            seq=pos[kind,person,session]
            pos[kind,person,session]+=1
            ordinal=((session-1)%2)*6+seq
            assert seq<6 and 1<=session<=4
        else:
            v=re.fullmatch(r'Subject_(\d+)_(FF|Inv)([123])\.dat',u.source)
            person=int(v[1]);kind=g+'_'+v[2];session=int(v[3])
            ordinal=0
        tag=p/('%03d'%u.index)
        with np.load(str(tag)+'-s.npz')as s:
            t,M,trial,rate=[s[x]for x in ('tick','mask','trial','rate')]
        with np.load(str(tag)+'-x.npz')as e:
            X,ok=e['x'].astype(float),e['supported']
        with np.load(str(tag)+'-y.npz')as a:
            y,flags,status=a['cue'],a['flags'],a['status']
        assert len(t)==len(X)==len(M)==len(flags)==len(ok)and np.isfinite(X[ok]).all()
        if g=='EP':assert len(y)==1
        for j,valid in enumerate(status):
            a=trial==j
            if valid=='usable':assert np.array_equal(M[a,y[j]],flags[a])
            meta=dict(source=g,tag=kind,person=person,session=session,stage=int(session>2),
                number=ordinal+j if session>2 or g=='EP'else (session-1)*len(y)+j,trial=j,file=u.sha256,
                pilot=int(u.pilot),cue=y[j],status=valid,rate=int(rate))
            yield meta,t[a],M[a].astype(bool),X[a],ok[a]


def prefix(ids,k,ok):
    n=0
    for i in range(0,len(ids)-k+1,k):
        if np.unique(ids[i:i+k]).size!=k or not ok[i:i+k].all():break
        n+=k
    return n


def first_axis(A):
    a=A[0]
    if a.sum()==1:return a.astype(float)
    for row in A[1:]:
        if (row&a).sum()==1:return (row&a).astype(float)
    return np.zeros(A.shape[1])


def balanced(ids,k,ok):
    n=np.argmax(~ok) if not ok.all() else len(ids)
    for i in range(n//k,0,-1):
        if np.all(np.bincount(ids[:i*k],minlength=k)==i):return i*k
    return 0


def source(g,drop=False):
    cases=defaultdict(list);audit=[];schedules=[];truth=[]
    for m,t,A,X,ok in raw(g):
        u,table=groups(A);k=len(table)
        nc=A.shape[1]
        r=prefix(u,k,ok)
        p=balanced(u,k,ok)
        z=dict(**m,k=k,nc=nc,events=len(t),supported=int(ok.sum()),complete=r,balanced=p,
               first_set=int(len(t)>=k and len(set(u[:k]))==k),
               first_five=int(r>=5*k),increasing=int((np.diff(t)>0).all()),
               isi=np.median(np.diff(t))/m['rate']if len(t)>1 else np.nan)
        audit.append(z)
        if m['status']!='usable' or (drop and m['pilot']):continue
        assert 0<=m['cue']<nc and len(A)
        y=m['cue']
        for key,sc in [('first',A[0].astype(float)),('first_axis',first_axis(A)),
                       ('frequency',A.sum(0).astype(float))]+[
                    ('pass%d'%(j+1),A[k*j].astype(float))for j in (1,2) if len(A)>k*j]:
            q=pmf(sc)
            schedules.append(dict(**m,model=key,accuracy=q[y],chance=1/nc,first_contains=A[0,y],
                first_fraction=A[0].mean(),ties=(q>0).sum(),**{'p%d'%j:v for j,v in enumerate(q)}))
        if g=='EP'and len(u)>=k:
            rem=set(range(k))-set(u[1:k])
            if len(rem)==1:
                q=np.eye(k)[min(rem)]
                schedules.append(dict(**m,model='complement',accuracy=q[y],chance=1/nc,first_contains=A[0,y],
                   first_fraction=A[0].mean(),ties=1,**{'p%d'%j:v for j,v in enumerate(q)}))
        def cols(B):
            return (B-B.mean(2,keepdims=True)).reshape(len(B),-1)
        row=dict(**m,ids=tuple(u),same=int(u[0]==u[-1]))
        truth.append(row)
        for b,ix in [('all',ok),('balanced',np.arange(len(A))<p),('one',np.arange(len(A))<k),
                          ('five',np.arange(len(A))<5*k)]:
            if (b=='one' and r<k)or(b=='five'and r<5*k):continue
            if not ix.any()or not ok[ix].all()or np.any(A[ix].sum(0)==0):continue
            ex=Choice(m['person'],m['stage'],m['number'],cols(X[ix,4:]),cols(X[ix,:4]),A[ix],int(y))
            cases[m['tag'],b].append((ex,m))
    T=pd.DataFrame(truth)
    assert not T.duplicated(['tag','person','stage','number']).any()
    reuse=[]
    for (tag,stage),z in T.groupby(['tag','stage']):
        for v in z.itertuples():
            other=z[z.person!=v.person]
            cond=other[other.number==v.number]
            rep=other[other['ids'].apply(lambda x:x==v.ids)]
            def prob(r):
                q=pmf(np.bincount(r.cue,minlength=6 if g=='EP'else 36))
                return q[v.cue]
            reuse.append(dict(tag=tag,stage=stage,person=v.person,number=v.number,
                   common=len(rep)>0,exact_other=int(len(rep)>0 and rep.cue.ne(v.cue).any()),
                   order=prob(rep),ordinal=prob(cond),seen=len(cond)>0))
    out=[];splits=[]
    for (tag,budget),items in cases.items():
        for person in sorted({u.person for u,m in items}):
            train=[u for u,m in items if u.person==person and not u.stage]
            test=[u for u,m in items if u.person==person and u.stage]
            meta=[m for u,m in items if u.person==person and u.stage]
            splits.append(dict(tag=tag,budget=budget,person=person,train=len(train),test=len(test),
                               usable=int(len(train)>=2 and len(test)>0)))
            if len(train)<2 or not test:continue
            scores,w=fit(train,test)
            for j,(u,m) in enumerate(zip(test,meta)):
                D={a:v[j]for a,v in scores.items()}
                D['first']=u.A[0].astype(float)
                D['first_axis']=first_axis(u.A)
                for name,value in D.items():
                    q=pmf(value)
                    out.append(dict(**m,budget=budget,model=name,prefix=w,events=len(u.A),sequence=u.schedule,
                           accuracy=q[u.y],chance=1/len(q),ties=(q>0).sum(),**{'p%d'%j:v for j,v in enumerate(q)}))
    OUT.mkdir(exist_ok=True)
    if drop:
        pd.DataFrame(out).to_csv(OUT/(g+'_nopilot.csv'),index=False)
        return
    for name,d in [('accuracy',out),('reuse',reuse),('audit',audit),('split',splits),('physical',schedules)]:
        pd.DataFrame(d).to_csv(OUT/(g+'_'+name+'.csv'),index=False)
    print(g,len(audit),len(out))

def shifted(z,k,seed=395):
    rng=np.random.default_rng(seed)
    observed=[];base=[];perm=[]
    for who,v in z.groupby('person'):
        w=v.sort_values('number')
        y=w.cue.to_numpy(int)
        i=np.arange(len(y))
        proba=w[['p'+str(j) for j in range(k)]].to_numpy()
        assert np.allclose(proba.sum(1),1)
        null=proba[i,y[(i[:,None]+i)%len(y)]].mean(1)
        assert np.allclose(null[0],v.accuracy.mean())
        observed.append(null[0]);base.append(null.mean());perm.append(null[rng.integers(len(null),size=10000)])
    p=(1+int((np.mean(perm,axis=0)>=np.mean(observed)-1.e-10).sum()))/10001
    return dict(**interval(np.array(observed),idx('g',['g']*len(perm),seed=seed)),shifted=np.mean(base),
             lift=np.mean(observed)-np.mean(base),p=p)


def summary(groupset):
    acc=[];cov=[];scheme=[];pairs=[];transfer=[];splits=[];record=[]
    for g in groupset:
        k=6 if g=='EP'else 36
        def frame(what):return pd.read_csv(OUT/(g+'_'+what+'.csv'))
        a=frame('audit')
        expected={'EP':192,'SP':60}[g]
        assert a.file.nunique()==expected
        for (tag,stage),z in a.groupby(['tag','stage']):
            cov.append(dict(tag=tag,stage=stage,subjects=z.person.nunique(),files=z.file.nunique(),
                commands=len(z),eligible=z.status.eq('usable').sum(),events=z.events.sum(),
                supported=z.supported.sum(),permutation=z.first_set.sum(),permutation5=z.first_five.sum(),
                balanced_events=z.balanced.sum(),balanced=(z.balanced>0).sum(),all_perm_supported=(z.complete==z.events).sum(),
                median_isi_seconds=z.isi.median(),increasing=z.increasing.sum(),pilot=z.pilot.sum()))
        for (tag,stage),z in frame('reuse').groupby(['tag','stage']):
            transfer.append(dict(tag=tag,stage=stage,subjects=z.person.nunique(),blocks=len(z),
                exact_support=z.common.sum(),other_label=z.exact_other.sum(),other_number_available=z.seen.sum(),
                exact_uniform=z.groupby('person').order.mean().mean(),ordinal=z.groupby('person').ordinal.mean().mean()))
        for (tag,b),z in frame('split').groupby(['tag','budget']):
            splits.append(dict(tag=tag,budget=b,subjects=z.person.nunique(),matched=z.usable.sum(),train=z.train.sum(),test=z.test.sum(),
                               used=(z.usable*z.test).sum()))
        for (tag,stage,m),z in frame('physical').groupby(['tag','stage','model']):
            scheme.append(dict(tag=tag,stage=stage,model=m,persons=z.person.nunique(),blocks=len(z),
                first_in_set=z.first_contains.mean(),first_set_chance=z.first_fraction.mean(),chance=1/k,
                micro=z.accuracy.mean(),total=z.accuracy.sum(),**shifted(z,k)))
        d=frame('accuracy')
        for (tag,b),z in d.groupby(['tag','budget']):
            for name,v in z.groupby('model'):
                acc.append(dict(tag=tag,budget=b,model=name,persons=v.person.nunique(),blocks=len(v),
                  events=v.events.sum(),micro=v.accuracy.mean(),chance=1/k,ties=v.ties.mean(),
                  **shifted(v,k)))
            w=z.pivot_table(index='person',columns='model',values='accuracy')
            for s,t in [('joint','eeg'),('joint','sym_joint'),('order','prior'),('eeg','pre'),('eeg','first')]:
                pairs.append(dict(tag=tag,budget=b,contrast=s+'_minus_'+t,people=len(w),
                    **interval((w[s]-w[t]).to_numpy(),idx(tag,[tag]*len(w),seed=395))))
        for kind,h in [('without_pilot_file',frame('nopilot')),('without_pilot_person',d[~d.person.isin(a.person[a.pilot==1])])]:
            for (tag,m),z in h[h.budget=='all'].groupby(['tag','model']):
                record.append(dict(tag=tag,model=m,subset=kind,subjects=z.person.nunique(),
                     commands=len(z),**shifted(z,k)))
    for z in [acc,scheme]:
        for v,w in zip(z,adjust([a['p']for a in z])):v['holm']=w
    for key,v in [('accuracy',acc),('control',scheme),('coverage',cov),('split',splits),('paired',pairs),
                   ('reuse',transfer),('pilot',record)]:tab(395,key,v)
    print(pd.DataFrame(acc).query("budget=='all'").pivot(index='tag',columns='model',values='estimate').round(4).to_string())
    print(pd.DataFrame(scheme).query("stage==1")[['tag','model','blocks','total','estimate','shifted','holm']].round(4).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:
            source(g)
            source(g,drop=True)
