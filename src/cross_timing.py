"""S412. Signed-lag timing transfer across P300 releases.

An observer gets only the centered candidate x lag matrix. Load evaluation
target membership separately, after order fits. No prescribed order is assumed.
"""
import hashlib,sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp,softmax
from scipy.linalg import solve
from scipy.interpolate import interp1d
from first_order import BASE,LCD,tab
from held_appliance import pool
from noise_pretraining import features,aggregate,weights,argprob,newton
from appliance_eeg import idx,interval

HOME=BASE/'s412features'
OUT=BASE/'s412out'


def lee(name):
    HOME.mkdir(exist_ok=True)
    frames,people,_,fold=pool(name)
    R=[]
    previous=pd.concat([pd.read_csv(BASE/'s390out'/(g+'.csv'))for g in sorted({f.g for f in frames})])
    score=previous.set_index(['key','view','shift']).sort_index()
    assert score.index.is_unique
    for j,f in enumerate(frames):
        with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as a:S=a['sums'].astype(float)
        rng=np.random.default_rng(3900+int.from_bytes(hashlib.sha256(f.stream.encode()).digest()[:4],'big'))
        t=np.asarray(f.ticks)-f.ticks[0]
        u=np.asarray(f.digits)-1
        white=aggregate(rng.standard_normal((400+t[-1],31)),t,u)
        phase=np.stack([np.roll(a,rng.integers(len(a)),axis=0)for a in S])
        first,_=weights(f.k)
        for view,x in [('real',S),('shift',phase),('noise',white)]:
            X=features(x)[0]
            ref=score.loc[(f.stream,'recorded_clock_noise'if view=='noise'else 'real',int(view=='shift'))]
            r=ref[['raw%d'%i for i in range(f.k)]].to_numpy(float)
            assert max(abs(X@first-r))<1.e-8
            R.append(dict(person=people[j],trial=j,view=view,X=X,first=u[0],last=u[-1],
                     evaluation_mask=np.eye(f.k,dtype=int)[f.cue-1]))
    np.savez_compressed(HOME/(name+'.npz'),**{k:np.stack([r[k]for r in R])for k in R[0]})
    print('S390 parity',name,len(frames),flush=True)


def read(name,include_masks=False):
    files=[HOME/(name+'.npz')]
    if name in ['SP','EP']:
        files=sorted(p for p in HOME.glob(name+'-*.npz')if not p.name.startswith(name+'-00'))
        assert len(files)==(192 if name=='EP'else 60)
    parts=[]
    fields=['X','first','person','trial','view','last']+(['evaluation_mask']if include_masks else [])
    n_all=0
    for path in files:
        if name in ['SP','EP']:
            old=pd.read_csv(BASE/'s391out'/(path.stem+'.csv'))
            n_all+=old['view'].isin(['real','unsupported']).sum()
        with np.load(path)as a:
            if not a.files:
                assert name in ['SP','EP']and (old['view']=='unsupported').all()
                continue
            z={key:a[key]for key in fields}
        X=z['X'];assert X.ndim==3
        if name in ['SP','EP']:
            q=old[old['view']!='unsupported']
            assert np.array_equal(z['view'],q['view']) and np.array_equal(z['trial'],q['trial'])
            assert np.array_equal(z['person'],q['person'])
            w,_=weights(6)
            prob=np.stack([argprob(x)for x in X@w])
            assert np.allclose(prob[np.arange(len(q)),z['first']],q['first'].to_numpy())
        if X.shape[-1]!=257:
            z['X']=interp1d(np.linspace(-2,2,X.shape[-1]),X,axis=-1)(np.linspace(-2,2,257))
        assert np.max(abs(z['X'].mean(1)))<1.e-9
        parts.append(z)
    a={key:np.concatenate([z[key]for z in parts])for key in fields}
    for view in ('shift','noise'):
        for field in ['first','last','person','trial']:
            assert np.array_equal(a[field][a['view']=='real'],a[field][a['view']==view])
    if not n_all:n_all=(a['view']=='real').sum()
    return a,n_all


def fit(arrays):
    """One observation per choice irrespective of candidate count, unit L2."""
    s=np.sqrt(sum((X*X).sum()for X,y in arrays)/sum(X.size for X,y in arrays))
    assert s>0
    data=[(X/s,y)for X,y in arrays]
    d=257
    t=sum(X[np.arange(len(y)),y].sum(0)for X,y in data)
    def obj(w):
        return sum(logsumexp(X@w,axis=1).sum() for X,y in data)-t@w+.5*w@w
    w=np.zeros(d)
    for step in range(100):
        g=w-t
        A=np.eye(d)
        for X,y in data:
            f=X.reshape(-1,d)
            p=softmax(X@w,axis=1)
            m=np.einsum('nk,nkd->nd',p,X)
            g+=m.sum(0)
            A+=(f.T*p.ravel())@f-m.T@m
        if np.linalg.norm(g)<1.e-5:
            if len(data)==1:
                assert np.allclose(w,newton(*data[0]),atol=1.e-6)
            return w/s,dict(steps=step,grad=np.linalg.norm(g),scale=s,n=sum(len(y)for X,y in data))
        z=solve(A,g,assume_a='pos')
        q=1.
        v=obj(w)
        while obj(w-q*z)>v-.01*q*(g@z)+1.e-9:
            q*=.5
            if q<1.e-12:raise ArithmeticError
        w-=q*z
    raise ArithmeticError


def train():
    OUT.mkdir(exist_ok=True)
    data={};res=[]
    for name in ('SP','EP','BS','LCD'):
        a,_=read(name)
        ix=a['view']=='real'
        data[name]=a['X'][ix],a['first'][ix]
    for sources in [['SP'],['EP'],['BS'],['LCD'],['EP','SP'],['LCD','BS']]:
        w,meta=fit([data[v]for v in sources])
        label='+'.join(sources)
        res.append(dict(source=label,**meta,weight_norm=np.linalg.norm(w),odd_norm=np.linalg.norm((w-w[::-1])/2)))
        np.savez(OUT/(label+'.npz'),w=w)
    tab(412,'fits',res)

def evaluate():
    coverage=[];output=[];effects=[]
    for target in ['EP','SP','LCD','BS']:
        a,n=read(target,include_masks=True)
        P=a['person'].astype(str)
        k=a['X'].shape[1]
        root=a['view']=='real'
        has=(a['evaluation_mask']>=0).all(1)
        coverage.append(dict(target=target,people=len(set(P)),k=k,all_blocks=n,eligible=root.sum(),
             with_command=int((has&root).sum()),first_eq_last=int((root&(a['first']==a['last'])).sum())))
        for source in ['EP','SP','BS','LCD','EP+SP','LCD+BS']:
            if target in source.split('+'):continue
            with np.load(OUT/(source+'.npz'))as z:w=z['w']
            raw=a['X']@w
            backwards=a['X']@w[::-1]
            odd=.5*(raw-backwards)
            v=np.arange(len(P))
            mask=np.where(has[:,None],a['evaluation_mask'].astype(float),np.nan)
            first=a['first'];last=a['last']
            def pick(logit):return np.stack([argprob(x)for x in logit])
            r=pick(raw);b=pick(backwards);o=pick(odd)
            d=pd.DataFrame(dict(person=P,view=a['view'],trial=a['trial'],family=[v[:2] for v in P]if target=='LCD'else target,
             first=r[v,first],opposite_first=b[v,first],last=b[v,last],opposite_last=r[v,last],
             odd_first=o[v,first],odd_last=pick(-odd)[v,last],odd_margin=odd[v,first]-odd[v,last],
             command=(r*mask).sum(1),odd_command=(o*mask).sum(1),
             actual_contains=mask[v,first],last_contains=mask[v,last],chance=np.full(len(P),1/k),
             command_chance=mask.mean(1)))
            d['command_minus_chance']=d.command-d.command_chance
            d['first_minus_chance']=d['first']-1/k
            d.to_csv(OUT/(source+'-to-'+target+'.csv'),index=False)
            cols=list(d.columns[4:])
            byview=d.groupby(['family','person','view'])[cols].mean()
            for stat in cols:
                h=byview[stat].unstack().dropna()
                meta=dict(source=source,target=target,stat=stat,k=k,people=len(h),blocks=d.loc[root,stat].count())
                if not len(h):continue
                ix=idx(target,h.index.get_level_values('family'),seed=412)
                for view in ('real','shift','noise'):
                    output.append(dict(**meta,view=view,**interval(h[view].to_numpy(),ix)))
                for bview in ('real','noise'):
                    diff=h[bview]-h['shift']
                    effects.append(dict(**meta,contrast=bview+'_minus_shift',**interval(diff.to_numpy(),ix)))
    tab(412,'coverage',coverage);tab(412,'observed',output);tab(412,'changes',effects)
    print(pd.DataFrame(output).query("view=='real' and stat in ['first','last','odd_first','command','actual_contains']").pivot(
        index=['source','target'],columns='stat',values='estimate').round(4).to_string(),flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='train':train()
        elif job=='summary':evaluate()
        else:lee(job)
