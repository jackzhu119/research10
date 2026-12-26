"""S420. A common 100-sample representation with a known interpolation operator."""
import sys,time,hashlib,re
from pathlib import Path
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from phase_replay import incidence
from schedule_transport import zero_mean,inverse,transform
from noise_pretraining import D,features,weights,aggregate
from bag_boundary import argprob,preprocess
from timing_transfer import translated
from appliance_eeg import idx,interval,hit,regularized_direction
from rotation_decomposition import save
from held_appliance import pool

OUT=BASE/'s420out'
HOME=BASE/'s420features'


def gram(P,k):
    # Block basis change to avoid multiplying by the full Kronecker matrix.
    Q=zero_mean(100)
    R=(P@P.T).toarray().reshape(k,100,k,100).transpose(0,2,1,3)
    C=Q@R@Q.T
    return C.transpose(0,2,1,3).reshape(k*99,k*99)


def receipt(g):
    rows=[]
    for file in sorted((BASE/'s380views').glob(g+'-??/receipt.csv')):
        if file.parent.name.endswith('-00'):continue
        for r in pd.read_csv(file).itertuples():
            key=file.parent.name+'-%03d'%r.index
            if g=='SP':
                a=re.search(r'Subject_(\d+)_(FF|Inv)([123])\.dat',r.source)
                person=int(a[1]);tag='SP_'+a[2];session=int(a[3])
            else:
                a=re.search(r'subject(\d+)/session(\d+)/',r.source)
                person=int(a[1]);tag=g;session=int(a[2])
            rows.append((key,tag,person,session))
    return rows


def external(g):
    for key,tag,person,session in receipt(g):
        with np.load(BASE/'s420input'/(key+'.npz'))as a:d=dict(a)
        if not d:continue
        with np.load(BASE/'s412features'/(key+'.npz'))as a:r=dict(a)
        assert np.array_equal(r['trial'][::3],d['trial'])
        for j,n in enumerate(d['n']):
            tr=d['trial'][j]
            meta=dict(tag=tag,person=g+str(person),stage=int(session>2),fold=-1,source_key=key,trial=tr,
               first=r['first'][3*j],last=r['last'][3*j],key=key+'-'+str(tr))
            yield meta,d['t'][j,:n],d['u'][j,:n],d['step'][j],d['x'][j],r['evaluation_mask'][3*j]


def native(g):
    frames,p,y,fold=pool(g)
    for j,f in enumerate(frames):
        k=f.k
        t=np.array(f.ticks)-f.ticks[0];u=np.array(f.digits)-1
        with np.load(BASE/'s383features'/f.g/(f.stream+'.npz'))as a:real=a['sums'].astype(float)
        rng=np.random.default_rng(3900+int.from_bytes(hashlib.sha256(f.stream.encode()).digest()[:4],'big'))
        R=rng.standard_normal((400+t[-1],31))
        noise=aggregate(R,t,u)
        z=np.stack([real,noise]).reshape(2,k,100,4,31).mean(3)/np.sqrt(len(t)/k)
        P=incidence(t,u,1.,k)
        np.testing.assert_allclose((P[:,:len(R)]@R).reshape(k,100,31),z[1],atol=1.e-10,rtol=1.e-10)
        meta=dict(tag=f.g,person=p[j],stage=1,fold=fold[j],source_key=f.stream,trial=j,first=u[0],last=u[-1],
                  key=f.g+'-'+str(j))
        yield meta,t,u,1.,z,np.eye(k,dtype=int)[y[j]]


def endpoint(x):
    k=len(x)
    issued=np.repeat(x,4,axis=1)
    if k in D:
        a,_=features(issued)
        w,v=weights(k)
        first=argprob(a@w);last=argprob(a@v);odd=a@(.5*(w-w[::-1]))
    else:
        first,last,_,odd,_,_=translated(issued)
    return first,last,argprob(odd)


def potential(x):
    # Average each consecutive group of five pooled time points into a bin.
    a=preprocess(x)
    k,t,c=a.shape
    z=a.reshape(k,20,5,c).mean(2).reshape(k,-1)
    return z/np.sqrt(np.mean(z*z))


def run(g):
    frames=external(g) if g in ('EP','SP')else native(g)
    root=HOME/g
    root.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    n=0
    for i,(m,t,u,step,X,mask)in enumerate(frames):
        path=root/(m['key']+'.npz')
        n+=1
        if path.exists():continue
        k=X.shape[1]
        assert m['first']==u[0] and m['last']==u[-1] and len(mask)==k
        P=incidence(t,u,step,k)
        W,rec=inverse(gram(P,k))
        d=dict(**m,**rec,k=k,n=len(u),valid=int(W is not None),mask=mask)
        def evaluate(name,Y):
            p,q,o=endpoint(Y)
            d[name+'__first']=p[u[0]];d[name+'__last']=q[u[-1]]
            d[name+'__odd']=o[u[0]]
            d[name+'__covered']=p@mask if np.min(mask)>=0 else np.nan
            d[name+'__odd_covered']=o@mask if np.min(mask)>=0 else np.nan
        for j,key in enumerate(['real','noise']):evaluate(key+'_pooled',X[j])
        if W:
            b=transform(np.concatenate([X[0],X[1],np.roll(X[0],1,axis=0),np.roll(X[1],1,axis=0)],axis=2),W)
            r,z,wr,wz=np.split(b,4,axis=2)
            evaluate('real_after',r);evaluate('noise_after',z)
            evaluate('real_wrong',np.roll(wr,-1,axis=0));evaluate('noise_wrong',np.roll(wz,-1,axis=0))
            d['features']=np.stack([potential(x)for x in [X[0],r,X[1],z]]).astype('float32')
        save(path,**d)
        if i%200==0:print(g,i,'rank',rec['rank'],rec['dimension'],round(time.monotonic()-t0,1),flush=True)
    assert n==dict(EP=192,SP=602,LCD=1796,BS=420)[g],n
    print(g,n,'complete',flush=True)


def read(g):
    result=[];X=[];Y=[]
    for path in sorted((HOME/g).glob('*.npz')):
        with np.load(path)as a:
            fields=dict(a)
        mask=fields.pop('mask')
        use=bool(fields['valid']and np.min(mask)>=0)
        x=fields.pop('features',None)
        record={k:v.item()for k,v in fields.items()}
        record['q']=len(X)if use else -1
        record['mask_chance']=np.mean(mask)if use else np.nan
        record['chance']=1/len(mask)
        if use:
            X.append(x)
            Y.append(mask)
        result.append(record)
    assert len(result)==dict(EP=192,SP=602,LCD=1796,BS=420)[g]
    h=pd.DataFrame(result)
    if not X:return h
    features=np.stack(X).astype(float);mask=np.stack(Y).astype(int)
    for tag in (['SP_FF','SP_Inv']if g=='SP'else[g]):
        part=h[h.q>=0]
        if g=='SP':part=part[part.tag==tag]
        field=part.person if g in ('EP','SP')else part.fold
        for i in field.unique():
            if g in ('EP','SP'):
                tr=part[(field==i)&(part.stage==0)]
                test=part[(field==i)&(part.stage==1)]
            else:
                tr=part[field!=i]
                test=part[field==i]
                assert not(set(tr.person)&set(test.person))
            if tr.empty or test.empty:continue
            a,b=tr.q.to_numpy(int),test.q.to_numpy(int)
            assert not set(a)&set(b)
            for f,j in [(0,0),(0,1),(1,1),(1,0),(0,2),(1,3)]:
                w=regularized_direction(features[a,f],mask[a])
                score=features[b,j]@w
                if g=='SP':
                    assert (mask[b,:6].sum(1)==1).all()and(mask[b,6:].sum(1)==1).all()
                    val=hit(score[:,:6],mask[b,:6].argmax(1))*hit(score[:,6:],mask[b,6:].argmax(1))
                else:val=hit(score,mask[b].argmax(1))
                h.loc[test.index,'fit%d_eval%d'%(f,j)]=val
    return h

def summary(gs):
    OUT.mkdir(exist_ok=True)
    coverage=[];reads=[];effects=[]
    for g in gs:
        h=read(g)
        h.to_csv(OUT/(g+'.csv'),index=False)
        for label in ([*LCD,'LCD']if g=='LCD'else['SP_FF','SP_Inv','SP']if g=='SP'else[g]):
            z=h if label==g else h[h.tag==label]
            good=z[z.valid==1]
            meta=dict(g=label,subjects=z.person.nunique(),n=len(z),rank_ok=len(good))
            coverage.append(dict(**meta,minimum_rank=z['rank'].min(),dimension=z.dimension.max(),min_eigen=z.minimum.min(),
               maximum_condition=good.condition.max()if len(good)else np.nan,
               max_residual=good.residual.max()if len(good)else np.nan,nominal_groups=z.k.iloc[0],eligible_mask=(good.q>=0).sum()))
            if not len(good):continue
            cols=[c for c in z if '__'in c or c.startswith('fit') or c in ['mask_chance','chance']]
            u=good.groupby(['tag','person'])[cols].mean()
            if g=='SP':
                # FF and Inv repeat the same people, also in the pooled summary.
                u=good.groupby('person')[cols].mean()
            for c in cols:
                d=u[c].dropna()
                if not len(d):continue
                I=idx(label,d.index.get_level_values('tag')if g=='LCD'else[label]*len(d),seed=420)
                b=dict(**meta,field=c,used=good[c].count(),people=len(d))
                reads.append(dict(**b,**interval(d.to_numpy(),I)))
                refs=[]
                if '_after__'in c:refs+=[c.replace('_after__','_'+m+'__')for m in ('pooled','wrong')]
                if c in ['fit1_eval1','fit0_eval1']:refs+=['fit0_eval0']
                if c=='fit1_eval1':refs+=['fit0_eval1']
                for ref in refs:
                    assert d.index.equals(u[ref].dropna().index)
                    effects.append(dict(**b,reference=ref,**interval((d-u[ref].dropna()).to_numpy(),I)))
    for k,d in [('coverage',coverage),('readouts',reads),('effects',effects)]:
        if d:tab(420,k,d)
    print(pd.DataFrame(coverage).round(5).to_string(index=False))
    if reads:print(pd.DataFrame(reads).query("field in ['real_pooled__first','real_after__first','noise_pooled__first','noise_after__first','fit0_eval0','fit1_eval1']").pivot(
        index='g',columns='field',values='estimate').round(4).to_string())


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:run(g)
