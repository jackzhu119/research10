"""S478. Transfer the same blind waveform rule to both physical task designs."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import oas

from first_order import BASE,ROOT,tab
from single_response import data,signal,CORE,VIS
from single_test import ground,target
from assignment_audit import constraints,options,votes,certify,credit
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust
from rotation_decomposition import save

OUT=BASE/'s478out'
NAMES={CORE:'CORE',VIS:'PURSUE'}
SUBSETS=['two','all']


def waveform(x):
    z=signal(x)
    r=np.sqrt(np.mean(z*z))
    if not np.isfinite(r) or r<=0:raise ValueError('bad waveform scale')
    return z/r


def learn(source):
    truth=ground(BASE,source)
    X={'pre':[],'post':[]}
    classes=[]
    for name,a in data(BASE,source):
        _,v=truth[name]
        if len(v) not in (200,210):continue
        y=target(a,v)
        classes.append((a['letters']==y[:,None]).ravel())
        for era in X:X[era].append(waveform(a[era]))
    assert len(classes)==(40 if source==CORE else 264)
    y=np.concatenate(classes)
    assert 5*y.sum()==len(y)
    D={}
    for era,v in X.items():
        z=np.vstack(v)
        mu=np.stack([z[y==k].mean(0)for k in [False,True]])
        cov,shrinkage=oas(z-mu[y.astype(int)],assume_centered=True)
        w=np.linalg.solve(cov,mu[1]-mu[0])
        D[era]=w/np.linalg.norm(w)
        D[era+'_shrinkage']=np.array(shrinkage)
    D['participants']=len(classes)
    return D


def means(logits,letters,m):
    x=np.asarray(logits).reshape(letters.shape)
    out=[]
    for z,code in zip(x,letters):
        rows=[z[code==j]for j in range(5)]
        if min(map(len,rows))<2:raise ValueError('two-repetition design unsupported')
        out.append([q[:m].mean()for q in rows])
    return np.array(out)


def allowed_and_scores(letters,event,baseline):
    n=len(letters)
    count=np.array([np.bincount(c,minlength=5)for c in letters])
    mask=constraints(count,8)
    cert=certify(count,8)
    _,basis=options(n,5)
    state={}
    for kind,m in [('two',2),('all',None)]:
        u=means(event,letters,m)
        v=means(baseline,letters,m)
        r=votes(u,mask,True)
        early=votes(v,mask)
        r.update(pre=early['neural'],joint_pre=early['joint'])
        np.testing.assert_allclose(np.tensordot(r['placebo_neural'],basis,axes=1),.2,rtol=0,atol=1.e-11)
        if mask.all():
            np.testing.assert_array_equal(r['neural'],r['joint'])
            np.testing.assert_allclose(r['placebo_neural'],r['placebo_joint'])
        for key,q in r.items():state[kind+'_'+key]=q
    return count,cert,state


def blind(destination):
    """Read only opposite-release truth. Test arrays lack target and event codes."""
    assert destination in NAMES
    train=CORE if destination==VIS else VIS
    fit=learn(train)
    label=NAMES[destination]
    save(OUT/(label+'_training.npz'),**fit)
    certs=[]
    outputs={}
    digest=hashlib.sha256()
    for j,(key,a) in enumerate(data(BASE,destination)):
        if set(a)!={'rows','pre','post','letters'}:raise ValueError('input boundary')
        logits=waveform(a['post'])@fit['post']
        early=waveform(a['pre'])@fit['pre']
        counts,cert,values=allowed_and_scores(a['letters'],logits,early)
        values.update(count=counts,rows=a['rows'],letters=a['letters'],
                      logits=logits,early=early,subject=np.asarray(key))
        for name,x in sorted(values.items()):
            outputs[str(j)+'_'+name]=x
            digest.update(name.encode()+x.tobytes())
        certs.append(dict(subject=key,**cert))
    save(OUT/(label+'_blind.npz'),**outputs)
    pd.DataFrame(certs).to_csv(OUT/(label+'_cert.csv'),index=False)
    return dict(task=label,source=NAMES[train],training_people=fit['participants'],
                records=len(certs),blocks=sum(z['blocks']for z in certs),
                post_shrinkage=fit['post_shrinkage'].item(),pre_shrinkage=fit['pre_shrinkage'].item(),
                prediction_digest=digest.hexdigest())


def evaluated(k):
    truth=ground(BASE,k)
    label=NAMES[k]
    cert=pd.read_csv(OUT/(label+'_cert.csv')).set_index('subject')
    with np.load(OUT/(label+'_blind.npz'),allow_pickle=False)as z:
        store=dict(z)
    out=[]
    for j,key in enumerate(cert.index):
        t=cert.loc[key]
        prefix=str(j)+'_'
        q={name[len(prefix):]:v for name,v in store.items()if name.startswith(prefix)}
        assert str(q['subject'])==key
        _,v=truth[key]
        y=target(q,v)
        sample='nominal' if len(v) in (200,210) else 'incomplete'
        if sample=='nominal':assert len(y)==5
        assert np.all(q['count'][np.arange(len(y)),y]==8)
        for subset in SUBSETS:
            for method in ['count','neural','joint','placebo_neural','placebo_joint','pre','joint_pre']:
                prob=q[subset+'_'+method]
                blocks,full=credit(prob,y,5)
                if method=='count':assert t.uniform_worst-1.e-10<=blocks<=t.uniform_best+1.e-10
                if method in ['joint','joint_pre','placebo_joint']:
                    assert t.min_any_feasible-1.e-10<=blocks
                if method=='placebo_neural':assert abs(blocks-.2)<1.e-11
                out.append(dict(person=key,task=label,sample=sample,subset=subset,blocks=len(y),
                              method=method,acc=blocks,complete=full))
    assert len(cert)==len(truth)
    return pd.DataFrame(out)


def summarize(records):
    rows=[];deltas=[];main=[];qa=[]
    for (task,part),t in records.groupby(['task','sample']):
        cert=pd.read_csv(OUT/(task+'_cert.csv')).set_index('subject').loc[sorted(set(t.person))]
        n=len(cert)
        I=idx(task,[0]*n,seed=478)
        meta=dict(task=task,sample=part,people=n,blocks=int(cert.blocks.sum()))
        qa.append(dict(**meta,forced=int(cert.forced.sum()),median_paths=cert.paths.median(),
                    unique=(cert.paths==1).sum(),uniform_worst=cert.uniform_worst.mean(),
                    uniform_best=cert.uniform_best.mean(),min_any_feasible=cert.min_any_feasible.mean()))
        for subset,d in t.groupby('subset'):
            for metric in ['acc','complete']:
                b=d.pivot(index='person',columns='method',values=metric)
                assert len(b)==n and b.notna().all().all()
                b['uniform']=.2 if metric=='acc' else 1./np.array([len(options(int(k),5)[0])for k in cert.blocks])
                z=dict(**meta,subset=subset,metric=metric)
                for name,val in b.items():
                    rows.append(dict(**z,method=name,**interval(val.to_numpy(),I)))
                for left,right in [('count','uniform'),('joint','neural'),('neural','uniform'),('neural','pre'),
                    ('joint','count'),('joint','placebo_joint'),('placebo_joint','placebo_neural')]:
                    x=(b[left]-b[right]).to_numpy()
                    pos,neg,p=sign_test(x)
                    rec=dict(**z,left=left,right=right,pos=pos,neg=neg,p=p,**interval(x,I))
                    deltas.append(rec)
                    if part=='nominal' and metric=='acc' and subset=='two':
                        if (task,left,right) in [('CORE','count','uniform'),('CORE','joint','neural'),
                              ('PURSUE','neural','uniform'),('PURSUE','neural','pre')]:main.append(rec.copy())
    assert len(main)==4
    for r,p in zip(main,adjust([x['p'] for x in main])):r.update(holm=p)
    for name,x in [('scores',rows),('contrasts',deltas),('primary',main),('audit',qa)]:tab(478,name,x)
    print(pd.DataFrame(main).round(5).to_string(index=False))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    if sys.argv[1]=='blind':
        tab(478,'inputs',[blind(k)for k in [CORE,VIS]])
    elif sys.argv[1]=='evaluate':
        d=pd.concat([evaluated(k)for k in [CORE,VIS]],ignore_index=True)
        d.to_csv(OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        summarize(d)
    else:raise ValueError('stage')
