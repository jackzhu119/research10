"""S614-5. Keep both hand names. Accuracy is never an input to naming."""
import pandas as pd
import numpy as np
from hashlib import sha256
from meaning_blind import FILES,STORE,OUT,PANEL,SITES,bp,prepared,tag,BASE,ROOT,tab,digest
from rest_compare import read,assess,auc,holm
from rest_mdm import MOTOR
from tess_features import CHECK
from feedback_consistency import HERE

SAVE=BASE/'s615score'


def audit_units():
    r=pd.read_csv(ROOT/'results/S615/forecast.csv').set_index('cohort')
    f=STORE/'cases.csv'
    assert set(r.roster)=={digest(f)}
    cases=pd.read_csv(f)
    assert not cases.key.duplicated().any()
    for label,u in cases.groupby('cohort'):
        assert sha256(''.join(u.sha256).encode()).hexdigest()==r.loc[label,'digest']
    return cases


def signed(y,v):
    assert len(y)==v.shape[-1] and set(y)=={0,1}
    r=(v>0)
    a=.5*(r[...,y==1].mean(-1)+1-r[...,y==0].mean(-1))
    b=.5*(r[...,y==0].mean(-1)+1-r[...,y==1].mean(-1))
    np.testing.assert_allclose(a+b,1.,rtol=0,atol=1.e-13)
    return a,b


def truth(r):
    if r.cohort in PANEL:return read(r.key)[0]
    path=(FILES/'labels'if r.cohort=='offline'else CHECK/'d1')/(r.key+'.npz')
    with np.load(path)as w:return w['y'].astype(int)


def rosters():
    repeated=set(prepared(2).query('kind=="online"').person)
    m=pd.read_csv(BASE/'s614phys/course_match.csv')
    n=m[m.type=='gdf']
    assert n.verified.sum()==4 and n.exact_count.eq(1).all()
    exercise=set('d1-'+str(t).zfill(4)for t in n.matching_entry)
    w=prepared(1)
    participant=set(w[w.code.isin(exercise)].person)
    assert len(participant)==1 and len(repeated)==4
    return repeated,exercise,participant


def summarize(a,label):
    c=[]
    for key,g in a.groupby(['source','target','sample','period']):
        info=dict(zip(['source','target','sample','period'],key))
        trials=int(g.trials.sum())
        assert not g.i.duplicated().any()
        metrics=['ba','auc','course_ba','course_auc']if info['target']in ['online','offline']else ['ba','auc']
        for metric in metrics:
            e=assess(g[metric].values-.5,615)
            c.append(dict(**info,metric=metric,trials=trials,n=e['n'],mean=e['mean']+.5,lo=e['lo']+.5,hi=e['hi']+.5,
                  above=e['better'],below=e['worse'],tied=e['tied'],p_sign=e['p_sign']))
    z=pd.DataFrame(c)
    tab(615,label,z)
    return z


def transfer():
    q=audit_units()
    rest,reference,use=rosters()
    schema=pd.read_csv(HERE/'records1.csv').set_index('code').prediction
    groups=[]
    for (target,i),rows in q.groupby(['cohort','i']):
        boxes={}
        for r in rows.itertuples():
            f=OUT/(r.key+'.npz')
            assert r.sha256==digest(f)
            with np.load(f)as src:v={k:src[k]for k in src.files}
            y=truth(r)
            periods=['all']
            if target in ('offline','online'):
                if i not in rest:periods.append('no_returnees')
                if i not in rest|use:periods.append('no_course_or_returnees')
                if target=='online':
                    if r.key in reference:periods.append('exercise_runs')
                    periods.append('schema_'+schema[r.key])
            for k,score in v.items():
                labels=y
                if target=='offline'and k!='four':
                    with np.load(FILES/'views'/(r.key+'.npz'))as z:labels=y[z['ordered']]
                assert score.shape==(len(SITES),len(labels))
                for b in periods:boxes.setdefault((k,b),[]).append((score,labels))
        for (k,b),a in boxes.items():
            scores=np.concatenate([x[0]for x in a],axis=1)
            y=np.concatenate([x[1]for x in a])
            first,second=signed(y,scores)
            rank=auc(y,scores)
            np.testing.assert_allclose(rank+auc(1-y,scores),1.,atol=1.e-14)
            for j,src in enumerate(SITES):
                if target==src:continue
                groups.append(dict(source=src,target=target,sample=b,period=k,i=i,trials=len(y),
                         ba=first[j],course_ba=second[j],auc=rank[j],course_auc=1-rank[j]))
    a=pd.DataFrame(groups)
    a.to_csv(SAVE/'transfer.csv',index=False)
    z=summarize(a,'transfer')
    show=z[(z.metric=='ba')&(z['sample']=='all')].copy()
    show['test']=show.target+'_'+show.period
    print(show.pivot(index='test',columns='source',values='mean').round(4).to_string(),flush=True)
    # Participant sign sensitivity, not a model-selection rule.
    subset=z[(z.metric=='ba')&(z['sample']=='no_course_or_returnees')&
             (((z.target=='offline')&(z.period=='four'))|
             ((z.target=='online')&(z.period=='execution')))].copy()
    assert len(subset)==10 and subset.n.eq(15).all()
    subset['holm']=holm(subset.p_sign.values)
    tab(615,'external',subset)


def inside():
    q=prepared(1)
    q=q[q.kind=='online'].sort_values(['person','gdf_time'])
    d=[]
    for i,g in q.groupby('person'):
        ids=[];blocks=[];targets=[]
        for a in g.itertuples():
            f=tag(a.code)
            assert a.feature_hash==digest(f)
            with np.load(f)as z:c=z['execution']
            with np.load(CHECK/'d1'/(a.code+'.npz'))as u:y=u['y'].astype(int)
            assert len(c)==len(y)
            ids.extend([a.day]*len(c));blocks.append(c);targets.extend(y)
        test=np.array(ids)>min(ids);train=~test
        feature=bp.covariances(np.concatenate(blocks))
        v=np.asarray(targets)
        def apply(labels):
            proto=bp.train(feature[train],labels[train],np.repeat(i,train.sum()))
            model=bp.Centroids(MOTOR,proto[None])
            return model.margin(feature[test])
        y=v[test];a=apply(v);b=apply(1-v)
        np.testing.assert_allclose(a,-b,rtol=0,atol=1.e-13)
        r,s=signed(y,a)
        g0,g1=signed(1-y,b)
        d.append(dict(i=i,train=train.sum(),test=test.sum(),original=r,flipped=g0,one_side=s,
             ties=(a==0).sum(),unchanged=np.sum((a>0)==(b>0)),error=np.max(abs(a+b))))
    a=pd.DataFrame(d)
    a.to_csv(SAVE/'inner.csv',index=False)
    assert np.allclose(a.original,a.flipped)
    out=dict(n=len(a),fit=a.train.sum(),test=a.test.sum(),original=a.original.mean(),swapped=a.flipped.mean(),
       single_swap=a.one_side.mean(),ties=a.ties.sum(),unchanged=a.unchanged.sum(),err=a.error.max())
    tab(615,'within',[out])
    print(out,flush=True)


if __name__=='__main__':
    SAVE.mkdir(exist_ok=True)
    transfer();inside()
