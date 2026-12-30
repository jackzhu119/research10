"""S633/634. All outcomes by person; retain days as repeated measures.
Primary denominators require immediately adjacent visits. Never bridge
other commands, block boundaries, or missing events for pair endpoints.
"""
from pathlib import Path
from functools import lru_cache
from datetime import datetime
import sys,json
import numpy as np,pandas as pd
from rest_compare import assess,holm,true_metrics,auc
from visit_match import weights,estimate
from pair_matching import randomization,DRAWS
from shu_predict import H,PEOPLE,TS,SWAP,BASE,ROOT,tab,key,read,seal,save

DST=BASE/'s633score'
OUTCOMES='opposite same all ba lower accuracy left right'.split()
TRUTH='agree ba lower left right accuracy corrected broken'.split()


@lru_cache(220)
def outcome(k):
    with np.load(TS/'truth'/(k+'.npz'))as q:
        y=q['hand'].astype(int);can=q['can']
        assert np.isin(y,[0,1]).all()and len(can)==len(y)-1
        assert np.all(np.diff(q['ordinal'])[can]==1)and np.all(np.diff(q['group'])[can]==0)
        assert np.all(np.rint(np.diff(q['tick'])[can]/8000.)==1)
        data=dict(clean=bool(q['clean']),complete=bool(q['complete']))
    switch=y[1:]!=y[:-1]
    parts=dict(opposite=switch&can,same=(~switch)&can,all=can)
    assert all(np.any(t)for t in parts.values())
    return y,parts,data


def eligibility(g):
    """Check actual start times for archived visit ordering before chronology tests."""
    out={}
    for i in range(1,PEOPLE[g]+1):
        end=None
        for v in range(1,4):
            k=key(g,i,v)
            m=json.loads((TS/'meta'/(k+'.json')).read_text())
            start=datetime.strptime(m['time'],'%d.%m.%y%H.%M.%S').timestamp()
            out[k]=end is not None and end<start
            end=start+m['secs']
    return out


def success(y,parts,z):
    correct=np.asarray(z)>0
    hit=correct==y
    joint=hit[...,1:]&hit[...,:-1]
    values={part:joint[...,mask].mean(-1)for part,mask in parts.items()}
    l=hit[...,y==0].mean(-1);r=hit[...,y==1].mean(-1)
    values.update(ba=(l+r)/2,lower=np.minimum(l,r),left=l,right=r,accuracy=hit.mean(-1))
    return {k:v.mean(-1)for k,v in values.items()}


def shift_score(y,masks,assessment,q):
    return success(y,masks,assessment-q[:,None])


def rest_records(g):
    valid=eligibility(g);rows=[];nobs=[]
    for i in range(1,PEOPLE[g]+1):
        last=None
        for v in range(1,4):
            k=key(g,i,v)
            y,masks,quality=outcome(k)
            p=read(k)
            info=dict(panel=g,i=i,day=v,group='pilot'if i==1 else 'held',key=k,eligible=int(valid[k]),
                      both_clean=int(quality['clean']and last is not None and outcome(key(g,i,v-1))[2]['clean']))
            nobs.append(dict(**info,**quality,trials=len(y),**{part:int(z.sum())for part,z in masks.items()}))
            for h in H:
                for anchor,clock in [('first','task'),('second','task'),('first','late')]:
                    raw=p[h+'_'+clock]
                    options={'current':p[h+'_'+anchor],'zero':0.*p[h+'_'+anchor]}
                    if valid[k]:options['previous']=last[h+'_'+anchor]
                    uu=auc(y,raw)
                    for mode,bias in options.items():
                        val=shift_score(y,masks,raw,bias)
                        np.testing.assert_allclose(auc(y,raw-bias[:,None]),uu,atol=1.e-12)
                        rows.append(dict(**info,head=h,anchor=anchor,clock=clock,ref=mode,auc=uu.mean(),**val))
            last=p
    return rows,nobs


def compare_rest(d):
    out=[];levels=[]
    dims=['panel','head','anchor','clock']
    for scenario in ['prospective','all_days','clean_pair','visit2','visit3']:
        t=d[d.group=='held']
        if scenario!='all_days':t=t[t.eligible==1]
        if scenario=='clean_pair':t=t[t.both_clean==1]
        if scenario.startswith('visit'):t=t[t.day==int(scenario[-1])]
        if scenario=='all_days':t=t[t.ref!='previous']
        a=t.groupby(dims+['i','ref'],as_index=False)[OUTCOMES+['auc']].mean()
        for desc,u in a.groupby(dims):
            b=dict(zip(dims,desc));b.update(scenario=scenario)
            z={nm:m.set_index('i').sort_index()for nm,m in u.groupby('ref')}
            for ref,s in z.items():
                levels.append(dict(**b,reference=ref,n=len(s),**s[OUTCOMES+['auc']].mean().to_dict()))
                if ref=='current':continue
                assert z['current'].index.equals(s.index)
                for k in OUTCOMES:
                    extra=assess((z['current'][k]-s[k]).values,633)
                    out.append(dict(**b,reference=ref,metric=k,current=z['current'][k].mean(),
                                    control=s[k].mean(),**extra))
    q=pd.DataFrame(out)
    p=q[(q.scenario=='prospective')&(q.anchor=='first')&(q.clock=='task')&(q.metric=='opposite')].copy()
    assert len(p)==8
    p['holm']=p.groupby('panel').p_sign.transform(lambda x:holm(x.values))
    tab(633,'primary',p[p.panel==2]);tab(633,'replication',p[p.panel==3])
    tab(633,'levels',levels);tab(633,'effects',q)
    print(p[['panel','head','reference','n','current','control','mean','lo','hi','better','worse','holm']].round(6).to_string(index=False))


def calibration():
    seal()
    DST.mkdir(exist_ok=True)
    data=[];meta=[]
    for g in PEOPLE:
        r,a=rest_records(g);data.extend(r);meta.extend(a)
    df=pd.DataFrame(data)
    m=pd.DataFrame(meta)
    assert not m.key.duplicated().any()
    m.to_csv(DST/'physical.csv',index=False);df.to_csv(DST/'rest.csv',index=False)
    c=m.groupby(['panel','group','day']).agg(people=('i','nunique'),clean=('clean','sum'),
       complete=('complete','sum'),prior=('eligible','sum'),both_clean=('both_clean','sum'),
       trials=('trials','sum'),opposite=('opposite','sum'),same=('same','sum'),pairs=('all','sum')).reset_index()
    tab(633,'population',c)
    compare_rest(df)


def donor_matrix(g):
    n=PEOPLE[g]-1
    # Same person-to-person assignment on all dates. For each comparison
    # use the actual shift measured for the corresponding donor visit.
    rest={h:[]for h in H};spatial={k:[]for k in ['agree','ba']}
    positions=range(2,n+2)
    for v in [1,2,3]:
        group=[key(g,p,v)for p in positions]
        z=[read(k)for k in group]
        op={h:[]for h in H};shape={k:[]for k in spatial}
        for j,k in enumerate(group):
            y,q,_=outcome(k)
            for h in H:
                values=z[j][h+'_task']
                bias=np.stack([a[h+'_first']for a in z])
                hit=(values[None]>bias[:,:,None])==y
                pair=(hit[:,:,1:]&hit[:,:,:-1])[:,:,q['opposite']]
                op[h].append(pair.mean((1,2)))
            with np.load(SWAP/(k+'.npz'))as a:
                pred=np.unpackbits(a['packed'],axis=-1,count=len(y),bitorder='little').astype(bool)
                assert pred.shape==(n,7,len(y))
                np.testing.assert_array_equal(pred[j],z[j]['own']>0)
            shape['agree'].append((pred==(z[j]['teacher']>0)).mean((1,2)))
            shape['ba'].append(.5*((pred[...,y==0]==0).mean((1,2))+(pred[...,y==1]==1).mean((1,2))))
        for h in H:rest[h].append(np.stack(op[h]))
        for k in spatial:spatial[k].append(np.stack(shape[k]))
    save(DST/f'donor{g}.npz',**{k:np.stack(x)for k,x in {**rest,**spatial}.items()})
    rows=[]
    for label,arrays,seed in [('bias',rest,633),('shape',spatial,634)]:
        rng=np.random.default_rng([seed,g])
        perm=rng.permuted(np.broadcast_to(np.arange(n),(DRAWS,n)),axis=1)
        for k,a in arrays.items():
            mean=np.mean(a,axis=0)
            diag=mean.diagonal();other=(mean.sum(1)-diag)/(n-1)
            q=randomization(mean,perm)
            # Recipient and comparator roles share identities. Resample the
            # two axes jointly as in S643, also retain conditional intervals.
            a=assess(diag-other,seed)
            draws,_=weights(n,seed,permutations=1)
            z=estimate(mean,draws,perm)
            np.testing.assert_allclose([a['mean'],q['permutation_p']],[z['effect'],z['p']],atol=1.e-12)
            a.update(conditional_lo=a['lo'],conditional_hi=a['hi'],lo=z['lo'],hi=z['hi'])
            rows.append(dict(panel=g,control=label,measure=k,own=diag.mean(),other=other.mean(),
                             **q,**a))
    return rows


def loss_records(g):
    rows=[];valid=eligibility(g)
    for i in range(1,PEOPLE[g]+1):
        for v in (1,2,3):
            k=key(g,i,v)
            p=read(k);target=p['teacher'][None]
            y,parts,policy=outcome(k)
            methods={tag:p[tag]for tag in ['own','spline','refit_paired']}
            methods['masked']=p['masked_task']-p['masked_first'][:,None]
            if valid[k]:methods.update(past=p['previous'],past_shape=p['past_shape'])
            for name,x in methods.items():
                m=true_metrics(y,x,target)
                s=success(y,parts,x)
                rows.append(dict(panel=g,group='pilot'if i==1 else'held',i=i,method=name,
                      day=v,earlier=int(valid[k]),clean=int(policy['clean']),
                      **{a:m[a].mean()for a in TRUTH},**{a:s[a]for a in parts}))
    return rows


def loss():
    seal();DST.mkdir(exist_ok=True)
    donor=pd.DataFrame([r for g in PEOPLE for r in donor_matrix(g)])
    tab(633,'owner',donor[donor.control=='bias'])
    tab(634,'owner',donor[donor.control=='shape'])
    df=pd.DataFrame([r for g in PEOPLE for r in loss_records(g)])
    df.to_csv(DST/'loss.csv',index=False)
    stats=[];levels=[];tests=[]
    for g in PEOPLE:
        for panel in ['all','later','clean']:
            v=df[(df.panel==g)&(df.group=='held')]
            if panel=='later':v=v[v.earlier==1]
            else:v=v[~v.method.isin(['past','past_shape'])]
            if panel=='clean':v=v[v.clean==1]
            cols=TRUTH+['opposite','same','all']
            t=v.groupby(['method','i'])[cols].mean().reset_index()
            arm={s:q.set_index('i').sort_index()for s,q in t.groupby('method')}
            for name,q in arm.items():
                info=dict(panel=g,window=panel,method=name)
                levels.append(dict(**info,n=len(q),**q[cols].mean().to_dict()))
                if name=='own':continue
                assert q.index.equals(arm['own'].index)
                for k in cols:
                    r=dict(**info,metric=k,own=arm['own'][k].mean(),control=q[k].mean(),
                           **assess((arm['own'][k]-q[k]).values,634))
                    stats.append(r)
                    if panel=='all'and(name,k)in [('spline','agree'),('masked','ba')]:
                        tests.append(dict(**r,p=r['p_sign']))
            if panel=='all':
                q=donor[(donor.panel==g)&(donor.measure=='agree')].iloc[0]
                np.testing.assert_allclose(q.own,arm['own'].agree.mean(),atol=1.e-12)
                tests.append(dict(panel=g,window=panel,method='off_diagonal',metric='agree',own=q.own,
                            control=q.other,p=q.permutation_p,**{k:q[k]for k in ['n','mean','lo','hi','better','worse','tied','p_sign']}))
    r=pd.DataFrame(tests)
    assert len(r)==6
    r['holm']=r.groupby('panel').p.transform(lambda v:holm(v.values))
    tab(634,'primary',r[r.panel==2]);tab(634,'replication',r[r.panel==3]);tab(634,'effects',stats);tab(634,'levels',levels)
    print(r[['panel','method','metric','n','own','control','mean','lo','hi','p','holm']].round(6).to_string(index=False))
    print(donor[['panel','control','measure','mean','permutation_p']].round(5).to_string(index=False))


if __name__=='__main__':
    for arg in sys.argv[1:]:{'loss':loss,'calibration':calibration}[arg]()
