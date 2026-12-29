"""S609. Independent day-level readout for pre- and post-conditioning quiet signals."""
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from multiday_blind import CHECK,BASE,ROOT,tab,sealed
from rest_compare import assess,holm,auc
from feedback_consistency import HERE

SCORE=BASE/'s609score'
PANELS={'all':[2,3,4],'healthy':[2,3],'returnees':[2],'single':[3],'SCI':[4]}


def truth(r):
    values=[];run=[];actual=[]
    for j,k in enumerate(r.records.split()):
        with np.load(CHECK/f'd{r.d}'/(k+'.npz'))as w:
            values.append((w['y'].astype(int),w['result'].astype(int),w['end']-w['execution']))
            run.extend([j]*len(w['y']))
        f=HERE/f'd{r.d}'/(k+'.npz')
        if f.exists():
            with np.load(f)as w:
                np.testing.assert_array_equal(w['y'],values[-1][0])
                np.testing.assert_array_equal(w['choice']==w['y'],values[-1][1]==3)
                actual.append(w['choice'])
    y,code,duration=[np.concatenate(s)for s in zip(*values)]
    assert len(y)==len(run)==r.n and set(y)=={0,1}
    online=np.concatenate(actual)if len(actual)==r.runs else None
    return y,np.array(run),duration,online


def perf(y,run,v,a):
    base=(v>0)
    pred=(v>a)
    hit=(pred==y);old=base==y
    l=hit[y==0].mean();r=hit[y==1].mean()
    pair=np.diff(run)==0
    diff=np.diff(y)!=0
    def joint(mask):return (hit[:-1]&hit[1:])[mask].mean()
    return dict(ba=(l+r)/2,left=l,right=r,gap=r-l,low=min(l,r),acc=hit.mean(),
        auc=auc(y,v-a),offset=a,repairs=(hit&~old).mean(),breaks=(old&~hit).mean(),
        opposite=joint(pair&diff),same=joint(pair&~diff),both=joint(pair),
        center=(v[y==0].mean()+v[y==1].mean())/2,independent=l*r)


def dayrows(reverse=False):
    rows=[];audit=[]
    for d in [2,3,4]:
        prior={}
        for r,o in sealed(d):
            key=r.person
            y,run,duration,response=truth(r)
            assert response is not None
            if reverse:
                y=1-y
                response=np.where(response<0,response,1-response)
            obs=response==y
            true_gap=obs[y==1].mean()-obs[y==0].mean()
            mask=np.diff(run)==0
            tag=dict(archive=d,i=key,key=r.code,day=r.day)
            audit.append(dict(**tag,n=len(y),runs=r.runs,short=int((duration<512).sum()),
                 transitions=int(mask.sum()),opposite=int((mask&(np.diff(y)!=0)).sum()),
                 same=int((mask&(np.diff(y)==0)).sum()),actual_gap=true_gap,actual_hit=obs.mean(),
                 actual_nonresponse=(response<0).mean()))
            if key in prior:
                assert r.previous==prior[key][0] and prior[key][1]<r.first_time
            else:assert r.previous==''
            for lead in [14,7]:
                for task in ['execution','cue']:
                    z=o[f'{task}_{lead}']
                    offsets={'zero':0.,'start':float(o[f'start_{lead}']),'post':float(o[f'post_{lead}'])}
                    if key in prior:offsets['prior']=float(prior[key][2][f'post_{lead}'])
                    for method,a in offsets.items():
                        row=perf(y,run,z,a)
                        np.testing.assert_allclose(row['auc'],auc(y,z),rtol=0,atol=1.e-14)
                        rows.append(dict(**tag,sites=lead,task=task,method=method,actual_gap=true_gap,**row))
            prior[key]=(r.code,r.last_time,o)
    return pd.DataFrame(rows),pd.DataFrame(audit)


def within(v):
    out=[]
    for i,p in v.groupby('i'):
        if len(p)<2:continue
        x=p.offset.to_numpy()
        for metric in ['gap_zero','center','actual_gap']:
            y=p[metric].to_numpy()
            xc=x-x.mean();yc=y-y.mean()
            out.append(dict(i=i,archive=p.archive.iloc[0],n_days=len(x),metric=metric,cov=float(np.mean(xc*yc)),
                 originally=np.var(y),spread=np.var(x),day_correlation=np.corrcoef(xc,yc)[0,1]if all([np.ptp(x),np.ptp(y)])else np.nan))
    return pd.DataFrame(out)


def permutation(v,metric,seed=609):
    rng=np.random.default_rng(seed);null=np.zeros(100000);observed=[]
    for i,p in v.groupby('i'):
        if len(p)<2:continue
        x=p.offset.to_numpy();y=p[metric].to_numpy()
        x=x-x.mean();y=y-y.mean()
        observed.append(np.mean(x*y))
        draws=np.array(list(permutations(range(len(x)))))
        scores=x[draws]@y/len(x)
        null+=rng.choice(scores,len(null))
    null/=len(observed)
    p=(1+(abs(null)>=abs(np.mean(observed))-1.e-14).sum())/(1+len(null))
    return float(p)


def run(reverse=False):
    SCORE.mkdir(exist_ok=True)
    suffix='_course' if reverse else ''
    def table(label,t):tab(614 if reverse else 609,label+suffix,t)
    r,people=dayrows(reverse)
    if reverse:
        prev=pd.read_csv(SCORE/'days.csv')
        assert (prev.key==r.key).all()and (prev.method==r.method).all()
        np.testing.assert_allclose(prev.ba+r.ba,1.,atol=1.e-13)
        np.testing.assert_allclose(prev.gap,r.gap,atol=1.e-13)
        np.testing.assert_allclose(prev.low+r.low,1.-abs(r.gap),atol=1.e-13)
        np.testing.assert_allclose(prev.auc+r.auc,1.,atol=1.e-13)
    r.to_csv(SCORE/('days'+suffix+'.csv'),index=False)
    people.to_csv(SCORE/('counts'+suffix+'.csv'),index=False)
    table('coverage',people.groupby('archive',as_index=False).agg(people=('i','nunique'),dates=('key','count'),
        runs=('runs','sum'),trials=('n','sum'),short=('short','sum'),transitions=('transitions','sum'),
        opposite=('opposite','sum'),same=('same','sum')))
    fields=['ba','left','right','low','acc','opposite','same','both','independent','repairs','breaks','auc']
    stats=[];levels=[];corr=[]
    for (sites,task),g in r.groupby(['sites','task']):
        for label,arms in PANELS.items():
            b=g[g.archive.isin(arms)]
            w={key:q.set_index('key')for key,q in b.groupby('method')}
            for method,ref in [('post','zero'),('post','prior'),('start','zero'),('post','start')]:
                a=w[method];z=w[ref]
                keys=a.index.intersection(z.index)
                tags=dict(panel=label,sites=sites,task=task,method=method,reference=ref)
                for role,h in [('candidate',a),('reference',z)]:
                    view=h.loc[keys].groupby('i')[fields].mean()
                    levels.append(dict(**tags,role=role,n=len(view),dates=len(keys),**view.mean().to_dict()))
                v=a.loc[keys,fields]-z.loc[keys,fields]
                v=v.groupby(a.loc[keys,'i']).mean()
                for field in fields:
                    stats.append(dict(**tags,metric=field,**assess(v[field].values,609)))
            for rest in ['post','start']:
                a=w[rest].copy();a['gap_zero']=w['zero'].gap
                info=within(a)
                for metric,z in info.groupby('metric'):
                    v=z['cov'].to_numpy()
                    var=np.sqrt(z.originally.mean()*z.spread.mean())
                    perm=permutation(a,metric)if (sites==14 and task=='execution'and label in ('all','healthy'))else np.nan
                    corr.append(dict(panel=label,sites=sites,task=task,method=rest,reference='within',
                        metric=metric,**assess(v,609),centered_r=v.mean()/var if var>0 else np.nan,
                        p_permute=perm,n_days=z.n_days.sum()))
    s=pd.DataFrame(stats);c=pd.DataFrame(corr)
    table('effects',s);table('levels',levels);table('changes',c)
    a=pd.concat([s,c],ignore_index=True)
    sub=a[(a.panel=='all')&(a.method=='post')&(a.sites==14)&(a.task=='execution')]
    main=sub[((sub.reference=='zero')&(sub.metric=='opposite'))|
             ((sub.reference=='prior')&(sub.metric=='low'))|
             ((sub.reference=='within')&(sub.metric=='gap_zero'))].copy()
    assert len(main)==3 and set(main.n)=={10}
    main['holm']=holm(main.p_sign.values)
    table('primary',main)
    print(main[['reference','metric','n','mean','lo','hi','better','worse','tied','holm','centered_r','p_permute']].round(6).to_string(index=False))


if __name__=='__main__':
    run()
    run(True)
