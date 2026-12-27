"""S549. Coincident comparison marginals, two distinct discrimination tasks."""
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from appliance_eeg import interval,idx
from clinical_phase import PANELS,OUT as CLINICAL,split,target
from retained_alternatives import support,voter
from score_balanced_events import validate,PHYS,PRUNING,panel,load,digest,OUT as RULE
from reciprocal_mass import evaluate
from paired_assignment import couple

OUT=BASE/'s549out'


def apply(task,p,day,g,t,w,z,unit=None):
    pairs=couple(t,w,g)
    assert len(pairs.weight) and np.allclose(2*pairs.weight.sum(),w.sum())
    base=pairs.margins(z['wave']).sum(1)
    delta=pairs.margins(z['joint']).sum(1)
    np.testing.assert_allclose(base,delta,rtol=1.e-12,atol=5.e-12)
    np.testing.assert_array_equal(np.sign(base),np.sign(delta))
    rng=np.random.default_rng([549,p,day])
    shift=rng.integers(-15,16,size=w.shape[1])+rng.integers(-15,16,size=(g.max()+1,1))[g]
    test=pairs.margins(z['wave']+shift).sum(1)
    np.testing.assert_allclose(base,test,rtol=1.e-12,atol=5.e-12)
    np.testing.assert_array_equal(np.sign(base),np.sign(test))
    active=w.sum(1)>0
    check=dict(study=task,person=p,cluster=p if unit is None else unit,day=day,
        retained=w.sum(),directed=np.count_nonzero(w),pairs=len(base),positive=active.sum(),all_positive=len(t),
        active=np.unique(g[active]).size,commands=np.unique(g).size,err=np.max(np.abs(delta-base)),
        check_err=np.max(np.abs(test-base)),changes=np.count_nonzero(np.sign(delta)!=np.sign(base)))
    ans=[]
    for key,a in z.items():
        rec=pairs.evaluate(a)
        assert abs(rec['auc']-evaluate(t,a,w))<1.e-12
        if key=='rank':assert rec['assignment']==.5 and rec['tied']==1
        ans.append(dict(**check,method=key,**rec))
    return ans


def clinical(tag,p,h):
    with np.load(CLINICAL/'pred'/f'{tag}-{p}.npz')as z:
        y=np.stack([target(r.file)for r in h.itertuples()])
        g,t=np.nonzero(y)
        possible=(~y)[g]
        cnt=y.astype(int).T@(~y).astype(int)
        scale=np.divide(np.minimum(cnt,cnt.T),cnt,out=np.zeros_like(cnt,float),where=cnt>0)
        w=scale[t]*possible
        heads={}
        for key in ['rank','wave','joint']:
            a=np.stack([z[f'{r.number}_real_{key}'][z[f'{r.number}_real_path']]for r in h.itertuples()])
            heads[key]=a[g]
        assert not np.any(((z['prior']==0)|(z['prior']==1))&(w.sum(0)>0))
        return apply(tag,p,0,g,t,w,heads)


def won(p):
    s=voter(p)
    with np.load(RULE[547]/'weights'/f'{p:03d}.npz')as a:
        t=a['target'];g=a['stream']
        held=a['half'];z=np.zeros_like(held)
        for i,(j,q,v)in enumerate(support(p)):
            assert g[i]==j and q==t[i]
            z[i,v]=s[j]
        out=[]
        for d in (0,1):
            use=(g//20)==d
            # Frequencies conditional on actual item exposure in the other half.
            pos=np.bincount(t[~use],minlength=21)
            neg=a['possible'][~use].sum(0)
            prior=np.broadcast_to(np.log(pos+.5)-np.log(neg+.5),z[use].shape)
            out+=apply('won_pilot'if p==4 else 'won',p,d,g[use],t[use],held[use],
                 dict(rank=prior,wave=z[use],joint=z[use]+prior))
        return out


def zheng(p,files):
    ans=[]
    name=f'{p:03d}.npz'
    with np.load(RULE[548]/'weights'/('zheng'+name))as a,np.load(PHYS/'scores'/name)as v:
        for d in (0,1):
            g=a[f'stream{d}'];t=a[f'target{d}']
            eeg=v['eeg'].reshape(2,42,100)[d,g]
            b=v['explicit'].reshape(2,42,100,4)[d,g,:,1]
            np.testing.assert_array_equal(b,np.broadcast_to(b[0],b.shape))
            rec=dict(rank=b,wave=eeg,joint=eeg+b)
            full=[];cut=[]
            for j in files[d*3:d*3+3]:
                f=f'{j:03d}.npz'
                with np.load(PRUNING/'keys'/f)as m,np.load(PRUNING/'calls'/f)as q:
                    s=np.zeros(1400);s[m['pruned']]=q['pruned_recorded_score']
                    full.append(q['full_recorded_score']);cut.append(s)
            rec['full_context']=np.stack(full).reshape(42,100)[g]
            for arm in ['whole','pruned']:
                if arm=='pruned':rec['pruned_context']=np.stack(cut).reshape(42,100)[g]
                ans+=apply('zheng_'+arm,p,d,g,t,a[arm+str(d)],rec,(p+1)//2)
    return ans


def run():
    validate()
    ref=pd.read_csv(ROOT/'results/S513/seal.csv').set_index('kind')
    assert digest(list((CLINICAL/'pred').glob('*.npz')))==ref.loc['pred'].to_dict()
    OUT.mkdir(exist_ok=True)
    rows=[]
    for tag in PANELS:
        d=split(tag)
        for p,h in d[d.test].groupby('person'):rows.extend(clinical(tag,p,h))
    for p in range(1,56):rows.extend(won(p))
    for p,h in panel().groupby('person'):rows.extend(zheng(p,h.file.to_numpy()))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'sessions.csv',index=False)
    b=d[d.method=='wave']
    tab(549,'support',b.groupby('study').agg(people=('person','nunique'),clusters=('cluster','nunique'),
        all_positive=('all_positive','sum'),active_positive=('positive','sum'),
        all_commands=('commands','sum'),active_commands=('active','sum'),mass=('retained','sum'),
        directed=('directed','sum'),paired=('pairs','sum'),maxerr=('err','max'),
        maxstress=('check_err','max'),changed=('changes','sum')).reset_index())
    results=[];differences=[]
    pre=pd.read_csv(ROOT/'results/S514/support.csv')
    data=[]
    for (tag,p,key),h in d.groupby(['study','person','method']):
        fields=['auc','assignment','margin','tied']
        r=np.average(h[fields].values,axis=0,weights=h.retained)
        data.append(dict(study=tag,person=p,unit=h.cluster.iloc[0],method=key,**dict(zip(fields,r))))
    subjects=pd.DataFrame(data)
    subjects.to_csv(OUT/'subjects.csv',index=False)
    for tag,v in subjects.groupby('study'):
        grouped=v.groupby(['unit','method'])[fields].mean()
        I=idx(tag,[0]*v.unit.nunique(),seed=549)
        for key in sorted(set(v.method)):
            z=grouped.xs(key,level='method')
            r=interval(z.assignment.to_numpy(),I)
            results.append(dict(study=tag,method=key,clusters=len(z),auc=z.auc.mean(),assignment=r['estimate'],
                    lower=r['ci025'],upper=r['ci975'],margin=z.margin.mean(),tied=z.tied.mean()))
            if tag in PANELS:
                orig=pre[(pre.study==tag)&(pre.method=='reciprocal')][key].iloc[0]
                assert abs(z.auc.mean()-orig)<1.e-11
            if tag=='won'and key=='wave':
                original=pd.read_csv(ROOT/'results/S547/scores.csv').query("part=='held' and method=='eeg' and scheme=='half'")
                assert abs(z.auc.mean()-original.estimate.iloc[0])<1.e-11
        checks=[('joint','wave')]
        if tag=='zheng_pruned':checks.append(('pruned_context','full_context'))
        for x,y in checks:
            delta=grouped.xs(x,level='method')-grouped.xs(y,level='method')
            if x=='joint':assert (delta.assignment==0).all()
            for f in ['auc','assignment']:
                r=interval(delta[f].to_numpy(),I)
                differences.append(dict(study=tag,contrast=x+'_minus_'+y,metric=f,clusters=len(delta),
                      positive=(delta[f]>0).sum(),negative=(delta[f]<0).sum(),**r))
    tab(549,'rates',results);tab(549,'changes',differences)
    print(pd.DataFrame(results)[['study','method','auc','assignment','lower','upper']].round(6).to_string(index=False))


if __name__=='__main__':
    run()
