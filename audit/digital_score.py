"""S675/676 post-seal assessment. Repeated scenarios are never independent people."""
import numpy as np,pandas as pd
from digital_lock import (NOM,FALL,PANEL,HEADS,BASE,ROOT,TAGS,METHODS,roster,
                           target,artifacts,aggregate,tab,seal_check)
from cue_check import audit,direction
from impact_value import stats,finish
from paired_benefit import utility,ledger

OUT=BASE/'s675checks'
CHECK=BASE/'s676read'


def checked(panel,n):
    r=pd.read_csv(ROOT/f'results/S{n}/seal.csv').set_index('panel').loc[panel]
    assert aggregate(artifacts(panel,n))=={k:r[k]for k in ['files','size','sha256']}


def unpack(g,i,key):
    y=target(key).astype(int)
    obs=[];u=[]
    with np.load(NOM/(key+'.npz'))as a,np.load(FALL/(key+'.npz'))as b:
        assert a['heads'].tolist()==b['heads'].tolist()==list(HEADS)
        assert b['methods'].tolist()==METHODS and np.array_equal(b['tags'],TAGS)
        scores=b['scores']
        for h,kind in enumerate(HEADS):
            task=a['task'][h]
            np.testing.assert_array_equal(scores[h,0,-1],task)
            assert task.shape==y.shape
            vote=direction(a['bits'][h])
            assert vote==a['nomination'][h]
            np.testing.assert_array_equal(a['bits'][h],a['quiet'][h]>0)
            methods=dict(vote=vote,margin=int(np.sign(a['quiet'][h].mean())),opposite=-vote)
            pred=task>0
            for start in [0,10]:
                if start:methods['prefix']=direction(pred[:start])
                for m,v in methods.items():
                    out=audit(y[start:],pred[start:],v)
                    obs.append(dict(panel=g,head=kind,person=i,window='tail'if start else'full',
                            method=m,events=len(y)-start,right_bits=int(a['bits'][h].sum()),**out))
            d=utility(y,pred,scores[h]>0)
            for j,mask in enumerate(TAGS):
                for t,m in enumerate(METHODS):
                    u.append(dict(panel=g,head=kind,person=i,mask=j,method=m,events=len(y),
                                  **{k:z[j,t]for k,z in d.items()}))
    return obs,u


def summary(z,seed):
    return {k:v for k,v in stats(z,seed).items()if k!='p_sign'}


def alert(df):
    pri=[];levels=[];compare=[];idchecks=[]
    for (g,h,window),v in df.groupby(['panel','head','window']):
        x=v[v.method=='vote'].sort_values('person')
        common=dict(panel=g,head=h,window=window)
        for k,z in v.groupby('method'):
            s=summary(z.hit,675)
            levels.append(dict(**common,method=k,n=len(z),events=z.events.sum(),
                    tied=(z.direction==0).sum(),left_checks=(z.direction==1).sum(),
                    right_checks=(z.direction==-1).sum(),equal_recall=z.tie_outcome.sum(),
                    hit=s['mean'],hit_lo=s['lo'],hit_hi=s['hi'],selected_error=z.error.mean(),
                    random_error=z.random.mean(),first_selected=z.first_error.mean(),
                    first_random=z.first_random.mean(),first_position=z.first_index.mean(),
                    random_position=z.random_index.mean(),not_first=z.first_after_start.mean()))
        signed=x.output_imbalance-x.correction-x.gap
        assert abs(signed).max()<1.e-12
        idchecks.append(dict(**common,n=len(x),balanced=x.balanced.sum(),
            output_equal=(abs(x.output_imbalance-x.gap)<1.e-12).sum(),adjusted_max=abs(signed).max(),
            mean_abs_adjustment=abs(x.correction).mean()))
        for metric,ref in [('error','random'),('first_error','first_random')]:
            name=''if metric=='error'else'first_'
            higher=max(x[name+'left'].mean(),x[name+'right'].mean())
            controls={'random':x[ref].values,'left':x[name+'left'].values,'right':x[name+'right'].values}
            for m in ('margin','opposite')+(('prefix',)if window=='tail'else ()):
                p=v[v.method==m].sort_values('person')
                np.testing.assert_array_equal(p.person,x.person)
                controls[m]=p[metric].values
            for k,t in controls.items():
                a=x[metric].values
                r=dict(**common,metric=metric,baseline=k,selected=a.mean(),comparator=t.mean(),best_constant=higher)
                z=stats(a-t,675)
                if window=='full'and g in PANEL[:2]and k=='random':pri.append(dict(**r,**z))
                compare.append(dict(**r,**{t:b for t,b in z.items()if t!='p_sign'}))
    assert len(pri)==8
    finish(675,pri);tab(675,'levels',levels);tab(675,'comparisons',compare);tab(675,'identity',idchecks)


def banks(df):
    pri=[];levels=[];contrasts=[];detail=[]
    count=['corrected_count','spoiled_count','flips']
    for (g,h),v in df.groupby(['panel','head']):
        d=v.groupby(['person','method']).mean(numeric_only=True).reset_index()
        common=dict(panel=g,head=h)
        for m,u in d.groupby('method'):
            base=v[v.method==m]
            levels.append(dict(**common,method=m,n=len(u),events=int(u.events.sum()),
                   cases=int(base.events.sum()),**{k:int(base[k].sum())for k in count},
                   **{k:u[k].mean()for k in ['agreement','balanced_agreement','ba','lower',
                           'aligned_correct','aligned_wrong','repairs','harms']}))
        for a,b in [('aligned','bank'),('bank','conditional'),('aligned','conditional'),
                    ('bank','spline'),('bank','intact'),('aligned','intact')]:
            z=d[d.method==a].sort_values('person')
            r=d[d.method==b].sort_values('person')
            np.testing.assert_array_equal(z.person,r.person)
            def pair(field):return (z[field].values,r[field].values)
            terms=ledger(pair('ba'),pair('aligned_correct'),pair('aligned_wrong'))
            detail.append(dict(**common,method=a,reference=b,**{k:u.mean()for k,u in terms.items()}))
            for metric in ['ba','lower','agreement']:
                p,q=pair(metric)
                w=dict(**common,method=a,reference=b,metric=metric,model=p.mean(),other=q.mean())
                zt=stats(p-q,676)
                if g in PANEL[:2]and a=='aligned'and b=='bank'and metric!='agreement':
                    pri.append(dict(**w,**zt))
                contrasts.append(dict(**w,**{m:e for m,e in zt.items()if m!='p_sign'}))
    assert len(pri)==8
    finish(676,pri);tab(676,'levels',levels);tab(676,'comparisons',contrasts);tab(676,'agreement',detail)


def main():
    for g in PANEL:
        seal_check(g)
        for n in [675,676]:checked(g,n)
    d=[unpack(g,i,k)for g in PANEL for i,(_,k)in enumerate(roster(g))]
    a=pd.DataFrame([v for t,u in d for v in t])
    b=pd.DataFrame([v for t,u in d for v in u])
    assert len(a)==121*2*7 and len(b)==121*2*7*5
    for df,folder in [(a,OUT),(b,CHECK)]:
        folder.mkdir(exist_ok=True,parents=True)
        df.to_csv(folder/'individual.csv',index=False)
    alert(a);banks(b)


if __name__=='__main__':main()
