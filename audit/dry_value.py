"""S772. Evaluate observed continuation groups, with no claims about unseen EEG."""
import numpy as np,pandas as pd
from dry_prepare import (BASE,ROOT,tab,MODELS,KEY,TRACE,OUT,stamp,tasks,path,split_max,digest)
from layout_readout import correct,paired
from stop_curve import curve

SAVE=BASE/'s772read'


def evaluate(i,k):
    with np.load(path(i,k))as a:
        assert a['labels'].tolist()==MODELS
        p=a['prediction']
        s=a['scores'];train=a['train_vote'];idx=a['index'];n=a['counts']
        np.testing.assert_array_equal(split_max(s),p[[1,3]])
    with np.load(path(i,k,TRACE))as b:
        mask=b['training']==0
        q=b['source_trial'][mask]
    with np.load(path(i,k,KEY))as z:
        y=z['label'][mask]
        cal=z['train']
    np.testing.assert_array_equal(train,.5*(np.eye(32)[cal[:32]]+np.eye(32)[cal[32:]]))
    base=np.cumsum(n)-n
    assert np.array_equal(y[base][idx],y)and np.array_equal(q[base][idx],q)
    assert (np.diff(q[base])==1).all()
    credit=p[:,np.arange(len(y)),y]
    assert credit.shape==(len(MODELS),len(y))
    # Equal, unknown modulo phase integrates over every offset, before EEG.
    unknown=np.stack([split_max(train[(np.arange(len(n))+d)%32])for d in range(32)]).mean(0)
    hidden=unknown[np.arange(len(n)),y[base]]
    info=dict(condition=k,person=i,actual=len(n),epochs=len(y),initial=int(n.min()),
         longest=int(n.max()),observed_three=(n>=3).sum(),calibration_agreement=int(sum(cal[32:]==cal[:32])),
         cycle=int((y[base]==np.arange(len(n))%32).sum()),first_position=int(q[0]),
         forecast=credit[0,base].sum(),hidden=hidden.mean(),previous=(y[base][1:]==y[base][:-1]).mean(),
         training_support=len(np.unique(cal[:32])))
    a=[];steps=[]
    for j,model in enumerate(MODELS):
        m=credit[j];paths=[m[h:h+l]for h,l in zip(base,n)]
        c=curve(paths)
        np.testing.assert_allclose(c['frozen'][-1],m[base+n-1].mean())
        r=dict(condition=k,person=i,model=model,full=m[base+n-1].mean(),
             first=m[base].mean(),sum_first=m[base].sum(),sum_full=m[base+n-1].sum(),
             total=len(n),q3=np.sum(n>=3))
        for ix in range(int(n.max())):
            h=n>ix
            steps.append(dict(condition=k,person=i,model=model,step=ix+1,at=int(h.sum()),
                 remain=c['active'][ix],starting=c['frozen'][ix],coverage=c['coverage'][ix],
                 lower=c['lower'][ix],upper=c['upper'][ix]))
            np.testing.assert_allclose(c['active'][ix],m[base[h]+ix].mean(),atol=1.e-12)
            np.testing.assert_allclose(c['frozen'][ix],m[base+np.minimum(n-1,ix)].mean(),atol=1.e-12)
        if k in ['dynamic','threeepochs']:
            survive=n>=3
            r.update(frozen3=m[base+np.minimum(n-1,2)].mean(),
               active3=m[base[survive]+2].mean()if survive.any()else np.nan,
               initial3=m[base[survive]].mean()if survive.any()else np.nan,
               ratio=survive.mean(),full_128=int(len(n)==128))
        a.append(r)
    return info,a,steps


def main():
    m=pd.read_csv(ROOT/'results/S772/seal.csv').set_index('view')
    for k,d in [('truth',KEY),('scores',OUT),('trace',TRACE)]:
        assert stamp(d)==m.loc[k].to_dict()
    data=[evaluate(i,k)for i,k in tasks()]
    code,perf,steps=pd.DataFrame([a for a,_,_ in data]),pd.DataFrame([x for _,b,_ in data for x in b]),pd.DataFrame([x for _,_,c in data for x in c])
    assert code.actual.sum()==5825
    SAVE.mkdir(exist_ok=True)
    for k,d in [('history',code),('measures',perf),('steps',steps)]:d.to_csv(SAVE/(k+'.csv'),index=False)
    schedules=code.groupby('condition',as_index=False).agg(dict(person='size',actual='sum',epochs='sum',
            observed_three='sum',calibration_agreement='sum',cycle='sum',forecast='sum',hidden='mean',
            previous='mean',training_support='min',first_position='min'))
    schedules=schedules.rename(columns={'person':'people','first_position':'min_index'})
    summary=[];tests=[]
    for (c,name),d in perf.groupby(['condition','model']):
        q=d[d.q3>0]
        item=dict(condition=c,model=name,n=len(d),actions=d.total.sum(),observed=d.q3.sum(),
             eligible=len(q),correct_first=d.sum_first.sum(),correct_end=d.sum_full.sum(),
             first=d['first'].mean(),terminal=d.full.mean(),first_kept=q.initial3.mean(),
             all3=q.frozen3.mean(),active3=q.active3.mean())
        if c in ['dynamic','threeepochs']:
            item.update(first_effect=(q['first']-q.initial3).mean(),gap=(q.frozen3-q.active3).mean())
            if c=='threeepochs':
                assert len(q)==len(d) and np.allclose(q.frozen3,q.active3)and np.allclose(q['first'],q.initial3)
            if name=='eeg':
                joint=perf[(perf.condition==c)&(perf.model=='joint')].set_index('person')
                b=d.set_index('person')
                pairs={'initial_order_credit':(joint['first'],b['first'])}
                if c=='dynamic':pairs.update(all_minus_active=(q.frozen3,q.active3),
                      first_minus_surviving=(q['first'],q.initial3))
                for label,(x,y)in pairs.items():
                    assert np.isfinite(x-y).all()
                    tests.append(dict(condition=c,endpoint=label,left=x.mean(),right=y.mean(),**paired(x-y,772)))
        summary.append(item)
    assert len(tests)==4
    correct(tests)
    v=steps.groupby(['condition','model','step'],as_index=False).agg(dict(person='size',at='sum',remain='mean',
            starting='mean',coverage='mean',lower='mean',upper='mean')).rename(columns={'person':'people'})
    for k,t in [('schedule',schedules.to_dict('records')),('levels',summary),('primary',tests),
                ('curves',v.to_dict('records')),('readout',[digest(list(SAVE.glob('*.csv')))])]:tab(772,k,t)
    print(schedules.round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(summary).query("model=='eeg'").round(4).to_string(index=False))


if __name__=='__main__':main()
