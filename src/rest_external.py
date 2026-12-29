"""S580/1: joint families and prospectively specified feedback-only sensitivity.

Both are validations of off-the-shelf S574–578. Weak side from the first
20 labelled commands is for evaluation only. Each person contributes once.
"""
import numpy as np
import pandas as pd
from fixed_side import recall,weak
from rest_compare import read,average,VIEWS,ROOT,BASE,tab,assess,holm,auc
from transport_blind import verified,ROOT2
from rest_mdm import MOTOR


def families():
    comparisons=[]
    for tag,key,n in [('cho','Cho1_MI',51),('dreyer','Dreyer1_MI',86)]:
        for s,what,family,rule in [
          (574,'future_minimum','rest',dict(head='full',support='after',method='rest',vs='zero',metric='lower')),
          (578,'prefix_identified','rest',dict(head='full',identification='prefix',side='weak')),
          (575,'spline_agree','loss',dict(vs='spline',metric='agree')),
          (575,'refit_ba','loss',dict(vs='refit',metric='ba'))]:
            x=pd.read_csv(ROOT/f'results/S{s}/changes_{tag}.csv')
            target=x.dataset==key
            for k,v in rule.items():target&=x[k]==v
            g=x[target]
            assert len(g)==1 and g.n.item()==n
            a={k:g[k].item()for k in ('n','mean','lo','hi','better','worse','tied','p_sign')}
            assert a['better']+a['worse']+a['tied']==n
            comparisons.append(dict(dataset=key,source=s,family=family,metric=what,**a))
    b=pd.DataFrame(comparisons)
    for label,a in b.groupby('family'):
        assert len(a)==4
        b.loc[a.index,'holm']=holm(a.p_sign)
    tab(580,'primary',b)
    print(b.round(6).to_string(index=False))


def feedback():
    # The third and later runs deliver actual BCI feedback. Score pre-feedback
    # windows only. Prefix identification does not depend on these labels.
    (key,keys),=verified('dreyer')
    assert key=='Dreyer1_MI'and len(keys)==86
    a=[]
    for i,k in enumerate(keys):
        y,d=read(k)
        with np.load(VIEWS/'inputs'/(k+'.npz'))as data:flag=data['run']>=3
        prefix=d['prefix'];assert not (prefix&flag).any()
        q=y[flag];t=flag[~prefix]
        def record(arm,metric,u,v):
            a.append(dict(i=i,arm=arm,metric=metric,events=len(q),base=u,method=v))
        for h in ('full','intact'):
            pre=recall(y[prefix],d[h][:,prefix])
            z=d[h][:,flag];s=z-d[h+'_rest'][:,None]
            u=average(q,z,z);v=average(q,s,z)
            np.testing.assert_allclose(auc(q,s),auc(q,z),atol=1.e-12)
            w=weak(pre,q,z,s)
            for metric in ('weak','other','ba'):
                record(h,metric,w['zero_'+metric],w['cal_'+metric])
            for metric in ('gap','lower','accuracy'):
                record(h,metric,u[metric],v[metric])
            np.testing.assert_allclose(w['cal_ba'],v['ba'])
        with np.load(ROOT2/(k+'.npz'))as rows:
            # s is the intact, onset-calibrated compact readout.
            matrix=np.stack([[rows[ch+'_personal'][:,t],rows[ch+'_spline'][:,t],
                        d[ch+'_refit'][:,t]]for ch in MOTOR])
        b=average(q,matrix,s)
        for m,j in [('agree',1),('ba',2)]:
            u=b[m].mean(0)
            record('paired',m,u[j],u[0])
    table=pd.DataFrame(a)
    out=BASE/'s581stats'
    out.mkdir(exist_ok=True)
    table.to_csv(out/'feedback.csv',index=False)
    agg=[]
    for (arm,metric),g in table.groupby(['arm','metric']):
        assert len(g)==g.i.nunique()==86
        cmp='zero'if arm!='paired'else 'paired_spline'if metric=='agree'else 'refit'
        agg.append(dict(arm=arm,metric=metric,control=cmp,events=g.events.sum(),
            mean_control=g.base.mean(),mean_method=g.method.mean(),
            **assess((g.method-g.base).to_numpy(),581)))
    tab(581,'feedback',agg)
    print(pd.DataFrame(agg).round(6).to_string(index=False))


if __name__=='__main__':
    families()
    feedback()
