"""S596. Join held text keys only after correction and votes have been fixed."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from guard_forecast import (BASE,ROOT,tab,OUT,signature,TAGS,BNCI,
                   old_bnci,CAL,data,METHODS)
from openbmi_table import instruction
from speller_audit import top
from rest_compare import assess,holm

READ=BASE/'s596score'
BY=['panel','head','branch','budget']
CONTRASTS=[('guard','eeg'),('guard','joint'),('guard','mean'),('joint','eeg'),('mean','eeg')]


def keys():
    d={}
    for tag in TAGS:
        for a in data(tag):
            d[tag,int(a.person),int(a.prompt),0]=a.label
    for tag in BNCI:
        trials=list(old_bnci(tag))
        for p in sorted(set(v.person for v in trials)):
            d[tag,p,0,0]=np.array([a.y for a in trials if a.person==p and a.stage==1])
    return d


def truths(q,d):
    if q.panel=='Lee':return instruction('test')
    if q.panel=='noble':
        with np.load(CAL/f'test-{q.person:02d}.npz')as x:return x[f'{q.setting}_{q.visit}_cues']
    return d[q.panel,q.person,q.visit,q.setting]


def fits():
    assert signature()==pd.read_csv(ROOT/'results/S596/seal.csv').iloc[0].to_dict()
    return pd.read_csv(OUT/'fits.csv')


def read(q):
    with np.load(OUT/'scores'/(q.key+'.npz'))as z:return dict(z)


def auc(s,y):
    assert s.shape[1:]==y.shape and np.ptp(y.sum(1))==0
    a=y.sum(1)
    r=(rankdata(s,axis=2)*y).sum(2)
    return (r-.5*a*(a+1))/(a*(y.shape[1]-a))


def records(rows):
    truth=keys()
    result=[]
    for q in rows.itertuples():
        z=read(q);target=truths(q,truth)
        n=len(target)
        roles=z['layout'][np.arange(n),:,target]
        for budget,L in [('first',int(z['period'])),('full',q.slots)]:
            y=roles[:,:L]
            means=auc(z['scores'][:,:,:L],y)
            values=z[budget]
            acc=np.stack([top(v,target)for v in values])
            win=(values>=values.max(2,keepdims=True)-1.e-10)
            np.testing.assert_array_equal(win[[3,5]],win[[4,6]])
            np.testing.assert_array_equal(acc[[3,5]],acc[[4,6]])
            np.testing.assert_array_equal(means[[3,5]],means[[4,6]])
            if not z['valid'].all():
                np.testing.assert_allclose(acc[:,~z['valid']],1/36)
                np.testing.assert_allclose(means[:,~z['valid']],.5)
            entry=dict(panel=q.panel,head=q.head,branch=q.branch,person=q.person,
                        key=q.key,budget=budget,n=n,slots=L)
            for k,method in enumerate(METHODS):
                entry[method+'_choice']=acc[k].mean()
                entry[method+'_flash']=means[k].mean()
            for new,base in CONTRASTS:
                i=METHODS.index(new);j=METHODS.index(base)
                r=acc[i]-acc[j];pref=new+'_'+base+'_'
                entry[pref+'repair']=r.clip(min=0).sum()
                entry[pref+'damage']=(-r).clip(min=0).sum()
                entry[pref+'changed']=np.any(win[i]!=win[j],axis=1).sum()
            result.append(entry)
    return pd.DataFrame(result)


def checks(d):
    # Separate computation of each pre-existing unmodified endpoint.
    lee=pd.read_csv(ROOT/'results/S585/commands.csv')
    packets=pd.read_csv(ROOT/'results/S585/clocks.csv')
    ext=pd.read_csv(ROOT/'results/S506/scores.csv')
    prior=pd.read_csv(ROOT/'results/S508/endpoints.csv')
    out=[]
    for which,g in d.groupby(BY):
        tag,h,b,k=which
        m=g.groupby('person').mean(numeric_only=True).mean()
        full=k=='full'
        if tag=='Lee':
            seq=5 if full else 1
            if b=='packet':
                a=packets[(packets['head']==h)&(packets.seq==seq)&(packets['mode']=='native')].iloc[0]
                v={'eeg_choice':a.packet_score}
            else:
                a=lee[(lee['head']==h)&(lee.seq==seq)&(lee.model=='personal')].iloc[0]
                v=dict(eeg_choice=a.EEG,prior_choice=a.design,joint_choice=a.joint)
                if full:v.update(eeg_flash=a.flash,prior_flash=a.flash_design,joint_flash=a.flash_joint)
        elif tag in TAGS:
            q=ext[(ext['mode']==tag)&(ext.regime=='own_same_mode')&(ext.dose==('10'if full else '1'))]
            v=dict(eeg_choice=q.wave.item())
        else:
            q=prior[(prior.study==tag)&(prior.prior_type=='any')&(prior.budget==('full'if full else 'two'))]
            v=dict(eeg_choice=q.wave.item())
        for metric,u in v.items():
            assert abs(m[metric]-u)<1.e-10
            out.append(dict(zip(BY,which),metric=metric,observed=m[metric],previous=u,abs_err=abs(m[metric]-u)))
    return out


def summary(d):
    stats=[];tests=[]
    for key,g in d.groupby(BY):
        # Within every panel and readout, records have the same n.
        assert g.n.nunique()==1
        c=g.groupby('person').mean(numeric_only=True)
        h=dict(zip(BY,key),people=len(c),commands=g.n.sum(),flashes=(g.n*g.slots).sum())
        for metric in ['choice','flash']:
            r={m:c[m+'_'+metric].mean()for m in METHODS}
            stats.append(dict(**h,metric=metric,**r))
            for j,(a,b)in enumerate(CONTRASTS):
                prefix=a+'_'+b+'_'
                result=assess(c[a+'_'+metric]-c[b+'_'+metric],596)
                info={}
                if metric=='choice':
                    info={q:g[prefix+q].sum()for q in ('repair','damage','changed')}
                    np.testing.assert_allclose(result['mean'],(info['repair']-info['damage'])/h['commands'],atol=1.e-14)
                primary=key[1]!='oas4'and key[2]=='native'and key[3]=='full'and metric=='choice'and j<2
                tests.append(dict(**h,metric=metric,method=a,reference=b,primary=int(primary),**result,**info))
    t=pd.DataFrame(tests)
    w=t.primary==1
    assert w.sum()==20
    t.loc[w,'p_holm']=holm(t.loc[w,'p_sign'])
    tab(596,'effects',t);tab(596,'endpoints',stats)
    t=t[w]
    print(t[['panel','reference','mean','lo','hi','repair','damage','better','worse','p_holm']].round(5).to_string(index=False))


def run():
    d=records(fits())
    READ.mkdir(exist_ok=True)
    d.to_csv(READ/'per_file.csv',index=False)
    earlier=checks(d);tab(596,'parity',earlier)
    print('previous baselines',len(earlier))
    summary(d)


if __name__=='__main__':run()
