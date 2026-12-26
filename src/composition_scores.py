"""S427. Within-command position standardization; report people, never pooled rows as n."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from first_order import tab,LCD
from real_composition import OUT,METHODS
from appliance_eeg import idx,interval

TARGET=['joint','explicit_joint','noise_joint','reversed_joint']
DIAG=[name+'_'+k for name in ('position','reversed','noise')for k in ('support','order','tail')]


def paired(d):
    keys=['tag','person','command','axis','k','pilot']
    score=d[METHODS].copy()
    for t in TARGET:score['gain_'+t]=d[t]-d.erp
    a=d[keys].join(score)
    a['first']=d.slot==0
    collapsed=a.groupby(keys+['first'])[score.columns].mean()
    F=collapsed.xs(True,level='first')
    N=collapsed.xs(False,level='first')
    ids=F.index.intersection(N.index)
    f=F.loc[ids];n=N.loc[ids]
    obs=a.groupby(keys)[score.columns].mean()
    if not len(ids):return {'unrestricted':obs}
    k=ids.get_level_values('k').to_numpy()[:,None]
    uniform=n+(f-n)/k
    medium=(f+n)*.5
    np.testing.assert_allclose(medium-uniform,(f-n)*(.5-1/k),atol=1.e-12)
    out=dict(unrestricted=obs,observed=obs.loc[ids],uniform=uniform,half=medium,
             first=f,other=n,shift=medium-uniform,extreme=f-uniform)
    return out


def sign_test(v):
    pos=int((v>1e-12).sum());neg=int((v< -1e-12).sum())
    return pos,neg,binomtest(pos,pos+neg).pvalue if pos+neg>0 else 1.


def summary(gs):
    coverage=[];out=[];diag=[];pri=[];total=[]
    for g in gs:
        a=pd.read_csv(OUT/(g+'-coverage.csv'))
        b=pd.read_csv(OUT/(g+'-audit.csv'))
        if (OUT/(g+'-scores.csv')).stat().st_size>1:d=pd.read_csv(OUT/(g+'-scores.csv'))
        else:d=pd.DataFrame(columns=['tag'])
        if len(d):total.append(d)
        for tag,A in a[a.test==1].groupby('tag'):
            B=b[b.tag==tag]
            v=d[d.tag==tag]
            c=dict(group=tag,commands=len(A),participants=A.person.nunique(),
                   labels=int(A.eligible.sum()),calibrated=len(B),recognized=int(B.recognized.sum()),
                   partial=int(B.remainder.sum()),possible=int(B.reps.sum()),
                   bad_order=int(B.invalid_order.sum()),no_eeg=int(B.no_eeg.sum()),full=int(B.complete.sum()),
                   partition_repetitions=len(v),excluded_leading=int((B.skip*B.recognized).sum()))
            if len(v):
                ids=v.groupby(['person','command','axis']).slot
                n=ids.apply(lambda x:(x==0).sum())
                c.update(partitions=len(n),both=int(((n>0)&(n<ids.size())).sum()),
                       no_first=int((n==0).sum()),always_first=int((n==ids.size()).sum()),
                       contains=int((v.slot==0).sum()),k=v.k.iloc[0])
            coverage.append(c)
    all_data=pd.concat(total,ignore_index=True)
    groups=sorted(all_data.tag.unique())
    if set(LCD)<=set(groups):groups+=['LCD']
    for tag in groups:
        A=all_data[all_data.tag.isin(LCD)]if tag=='LCD'else all_data[all_data.tag==tag]
        for pilot in (True,False):
            if not pilot and not A.pilot.any():continue
            v=A if pilot else A[~A.pilot.astype(bool)]
            if not len(v):continue
            flags='all'if pilot else 'no_pilot'
            u=v.groupby(['tag','person'])[METHODS+DIAG].mean()
            ii=idx(tag,u.index.get_level_values('tag'),seed=427)
            for s in u:
                diag.append(dict(group=tag,subset=flags,metric=s,people=len(u),reps=len(v),
                            **interval(u[s].to_numpy(),ii)))
            for key,b in paired(v).items():
                t=b.groupby(level=['tag','person']).mean()
                ix=idx(tag,t.index.get_level_values('tag'),seed=427)
                for method in t:
                    val=t[method].to_numpy()
                    r=dict(group=tag,subset=flags,policy=key,method=method,people=len(t),partitions=len(b),
                            **interval(val,ix))
                    out.append(r)
                    if key=='shift'and method in ('gain_joint','gain_explicit_joint','gain_reversed_joint','gain_noise_joint'):
                        pos,neg,p=sign_test(val)
                        pri.append(dict(**r,positive=pos,negative=neg,p=p))
    test=pd.DataFrame(pri)
    test['holm']=np.nan
    for (subset,method),v in test.groupby(['subset','method']):
        q=v[~v.group.isin([*LCD,'LCD','BS'])].sort_values('p')
        test.loc[q.index,'holm']=np.minimum(1,np.maximum.accumulate(q.p.to_numpy()*np.arange(len(q),0,-1)))
    tab(427,'coverage',coverage);tab(427,'estimands',out);tab(427,'performance',diag)
    tab(427,'tests',test.to_dict('records'))
    r=pd.DataFrame(out).query("subset=='all'and method=='gain_joint'")
    print(r.pivot(index='group',columns='policy',values='estimate').round(4).to_string())
    print(test[(test.subset=='all')&(test.method=='gain_joint')].round(5).to_string(index=False))
    print(pd.DataFrame(diag).query("subset=='all' and metric in ['position_support','position_order','erp','joint','explicit_joint']").pivot(index='group',columns='metric',values='estimate').round(4).to_string())


if __name__=='__main__':summary(sys.argv[1:])
