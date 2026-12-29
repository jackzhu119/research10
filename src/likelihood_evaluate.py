"""S605. Paired choice effects in prior held commands, including all budgets."""
import numpy as np
import pandas as pd
from likelihood_forecast import BASE,ROOT,tab,OUT,signature
from unlit_score import target_map
from openbmi_table import instruction
from board_records import TRUTH
from rest_compare import assess,holm

READ=BASE/'s605score'


def rows():
    labels=target_map()
    for q in pd.read_csv(OUT/'record.csv').itertuples():
        if q.panel=='Lee':y=instruction('test')
        elif q.setting==0:y=labels[q.panel,q.person,q.visit]
        else:y=np.load(TRUTH/(q.key+'.npz'))['y']
        with np.load(OUT/'decisions'/(q.key+'.npz'))as f:
            v=f['credits']
        n,k=v.shape[:2]
        assert n==q.n and k==q.rotations
        selected=v[np.arange(n),:,:,:,y]
        assert selected.shape==(n,k,2,2)
        for j,head in enumerate(['local','legacy']):
            changed=(v[:,:,j,0]!=v[:,:,j,1]).any(-1)
            for b,s in [('first',slice(0,1)),('full',slice(-1,None)),('average',slice(None))]:
                a=selected[:,s,j,0];p=selected[:,s,j,1]
                delta=p-a
                yield dict(panel=q.panel,person=q.person,key=q.key,head=head,budget=b,
                      commands=n,decisions=a.size,changed=changed[:,s].sum(),
                      direct=a.mean(),combined=p.mean(),delta=delta.mean(),
                      repaired=delta.clip(min=0.).sum(),damaged=(-delta).clip(min=0.).sum(),
                      n_up=int((delta>0).sum()),n_down=int((delta<0).sum()))


def parity(d):
    base=d[(d['head']=='legacy')&(d.budget!='average')].groupby(['panel','budget']).direct.mean()
    prior=pd.read_csv(ROOT/'results/S596/endpoints.csv')
    prior=prior[(prior['head']!='oas4')&(prior.branch=='native')&(prior.metric=='choice')]
    a=pd.read_csv(ROOT/'results/S602/als.csv')
    for (study,k),v in base.items():
        if study=='als':ref=a[(a.budget==k)&(a.method=='eeg')].accuracy.item()
        else:ref=prior[(prior.budget==k)&(prior.panel==study)].eeg.item()
        np.testing.assert_allclose(v,ref,atol=1.e-10,rtol=0)


def run():
    assert signature()==pd.read_csv(ROOT/'results/S605/seal.csv').iloc[0].to_dict()
    d=pd.DataFrame(rows())
    parity(d)
    READ.mkdir(exist_ok=True)
    d.to_csv(READ/'records.csv',index=False)
    metrics=[]
    for (study,h,b),g in d.groupby(['panel','head','budget']):
        u=g.groupby('person').mean(numeric_only=True)
        totals={c:g[c].sum()for c in ['commands','decisions','changed','repaired','damaged','n_up','n_down']}
        assert g.commands.nunique()==1
        np.testing.assert_allclose(u.combined-u.direct,u.delta,atol=1.e-13)
        metrics.append(dict(panel=study,head=h,budget=b,direct=u.direct.mean(),combined=u.combined.mean(),
                 **totals,**assess(u.delta,605)))
    t=pd.DataFrame(metrics)
    for h in ('local','legacy'):
        ix=(t['head']==h)&(t.budget=='average')
        assert ix.sum()==9
        t.loc[ix,'p_holm']=holm(t.loc[ix,'p_sign'])
    tab(605,'effects',t)
    u=t[t.budget=='average']
    print(u[['panel','head','direct','combined','mean','lo','hi','better','worse','p_holm']].round(5).to_string(index=False))


if __name__=='__main__':run()
