"""S622. Forecast error with participants as units and effects on absolute scale."""
import pandas as pd
import numpy as np
from layout_checks import DEST,SAVE,BASE,ROOT,tab,sha256
from rest_compare import assess


def compare():
    f=SAVE/'estimates.csv'
    assert sha256(f.read_bytes()).hexdigest()==pd.read_csv(ROOT/'results/S622/forecast.csv').sha.item()
    p=pd.read_csv(f)
    truth=pd.read_csv(DEST/'estimates.csv.gz')
    labels=['panel','key','head','trial']
    q=p.merge(truth[labels+['native','minimal','delta']],on=labels,validate='one_to_one')
    assert len(q)==10648
    q['error']=q.predicted-q.delta
    q['pool_error']=q.group-q.delta
    q['unit_error']=q.reference-q.delta
    summary=[];spread=[]
    for (panel,head),u in q.groupby(['panel','head']):
        a=u.groupby('person').mean(numeric_only=True)
        z=a.dropna(subset=['predicted'])
        info=dict(panel=panel,head=head,n=len(a),commands=len(u),unavailable=u.predicted.isna().sum())
        summary.append(dict(**info,uniform=u.uniform.sum(),native=a.native.mean(),measured=a.delta.mean(),unit=a.reference.mean(),
          peer_raw=a.base.mean(),peer_predicted=a.predicted.mean(),predicted_pooling=a.group.mean(),
          bias=z.error.mean(),mae_person=abs(z.error).mean(),unchanged_mae=abs(z.delta).mean(),
          pooling_mae=abs(z.pool_error).mean(),fixed_unit_mae=abs(z.unit_error).mean()))
        # Raw, not standardized, paired differences. No new significance tests.
        d=a.delta.dropna()
        v=assess(d,622)
        spread.append(dict(**info,na=len(a)-len(d),mean=d.mean(),sd=d.std(),q25=d.quantile(.25),
           median=d.median(),q75=d.quantile(.75),lo=v['lo'],hi=v['hi'],positive=v['better'],negative=v['worse'],
           no_change=v['tied'],min=d.min(),max=d.max(),ceiling_native=(a.native==1).sum(),
           ceiling_projected=(a.minimal==1).sum()))
    t=pd.DataFrame(summary)
    tab(622,'dispersion',spread)
    tab(622,'prediction',t)
    print(t[t['head']=='legacy'][['panel','measured','peer_predicted','bias','mae_person','unchanged_mae']].round(5).to_string(index=False))
    print(t.groupby('head')[['mae_person','unchanged_mae','pooling_mae','fixed_unit_mae']].mean().round(5))
    for k,r in t.groupby('head'):
        print(k,abs(r.bias).mean(),abs(r.measured).mean())


if __name__=='__main__':compare()
