"""S542. Compare frozen decimated scores and original/supplemented maps."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from filtered_nominal import OUT,VIEWS,CASES
from won_blind import KEY
from gap_prior import evaluate_score
from layout_prior import top_recall
from typing_packets import digest
from appliance_eeg import interval,idx


def verify():
    for q in pd.read_csv(ROOT/'results/S542/inputs.csv').to_dict('records'):
        v={'anonymous':VIEWS,'key':OUT/'keys','erp':OUT/'erp'}[q.pop('kind')]
        assert digest(list(v.glob('*.npz')))==q
    s=digest(list((OUT/'blind').glob('*.npz'))+list((OUT/'wave').glob('*.npz')))
    assert pd.read_csv(ROOT/'results/S542/seal.csv').iloc[0].to_dict()==s


def evaluate(k):
    name=f'{k:03d}.npz'
    meta=dict(part='pilot'if k==4 else 'held',person=k)
    streams=[];halves=[];support=[]
    with np.load(OUT/'erp'/name)as d,np.load(OUT/'keys'/name)as m,np.load(OUT/'blind'/name)as z,np.load(OUT/'wave'/name)as q,np.load(VIEWS/name)as w,np.load(KEY/name)as old:
        for h in range(2):
            sl=slice(300*h,300*h+300)
            y=d['y'][sl]
            v={'eeg':q['score'][sl]}
            np.testing.assert_allclose(d['x'][sl]@q['w'][h],v['eeg'],atol=1.e-11,rtol=1.e-12)
            keep=m['keep'+str(h)]
            ok=m['ok'+str(h)]
            np.testing.assert_array_equal(ok,old['support'][20*h:20*h+20])
            for a in CASES:
                key=a+str(h)
                val=z[key][np.argsort(m[key])]
                v[a]=val[keep]if a=='completed'else val
            def restore(arm):
                field=arm+str(h)
                return w[field][np.argsort(m[field])]
            np.testing.assert_array_equal(restore('recorded'),restore('completed')[keep])
            support.append(dict(**meta,half=h,complete=ok.sum(),matched=len(y),samples=restore('recorded').size,
                        verified_erp=len(y),size=restore('completed').shape[0],error=q['error'][h]))
            for key,pred in v.items():
                a=pred[y,None];b=pred[None,~y]
                auc=float(((a>b)+.5*(a==b)).mean())
                halves.append(dict(**meta,half=h,method=key,auc=auc,recall=top_recall(pred,y,20)))
                for j,(s,u)in enumerate(zip(pred.reshape(20,15),y.reshape(20,15))):
                    streams.append(dict(**meta,half=h,method=key,stream=h*20+j,complete=ok[j],**evaluate_score(s,u)))
    return streams,halves,support


def run():
    verify()
    output=[evaluate(k)for k in range(1,56)]
    d,h,r=[pd.DataFrame([v for u in a for v in u])for a in zip(*output)]
    for name,x in zip(['streams','halves','support'],[d,h,r]):x.to_csv(OUT/(name+'.csv.gz'),index=False)
    results=[];summary=[];diff=[]
    for part,f in d.groupby('part'):
        a=f.groupby(['method','person'])[['top','auc']].mean().reset_index()
        b=h[h.part==part].groupby(['method','person'])[['recall','auc']].mean().reset_index()
        I=idx(part,[0]*a.person.nunique(),seed=542)
        for key,g in a.groupby('method'):
            s=f[f.method==key];u=b[b.method==key]
            results.append(dict(group=part,method=key,people=len(g),streams=len(s),hits=s.top.sum(),unique=s.unique.sum(),
                **interval(g.top.to_numpy(),I),within_auc=g.auc.mean(),half_auc=u.auc.mean(),
                recall20=u.recall.mean(),held_items=int(len(s)*15),retrieved=20*h[(h.part==part)&(h.method==key)].recall.sum()))
            for flag,z in s.groupby('complete'):
                summary.append(dict(group=part,method=key,completable=flag,streams=len(z),hits=z.top.sum(),auc=z.auc.mean()))
        for d0,label in [(a,'top'),(b,'recall')]:
            x=d0.pivot(index='person',columns='method',values=label)
            for ctrl in ['completed','eeg','shared','independent','scramble']:
                z=(x.recorded-x[ctrl]).to_numpy()
                diff.append(dict(group=part,metric=label,reference=ctrl,people=len(z),**interval(z,I),
                           positive=(z>1.e-12).sum(),negative=(z< -1.e-12).sum()))
    tab(542,'recall',results);tab(542,'paired',diff);tab(542,'scope',summary)
    tab(542,'check',r.groupby('part').agg(people=('person','nunique'),halves=('half','size'),complete=('complete','sum'),
              full_pz=('size','sum'),equal_original=('matched','sum'),equal_values=('samples','sum'),
              equal_erp=('verified_erp','sum'),max_oas=('error','max')).reset_index())
    print(pd.DataFrame(results).iloc[:6].round(6).to_string(index=False))


if __name__=='__main__':run()
