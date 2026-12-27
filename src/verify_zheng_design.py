"""S540 cross-day validation under the externally specified nine-image display."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from zheng_design import OUT,METHODS,CLOCKS,tasks,load,features_for
from layout_prior import top_recall,count
from typing_packets import digest
from appliance_eeg import interval,idx
from composition_scores import sign_test
from script_transfer import adjust


def credit(s,y):
    a=s[y];b=s[~y]
    result=(a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:])
    return result.sum(),result.size


def assess(p,files):
    d=load(files)
    ix=(np.arange(100)>=10)&(np.arange(100)<90)
    meta=dict(person=p,dyad=(p+1)//2)
    rows=[];verify=[]
    with np.load(OUT/'scores'/f'{p:03d}.npz')as z:
        for side in [0,1]:
            f=files[side*3:side*3+3]
            raw=features_for(f)
            np.testing.assert_allclose(raw@z['weights'][side],z['eeg'][side*4200:side*4200+4200],rtol=1.e-12,atol=1.e-12)
        pools={key:z[key].reshape(-1,100,4)for key in CLOCKS}
        good=z['valid'].reshape(-1,100,4)
        for j,(t,y,b)in enumerate(zip(d['tick'],d['y'],z['eeg'].reshape(-1,100))):
            assert y.sum()==4
            early=np.diff(np.flatnonzero(y))<5
            row=dict(**meta,run=int(files[j//14]),stream=j,day=j//42,target=int(y.sum()),
                 forbidden=int(y[~ix].sum()),spacing=int(early.sum()),sample_early=int((np.diff(t[y])<500).sum()),
                 oas_error=z['errors'][j//42])
            for h,name in enumerate(CLOCKS):
                row[name+'_covered']=int(good[j,:,h].all())
                row[name+'_equal']=int(np.array_equal(pools[name][j],pools['explicit'][j]))
            verify.append(row)
            for time,method,s in [('none','eeg',b)]+[(h,u,pools[h][j,:,k])for h in CLOCKS for k,u in enumerate(METHODS)]:
                a,m=credit(s,y)
                c,l=credit(s[ix],y[ix])
                rows.append(dict(**meta,day=j//42,run=int(files[j//14]),stream=j,timing=time,method=method,
                     recall=top_recall(s,y,9),correct=a,pairs=m,interior_correct=c,interior_pairs=l))
    return rows,verify


def summarize(d):
    values=[]
    for (p,h,m),v in d.groupby(['person','timing','method']):
        values.append(dict(person=p,dyad=(p+1)//2,timing=h,method=m,streams=len(v),pairs=v.pairs.sum(),
              interior_pairs=v.interior_pairs.sum(),recall=v.recall.mean(),auc=v.correct.sum()/v.pairs.sum(),
              interior_auc=v.interior_correct.sum()/v.interior_pairs.sum()))
    a=pd.DataFrame(values)
    table=a.groupby(['timing','method']).agg(people=('person','size'),dyads=('dyad','nunique'),streams=('streams','sum'),
          pairs=('pairs','sum'),interior_pairs=('interior_pairs','sum'),recall9=('recall','mean'),
          within_auc=('auc','mean'),interior_auc=('interior_auc','mean')).reset_index()
    tab(540,'scores',table)
    x=a[a.timing.isin(['none','recorded'])]
    tests=[];other=[]
    for metric in ['recall','auc','interior_auc']:
        z=x.pivot(index='person',columns='method',values=metric)
        z=z.groupby((z.index+1)//2).mean()
        assert len(z)==7
        I=idx('dyads',[0]*7,seed=540)
        z['chance']=.09 if metric=='recall'else .5
        for m,k in [('interior','chance'),('masked_eeg','eeg'),('spaced_eeg','eeg'),('spaced_eeg','masked_eeg')]:
            delta=(z[m]-z[k]).to_numpy()
            pos,neg,p=sign_test(delta)
            r=dict(metric=metric,first=m,second=k,dyads=7,positive=pos,negative=neg,**interval(delta,I))
            if metric=='recall':tests.append(dict(**r,p=p))
            else:other.append(r)
    for r,p in zip(tests,adjust([h['p']for h in tests])):r['holm']=p
    tab(540,'paired',tests);tab(540,'secondary',other)
    split=d[d.timing.isin(['none','recorded'])].groupby(['day','method']).agg(streams=('stream','size'),recall9=('recall','mean')).reset_index()
    tab(540,'days',split)
    print(table[table.timing.isin(['none','recorded'])].round(6).to_string(index=False));print(pd.DataFrame(tests).round(6).to_string(index=False))


def run():
    assert digest(list((OUT/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S540/seal.csv').iloc[0].to_dict()
    out=[assess(p,files)for p,files in tasks()]
    d=pd.DataFrame([v for u,_ in out for v in u])
    q=pd.DataFrame([v for _,u in out for v in u])
    d.to_csv(OUT/'ranking.csv.gz',index=False);q.to_csv(OUT/'audit.csv',index=False)
    rec=dict(streams=len(q),people=q.person.nunique(),dyads=q.dyad.nunique(),targets=q.target.sum(),
             forbidden=q.forbidden.sum(),spacing=q.spacing.sum(),under500ms=q.sample_early.sum(),
             max_fit_disagreement=q.oas_error.max(),admissible=count(80,4,5))
    for h in CLOCKS:
        rec[h+'_covered']=q[h+'_covered'].sum()
        rec[h+'_exact']=q[h+'_equal'].sum()
    tab(540,'support',[rec])
    summarize(d)


if __name__=='__main__':run()
