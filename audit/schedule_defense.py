"""S776: identical query set comparisons, with exact cyclic and fresh controls."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from hidden_history import (BASE,ROOT,tab,verify,stamp_files,digest,cases,score,
                         answers,file,paired,correct,EVAL)
from fresh_schedule import fresh
OUT=BASE/'s776fresh'


def one(z):
    with np.load(file(z))as r:p=r['table']
    g,i,v,j=z
    row=fresh(score(z),answers(z),p)
    return dict(panel=g,person=i,visit=v,run=j,**row)


def main():
    verify()
    assert stamp_files()==pd.read_csv(ROOT/'results/S774/seal.csv').iloc[0].to_dict()
    assert digest([EVAL/'results.csv'])==pd.read_csv(ROOT/'results/S774/readout.csv').iloc[0].to_dict()
    prior=pd.read_csv(EVAL/'results.csv')
    with ProcessPoolExecutor(3)as pool:q=pd.DataFrame(list(pool.map(one,cases())))
    idx=['panel','person','visit','run']
    ref=prior.groupby(idx,as_index=False).agg(dict(ordered='mean',eeg='mean',at='size'))
    r=q.merge(ref.rename(columns={'eeg':'current'}),on=idx,validate='one_to_one')
    assert len(r)==len(q)==len(ref)
    np.testing.assert_allclose(r.eeg_matched,r.current,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(r.recorded,r.ordered,rtol=0,atol=1.e-12)
    assert (r.records==r['at']+3).all()
    OUT.mkdir(exist_ok=True);f=OUT/'runs.csv';r.to_csv(f,index=False)
    summary=[];tests=[]
    for g,d in r.groupby('panel'):
        meta=dict(panel=g,runs=len(d),commands=d.records.sum(),queries=d['at'].sum(),
                   triples=d.triples.sum(),quadruples=d.ordered_queries.sum())
        cols=['cyclic_oracle','mode','orientations','recorded','fresh','oracle',
                'conditional','eeg','eeg_matched']
        w=d.records
        z=d[cols].mul(w,axis=0)
        for k in ['recorded','conditional','eeg_matched']:z[k]=d[k]*d['at']
        a=pd.concat([d[['person','visit','records','at']],z],axis=1).groupby(['person','visit']).sum()
        z=a[cols].div(a.records,axis=0)
        for k in ['recorded','conditional','eeg_matched']:z[k]=a[k]/a['at']
        b=z.groupby('person').mean()
        summary.append(dict(**meta,people=len(b),**b.mean().to_dict()))
        tests.append(dict(**meta,observed=b.recorded.mean(),fresh=b.conditional.mean(),
                     **paired(b.recorded-b.conditional,776)))
    assert len(tests)==10
    correct(tests)
    for n,a in [('primary',tests),('levels',summary),('readout',[digest([f])])]:tab(776,n,a)
    print(pd.DataFrame(summary)[['panel','cyclic_oracle','orientations','fresh','oracle','recorded',
                   'conditional','eeg_matched']].round(5).to_string(index=False))
    print('quadruples',q.ordered_queries.sum())
    print(pd.DataFrame(tests)[['panel','wins','losses','holm']].round(7).to_string(index=False))


if __name__=='__main__':main()
