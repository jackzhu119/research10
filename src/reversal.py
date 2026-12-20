"""S9 at fixed marks, with a held session extension. Run from the project root."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stats_common import describe,holm
R=['axis','person','session','run']
G=R+['previous_Y','Y']

def prepare(s8):
    df=pd.read_csv(s8/'paths.csv.gz',dtype={'h':str})
    idx=R+['slot','native_index','Y','U','previous_Y']
    t=df[df.h.isin(['40','1000'])].pivot(index=idx,columns='h',values='sign').reset_index()
    assert len(t)==18600 and t[['40','1000']].notna().all().all()
    return t

def products(t,lag=1):
    t=t.sort_values(R+['slot']).reset_index(drop=True)
    assert t.groupby(R).size().eq(25).all()
    gr=t.groupby(R,sort=False)
    assert np.array_equal(gr.cumcount()+1,t.slot)
    assert np.array_equal(gr.Y.shift().fillna(0),t.previous_Y)
    left=np.flatnonzero(t.slot<=25-lag);right=left+lag
    assert np.array_equal(t.loc[left,R].values,t.loc[right,R].values)
    pool=t.groupby(G,sort=False)
    equal=pool.ngroup().values[left]==pool.ngroup().values[right]
    z=t.loc[left,R].copy().reset_index(drop=True)
    z['switch']=t.Y.values[left]!=t.Y.values[right]
    assert not (z.switch & equal).any()
    n=pool.Y.transform('size').values[left]
    for a,b,key in [('U','40','f40'),('40','U','r40'),('U','1000','f1000'),('1000','U','r1000'),('U','U','UU'),('40','40','early'),('1000','1000','late')]:
        observed=t[a].values[left]*t[b].values[right]
        expected=pool[a].transform('mean').values[left]*pool[b].transform('mean').values[right]
        if equal.any():
            cross=(t[a]*t[b]).groupby(pool.ngroup()).transform('mean').values[left]
            # Exclude identical draws when both positions share a permutation pool.
            expected[equal]=(n[equal]*expected[equal]-cross[equal])/(n[equal]-1)
        z[key]=100*(observed-expected)
    return z

def run(t,out,prior=None):
    summary=[];lagrows=[];subject=[]
    for lag in range(1,7):
        e=products(t,lag)
        for ax,v in e.groupby('axis'):
            people=v.groupby('person')[['UU','early','late']].mean()
            for meas in people:
                lagrows.append(dict(axis=ax,lag=lag,measure=meas,pairs=len(v),**describe(people[meas])))
        if lag!=1:continue
        pairs=e[e.switch]
        for ax,w in pairs.groupby('axis'):
            p=w.groupby('person')[['f40','f1000','r40','r1000','UU']].mean()
            if prior is not None:
                old=prior[prior.axis==ax].set_index('person').sort_index()
                assert np.array_equal(p.index,old.index)
                np.testing.assert_allclose(p[['f40','f1000']].values,old[['K40','K1000']].values,atol=1e-10)
            for h in ['40','1000']:
                f=p['f'+h];r=p['r'+h]
                for role,x in [('forward',f),('reverse',r),('shared',(f+r)/2),('asymmetry',f-r)]:
                    summary.append(dict(axis=ax,h=h,contrast=role,pairs=len(w),**describe(x)))
            subject.append(p.assign(axis=ax).reset_index())
    q=pd.concat(subject)
    contrast=q.pivot(index='person',columns='axis',values='f40')
    summary.append(dict(axis='UD-LR',h='40',contrast='forward_difference',pairs=len(pairs),**describe(contrast.UD-contrast.LR)))
    tab=pd.DataFrame(summary)
    primary=tab.contrast.eq('asymmetry')
    assert primary.sum()==4
    tab.loc[primary,'holm']=holm(tab.loc[primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    tab.to_csv(out/'reversal.csv',index=False)
    pd.DataFrame(lagrows).to_csv(out/'lags.csv',index=False)
    print(tab[['axis','h','contrast','estimate','lo','hi','holm']].round(4).to_string(index=False))
    return q
if __name__=='__main__':
    path=Path(sys.argv[1])
    run(prepare(path),Path('results/S9'),pd.read_csv(path/'people.csv'))
