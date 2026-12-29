"""S622. Total effect using only native raw AUC from other people in a panel."""
import pandas as pd
import numpy as np
from scipy.special import ndtri
from likelihood_forecast import panels,BASE,ROOT,tab
from vote_forecast import OUT as BLIND,fingerprint,HEADS
from vote_readout import DEST
from layout_expectation import expected,numerical
from hashlib import sha256
SAVE=BASE/'s622forecast'


def prepare():
    assert fingerprint()==pd.read_csv(ROOT/'results/S621/seal.csv').iloc[0].to_dict()
    a=pd.read_csv(DEST/'estimates.csv.gz',usecols=['panel','key','i','trial','head','native'])
    z=pd.read_csv(BLIND/'checks.csv')
    t=a.merge(z[['key','j','setting','slots','digest']],left_on=['key','trial'],right_on=['key','j'],validate='many_to_one')
    assert len(t)==len(a)==10648
    dims=['head','panel','slots','setting']
    q=t.groupby(dims+['i'],as_index=False).native.mean()
    for label,method in [('total','sum'),('people','size')]:q[label]=q.groupby(dims).native.transform(method)
    assert q.people.gt(1).all()
    q['other']=(q.total-q.native)/(q.people-1)
    m=t.merge(q[dims+['i','other']],on=dims+['i'],validate='many_to_one')
    return m.set_index(['key','trial','head'])


def forecasts():
    SAVE.mkdir(exist_ok=True)
    q=prepare()
    out=[];sim=[];visited=set();performance={}
    for meta,z,_ in panels():
        panel=meta['panel']
        for j,a in enumerate(z['table']):
            digest=sha256(a.astype('u1').tobytes()).hexdigest()
            first=q.loc[(meta['key'],j,'legacy')]
            second=q.loc[(meta['key'],j,'local')]
            assert first.digest==second.digest==digest
            d=[first.other,second.other]
            sd=np.sqrt(2)*ndtri(d)
            simid=(digest,tuple(d))
            if simid not in performance:
                active=np.isfinite(sd)
                gains=expected(a,np.r_[0.,1.,sd[active]])
                np.testing.assert_allclose(gains[0],.5,atol=1.e-12)
                np.testing.assert_allclose(gains[2:,0],np.array(d)[active],atol=1.e-12)
                perf=np.full((2,3),np.nan)
                perf[active]=gains[2:]
                performance[simid]=gains[1],perf
            ref,perf=performance[simid]
            if panel not in visited:
                for b in [0,1]:
                    theory=expected(a,b)
                    avg,se=numerical(a,b,8192,[622,len(visited),b])
                    for stage,m,h,v in zip(['raw','pooled','canonical'],theory,avg,se):
                        sim.append(dict(panel=panel,contrast=b,stage=stage,draws=8192,
                            expectation=m,simulation=h,difference=h-m,se=v,z=(h-m)/v if v else np.nan))
                visited.add(panel)
            for l,head in enumerate(HEADS):
                out.append(dict(**meta,trial=j,head=head,snr=sd[l],uniform=int(np.ptp(a.sum(1))==0),
                       reference=ref[2]-ref[0],avg=ref[1]-ref[0],base=d[l],predicted=perf[l,2]-perf[l,0],
                       group=perf[l,1]-perf[l,0]))
    m=pd.DataFrame(out)
    assert len(m)==10648 and len(visited)==9
    m.to_csv(SAVE/'estimates.csv',index=False)
    tab(622,'forecast',[dict(commands=len(m)//2,layouts=len({k[0]for k in performance}),
           finite=m.predicted.notna().sum(),models=m['head'].nunique(),
           sha=sha256((SAVE/'estimates.csv').read_bytes()).hexdigest())])
    tab(622,'simulation',sim)
    print('maximum absolute Monte Carlo z',pd.DataFrame(sim).z.abs().max())
    print(m.groupby(['panel','head']).agg(valid=('predicted','count'),balanced=('uniform','mean'),
           unit_effect=('reference','mean'),predicted=('predicted','mean')).round(4).to_string())


if __name__=='__main__':forecasts()
