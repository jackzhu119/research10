"""S63. Five scalar speeds compared on the original S62 support."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from public_files import ROOT
from speed_affine import batch,fit
from affine_replay import trials,replay,aggregate
from continuous_clock import signflip
from stats_common import describe,holm

def artificial(seed,n):
    r=np.random.default_rng(seed)
    x=r.normal(size=(n,20,2));g=r.uniform(4,14,(n,2));b=r.normal(size=(n,2))*8
    truth=x*g[:,None]+b[:,None]
    pos=np.cumsum(truth,axis=1)
    v=np.diff(np.round(pos,0),axis=1,prepend=np.zeros((n,1,2)))
    records=[]
    for name,a in [('exact',truth[:,:5]),('grid',v[:,:5]),('reversed',v[:,:5][:,::-1])]:
        u,m,d=batch(x[:,:5],np.linalg.norm(a,axis=-1))
        error=np.linalg.norm(x[:,5:]*u[:,None]+m[:,None]-truth[:,5:],axis=2)
        if name=='exact':np.testing.assert_allclose(error,0,atol=1.e-7)
        records.append(dict(model=name,n=n,median_error=np.median(error),mean_error=np.mean(error),
                     median_gain_error=np.median(abs(u-g)),unphysical=sum(t['unphysical'] for t in d)))
    return records

def one(job):
    d,x,v=trials(*job)
    s=d[d.eligible].reset_index(drop=True)
    speed=np.linalg.norm(v,axis=2)
    extra={};reports=[]
    for name,z in [('Speed',speed),('BackwardsSpeed',speed[:,::-1])]:
        gain,off,rec=batch(x[:,6:],z)
        q=pd.DataFrame(rec)
        q['method']=name;q['dataset']=job[1];q['person']=job[2]
        extra[name]=(gain,off,10*q.rmse.to_numpy()**2)
        reports.append(q)
    tab=replay(s,x,v,extra)
    for q in reports:
        scores=tab[tab.method==q.method.iloc[0]].correct.to_numpy()
        q['accuracy']=scores
    return d,tab,pd.concat(reports)

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    synth=artificial(63001,256)
    jobs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:answers=list(pool.map(one,jobs))
    d,t,report=(pd.concat(a,ignore_index=True) for a in zip(*answers))
    out=aggregate(d,t)
    old=pd.read_csv(ROOT/'results/S62/scores.csv')
    test=out['scores'].merge(old,on=['dataset','metric','method'],validate='one_to_one')
    assert len(test)==len(old)
    np.testing.assert_allclose(test.mean_x,test.mean_y,atol=1.e-9)
    out.pop('effects')
    tests=[];diagnostics=[]
    for ds,z in t[t.edge>0].groupby('dataset'):
        a=z.groupby(['person','method']).correct.mean().unstack()
        for model,basecase in [('Speed','History'),('Speed','BackwardsSpeed'),('Unordered','Speed')]:
            diff=a[model]-a[basecase]
            tests.append(dict(dataset=ds,model=model,base=basecase,primary=ds=='Wang',
                         exact=signflip(diff) if ds=='Wang' else np.nan,**describe(diff)))
    for (ds,mode),g in report.groupby(['dataset','method']):
        rs=[]
        for _,x in g.dropna(subset=['accuracy']).groupby('person'):
            if x.accuracy.nunique()>1:rs.append(spearmanr(x.inverse_condition,x.accuracy).statistic)
        diagnostics.append(dict(dataset=ds,method=mode,eligible=len(g),rank_deficient=sum(g['rank']<5),
            unphysical_lift=sum(g.unphysical),failed_selected=sum(~g.converged),starts=g.starts.sum(),
            failed_starts=g.failed.sum(),condition_median=1/g.inverse_condition.median(),rmse_median=g.rmse.median(),
            estimable_people=len(rs),median_condition_alignment=np.median(rs) if rs else np.nan))
    u=pd.DataFrame(tests)
    u.loc[u.primary,'holm_exact']=holm(u.loc[u.primary,'exact'])
    out.update(tests=u,quality=pd.DataFrame(diagnostics),synthetic=pd.DataFrame(synth))
    for label,sub in out.items():sub.to_csv(dest/(label+'.csv'),index=False)
    print(out['synthetic'].round(6).to_string(index=False))
    print(out['quality'].round(5).to_string(index=False))
    print(out['scores'].pivot(index=['dataset','metric'],columns='method',values='mean').round(4).to_string())
    print(u[['dataset','model','base','estimate','lo','hi','positive','holm_exact']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
