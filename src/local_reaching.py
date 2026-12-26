"""Frozen S274 channels. Compare static and adaptive order evidence at early times.

Only the first visit(s) in a block are used in its reference. No current labels,
current kinematics for the scalp stream, or class-specific event gaps. The local
null is conditional symmetry of sensor votes, not an assertion about human data.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from local_orders import categorical
from kinematic_votes import SENSORS,ROOT
from kinematic_evidence import smaller_groups
from stats_common import describe,holm

M=(4,4,4,4)
LN2=np.log(2.)

def strings(base):
    with np.load(base/'s274/votes.npz')as z:
        assert list(z['sensors'])==SENSORS
        a=z['held'][:,:,1];w=z['channels'][:,:,1]
    np.testing.assert_allclose(w.sum(-1),1.)
    assert a.shape==(20,len(SENSORS),240)
    for i in range(20):
        for u,sensor in enumerate(SENSORS):
            X=a[i,u].reshape(5,3,16)
            R=w[i,u]
            for b in range(5):
                for refs in (1,2):
                    for method,h,y in [('own',b,refs),('adjacent',b-1,refs),('fresh',b-1,0)]:
                        if h<0:continue
                        assert h<b or y>=refs
                        info=dict(person=i+1,sensor=sensor,block=b+6,visit=refs+1,reference=method)
                        yield info,R.T[X[h,:refs]].prod(axis=0),X[b,y],R

def one(vals):
    meta,w,v,R=vals
    out=[]
    for b in (2,4):
        # With 8 pairs the unseen static bag product can have 10^7 terms.
        # Width 2 uses static wide only. Adaptive is exact with either support.
        d=categorical(M,w[None],v[None],R,b,b==4)
        if b==2:
            np.testing.assert_allclose(smaller_groups(M,w[None],R.T[v][None])[1],d['static'][:,-1],atol=2e-10)
        for name,bits in d.items():out.append(dict(**meta,width=b,method=name,**{
              's'+str(j):float(x)for j,x in enumerate(bits[0]/LN2)}))
    return out

def report(d,folder):
    pos=['s'+str(j)for j in range(17)]
    q=d[d.block>6].copy()
    assert len(q)==20*4*4*2*3*7
    x=q[pos].to_numpy()
    q['peak']=x.max(1)
    q['cross']=q.peak>=np.log2(20.)
    q['first']=np.where(q.cross,np.argmax(x>=np.log2(20.),1),np.nan)
    q['early_cross']=(x[:,:9].max(1)>=np.log2(20.))
    q['positive_mid']=q.s8>0
    pub=ROOT/'results/S284';pub.mkdir(exist_ok=True)
    d.to_csv(folder/'local.csv',index=False)
    k=['width','sensor','reference','method']
    stats=q.groupby(k).agg(people=('person','nunique'),strings=('visit','size'),cross=('cross','sum'),
             first_median=('first','median'),early=('early_cross','sum'),positive_mid=('positive_mid','sum'),
             med8=('s8','median'),med16=('s16','median'),peak=('peak','mean'))
    stats.join(q.groupby(k)[pos].mean()).to_csv(pub/'curves.csv')
    y=q[q.sensor=='scalp']
    means=y.groupby(['person','width','reference','method'])[pos].mean()
    def v(method,ref,j,b=4):
        return means.xs((b,ref,method),level=[1,2,3])['s'+str(j)].to_numpy()
    def test(name,A,B):
        return dict(contrast=name,first_mean=np.mean(A),second_mean=np.mean(B),**describe(A-B,seed=284))
    tests=[test('adaptive_own_vs_adjacent_8',v('adaptive','own',8),v('adaptive','adjacent',8)),
           test('adaptive_own_vs_static_wide_8',v('adaptive','own',8),v('static','own',8)),
           test('adaptive_own_vs_adjacent_16',v('adaptive','own',16),v('adaptive','adjacent',16))]
    others=[test('adaptive_own_vs_static_finite_8',v('adaptive','own',8),v('static_finite','own',8)),
            test('static_minus_adaptive_terminal',v('static','own',16),v('adaptive','own',16)),
            test('adaptive_own_vs_fresh_8',v('adaptive','own',8),v('adaptive','fresh',8)),
            test('adaptive_own_vs_adjacent_8_pairs',v('adaptive','own',8,2),v('adaptive','adjacent',8,2)),
            test('static_own_vs_adjacent_pairs',v('static','own',16,2),v('static','adjacent',16,2))]
    old=pd.read_csv(ROOT/'results/S276/tests.csv').set_index('test').loc['pairs']
    np.testing.assert_allclose(old.estimate,others[-1]['estimate'],atol=2.e-10)
    for f in ('p','sign_p'):
        for t,z in zip(tests,holm([row[f]for row in tests])):t['holm_'+f]=z
    for tag,rows in [('primary',tests),('secondary',others)]:
        df=pd.DataFrame(rows)
        df.to_csv(pub/(tag+'.csv'),index=False)
        print(df[['contrast','first_mean','second_mean','estimate','lo','hi','positive','negative']].round(5).to_string(index=False))

def run(base,workers):
    folder=base/'s284';folder.mkdir(exist_ok=True)
    allrows=[]
    with ProcessPoolExecutor(workers)as pool:
        for r in pool.map(one,strings(base),chunksize=4):
            allrows.extend(r)
    report(pd.DataFrame(allrows),folder)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
