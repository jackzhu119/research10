"""S272. Compare direction-specific waveform reliability on two measured clocks."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from kinematic_pre import sensor,SENSORS,ROOT,corrected

def directions(x,block,codes,passes):
    """One outward-minus-reverse direction half-difference in each cell of each block."""
    shape=x.shape[1:]
    codes=np.asarray(codes)
    d=np.full((10,4,4)+shape,np.nan)
    counts=np.zeros((10,4,4),int)
    for b in range(10):
        for j,c in enumerate([11,12,21,22]):
            for k in range(4):
                v=x[(block==b)&(codes==10*c+1+k)]
                counts[b,j,k]=len(v)
                if len(v)>=passes:d[b,j,k]=v.mean(0)
    return .5*(d[:,:,:2]-d[:,:,2:]),counts

def cross(d):
    """Pool numerator and denominator over all valid block × condition × opposite axes."""
    w=d.reshape(10,8,-1)
    ok=np.isfinite(w).all(-1)
    n=ok.sum(0)
    if (n<2).any():raise ValueError('no independent test block')
    w=np.where(ok[:,:,None],w,0.)
    # Each predictor explicitly removes its own block. Singleton cells are not assessed.
    other=(w.sum(0,keepdims=True)-w)/(n[None,:,None]-1)
    num=np.sum(other*w);den=np.sum(w*w)
    return dict(used=ok.sum(),cross=num,raw=den,reliability=num/den)

def evaluate(base,pid,t):
    b=base/'s270'
    u=t[t.person==pid].reset_index(drop=True)
    with np.load(b/f'p{pid:03}.npz')as f:
        X={k:f[k+'_trace']for k in ['event','target']}
    assert len(u)==len(X['target'])
    both=np.isfinite(X['event']).all(axis=(1,2))&np.isfinite(X['target']).all(axis=(1,2))
    rows=[]
    for leg in [0,1]:
        sel=(u.inward==leg).values&both
        block=u.block.values[sel];code=u.code.values[sel]
        for key,x in X.items():
            for s in SENSORS:
                h=sensor(x[sel],s)
                for min_n in [1,3]:
                    a,n=directions(h,block,code,min_n)
                    for signal,v in [('level',a-a.mean(-2,keepdims=True)),('change',np.diff(a,axis=-2))]:
                        rows.append(dict(person=pid,inward=leg,mode='any'if min_n==1 else 'complete',
                         sensor=s,anchor=key,measurement=signal,inputs=n.sum(),max_reps=n.max(),min_reps=n.min(),**cross(v)))
    return rows

def finish(q,out):
    def reports(z,cohort):
        group=['inward','mode','sensor','measurement']
        w=z.pivot(index=group+['person'],columns='anchor',values='reliability')
        w['effect']=w.event-w.target
        f=w.groupby(group)
        v=f.mean();v['people']=f.effect.count();v['event_better']=f.effect.apply(lambda p:(p>0).sum())
        gg=z[z.anchor=='event'].groupby(group)
        v['used']=gg.used.sum();v['inputs']=gg.inputs.sum()
        v['min']=f.effect.min();v['max']=f.effect.max();v['cohort']=cohort
        return v.reset_index()
    v=pd.concat([reports(q[q.person>1],'held'),reports(q,'full')])
    v.to_csv(out/'alignment.csv',index=False)
    for n,z in [('primary',q[q.person>1]),('all',q)]:
        y=z[(z.inward==0)&(z['mode']=='any')&(z.sensor!='display')]
        w=y.pivot(index=['person','sensor','measurement'],columns='anchor',values='reliability')
        ch={' '.join(k):c.event-c.target for k,c in w.groupby(['sensor','measurement'])}
        assert len(ch)==6 and all(len(f)==(19 if n=='primary'else 20)for f in ch.values())
        tests=corrected(ch);tests.to_csv(out/(n+'.csv'),index=False)
        if n=='primary':print(tests[['test','estimate','lo','hi','median','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(v[(v.cohort=='held')&(v['mode']=='any')].round(6).to_string(index=False))
def main(base):
    d=base/'s272';d.mkdir(exist_ok=True)
    out=ROOT/'results/S272';out.mkdir(exist_ok=True)
    t=pd.read_csv(base/'s268/legs.csv')
    q=pd.DataFrame([h for pid in range(1,21)for h in evaluate(base,pid,t)])
    q.to_csv(d/'people.csv',index=False)
    finish(q,out)
if __name__=='__main__':main(Path(sys.argv[1]))
