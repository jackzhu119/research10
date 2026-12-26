"""S329. Inspect assignability without waveform outcomes."""
from pathlib import Path
from math import comb
import io,sys,zipfile
import numpy as np
import pandas as pd
from attention_design import ROOT

def same(x):
    n=np.bincount(x)
    return np.sum(n*(n-1))/(len(x)*(len(x)-1))
def audit(x,groups):
    r,n=x.shape
    assert (np.sort(x)==np.arange(n)).all()
    def collide(code):
        h=np.bincount(code.ravel()).astype('i8')
        return int(h@(h-1)//2)
    g=dict(all_distinct=len({tuple(v)for v in x}),expected_positions=comb(r,2),
        exact_positions=collide(x+n*np.arange(n)),expected_pairs=comb(r,2)*(n-1)/n,
        exact_pairs=collide(n*x[:,:-1]+x[:,1:]),
        expected_halves=n*r/4,halves=float(((np.bincount(x[:,:n//2].ravel())-r/2)**2).sum()))
    for name,y in groups.items():
        v=y[x]
        g['expected_'+name]=same(y);g[name]=(v[:,1:]==v[:,:-1]).mean()
    return g
def review(b):
    data=[];groups=None;orders=[];patterns=[];fillers=[];pix=[]
    with zipfile.ZipFile(b/'s282meta/on004018.zip')as z:
        for f in sorted(t for t in z.namelist()if t.endswith('_events.tsv')):
            df=pd.read_csv(io.BytesIO(z.read(f)),sep='\t',keep_default_na=False)
            a=df[df.istarget==0]
            v=a[['stimulusnumber','stimulusname','levelA','levelB','levelC','withinexemplarnumber']].drop_duplicates().sort_values('stimulusnumber')
            assert len(v)==v.stimulusname.nunique()==200
            if not pix:pix.append(v.reset_index(drop=True))
            else:pd.testing.assert_frame_equal(pix[0],v.reset_index(drop=True))
            if groups is None:
                groups={key:np.unique(v[key],return_inverse=True)[1]for key in ['levelA','levelB','levelC','withinexemplarnumber']}
            u=a.stimulusnumber.to_numpy(int).reshape(40,200)-1
            hz=1000//int(np.median(np.diff(df.onset)))
            g=audit(u,groups)
            assert (a.trialnumber.to_numpy().reshape(40,-1)==np.arange(1,41)[:,None]).all()
            for k,x in df.groupby('trialnumber'):
                t=x.istarget.to_numpy()
                fillers.append((hz,k,t.sum(),np.flatnonzero(t)[0],len(t)-1-np.flatnonzero(t)[-1]))
                patterns.append(tuple(np.flatnonzero(t)))
            data.append(dict(person=f.split('/')[0],hz=hz,**g))
            orders.append(u)
    d=pd.DataFrame(data)
    a=np.vstack(orders);assert a.shape==(1280,200)
    assert len({tuple(x)for x in a})==len(a)
    # Circular shifts and exact reversals are another potential kind of script reuse.
    def rotate(x):return tuple(np.roll(x,-np.argmin(x)))
    y={min(rotate(x),rotate(x[::-1]))for x in a}
    print('orders up to rotation/reversal',len(y),'target patterns',len(set(patterns)))
    out=ROOT/'results/S329';out.mkdir(exist_ok=True)
    h=d.drop(columns='person').groupby('hz').mean().reset_index()
    g=pd.DataFrame(fillers,columns=['hz','trial','fillers','lead','tail']).groupby('hz').agg(
        sequences=('trial','size'),min_early=('lead','min'),min_late=('tail','min'),targets=('fillers','sum'))
    h=h.merge(g.reset_index())
    h['global_upto_rot_reverse']=len(y);h['global_target_patterns']=len(set(patterns))
    h.to_csv(out/'orders.csv',index=False)
    print(h.T.round(5).to_string())
    folder=b/'s329audit';folder.mkdir(exist_ok=True)
    d.to_csv(folder/'orders.csv',index=False)
if __name__=='__main__':review(Path(sys.argv[1]))

