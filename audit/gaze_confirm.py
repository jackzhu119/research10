"""Post-S751 timing validation only; no changes to either eye score."""
import numpy as np,pandas as pd
from scipy.spatial import distance
from gaze_forecast import (gs,mv,IDS,xy,profile,source,ident,SCP,LAG,ALPHABET,GRID,json,name,
        seal as primary,BASE,ROOT,digest,tab)
from eye_choices import seal,path
from fit_views import parse

HERE=BASE/'s751clock'


def one(i):
    t,ok,gaze=xy(i)
    p=mv.physical(next(r for r in source(SCP)if ident(r)[0]==i and r['file'].endswith('.eeg')))
    names,_,_=parse(p.with_suffix('.vhdr'))
    a=np.memmap(p,dtype='<f4',mode='r').reshape(-1,len(names))
    v=a[:,[names.index(k)for k in ['Fp1','Fp2','Pz']]].astype(float)
    f=mv.name(mv.CB,i,1,'cal')
    tick=mv.load('onset',f)['t'].reshape(100,10)/300
    half=(tick[49,-1]+tick[50,0])/2.
    r=profile(t,ok,(v[:,0]+v[:,1])/2.-v[:,2],half,min(len(a)/300,t[-1]))
    j=int(r.argmax());lag=(j-LAG)/60
    with np.load(name(i))as z:old=z['timing'][0];check=z['timing'][2]
    np.testing.assert_allclose(r[LAG+round(old*60)],check,atol=1.e-10)
    grid=json.loads(GRID.read_text());pts=np.array([grid[k]for k in ALPHABET])
    with np.load(path(i))as z:s=z['pre'][0]
    for j,h in enumerate(tick[50:,0]):
        inside=(t>=h-1.5)&(t<=h-.75)&ok
        if h-.75>t[-1]or not inside.any():assert np.all(s[j]==0)
        else:
            med=np.array([np.quantile(gaze[inside,u],.5)for u in range(2)])
            z=distance.cdist(med[None,:],pts,'sqeuclidean')[0]
            np.testing.assert_allclose(-s[j]*.0242,z,atol=1.e-14,rtol=0)
    return dict(person=i,first=old,later=lag,delta=abs(old-lag),corr=r.max(),at_fixed=check)


def main():
    assert primary()==pd.read_csv(ROOT/'results/S745/forecast.csv').to_dict('records')[0]
    assert seal()==pd.read_csv(ROOT/'results/S751/seal.csv').to_dict('records')[0]
    gs.seal()
    d=pd.DataFrame([one(i)for i in IDS])
    HERE.mkdir(exist_ok=True);d.to_csv(HERE/'lags.csv',index=False)
    r=dict(n=len(d),distance_checks=len(d)*50*28,peak_min=d.later.min(),peak_median=d.later.median(),
           peak_max=d.later.max(),drift_median=d.delta.median(),drift_max=d.delta.max(),
           min_lead_at_peak=.75-d.later.max(),positive_lead_count=(d.later<.75).sum(),
           median_correlation=d['corr'].median(),median_at_training_lag=d.at_fixed.median(),
           **digest(list(HERE.glob('*'))))
    tab(751,'clock',[r]);print(r)


if __name__=='__main__':main()
