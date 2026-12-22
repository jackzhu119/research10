"""S190. Format identity by spectral coherence. No task prediction."""
from pathlib import Path
import zipfile,sys
import numpy as np
import pandas as pd
from scipy.signal import coherence
from fine_native import keys,checkfile,native,eeg
PILOT=[1,41,49,52,71,72,73,80,118,195,240]

def spectral(x,y):
    n=min(len(x),len(y))-500
    a=x[2000:n];b=y[2000:n].astype(float)
    keep=(np.ptp(a,axis=0)>0)&(np.ptp(b,axis=0)>0)
    if not keep.any():raise ValueError('No varying channel')
    f,c=coherence(a[:,keep],b[:,keep],fs=500,window='hann',nperseg=1000,
                  noverlap=500,detrend='constant',axis=0)
    assert c.shape==(501,int(keep.sum())) and np.isfinite(c).all()
    d={'constant':int((~keep).sum())}
    for key,i,j in [('task',4,30),('high',40,100)]:
        v=c[(f>=i)&(f<=j)]
        d[key]=np.median(v);d[key+'_mean']=np.mean(v)
    return d

def run(base,log,dest):
    for d in [log,dest]:d.mkdir(exist_ok=True,parents=True)
    raw=checkfile(base,'sourcedata');secondary=checkfile(base,'edffile')
    rec=[]
    with zipfile.ZipFile(raw) as z,zipfile.ZipFile(secondary) as ed:
        jobs=list(keys(z));mapped={(p,r):f for p,r,m,name,f in jobs}
        for i,(p,r,m,name,link) in enumerate(jobs,1):
            x,_,_,_=native(z,name)
            group='event' if p==6 else 'repeated' if p==10 else 'shared' if (p,r)==(9,8) else 'other'
            a=dict(index=i,pilot=i in PILOT,group=group,person=p,run=r)
            for method,file in [('same',link),('following',mapped[p,r%8+1])]:
                data,_,_=eeg(ed.read(file))
                rec.append(dict(**a,method=method,**spectral(x,data)))
            if p==6 or (p==9 and r==8) or p==10:
                b,_,_=eeg(ed.read(mapped[9,8]))
                rec.append(dict(**a,method='common',**spectral(x,b)))
            if i%80==0:print(i,flush=True)
    q=pd.DataFrame(rec)
    q.to_csv(log/'format.csv',index=False)
    s=pd.concat([v.groupby(['group','method']).agg(n=('task','size'),constant=('constant','sum'),smallest=('task','min'),median=('task','median'),
       largest=('task','max'),mean=('task_mean','mean'),high_median=('high','median'),high_mean=('high_mean','mean')).assign(scope=h)
       for h,v in [('all',q),('new',q[~q.pilot])]])
    s.to_csv(dest/'profile.csv')
    print(s[s.scope=='all'].round(6).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
