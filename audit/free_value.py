"""S773. Score agreement with a logged choice only. No free-typing target."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np,pandas as pd
from free_transfer import (ROOT,BASE,tab,OUT,stamp,METHODS,tasks,digest,split_max,
                                   state,HOME,ID,DATA,clocks)
from free_clock import SAVE as prior
from layout_readout import correct,paired
SAVE=BASE/'s773result'


def read(job):
    i,a=job
    b=(HOME/ID/a['file']).read_bytes()
    assert sha256(b).hexdigest()==a['sha256']
    head,x=state(b)
    with np.load(OUT/f'{i:02}.npz')as z:
        p=z['prob'];prior=z['pure'];ix=z['indices'];person=int(z['person'])
        assert z['methods'].tolist()==METHODS
        pos=z['position'];unseen=z['undisplayed']
        np.testing.assert_array_equal(p[:,:,0],split_max(z['evidence']))
    y=x['SelectedTarget']
    q=x['PhaseInSequence']==2
    first=np.flatnonzero(np.diff(q.astype(int),prepend=0)>0)
    end=np.flatnonzero(np.diff(q.astype(int),append=0)<0)+1
    t=np.flatnonzero(np.diff(x['StimulusBegin'],prepend=0)>0)
    with np.load(DATA/'design'/(a['file'].split('/')[-1].removesuffix('.dat')+'.npz'))as z:
        d=z['display']
    vals=[]
    for j,h in enumerate(ix):
        cut=(t>=first[h])&(t<end[h]);m=d[cut];s=t[cut]
        k,_,v=clocks(m,s,int(end[h]),256)
        np.testing.assert_array_equal(pos[j],[end[h],k,len(m)])
        np.testing.assert_array_equal(prior[j],v[0])
        assert unseen[j]==(s[k]>s[2]+154)
        stop=first[h+1]if h+1<len(first)else len(y)
        u=np.unique(y[end[h]:stop])
        codes=u[u>0]
        if not len(codes):continue
        assert len(codes)==1 and 1<=codes[0]<=36
        a0=codes[0]-1
        for r,name in enumerate(['early','final']):
            vals.append(dict(person=person,file=i,trial=h,when=name,unseen=int(unseen[j]),pure=prior[j,a0],
                **dict(zip(METHODS,p[j,r,:,a0]))))
    return vals


def main():
    assert stamp()==pd.read_csv(ROOT/'results/S773/seal.csv').iloc[0].to_dict()
    f=prior/'audit.csv'
    assert digest([f])==pd.read_csv(ROOT/'results/S771/readout.csv').iloc[0].to_dict()
    labels=pd.read_csv(f).query('valid==1')
    with ProcessPoolExecutor(3)as p:data=pd.DataFrame([s for r in p.map(read,enumerate(tasks()))for s in r])
    keys=['file','trial','person']
    d=data.merge(labels[keys+['condition','credit_clock']],on=keys,validate='many_to_one')
    assert len(d)==len(data)
    np.testing.assert_allclose(d.pure,d.credit_clock,rtol=0,atol=1.e-14)
    SAVE.mkdir(exist_ok=True);t=SAVE/'decisions.csv';d.to_csv(t,index=False)
    tests=[];full=[]
    for (c,b),z in d.groupby(['condition','when']):
        for cut,a in [('available',z),('completers',z[z.person!=5])]:
            h=a.groupby('person').mean(numeric_only=True)
            gains=a.clock-a.eeg
            r=dict(condition=c,budget=b,cohort=cut,recorded=len(labels[labels.condition==c]),
              commands=len(a),unseen=a.unseen.sum(),people=len(h),**h[METHODS+['pure']].mean().to_dict(),
              improved=gains.clip(lower=0).sum(),spoiled=-gains.clip(upper=0).sum())
            full.append(r)
            if cut=='available':
                tests.append(dict(**r,**paired(h.clock-h.eeg,773)))
    assert len(tests)==6
    correct(tests)
    for k,v in [('primary',tests),('agreement',full),('readout',[digest([t])])]:tab(773,k,v)
    print(pd.DataFrame(tests)[['condition','budget','recorded','commands','unseen','eeg','clock',
           'pure','change','lo','hi','wins','losses','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()
