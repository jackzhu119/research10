"""S344. ERP CORE flankers. All event codes from native BIDS tables."""
from pathlib import Path
import io,zipfile,json
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT

def panels(z,p):
    d=pd.read_csv(io.BytesIO(z.read(p)),sep='\t')
    params=json.loads(z.read(p.replace('events.tsv','eeg.json')))
    fs=float(params['SamplingFrequency'])
    sample=d['sample'].to_numpy()
    assert fs==1024 and np.all(np.diff(sample)>=0)
    # BIDS seconds use four decimals. These sample labels are one-based.
    off=sample-1-fs*d.onset.to_numpy()
    assert np.array_equal(np.rint(fs*d.onset),sample-1)
    assert np.max(abs(off))<=fs*.00005+1.e-9
    pos=np.flatnonzero(d.trial_type.eq('stimulus'))
    gaps=np.diff(sample[pos])
    idx=np.argsort(gaps)
    cuts=np.sort(idx[-9:]+1)
    assert gaps[idx[-9]]>gaps[idx[-10]]
    val=d.value.to_numpy(int)
    assert np.isin(val[pos],[11,12,21,22]).all()
    other=np.flatnonzero(~d.trial_type.eq('stimulus'))
    assert d.trial_type.iloc[other].eq('response').all()
    code=json.loads(z.read('task-flankers_events.json'))['value']['Levels']
    assert all(str(v)in code for v in np.unique(val))
    for v in np.unique(val[other]):
        assert ('(correct)'in code[str(v)])==(v//100==v%10)
    result=[];log=[]
    for j,ix in enumerate(np.split(np.arange(len(pos)),cuts)):
        f=val[pos[ix]]
        intact=len(f)==40
        if intact:assert np.array_equal(np.sort(f),np.repeat([11,12,21,22],10))
        a=np.zeros((len(ix),5))
        for i,s in enumerate(ix):
            t=pos[s];end=pos[s+1]if s+1<len(pos)else len(d)
            a[i,0]=(val[t]//10-1)*2+(val[t]%10-1)
            if t+1==end:continue
            r=val[t+1]
            assert r%100==val[t]
            dt=(sample[t+1]-sample[t])/fs
            assert dt>0
            a[i,1:]=[r//100==val[t]%10,1,dt,end-t-2]
        if intact:result.append((j,a))
        log.append(dict(length=len(ix),intact=intact,absent=int(np.sum(a[:,2]==0)),
                   extra=int(a[:,4].sum()),outside=int((a[:,3]>1.4).sum())))
    return result,log,float(gaps[idx[-9]]/fs),float(gaps[idx[-10]]/fs),float(np.max(abs(off)))

def run():
    b=BASE/'s344arrays';b.mkdir(exist_ok=True)
    out=ROOT/'results/S344';out.mkdir(exist_ok=True)
    logs=[];sep=[];rows=[]
    with zipfile.ZipFile(BASE/'s282meta/nm000132.zip')as z:
        keys=sorted(p for p in z.namelist()if p.endswith('_task-flankers_events.tsv'))
        assert len(keys)==40
        for j,p in enumerate(keys):
            v,a,l,h,g=panels(z,p)
            logs.extend(dict(person=j,**x)for x in a)
            sep.append([l,h,g])
            for k,r in v:rows.append((j,k,r))
    assert np.min(sep,axis=0)[0]>np.max(sep,axis=0)[1]
    pid,ix,values=map(np.asarray,zip(*rows))
    y=values[:,:,0].astype(int)
    assert len(pid)==395 and len(np.unique(y,axis=0))==395
    f=b/'native.npz'
    d=dict(person=pid,group=ix,stim=y,correct=values[:,:,1],available=values[:,:,2],
           time=values[:,:,3],extra=values[:,:,4])
    np.savez_compressed(f,**d)
    with np.load(f,allow_pickle=False)as h:
        for k,x in d.items():np.testing.assert_array_equal(h[k],x)
    t=pd.DataFrame(logs);t.to_csv(b/'panels.csv',index=False)
    agg=t.groupby('intact').agg(people=('person','nunique'),groups=('person','size'),
          stimuli=('length','sum'),absent=('absent','sum'),extra=('extra','sum'),later_1400ms=('outside','sum'))
    agg['max_internal']=np.max(sep,axis=0)[1];agg['min_separation']=np.min(sep,axis=0)[0]
    agg['max_clock_samples_after_one_based']=np.max(sep,axis=0)[2]
    agg.to_csv(out/'design.csv')
    st=[]
    for tag,w in [('joint',y),('conflict',y//2),('target',y%2)]:
        for lag in range(1,9):
            same=(w[:,lag:]==w[:,:-lag]).mean(1);p=(40/len(np.unique(w))-1)/39
            dif=np.array([same[pid==j].mean()-p for j in range(40)])
            st.append(dict(label=tag,lag=lag,rate=same.mean(),expected=p,gap=dif.mean(),
                           person_t=dif.mean()/dif.std(ddof=1)*np.sqrt(40)))
    s=pd.DataFrame(st);s.to_csv(out/'schedule.csv',index=False)
    print(agg.to_string());print(s.groupby('label').person_t.agg(['min','max']))
if __name__=='__main__':run()
