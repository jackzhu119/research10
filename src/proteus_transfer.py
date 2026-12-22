"""S215. Hold out one acquisition interface, then cross measurement epochs."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from proteus_eeg import sha,fit,WINDOWS,rank_audit,describe,holm

def load_record(path,row):
    f=path/row.file
    if f.stat().st_size!=row.bytes or sha(f)!=row.sha256:raise ValueError('Training data integrity')
    with np.load(f) as d:return {k:d[k] for k in d.files}

def score_pair(y,z,a,b):
    m=(y==a)|(y==b)
    return np.where(m,.5+.5*np.sign((z[:,b]-z[:,a])*(2.*(y==b)-1)),np.nan)

def run_scores(y,z):
    assert len(y) in (30,36) and np.all(np.bincount(y)==len(y)//3)
    g=np.arange(len(y))%3
    u=rank_audit(y,z,g)
    altered=z+np.eye(3)[2-g]*100
    np.testing.assert_allclose(rank_audit(y,altered,g)['log_e'],u['log_e'],atol=1.e-12)
    u.update(mi_sub=score_pair(y,z,0,1),mi_word=score_pair(y,z,0,2),sub_word=score_pair(y,z,1,2))
    return u

def analyze(job):
    folder,table,log=job
    trials=[(r,load_record(folder,r)) for r in table.itertuples()]
    info=[]
    for train,x in trials:
        if train.phase!='sham':continue
        for region in ['central','all']:
            for a in WINDOWS:
                label=a+'_'+region
                m=fit(x[label],x['y'],3)
                np.savez_compressed(log/f'P{train.person:02}-{train.session}-{train.interface}-{label}.npz',**vars(m))
                for test,d in trials:
                    if test.phase!='online':continue
                    assert np.array_equal(d['names'],x['names']) and d['slot'][0]==0
                    for b in WINDOWS:
                        z=m.predict(d[b+'_'+region])
                        y=d['y'];q=run_scores(y,z)
                        info.append(pd.DataFrame(dict(person=test.person,session=test.session,run=test.run,
                            interface=test.interface,train=train.interface,arm='same' if test.interface==train.interface else 'other',
                            origin=a,window=b,region=region,slot=d['slot'],y=y,mi=z[:,0],sub=z[:,1],word=z[:,2],**q)))
    return pd.concat(info,ignore_index=True)

def summarize(d,dest):
    key=['region','interface','arm','origin','window']
    cols=['accuracy','log_e','mi_sub','mi_word','sub_word']
    per=d.groupby(key+['person','session','run'])[cols].mean().groupby(
        key+['person','session']).mean().groupby(key+['person']).mean()
    a=per.groupby(key).mean()
    a.to_csv(dest/'transfer.csv')
    tests=[]
    picked=per.xs(('all','other','task'),level=('region','arm','origin'))
    for n,v in picked.groupby('interface'):
        t=v.xs('task',level='window');b=v.xs('pre',level='window')
        for tag,x in dict(accuracy=t.accuracy-1/3,evidence=t.log_e,nonmotor=t.sub_word-.5,above_pre=t.accuracy-b.accuracy).items():
            tests.append(dict(interface=n,measure=tag,**describe(x)))
    r=pd.DataFrame(tests)
    for k in ['p','sign_p']:r['holm_'+k]=holm(r[k])
    r.to_csv(dest/'effects.csv',index=False)
    print(a.xs(('task','task'),level=('origin','window')).round(5).to_string())
    print(r[['interface','measure','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(a.xs(('all','other'),level=('region','arm')).accuracy.unstack().round(4).to_string())

def main(folder,log,dest,workers):
    for p in [log,dest]:p.mkdir(exist_ok=True,parents=True)
    t=pd.read_csv(folder/'inputs.csv')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a=pd.concat(pool.map(analyze,[(folder,x,log) for _,x in t.groupby(['person','session'])]),ignore_index=True)
    assert len(a)==1692*2*2*4*4
    a.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summarize(a,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
