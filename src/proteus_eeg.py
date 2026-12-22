"""S214. From sham acquisition to online cues in two interfaces, no test adaptation."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from proteus_source import sources,read,slots,PRED
from fixed_sitstand import extract
from mi_four import fit
from multisite_source import columns,WIDE,sha
from multicell import rank_audit
from stats_common import describe,holm

WINDOWS=dict(pre=('cue',-1000),task=('cue',250),feedback=('feedback',250),late=('feedback',1250))

def features(key,raw,c,e):
    q,extra=slots(e,raw.shape[1])
    keep=(q.end>=0)&(q.feedback>=0)
    d=q[keep]
    idx=columns(c.name.tolist(),WIDE)
    out={'slot':d.slot.to_numpy(),'y':d.y.to_numpy(),'names':np.array(c.name.tolist(),str)}
    for name,(field,delay) in WINDOWS.items():
        start=d[field].to_numpy()+delay
        end=start+1000
        assert np.all(start-500>=0) and (end<=d.end).all()
        if name=='task':assert (end<=d.feedback).all()
        if name=='pre':assert (end==d.cue).all()
        for region,v in [('central',raw[idx]),('all',raw)]:out[name+'_'+region]=extract(v,start,1000,hz=500)
    # For later sensory-response checks only. 100-ms means, cue and feedback.
    for marker in ['cue','feedback']:
        t=d[marker].to_numpy()
        j=t[:,None]+np.arange(-1000,1250)
        z=raw[:,j].transpose(1,0,2)
        out['bins_'+marker]=z.reshape(len(t),len(c),45,50).mean(-1)
    return out

def prepare(job):
    key,f,c,e,tags,log=job
    x,info=read(f,c,e)
    v=features(key,x,c,e)
    path=log/(f.stem+'.npz')
    np.savez_compressed(path,**v)
    return dict(**tags,file=path.name,source=key,physical=info['digital_sha'],events=len(v['y']),
                bytes=path.stat().st_size,sha256=sha(path))

def analyze(job):
    table,log=job
    data=[];tags=[];layout=None
    for r in table.itertuples():
        with np.load(log/r.file) as v:
            if layout is None:layout=v['names']
            np.testing.assert_array_equal(v['names'],layout)
            data.append({k:v[k] for k in v.files if k not in ('bins_cue','bins_feedback','names')})
            tags.append(pd.DataFrame(dict(person=r.person,session=r.session,interface=r.interface,
                phase=r.phase,run=r.run,y=v['y'],slot=v['slot'])))
    meta=pd.concat(tags,ignore_index=True)
    assert len(tags)==6 and table['run'].nunique()==6
    train=meta.phase=='sham';target=meta[~train]
    assert len(target) in [120,126,132]
    out=[];store={}
    for region in ['central','all']:
        for win in WINDOWS:
            name=win+'_'+region
            c=np.concatenate([v[name] for v in data])
            model=fit(c[train],meta[train].y.to_numpy(),3)
            for k,x in vars(model).items():store[name+'_'+k]=x
            for z,g in target.groupby('run'):
                y=g.y.to_numpy();j=g.slot.to_numpy()
                assert np.array_equal(j,np.arange(len(j))) and np.all(np.bincount(y)==len(y)//3)
                s=model.predict(c[g.index])
                choices={win:s}
                if win=='task':
                    choices['lag']=-np.vstack([np.zeros((1,3)),s[:-1]])
                    choices['clock']=np.eye(3)[PRED[j%3]]
                for key,score in choices.items():
                    a=rank_audit(y,score,j%3)
                    if key=='clock':np.testing.assert_allclose(a['log_e'],0.,atol=1.e-12)
                    q=g.copy();q['region']=region;q['window']=key
                    q[['mi','sub','word']]=score
                    for col,v in a.items():q[col]=v
                    out.append(q)
    path=log/('models-%02d-%d.npz'%(meta.person.iloc[0],meta.session.iloc[0]))
    np.savez_compressed(path,**store)
    return pd.concat(out,ignore_index=True)

def summarize(a,dest):
    keys=['region','interface','window'];metrics=['accuracy','log_e','quota','chance','available']
    def mean(data,base):
        return data.groupby(base+['person','session','run'])[metrics].mean().groupby(
            base+['person','session']).mean().groupby(base+['person']).mean()
    v=mean(a,keys);m=v.groupby(keys).mean()
    m.to_csv(dest/'summary.csv')
    by=keys+['y'];mean(a,by).groupby(by).mean().to_csv(dest/'by_task.csv')
    tests=[]
    for arm,g in v.xs('central',level='region').groupby('interface'):
        def w(key):return g.xs(key,level='window')
        r=w('task')
        for name,x in dict(accuracy=r.accuracy-1/3,above_pre=r.accuracy-w('pre').accuracy,
                         evidence=r.log_e,feedback=w('feedback').log_e-r.log_e).items():
            tests.append(dict(interface=arm,contrast=name,**describe(x)))
    b=pd.DataFrame(tests)
    for k in ['p','sign_p']:b['holm_'+k]=holm(b[k])
    b.to_csv(dest/'effects.csv',index=False)
    print(m[['accuracy','log_e','quota']].round(5).to_string())
    print(b[['interface','contrast','estimate','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))

def main(root,design,old,log,dest,workers):
    for p in [dest,log]:p.mkdir(exist_ok=True,parents=True)
    jobs=[(*job,log) for job in sources(root,design)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        r=pd.DataFrame(list(pool.map(prepare,jobs)))
    t=pd.read_csv(old/'source.csv').set_index('file')
    assert len(r)==84 and r.events.sum()==2648
    np.testing.assert_array_equal(t.loc[r.source].digital_sha,r.physical)
    r.to_csv(log/'inputs.csv',index=False)
    jobs=[(g,log) for _,g in r.groupby(['person','session'])]
    assert len(jobs)==14
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a=pd.concat(pool.map(analyze,jobs),ignore_index=True)
    assert len(a)==1692*2*6
    a.to_csv(log/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    r.groupby(['interface','phase']).agg(people=('person','nunique'),runs=('file','size'),included=('events','sum')).to_csv(dest/'coverage.csv')
    summarize(a,dest)
if __name__=='__main__':main(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
