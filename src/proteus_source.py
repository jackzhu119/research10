"""S212. Reconcile raw PROTEUS cue timing and score three-class schedules."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import factorial,prod
from hashlib import sha256
import json,sys
import numpy as np
import pandas as pd
import pyedflib
from multisite_source import sha
from stats_common import describe,holm

ROOT=Path(__file__).resolve().parents[1]
TASKS=['mi','sub','word']
PRED=np.array([2,1,0])

def sources(root,design):
    a=pd.read_csv(ROOT/'catalog/source_Proteus_signals.csv')
    t=pd.read_csv(ROOT/'catalog/Designs_metadata.csv').query("dataset=='Proteus'")
    def check(base,row):
        f=base/'Proteus'/row.file
        if sha(f)!=row.sha256 or f.stat().st_size!=row.bytes:raise ValueError('File identity failure')
        return f
    tech={r.file:check(root,r) for r in a.itertuples()}
    events={r.file:check(design,r) for r in t.itertuples() if r.file.endswith('_events.tsv')}
    for key,f in tech.items():
        if not key.endswith('_eeg.edf'):continue
        prefix=key.removesuffix('eeg.edf')
        c=pd.read_table(tech[prefix+'channels.tsv']);e=pd.read_table(events[prefix+'events.tsv'])
        m=json.loads(tech[prefix+'eeg.json'].read_text())
        parts=f.name.split('_');task=m['TaskName']
        assert parts[2]=='task-'+task and m['SamplingFrequency']==500
        assert m['EEGChannelCount']==len(c)==41 and c.name.is_unique
        assert (c.type=='EEG').all() and (c.sampling_frequency==500).all() and (c.units=='µV').all()
        fields=dict(person=int(parts[0][5:]),session=int(parts[1][4:]),run=int(parts[3][4:]),task=task,
               interface='BH' if task.endswith('BH') else 'Graz',phase='online' if task.startswith('Online') else 'sham')
        assert ('sham feedback' in m['TaskDescription'])==(fields['phase']=='sham')
        yield key,f,c,e,fields

def read(f,c,e):
    with pyedflib.EdfReader(str(f)) as v:
        assert c.name.tolist()==v.getSignalLabels() and np.all(v.getSampleFrequencies()==500)
        assert all(v.getPhysicalDimension(i) in ['uV','µV'] for i in range(41))
        t,l,s=v.readAnnotations()
        keep=s!='BAD_ACQ_SKIP'
        np.testing.assert_array_equal(s[keep].astype(int),e.value)
        np.testing.assert_array_equal(np.rint(t[keep]*500),e['sample'])
        np.testing.assert_allclose(e.onset,t[keep],atol=1.e-5,rtol=0)
        n=v.getNSamples();assert (n==n[0]).all()
        if keep.all():stop=int(n[0])
        else:
            assert sum(~keep)==1
            stop=int(round(t[~keep][0]*500))
            assert 0<=n[0]-stop<=500
        q=np.array([v.readSignal(i,digital=True) for i in range(41)])[:,:stop]
        u=np.array([v.readSignal(i) for i in range(41)])[:,:stop]
        step=(v.getPhysicalMaximum()-v.getPhysicalMinimum())/(v.getDigitalMaximum()-v.getDigitalMinimum())
        info=dict(events=len(e),padding=int(n[0]-stop),samples=stop,max_step=step.max(),
          poor=int(step.max()>1.),non_good=int((c.status!='good').sum()),digital_sha=sha256(q.tobytes()).hexdigest())
    assert np.isfinite(u).all() and (np.ptp(u,axis=1)>0).all()
    return u,info

def slots(e,stop):
    t=e['sample'].to_numpy()
    starts=np.flatnonzero(e.value==768)
    cues=np.flatnonzero(e.trial_type.isin(TASKS))
    assert np.array_equal(np.searchsorted(starts,cues,side='right'),np.arange(1,len(cues)+1))
    ends=np.r_[starts[1:],len(e)]
    rows=[]
    for slot,(i,k,j) in enumerate(zip(starts,cues,ends)):
        y=int(e.value[k]-33024)
        assert 0<=y<3 and e.trial_type[k]==TASKS[y]
        def get(code):
            v=np.flatnonzero(e.value.to_numpy()[i:j]==code)
            if len(v)>1:raise ValueError('Duplicate')
            return int(t[i+v[0]]) if len(v) else -1
        fix=get(786);feedback=get(781);end=get(800)
        if not t[i]<=fix<t[k]<stop:raise ValueError('Impossible order')
        assert feedback==-1 or t[k]<feedback<stop
        assert end==-1 or t[k]<end<=stop
        last=end if end>0 else stop
        rows.append(dict(slot=slot,y=y,start=t[i],fix=fix,cue=t[k],feedback=feedback,end=end,
                     end_available=last,pre=t[k]-fix,delay=feedback-t[k] if feedback>0 else np.nan,
                     after=last-feedback if feedback>0 else np.nan))
    assert len(rows)==len(cues)
    return pd.DataFrame(rows),len(starts)-len(rows)

def counts(y):
    y=np.asarray(y,int)
    return np.bincount((np.arange(len(y))%3)*3+y,minlength=9).reshape(3,3)

@lru_cache(maxsize=4)
def uniform(m):
    # Integer counts of distinct schedules in each contingency table.
    a=[(i,j,m-i-j) for i in range(m+1) for j in range(m-i+1)]
    ways=Counter()
    for x in a:
        for y in a:
            z=tuple(m-i-j for i,j in zip(x,y))
            if min(z)<0:continue
            h=x+y+z
            ways[sum(i*i for i in h)]+=factorial(m)**3//prod(factorial(i) for i in h)
    assert sum(ways.values())==factorial(3*m)//factorial(m)**3
    return ways

def fit(c):
    options=np.array(list(permutations(range(3))))
    return options[c[np.arange(3),options].sum(1).argmax()]

def schedule(t,dest):
    events=t.groupby('file')
    records=[];byrun={}
    for key,x in events:
        r=x.iloc[0];y=x.y.to_numpy()
        good=len(y) in (30,36) and np.unique(np.bincount(y,minlength=3)).size==1
        if not good:continue
        c=counts(y);m=len(y)//3
        ways=uniform(m)
        p=sum(v for k,v in ways.items() if k>=(c*c).sum())/sum(ways.values())
        byrun[key]=c
        records.append(dict(interface=r.interface,phase=r.phase,person=r.person,file=key,n=len(y),
            expected=(1+2*(1-2/(3*m))**m)/3,absolute=c[np.arange(3),PRED].sum()/len(y),tail=p,
            sequence=bytes(y.tolist()).hex()))
    d=pd.DataFrame(records)
    out=[];tab=[]
    for (inter,role),g in d.groupby(['interface','phase']):
        total=sum(byrun[f] for f in g.file)
        tab.extend(dict(interface=inter,phase=role,position=j+1,**dict(zip(TASKS,total[j]))) for j in range(3))
        for i,r in g.iterrows():
            learn=g[g.person!=r.person]
            if len(learn):
                chosen=fit(sum(byrun[f] for f in learn.file))
                d.loc[i,'peer']=byrun[r.file][np.arange(3),chosen].sum()/r.n
                d.loc[i,'mapping']=''.join(map(str,chosen))
        out.append(dict(interface=inter,phase=role,people=g.person.nunique(),runs=len(g),
                 distinct=g.sequence.nunique(),cues=g.n.sum(),tail_min=g['tail'].min(),
                 tail_below_05=(g['tail']<.05).sum(),mapping=''.join(map(str,fit(total)))))
    pd.DataFrame(tab).to_csv(dest/'cells.csv',index=False)
    mean=d.groupby(['interface','phase','person'])[['expected','absolute','peer']].mean()
    v=pd.DataFrame(out).set_index(['interface','phase']).join(mean.groupby(['interface','phase']).mean())
    v.to_csv(dest/'orders.csv')
    tests=[]
    for inter,g in mean.xs('online',level='phase').groupby('interface'):
        for term in ['absolute','peer']:
            tests.append(dict(interface=inter,method=term,**describe(g[term]-1/3)))
    b=pd.DataFrame(tests)
    for name in ['p','sign_p']:b['holm_'+name]=holm(b[name])
    b.to_csv(dest/'effects.csv',index=False)
    print(v.round(5).to_string());print(b[['interface','method','estimate','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
    return d

def run(root,design,log,dest):
    for f in [log,dest]:f.mkdir(exist_ok=True,parents=True)
    stats=[];rows=[]
    for key,f,c,e,fields in sources(root,design):
        x,info=read(f,c,e)
        q,extra=slots(e,x.shape[1]);r=dict(file=key,**fields)
        stats.append(dict(**r,**info,cues=len(q),missing_fb=sum(q.feedback<0),missing_end=sum(q.end<0),extra=extra))
        rows.append(q.assign(**r))
    t=pd.DataFrame(stats)
    assert len(t)==84 and t.digital_sha.is_unique
    u=pd.concat(rows,ignore_index=True)
    t.to_csv(log/'source.csv',index=False);u.to_csv(log/'trials.csv',index=False)
    key=['interface','phase']
    a=t.groupby(key).sum(numeric_only=True)[['events','cues','samples','padding','poor','non_good','extra','missing_fb','missing_end']]
    a['records']=t.groupby(key).size()
    for name in ['pre','delay','after']:
        for agg in ['min','median','max']:a[name+'_'+agg]=u.groupby(key)[name].agg(agg)/500
    a.to_csv(dest/'timing.csv');print(a.to_string())
    d=schedule(u,dest)
    d.to_csv(log/'orders.csv',index=False)

if __name__=='__main__':run(*map(Path,sys.argv[1:5]))
