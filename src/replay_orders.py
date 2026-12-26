"""External order screen. Never uses a sensor sample or reaction time for matching.

One tuple per file and coding. Source folders are the clustering unit *within*
a release. Matching across named tasks is deliberately excluded. Timing, local
permutation orbit size and equality up to renaming are descriptive controls.
"""
from collections import Counter,defaultdict
from pathlib import Path
from math import lgamma,log
import io,re,sys,zipfile,hashlib
import numpy as np
import pandas as pd
from replay_source import ROOT,events,plan

CORE='nm000132'
VIS='on007056'
AUD='on007069'
YOUNG='on006480'
OLD='on006466'
BASE={'passive':106,'active':113,'passiveS':125,'activeS':132}
SPELL={'nm000136','nm000195','nm000199','nm000202','nm000215','nm000217','nm000244'}
ATT={'on004816','on004817'}
ROWS=['dataset','task','code']

def taskname(k,p):
    a=p.split('_task-')[1].split('_')[0]
    if k=='on000117':return a+'_'+p.split('/')[1][4:]
    return a

def unpack(b):
    d=pd.read_csv(io.BytesIO(b),sep='\t',keep_default_na=False,dtype=str)
    for col in ('value','trial_type'):
        if col in d:d[col]=d[col].str.strip()
    return d

def numeric(d,c):
    return pd.to_numeric(d[c],errors='coerce')

def codes(k,t,d):
    """Return a dict of views, indexed by original event-table row."""
    if k==CORE or k in [VIS,AUD]:
        v=numeric(d,'value')
        if k==CORE:v=v[d.trial_type=='stimulus']
        if t in ('MMN','AuditoryOddball'):
            v=v[v.isin([70,80])]  # excludes 180 initial standard sequence
            return dict(tone=v.astype(int))
        if t in ('P3','VisualOddball'):
            v=v[v.floordiv(10).between(1,5) & v.mod(10).between(1,5)].astype(int)
            return dict(marker=v,letter=v%10,target=(v//10==v%10).astype(int))
        if t=='N170':return dict(image=v.astype(int),category=d.event_type.loc[v.index])
        if t=='N2pc':return dict(marker=v.astype(int),side=(v//10%10).astype(int))
        if t=='N400':
            x=v[v//100==2].astype(int)
            return dict(marker=v.astype(int),relation=x//10%10)
        if t=='flankers':return dict(marker=v.astype(int),congruence=(v//10).astype(int))
        raise ValueError(t)
    if k=='nm000127':
        return dict(frequency=d.trial_type)
    if k in SPELL:
        s=d.trial_type
        return dict(target=s[s.isin(['Target','NonTarget'])])
    if k=='nm001192':
        if t.startswith('rest'):return {}
        v=numeric(d,'trial_type')
        if t=='oddball':return dict(tone=v[v.isin([1,11])].astype(int))
        v=v[v.between(1,30)|v.between(101,130)].astype(int)
        return dict(sound=v%100,target=v//100)
    if k=='on003061':
        f=d.value.str.replace(r'_with_repons?e$','',regex=True)
        return dict(tone=f[(d.trial_type=='stimulus')&f.isin(['standard','noise','oddball'])])
    if k=='on003620':
        s=d.trial_type.str.lower()
        v=s[s.str.startswith(('t_','ntcount_','ntdontcount_'))|s.isin(['target','non_target'])]
        return dict(target=v.str.startswith('t').astype(int))
    if k=='on004018':
        return dict(image=d.stimulusnumber,category=d.levelA,target=d.istarget)
    if k in ['on004574','on005429']:return {}  # cue phases / epoch indices only
    if k in (OLD,YOUNG):
        v=numeric(d,'trial_type'if 'trial_type' in d else 'value')
        out={}
        for u,a in BASE.items():
            if k==OLD and t!=u:continue
            w=v[v.between(a,a+2)].astype(int)-a
            out.update({('tone'if k==OLD else u):w})
        if k==YOUNG:
            out['marker']=v[v.isin([i+j for i in BASE.values() for j in range(3)])].astype(int)
        return out
    if k in ATT:
        return dict(pair=d.objectstimnumber+'|'+d.letterstimnumber,object=d.objectstimnumber,
                    letter=d.letterstimnumber,target_pair=d.objecttarget+'|'+d.lettertarget,
                    stream=d.loc[d.stimnumber=='0','streamnumber'])
    if k=='on000117':
        s=d.trial_type;v=s[s.str.fullmatch('(Ini|Imm|Del)(UF|SF|FF)')]
        return dict(image=d.stim_file.loc[v.index],marker=v,kind=v.str[-2:])
    raise ValueError('unrecognized release')

def canonical(z):
    table={}
    return tuple(table.setdefault(s,len(table))for s in z)

def period(x):
    """Exact repetition, not a prefix ending partway through another copy."""
    n=len(x)
    for j in range(1,int(n**.5)+1):
        if n%j:continue
        if x[:j]*(n//j)==x:return j
    for j in range(int(n**.5),1,-1):
        if n%j==0 and x[:n//j]*j==x:return n//j
    return n

def entropy(x):
    return (lgamma(len(x)+1)-sum(lgamma(v+1)for v in Counter(x).values()))/log(2)

def orders(base,k,scope):
    for p,b in events(base,k,scope):
        d=unpack(b)
        task=taskname(k,p)
        subj=p.split('/')[0]
        data=codes(k,task,d)
        t=numeric(d,'onset')
        if not data:data={'unavailable':d.iloc[:0,0]}
        for code,series in data.items():
            v=tuple(str(a)for a in series)
            # Comparison within a release using native onset units, rounded
            # only at precision 1e-6 to tolerate decimal parsing artifacts.
            ticks=t.loc[series.index].to_numpy()
            gaps=tuple(np.round(np.diff(ticks),6))
            yield dict(dataset=k,task=task,code=code,file=p,subject=subj,scope=scope,
                       rows=len(d),n=len(v),colors=len(set(v)),word=v,gaps=gaps,
                       monotone=int(np.isfinite(ticks).all()and np.all(np.diff(ticks)>0)),
                       period=period(v),bag_bits=entropy(v),
                       pair_bits=sum(a!=b for a,b in zip(v[::2],v[1::2])))

def matches(a,b):
    """Cross-subject hits. Multiple records of one participant never count as different people."""
    pool=defaultdict(set);gaps=defaultdict(set);canon=defaultdict(set);sufficient=set()
    for r in b:
        if r['colors']<2:continue
        v=r['word'];s=r['subject']
        pool[v].add(s);gaps[v,r['gaps']].add(s)
        canon[canonical(v)].add(s)
        sufficient.add(len(v))
    z=[]
    for r in a:
        v=r['word'];s=r['subject']
        eligible=r['colors']>=2
        hit=bool(pool.get(v,set())-{s})
        gap=bool(gaps.get((v,r['gaps']),set())-{s})
        ren=bool(canon.get(canonical(v),set())-{s})
        z.append(dict(**{k:u for k,u in r.items()if k not in ('word','gaps')},matched=int(hit),
                      renaming=int(ren),same_gaps=int(gap),eligible=int(eligible),
                      has_length=int(len(v)in sufficient),templates=len(pool.get(v,set())-{s})))
    df=pd.DataFrame(z)
    by=df.groupby('subject')
    r=by.matched.sum()
    return dict(people=len(r),runs=len(z),eligible_people=int(by.eligible.max().sum()),
                eligible_runs=int(df.eligible.sum()),same_length=int(df.has_length.sum()),
                hit_runs=int(df.matched.sum()),hit_people=int(r.gt(0).sum()),
                all_runs_hit_people=int(by.matched.min().sum()),same_gaps=int(df.same_gaps.sum()),
                renamed=int(df.renaming.sum()),distinct=len({w['word']for w in a if w['colors']>1}),
                min_len=int(df.n.min()),max_len=int(df.n.max()),nonincreasing=int((1-df.monotone).sum()),
                periodic_runs=int(df.period.lt(df.n).sum()),median_bag_bits=df.bag_bits.median(),
                median_free_pairs=df.pair_bits.median()),z

def sourcecounts(records):
    paths={r['file']:r for r in records}
    return dict(subjects=len({r['subject']for r in records}),tsv=len(paths),rows=sum(r['rows']for r in paths.values()),
                usable=len({r['file']for r in records if r['colors']>=2}),
                single_code=len({r['file']for r in records if r['colors']==1}),
                unavailable=len({r['file']for r in records if r['code']=='unavailable'}))

def run(base,mode):
    assert mode in ['ref','rep']
    pub=ROOT/'results/S282';pub.mkdir(parents=True,exist_ok=True)
    private=base/'s282';private.mkdir(exist_ok=True,parents=True)
    out=[];detail=[];coverage=[]
    totals=defaultdict(set)
    for study in plan(base):
        k=study['dataset']
        q=defaultdict(list)
        for scope in (['ref']if mode=='ref'else['ref','rep']):
            records=list(orders(base,k,scope))
            for r in records:
                q[r['task'],r['code'],scope].append(r)
                totals[k,scope].add(r['subject'])
            coverage.append(dict(dataset=k,scope=scope,**sourcecounts(records)))
        if mode=='rep':
            assert not totals[k,'ref']&totals[k,'rep']
            assert len({r['file']for a in q.values() for r in a})==study['events']
        for task,code in sorted({(t,c)for t,c,u in q}):
            a=q[task,code,mode]
            if not a:continue
            for pool in (['ref']if mode=='ref'else['ref','rep']):
                v,z=matches(a,q[task,code,pool])
                out.append(dict(dataset=k,task=task,code=code,query=mode,pool=pool,**v))
                detail.extend(dict(**r,pool=pool)for r in z)
    pd.DataFrame(out).to_csv(pub/(mode+'.csv'),index=False)
    pd.DataFrame(coverage).to_csv(pub/('coverage_'+mode+'.csv'),index=False)
    pd.DataFrame(detail).to_csv(private/(mode+'.csv'),index=False)
    pairs=[]
    for a,b in ((VIS,AUD),('on004816','on004817'),('nm000195','nm000199')):
        A=set.union(*(s for (k,_),s in totals.items()if k==a))
        B=set.union(*(s for (k,_),s in totals.items()if k==b))
        pairs.append(dict(a=a,b=b,folders_a=len(A),folders_b=len(B),same_key=len(A&B)))
    pd.DataFrame(pairs).to_csv(pub/('labels_'+mode+'.csv'),index=False)
    print(len(out),len(detail),len(coverage))

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
