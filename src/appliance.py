"""Strict temporal frames, independent auxiliary stream and exact BIDS association."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np

STUDIES={'BS':204,'DL':208,'EL':223,'AC':222,'TV':213}
ROOT=Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Frame:
    stream: str
    number: int
    start: int
    prompt: int | None
    cue: int | None
    stimulation: int
    end: int
    ticks: tuple
    digits: tuple
    strict: bool

    @property
    def g(self): return self.stream[:2]
    @property
    def person(self): return int(self.stream[2:4])
    @property
    def phase(self): return self.stream[4]
    @property
    def trial(self): return int(self.stream[5:7])
    @property
    def k(self): return 6 if self.g=='BS' else 4
    @property
    def passes(self):
        k=self.k
        return tuple(self.digits[i:i+k] for i in range(0,len(self.digits),k))
    @property
    def valid(self):
        return len(self.digits)==10*self.k and all(len(set(v))==self.k for v in self.passes)
    @property
    def eligible(self): return self.cue is not None and self.valid
    @property
    def y(self):
        assert self.cue is not None
        return tuple(int(v==self.cue) for v in self.digits)
    @property
    def slots(self):
        assert self.eligible
        return tuple(s.index(self.cue) for s in self.passes)


def parse(v,kind='clock'):
    key=v['source'][0]
    k=6 if key[:2]=='BS' else 4
    rows=v[kind]
    assert all(key==r[0] and 0<=r[1]<v['source'][3] and r[2] for r in rows)
    assert all(a[1]<b[1] for a,b in zip(rows,rows[1:]))
    stages={c:[j for j,x in enumerate(rows) if x[2]==c] for c in (11,12,13)}
    take=[];used=set()
    for ix,a in enumerate(stages[11]):
        limit=stages[11][ix+1] if ix+1<len(stages[11]) else len(rows)
        b,c=([t for t in stages[d] if a<t<limit] for d in [12,13])
        if len(b)!=1 or len(c)!=1 or b[0]>=c[0]:
            continue
        b,c=b[0],c[0]
        cue=[r for r in rows[a+1:b] if 1<=r[2]<=k]
        stim=[r for r in rows[b+1:c] if 1<=r[2]<=k]
        strict=len(cue)==1 and b-a==2 and c-b==len(stim)+1
        take.append(Frame(key,ix,rows[a][1],cue[0][1] if len(cue)==1 else None,
                     cue[0][2] if len(cue)==1 else None,rows[b][1],rows[c][1],
                     tuple(r[1] for r in stim),tuple(r[2] for r in stim),strict))
        used.update(range(a,c+1))
    return take,[r for j,r in enumerate(rows) if j not in used]


def load_records(path):
    return {g:json.loads((Path(path)/(g+'.json')).read_bytes()) for g in STUDIES}


def streams(d):
    return [v for key in ('units','combined') for v in d[key]]


def all_frames(data):
    return {g:[f for v in streams(d) for f in parse(v)[0]] for g,d in data.items()}


def summary(data):
    coverage=[];outside=[];overlap=[];placements=[];time=[];duplicates=[]
    flat=[v for d in data.values() for v in streams(d)]
    for hashes,label in [(Counter(v['source'][13] for v in flat),'file'),
                         (Counter(v['hashes'][0] for v in flat),'signal'),
                         (Counter(row[2] for d in data.values() for row in d['ancillary']),'calibration_signal')]:
        duplicates.append(dict(content=label,n=sum(hashes.values()),distinct=len(hashes),
                        shared=sum(n for n in hashes.values() if n>1),pairs=sum(n*(n-1)//2 for n in hashes.values())))
    for g,d in data.items():
        for phase in 'CLQ':
            records=[v for v in streams(d) if v['source'][0][4]==phase]
            if not records:continue
            def basic(kind='clock'):
                who=[v for v in records if v[kind] is not None]
                if not who:return
                meta=dict(g=g,phase=phase,kind=kind)
                parsed=[parse(v,kind) for v in who]
                frames=[f for w,s in parsed for f in w]
                ids=[v['source'][0]for v in who]
                ticks=[r[2] for v in who for r in v[kind]]
                good=[f for f in frames if f.eligible]
                coverage.append(dict(**meta,files=len(who),dummy=sum(t.endswith('D') for t in ids),
                    people=len(set(x[2:4] for x in ids)),samples=sum(v['source'][3]for v in who),
                    marks=len(ticks),starts=ticks.count(11),stim=ticks.count(12),ends=ticks.count(13),
                    frames=len(frames),single_cue=sum(f.cue is not None for f in frames),
                    permutations=sum(f.valid for f in frames),complete=len(good),
                    strict=sum(f.strict and f.valid for f in frames),distinct=len(set(f.digits for f in good)),
                    first_equal=sum(f.cue==f.digits[0] for f in good),
                    adjacent=sum(a[-1]==b[0] for f in good for a,b in zip(f.passes,f.passes[1:]))))
                pos=Counter()
                for w,s in parsed:
                    for _,t,k in s:
                        where='unframed' if not w else 'before' if t<w[0].start else 'after' if t>w[-1].end else 'between'
                        pos[where,k]+=1
                for (where,k),n in sorted(pos.items()):
                    outside.append(dict(**meta,location=where,code=k,n=n))
            basic()
            basic('auxiliary')
            for typ in ['next','next_reverse','across','across_reverse']:
                q=[r for r in d['pairs'] if r[0]==typ and r[1][4]==phase]
                if not q:continue
                overlap.append(dict(g=g,phase=phase,link=typ,n=len(q),comparable=sum(r[3] for r in q),
                        positive=sum(r[4]>0 for r in q),ticks=sum(r[4] for r in q),
                        changing=sum(r[5] for r in q),marked=sum(r[6] for r in q),
                        conflicts=sum(r[7] for r in q),whole=sum(r[8] for r in q)))
            m=[v for v in d['placement'] if v['id'][4]==phase]
            if m:
                z=[v for v in m if len(v['positions'])==1]
                placements.append(dict(g=g,phase=phase,attempted=len(m),unique=len(z),
                  multiple=sum(len(v['positions'])>1 for v in m),unmatched=sum(not v['positions']for v in m),
                  ticks=sum(v['n']for v in z),people=len(set(v['parent'] for v in z))))
                for kind in ['primary','aux']:
                    for (delta,ordered),n in Counter((v[kind]['offset'],v[kind]['ordered']) for v in z if kind in v).items():
                        part=[v[kind] for v in z if kind in v and (v[kind]['offset'],v[kind]['ordered'])==(delta,ordered)]
                        time.append(dict(g=g,phase=phase,kind=kind,n=n,split_minus_combined_ticks=delta,
                            same_digits=ordered,ticks_left=sum(v['nonzero_left']for v in part),
                            ticks_right=sum(v['nonzero_right']for v in part),
                            simultaneous_identical=sum(v['same_mark']for v in part),
                            full_match=sum(v['disagreements']==0 for v in part)))
    return dict(coverage=coverage,outside=outside,overlap=overlap,containment=placements,
                timing=time,duplicates=duplicates)


def bids(data,folder):
    """Match the declared file ordinal. Generic markers cannot verify named trials."""
    report=[]
    for g,d in data.items():
        sub=f'nm{STUDIES[g]:06d}'
        files={}
        for p in (Path(folder)/sub).rglob('*_events.tsv'):
            m=re.search(r'sub-(\d+)_ses-0_task-p300_run-(\d+)_events.tsv$',p.name)
            assert m
            key=tuple(map(int,m.groups()))
            assert key not in files
            with p.open()as f:
                r=list(csv.DictReader(f,delimiter='\t'))
            files[key]=tuple((int(z['sample']),{'Target':1,'NonTarget':0}.get(z['trial_type'],-1))for z in r)
        for phase in 'QLC':
            a=[v for v in streams(d) if v['source'][0][4]==phase and not v['source'][0].endswith('D')]
            if not a:continue
            if phase=='L' and g!='TV':continue
            if phase=='C' and g=='TV':continue
            result=Counter()
            for v in a:
                key=v['source'][0]
                i=int(key[2:4])
                j=int(key[5:7])
                if phase=='C':
                    matches=[q for p,q in files if i==p and len(files[p,q])>=1000]
                    assert len(matches)<=1
                    rid=matches[0] if matches else -1
                else:
                    rid=j-1+(30 if phase=='L' else 0)
                z=files.get((i,rid))
                if not z or (phase!="C" and len(z)>=1000):
                    result['unpaired']+=1;continue
                if any(y<0 for t,y in z):
                    result['generic']+=1;continue
                result['paired']+=1
                w,s=parse(v)
                if not w or any(f.cue is None for f in w):
                    result['unresolved_cue']+=1;continue
                obs=tuple(a for f in w for a in zip(f.ticks,f.y))
                result['source_events']+=len(obs)
                result['derivative_events']+=len(z)
                if len(obs)!=len(z):
                    result['unequal_length']+=1
                    lookup={tick:y for tick,y in z}
                    assert len(lookup)==len(z)
                    result['unequal_framed_present']+=sum(lookup.get(t)==y for t,y in obs)
                    extra=set(lookup)-{t for t,y in obs}
                    outside={t:c for _,t,c in parse(v)[1]}
                    result['unequal_extras']+=len(extra)
                    result['unequal_at_outside_digit']+=sum(outside.get(t) in range(1,1+w[0].k)for t in extra)
                    result['unequal_same_tick_prompt']+=sum(f.prompt in extra for f in w)
                    continue
                result['same_length']+=1
                result['ticks_equal']+=sum(t[0]==b[0] for t,b in zip(obs,z))
                result['labels_equal']+=sum(t[1]==b[1] for t,b in zip(obs,z))
                if z==obs:
                    result['exact_files']+=1
                    result['exact_events']+=len(obs)
            report.append(dict(g=g,phase=phase,files=len(a),**{k:result[k] for k in (
                'unpaired','generic','paired','unresolved_cue','source_events','derivative_events','unequal_length',
                'same_length','ticks_equal','labels_equal','exact_files','exact_events',
                'unequal_framed_present','unequal_extras','unequal_at_outside_digit','unequal_same_tick_prompt')}))
    return report


def write_tables(path,tables):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    for name,a in tables.items():
        assert a,name
        keys=list(dict.fromkeys(k for v in a for k in v))
        with (path/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,keys,lineterminator='\n')
            w.writeheader();w.writerows(a)
