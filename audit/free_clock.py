"""S771. Transfer the same hardware-clock control to another lab and typing task.

The public test files do not supply reliable current target labels. Compare
only an archived output state, without decoding or transcribing any text.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,re
import numpy as np,pandas as pd
from language_inputs import (HOME,ID,DATA,BASE,native,field,read_dat)
from first_order import tab,ROOT
from grid_identity import encoding
from stop_clock import clocks
from stop_curve import matched
from layout_readout import correct,paired
from rest_compare import holm
from typing_packets import digest

SAVE=BASE/'s771states'


def tasks():
    f=HOME/'manifest.ndjson'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pd.read_csv(ROOT/'results/S502/source.csv').iloc[0].sha256
    t=[json.loads(q)for q in f.read_text().splitlines()]
    assert len(t)==105
    out=[z for z in t if 'ses-test'in z['file']]
    assert len(out)==39
    return out


def state(blob):
    count=int(re.search(rb'HeaderLen=\s*(\d+)',blob[:300])[1])
    header=blob[:count].decode('latin1')
    cols=int(re.search(r'StatevectorLen=\s*(\d+)',header)[1])
    x=np.frombuffer(blob,dtype=np.dtype([('x','<f4',32),('a','u1',cols)]),offset=count)['a']
    positions={n:(int(i),int(j),int(k))for n,i,j,k in
        re.findall(r'(?m)^(\w+)\s+(\d+)\s+\d+\s+(\d+)\s+(\d+)\s*$',header)}
    def read(name):
        b,p,s=positions[name]
        a=np.unpackbits(x[:,p:p+(b+s+7)//8],axis=1,bitorder='little')
        return a[:,s:s+b].astype(int)@(1<<np.arange(b))
    return header,{k:read(k)for k in ['SelectedTarget','SelectedRow','SelectedColumn','PhaseInSequence','StimulusBegin']
                    if k in positions}


def runfile(job):
    i,a=job
    f=HOME/ID/a['file'];r=f.read_bytes()
    assert hashlib.sha256(r).hexdigest()==a['sha256']
    v=native(f);h,s=state(r);_,t=read_dat(r)
    for name in s.keys()&t.keys():np.testing.assert_array_equal(s[name],t[name])
    assert v['phase']=='free'and v['cue']is None and not v['y'].any()
    assert field(h,'EpochLength').split()[0]=='800ms'
    with np.load(DATA/'clock'/(f.stem+'.npz'))as z:
        np.testing.assert_array_equal(z['trial'],v['trial'])
        np.testing.assert_array_equal(z['tick'],v['t'])
    with np.load(DATA/'design'/(f.stem+'.npz'))as z:np.testing.assert_array_equal(z['display'],v['mask'])
    phase=s['PhaseInSequence']==2
    start=np.flatnonzero(np.diff(phase.astype(int),prepend=0)>0)
    end=np.flatnonzero(np.diff(phase.astype(int),append=0)<0)+1
    assert len(start)==len(end)==v['events']
    selected=s['SelectedTarget']
    items=[];streams=[];usable=[]
    for j,(a,b,last)in enumerate(zip(start,end,np.r_[start[1:],len(phase)])):
        t=v['t'][v['trial']==j];m=v['mask'][v['trial']==j]
        assert len(t)==len(m)and np.all((t>=a)&(t<b))
        idx=np.flatnonzero(selected[b:last]>0)+b
        values=np.unique(selected[idx])
        key=(len(values)==1 and 1<=values[0]<=36)
        if len(t):
            k,u,p=clocks(m,t,int(b),256)
            assert len(t)==1 or np.all(np.diff(t)==32)
        else:k=-1
        meta=dict(panel='ds005028',condition=v['condition'],person=v['person'],file=i,trial=j,
            exposures=len(t),word=int(field(h,'WordCompletion').split()[0]),samples=int(b-a),
            short=int(k<0),inputs=int(np.any(selected[a:b]>0)),
            empty=int(not len(t)),missing=int(not len(values)),ambiguous=int(len(values)>1),
            out_of_range=int(len(values)==1 and not key),
            tail=b-t[-1]if len(t)else np.nan,after=idx[0]-b if len(idx)else np.nan,
            valid=int(key and k>=0),depth=len(t)-k if k>=0 else np.nan)
        if key:
            code=int(values[0])
            if 'SelectedRow'in s and 'SelectedColumn'in s:
                d=encoding(selected[idx],s['SelectedRow'][idx],s['SelectedColumn'][idx],6,6)
                meta.update(ordinary=int(d['ordinary'][0]),quotient=int(d['quotient'][0]),
                            outside=int(not d['valid_position'][0]),consistent=int(d['ordinary'].all()))
        if meta['valid']:
            assert k==len(t)-7 and meta['tail']==32
            label=code-1
            for out,r in [('hit',u),('credit',p)]:
                meta.update({out+'_'+key:q[label] for q,key in zip(r,['clock','same','last','first','uniform'])})
            streams.append(m[:,label]);usable.append(meta)
        items.append(meta)
    if streams:
        for lag,fieldname in [(6,'matched'),(0,'sham')]:
            y=matched(streams,lag)
            for j,z in enumerate(usable):
                z[fieldname+'_end']=y['ended'][j]
                z[fieldname+'_control']=y['continuing'][j]
                z[fieldname+'_n']=y['pairs'][j]
                if lag==6:assert z['hit_clock']==z[fieldname+'_end']
    return items


def main():
    with ProcessPoolExecutor(3)as pool:
        d=pd.DataFrame([v for p in pool.map(runfile,enumerate(tasks()))for v in p])
    assert len(d)==1684
    SAVE.mkdir(exist_ok=True);f=SAVE/'audit.csv';d.to_csv(f,index=False)
    v=d[d.valid==1]
    quality=[];tests=[];diag=[]
    for c,q in d.groupby('condition'):
        a=q[q.valid==1]
        p=dict(condition=c,files=q.file.nunique(),people=q.person.nunique(),
               phases=len(q),valid=len(a),eligible_people=a.person.nunique(),
               min_delay=a.after.min(),max_delay=a.after.max())
        for k in ['empty','short','inputs','missing','ambiguous','out_of_range']:p[k]=q[k].sum()
        for k in ['word','ordinary','quotient','outside','consistent']:p[k]=a[k].sum(min_count=1)
        quality.append(p)
        for group,z in [('available',a),('completers',a[a.person!=5])]:
            if not len(z):continue
            for code,i,j in [('membership','hit_clock','hit_same'),('matched','matched_end','matched_control'),
                             ('last','hit_last','hit_same'),('matched_last','sham_end','sham_control'),
                             ('credit','credit_clock','credit_same')]:
                w=z[z[j].notna()];b=w.groupby('person')[[i,j]].mean()
                if not len(b):continue
                r=dict(condition=c,cohort=group,contrast=code,commands=len(w),left=b[i].mean(),right=b[j].mean(),
                       **paired(b[i]-b[j],771))
                if code in ('membership','matched')and group=='available':tests.append(r.copy())
                r.pop('p');diag.append(r)
    assert len(tests)<=6
    for t,p in zip(tests,holm([t['p']for t in tests]+[1.]*(6-len(tests)))):t['holm']=p
    for k,t in [('eligibility',quality),('controls',diag),('readout',[digest([f])]),('primary',tests)]:
        if t:tab(771,k,t)
    print(pd.DataFrame(quality).to_string(index=False))
    print(pd.DataFrame(tests).round(6).to_string(index=False))


if __name__=='__main__':main()
