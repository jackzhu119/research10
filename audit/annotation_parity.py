"""S129. Prospective byte-position check using files not used for S128."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,re,sys
import numpy as np
import pandas as pd
from physio_clock import edf,wfdb,independent

def locations(raw):
    offset=int(raw[184:192]);records=int(raw[236:244]);ns=int(raw[252:256])
    field=raw[256+216*ns:256+224*ns]
    width=2*sum(int(field[i:i+8]) for i in range(0,len(field),8))
    final=2*int(field[-8:])
    if len(raw)!=offset+records*width:raise ValueError('Unexpected length')
    values=[]
    for i in range(records):
        hi=offset+(i+1)*width
        signal=raw[hi-final:hi]
        for hit in re.finditer(rb'\+([.\d]+)\x15([.\d]+)\x14(T[012])\x14\x00',signal):
            pos=hit.start(3)
            expected=len(str(i))+7+len(hit[1])+len(hit[2])
            values.append((i,pos,expected,hit[1],hit[2],hit[3]))
    return values

def check(job):
    folder,name=job
    f=folder/name
    x,labels,c,info=edf(f)
    d=wfdb(f.with_suffix('.edf.event').read_bytes())
    independent(f,x,labels,c)
    assert c.fs==d.fs
    seen=set(zip(d.start.tolist(),d.n.tolist(),d.code.tolist(),strict=True))
    pos=locations(f.read_bytes())
    assert len(pos)==len(c.code)
    k=int(f.name[5:7])
    group={1:'baseline',2:'baseline',3:'unilateral',4:'unilateral',5:'bilateral',6:'bilateral'}
    task=group[k if k<3 else (k-3)%4+3]
    output=[]
    for j,(b,w,u,on,length,event) in enumerate(pos):
        assert b==c.record[j] and float(on)==c.onset[j] and float(length)==c.duration[j]
        assert int(event[1:])==c.code[j]
        key=(c.start[j],c.n[j],c.code[j])
        actual=int(key not in seen)
        if not actual:seen.remove(key)
        output.append(dict(dataset=task,person=int(name[1:4]),run=k,fs=c.fs,code=int(c.code[j]),block=b,late=b>=100,
            byte=w,expected=u,formula=int(u!=w),offset=w%2,omitted=actual,predicted=w%2,
            contradiction=int(w%2!=actual)))
    return output,dict(dataset=task,files=1,native=len(pos),side=len(d.code),unmatched=len(seen),
            failures=sum(v['contradiction'] for v in output),affected=any(v['omitted'] for v in output))

def run(uni,other,temp,dest,workers):
    jobs=[(b,f.name) for b in [uni,other] for f in sorted(b.glob('*.edf'))]
    assert len(jobs)==109*14
    with ProcessPoolExecutor(workers) as pool:
        records,files=zip(*pool.map(check,jobs),strict=True)
    a=pd.DataFrame([v for t in records for v in t]);u=pd.DataFrame(files)
    temp.mkdir(exist_ok=True,parents=True)
    a.to_csv(temp/'events.csv.gz',index=False)
    v=u.groupby('dataset').sum();v.to_csv(dest/'files.csv')
    print(v.to_string())
    for keys,output in [(['dataset','offset','omitted'],'truth'),(['dataset','late','fs','code','offset','omitted'],'strata')]:
        w=a.groupby(keys).agg(events=('person','size'),people=('person','nunique'),false=('contradiction','sum'),formula=('formula','sum'))
        w.to_csv(dest/(output+'.csv'))
        if output=='truth':print(w.to_string())
    print(a[a.contradiction==1].head(8).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
