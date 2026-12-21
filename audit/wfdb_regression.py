"""S129b. Hold the WFDB library and EEG fixed, vary the converter and TAL spelling."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,re,sys
import numpy as np
import pandas as pd
from physio_clock import edf,independent,wfdb
from wfdb_build import VERSIONS
from annotation_parity import locations

def perturb(raw):
    """Change the spelling of the final *nonempty* TAL time per 1 s annotation block."""
    modified=bytearray(raw)
    n=int(raw[252:256]);h=int(raw[184:192]);r=int(raw[236:244])
    a=raw[256+n*216:256+n*224];stride=(len(raw)-h)//r;size=int(a[-8:])*2
    last=[];index=0
    for j in range(r):
        end=h+(j+1)*stride;data=raw[end-size:end]
        m=list(re.finditer(rb'\+([0-9.]+)\x15[0-9.]+\x14T[0-2]\x14\x00',data))
        if not m:continue
        index+=len(m);last.append(index-1)
        i=m[-1].end(1)
        extra=b'0' if b'.' in m[-1][1] else b'.00'
        assert not any(data[-len(extra):])
        modified[end-size:end]=data[:i]+extra+data[i:-len(extra)]
    return bytes(modified),np.array(last,dtype=int)

def marks(c):
    return list(zip(c.start.tolist(),c.code.tolist(),c.n.tolist(),strict=True))

def translate(binary,f,fs,wrann=None):
    result=subprocess.run([binary,'-r',f.name],cwd=f.parent,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    items=[];lines=[]
    for row in result.stdout.decode().splitlines():
        time,sample,tag,sub,ch,num,field,duration=row.split()
        assert tag in ('T0','T1','T2') and field=='duration:'
        items.append((int(sample),int(tag[1]),round(float(duration)*fs)))
        lines.append(f'{time:>12} {sample:>8} " {sub} {ch} {num}\t{tag} duration: {duration}\n')
    raw=None
    if wrann:
        subprocess.run([wrann,'-r',f.name,'-a','event'],input=''.join(lines).encode(),cwd=f.parent,
                       check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        raw=f.with_suffix('.edf.event').read_bytes()
    return items,raw

def case(job):
    f,tools=job
    run=int(f.stem[5:7]);group='baseline' if run<3 else 'unilateral' if run%4 in (3,0) else 'bilateral'
    src=f.read_bytes();test,last=perturb(src)
    original_note=f.with_suffix('.edf.event').read_bytes()
    x,names,c,_=edf(f);actual=marks(c);published=marks(wfdb(original_note))
    a=locations(src);b=locations(test)
    diff=np.array([i[1]%2!=k[1]%2 for i,k in zip(a,b,strict=True)])
    np.testing.assert_array_equal(np.flatnonzero(diff),last)
    # A non-final TAL can be followed by nonzero words. No prediction from padding there.
    old=set(published)
    predicted=[v for i,v in enumerate(actual) if (v in old) ^ bool(diff[i])]
    rows=[]
    with TemporaryDirectory() as d:
        fa=Path(d)/'a.edf';fb=Path(d)/'b.edf'
        fa.write_bytes(src);fb.write_bytes(test)
        y,n2,c2,_=edf(fb)
        assert names==n2 and np.array_equal(x,y) and marks(c2)==actual
        np.testing.assert_array_equal(c.onset,c2.onset)
        np.testing.assert_array_equal(c.duration,c2.duration)
        independent(fb,x,names,c)
        for v in VERSIONS:
            exe=tools/('rdedfann-'+v)
            ref=v=='10.4.23'
            base,encoded=translate(exe,fa,c.fs,tools/'wrann' if ref else None)
            alternative,_=translate(exe,fb,c.fs)
            historical=v in ['10.4.23','10.5.22']
            expect=published if historical else actual
            alt=predicted if historical else actual
            rows.append(dict(dataset=group,version=v,files=1,events=len(actual),
                    modified=len(last),sidecar=len(published),output=len(base),after=len(alternative),
                    matches_sidecar=base==published,matches_native=base==actual,
                    original_fail=int(base!=expect),alternative_fail=int(alternative!=alt),
                    output_difference=len(set(base)^set(alternative)),unchanged=int(base==alternative),
                    binary_tested=int(ref),binary_equal=int(ref and encoded==original_note)))
    return rows

def run(uni,other,tools,dest,workers):
    jobs=[(f,tools.resolve()) for base in (uni,other) for f in sorted(base.glob('*.edf'))]
    assert len(jobs)==1526
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([r for part in pool.map(case,jobs) for r in part])
    info=t.groupby(['version','dataset']).sum().sort_index()
    print(info.to_string())
    info.to_csv(dest/'regression.csv')
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
