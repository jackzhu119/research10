"""S128. Three representations of a cue: EDF+ TAL, WFDB .event, and R5 cache."""
from pathlib import Path
from dataclasses import dataclass
from decimal import Decimal
import numpy as np
import re
from native_signal import NEIGHBORS

@dataclass
class Cues:
    fs:int
    onset:np.ndarray
    duration:np.ndarray
    code:np.ndarray
    record:np.ndarray
    @property
    def start(self):return np.rint(self.onset*self.fs).astype(int)
    @property
    def n(self):return np.rint(self.duration*self.fs).astype(int)
    @property
    def chained(self):return self.start[0]+np.r_[0,self.n.cumsum()[:-1]]

def edf(f):
    raw=f.read_bytes();head=raw[:256]
    assert head[:8].strip()==b'0' and head[192:197]==b'EDF+C' and int(head[244:252])==1
    cb=int(head[184:192]);nr=int(head[236:244]);ns=int(head[252:256])
    if cb!=256*(ns+1) or ns!=65:raise ValueError('Unexpected EDF+C setup')
    fields=[];pos=256
    for width in [16,80,8,8,8,8,8,80,8,32]:
        b=raw[pos:pos+ns*width].decode('ascii')
        fields.append([b[k:k+width].strip() for k in range(0,len(b),width)])
        pos+=ns*width
    name,chan,unit,low,high,mind,maxd,settings,counts,_=fields
    assert name[-1]=='EDF Annotations' and set(unit[:-1])=={'uV'}
    freq=list(map(int,counts));fs=freq[0]
    assert set(freq[:-1])=={fs} and fs in (128,160)
    names=[k.upper().strip('.') for k in name[:-1]]
    assert len(set(names))==64
    if not (low[:-1]==mind[:-1] and high[:-1]==maxd[:-1]):raise ValueError('Unknown scale')
    z=np.frombuffer(raw,offset=cb,dtype='<i2').reshape(nr,sum(freq))
    x=z[:,:64*fs].reshape(nr,64,fs).transpose(1,0,2).reshape(64,-1)
    a=[];dur=[];event=[];blocks=[]
    for i,line in enumerate(z[:,64*fs:]):
        chunks=line.tobytes().rstrip(b'\x00').split(b'\x00')
        clock=re.fullmatch(rb'\+([\d.]+)\x14\x14',chunks[0])
        if not clock or Decimal(clock[1].decode())!=i:raise ValueError('Gap in EDF record timestamps')
        for q in chunks[1:]:
            m=re.fullmatch(rb'\+([\d.]+)\x15([\d.]+)\x14T([012])\x14',q)
            if m is None:raise ValueError('Unmapped TAL')
            a.append(float(m[1]));dur.append(float(m[2]));event.append(int(m[3]));blocks.append(i)
    cues=Cues(fs,np.array(a),np.array(dur),np.array(event),np.array(blocks))
    assert (np.diff(cues.start)>0).all() and (cues.n>0).all()
    minimum=np.array(mind[:-1],int)[:,None];maximum=np.array(maxd[:-1],int)[:,None]
    qc=dict(min_uV=x.min(),max_uV=x.max(),flat_channels=(np.ptp(x.astype(int),1)==0).sum(),
        at_rail=((x==minimum)|(x==maximum)).sum(),outside=((x<minimum)|(x>maximum)).sum(),
        seconds=nr,fs=fs,values=x.size,reference='native',filters='|'.join(sorted(set(settings[:-1]))))
    return x,names,cues,qc

def wfdb(blob):
    """Parse only the dataset's documented resolution, NOTE, SKIP, AUX and EOF records."""
    header=re.match(rb'\x00X\x17\xfc## time resolution: (\d{3})\x00\x00\xec\xff\xff\xff\xff\x01\x00',blob)
    if not header:raise ValueError('Unrecognized WFDB clock')
    fs=int(header[1]);j=header.end();t=0
    starts=[];codes=[];lengths=[]
    while j+2<len(blob):
        word=int.from_bytes(blob[j:j+2],'little');j+=2
        kind=word>>10;v=word&1023
        if kind==59:
            if v:raise ValueError('Nonzero SKIP payload')
            t+=int.from_bytes(blob[j:j+2],'little',signed=True)*65536+int.from_bytes(blob[j+2:j+4],'little')
            j+=4
        elif kind==22:t+=v;starts.append(t)
        elif kind==63:
            m=re.fullmatch(rb'T([012]) duration: ([\d.]+)',blob[j:j+v])
            if not m or len(starts)!=len(codes)+1:raise ValueError('Unexpected WFDB note')
            codes.append(int(m[1]));lengths.append(float(m[2]));j+=v+(v%2)
        else:raise ValueError('Unexpected annotation type')
    if blob[j:]!=b'\x00\x00' or len(starts)!=len(codes):raise ValueError('Unexpected EOF')
    return Cues(fs,np.array(starts)/fs,np.array(lengths),np.array(codes),np.array(starts)//fs)

def independent(f,x,names,c):
    import pyedflib
    with pyedflib.EdfReader(str(f)) as z:
        assert z.signals_in_file==64 and np.all(z.getSampleFrequencies()==c.fs)
        assert [k.upper().strip('.') for k in z.getSignalLabels()]==names
        on,d,k=z.readAnnotations()
        np.testing.assert_array_equal(k,np.array(['T'+str(t) for t in c.code]))
        np.testing.assert_allclose(on,c.onset,rtol=0,atol=1.e-8)
        np.testing.assert_allclose(d,c.duration,rtol=0,atol=1.e-8)
        for j in range(64):
            assert z.getPhysicalDimension(j)=='uV'
            if not np.array_equal(x[j],z.readSignal(j,digital=True)):raise ValueError('EDF values disagree')
        for j in [names.index('C3'),names.index('C4')]:
            np.testing.assert_allclose(x[j],z.readSignal(j),rtol=0,atol=1.e-8)

def compare(c,d):
    if c.fs!=d.fs:raise ValueError('Sample rate disagreement')
    def table(k,ts):return {(int(a),int(n),int(code)) for a,n,code in zip(ts,k.n,k.code,strict=True)}
    displayed=table(c,c.start);chain=table(c,c.chained);notes=table(d,d.start)
    assert len(displayed)==len(chain)==len(c.code) and len(notes)==len(d.code)
    exact=len(displayed&notes);cumulative=len(chain&notes)
    union=len((displayed|chain)&notes)
    return dict(events=len(c.code),sidecar=len(d.code),
        matched_printed=exact,missing_printed=len(displayed)-exact,extra_printed=len(notes)-exact,
        matched_chain=cumulative,missing_chain=len(chain)-cumulative,extra_chain=len(notes)-cumulative,
        outside_both=len(notes)-union,nominal_drift=(c.start!=c.chained).sum(),
        max_drift=abs(c.start-c.chained).max(),block_printed=(c.start//c.fs!=c.record).sum(),
        block_chain=(c.chained//c.fs!=c.record).sum(),integer_duration_fail=(abs(c.n-c.duration*c.fs)>1e-7).sum(),
        active_side=(d.code>0).sum(),active_edf=(c.code>0).sum())
