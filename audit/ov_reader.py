"""S494. Strict, read-only subset of OpenViBE stream EBML used in Zenodo 13870023.
Skip experiment metadata. No code, configuration or external links are executed.
"""
import numpy as np
from typing import NamedTuple


class Record(NamedTuple):
    X:np.ndarray
    labels:tuple
    fs:int
    T:np.ndarray
    frames:int


def vint(a,i=0):
    """Flagged unsigned integers, including the OpenViBE 9/10 byte extension."""
    if i<0 or i>=len(a):raise ValueError('missing element')
    v=int(a[i])
    if v:
        width=9-v.bit_length()
    elif i+1<len(a)and a[i+1]>=64:
        width=9 if a[i+1]&128 else 10
    else:raise ValueError('invalid flag')
    end=i+width
    if end>len(a):raise ValueError('truncated integer')
    result=int.from_bytes(a[i:end],'big')^(1<<(7*width))
    if result.bit_length()>64:raise ValueError('unsupported element size')
    return result,end


def elements(a):
    i=0
    while i<len(a):
        v,j=vint(a,i);n,start=vint(a,j)
        if start+n>len(a):raise ValueError('truncated payload')
        yield v,a[start:start+n]
        i=start+n


def ordered(a,fields):
    parts=list(elements(a))
    if tuple(k for k,v in parts)!=fields:raise ValueError('unexpected stream structure')
    return [v for k,v in parts]


def number(x):
    if len(x)>8:raise ValueError('uint64')
    return int.from_bytes(x,'big')


def descriptor(header):
    h=dict(elements(header))
    rate,=ordered(h[0x7855de3748d375],(0x141c430c37006b,))
    nd,c,b=ordered(h[0x72f5607ed2cbed],(0x3febd42725d428,0xe3c03a7d5141,0xe3c03a7d5141))
    ch,*labels=list(elements(c))
    if number(nd)!=2 or ch[0]!=0x1302f736d8438a or number(ch[1])!=len(labels):
        raise ValueError('unsupported signal dimensions')
    if not all(k==0x153e40190227e0 for k,v in labels):raise ValueError('channel names')
    names=tuple(bytes(x).decode('ascii')for k,x in labels)
    if len(set(names))!=len(names):raise ValueError('channel duplication')
    samples,=ordered(b,(0x1302f736d8438a,))
    return number(rate),names,number(samples)


def stimuli(a):
    count,*rows=list(elements(a))
    if count[0]!=0xbb790b2b8574d8 or number(count[1])!=len(rows):
        raise ValueError('stimulation count')
    for k,m in rows:
        if k!=0x16eac629fbcaa1:raise ValueError('stimulation row')
        id0,t,d=ordered(m,(0x6fa5db4bac31e9,0xb866d814da5374,0x14ee055f87fbcc9c))
        yield number(t)/2**32,number(id0),number(d)/2**32


def stream(data):
    events=elements(memoryview(data))
    magic,h=next(events)
    if magic!=0xa45dfa3 or bytes(dict(elements(h))[0x282])!=b'OpenViBE_Stream_File':
        raise ValueError('OpenViBE signature')
    head,h=next(events)
    parts=list(elements(h))
    if head!=0xf59505ab3684c8d8 or number(parts[0][1])!=0:
        raise ValueError('unexpected header or compression')
    kinds=[number(v)for k,v in parts[1:]if k==0x732ec1d1fe904087]
    signal=0x5ba36127195feae1
    tick=0x6f752dd0082a321e
    if kinds not in ([signal,tick],[0x403488e7565d70b6,signal,tick]):
        raise ValueError('unsupported stream types')
    end=np.zeros(len(kinds),dtype=np.int64)
    flags=['new']*len(kinds)
    buffers=[];starts=[];codes=[]
    nstim=0
    for code,a in events:
        if code!=0x2e60ad1887a29bdf:raise ValueError('unexpected chunk')
        i,b,e,v=ordered(a,(0x30a56d8ab9c12238,0x93e6a0ac5a9467b,0x8b5cccd9c5024f29,0x8d4b0be87051265c))
        i=number(i);b=number(b);e=number(e)
        if not 0<=i<len(kinds)or b!=end[i]or e<b:raise ValueError('time discontinuity')
        end[i]=e
        role=kinds[i]
        (kind,w),=elements(v)
        if kind==0x2b395f108adfae:
            if flags[i]!='new' or b!=e:raise ValueError('stream header')
            if role==signal:fs,names,size=descriptor(w)
            flags[i]='open'
        elif kind==0xcf210102375310:
            if flags[i]!='open':raise ValueError('misplaced buffer')
            if role==signal:
                m,=ordered(w,(0x12066308fbc165,))
                raw,=ordered(m,(0xb18c10427d098c,))
                if len(raw)!=8*size*len(names):raise ValueError('sample count')
                buffers.append(np.frombuffer(raw,'<f8').reshape(len(names),size).T)
                starts.append((b,e))
            elif role==tick:
                s,=ordered(w,(0x6deabe7fc05a20,))
                codes.extend(stimuli(s))
                nstim+=1
        elif kind==0xd9ddc30b12873a:
            if flags[i]!='open' or len(w):raise ValueError('stream end')
            flags[i]='ended'
        else:raise ValueError('unknown chunk type')
    if not buffers or not codes or not fs or nstim!=len(buffers)or np.ptp(end):
        raise ValueError('incomplete frames')
    X=np.concatenate(buffers)
    T=np.asarray(codes)
    if not np.isfinite(X).all()or np.max(abs(np.array(starts)[:,1]/2**32*fs-
                             size*np.arange(1,len(buffers)+1)))>.1:raise ValueError('sampling clock')
    return Record(X,names,fs,T,len(buffers))
