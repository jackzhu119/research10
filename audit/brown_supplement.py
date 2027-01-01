"""Independent vectorized counts for two clinical five-gram baselines.

Reference: Gorenshtein et al., Zenodo 10.5281/zenodo.25157115 and
NLTK 3.10.4 KneserNeyInterpolated, discount 0.1. Brown Corpus (Francis
and Kucera) accessed from NLTK data for noncommercial research only.
"""
from functools import lru_cache
from pathlib import Path
import re,hashlib,zipfile,io
import xml.etree.ElementTree as ET
import numpy as np,requests
from prior_verify import BASE,SYMBOLS,SOURCE,ROOT,digest,save,tab
from prior_source import FILE
from prefix_replay import load

D=BASE/'s784brown'
A=BASE/'s784fit'
OUT=A/'language.npz'
REF='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/'
INDEX=REF+'index.xml'
URI=REF+'packages/corpora/brown.zip'
SHA='9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6'
NAMES=['ngram5','ngram5_kn']
RADIX=len(SYMBOLS)+2
N=len(SYMBOLS)


def get():
    import nltk
    from nltk.corpus import brown
    assert nltk.__version__=='3.10.4'
    d=D/'corpora';d.mkdir(exist_ok=True,parents=True)
    for url,f in [(INDEX,D/'source.xml'),(URI,d/'brown.zip')]:
        if not f.exists():
            r=requests.get(url,timeout=(14,80));r.raise_for_status()
            if url==URI:assert hashlib.sha256(r.content).hexdigest()==SHA
            f.write_bytes(r.content)
    descriptor=ET.parse(D/'source.xml').find('.//package[@id="brown"]')
    assert descriptor.attrib['sha256_checksum']==SHA and descriptor.attrib['url']==URI
    assert hashlib.sha256((d/'brown.zip').read_bytes()).hexdigest()==SHA
    nltk.data.path[:]=[str(D)]
    assert len(brown.fileids())==500
    return ' '.join(brown.words())


def normalize(text):
    return re.sub('[^A-Z1-9]+',' ',text.upper())


def encode(text):
    v=np.full(256,-1,dtype=np.int32)
    v[list(SYMBOLS.encode())]=np.arange(N)
    s=v[np.frombuffer(normalize(text).encode('ascii'),np.uint8)]
    assert len(s)>0 and s.min()>=0
    return s


def raw_counts(s,length):
    """Rows are contexts, last column index is the next symbol."""
    rows=np.zeros(len(s)-length,np.int32)
    for j in range(length+1):
        rows*=RADIX
        rows+=s[j:len(rows)+j]
    return np.unique(rows,return_counts=True)


def pack(i,val):
    ix,ind=np.unique(i//RADIX,return_inverse=True)
    data=np.zeros((len(ix),RADIX),np.int32)
    np.add.at(data,(ind,i%RADIX),val)
    return ix,data


def tables(s):
    z=np.r_[np.repeat(N,4),s,np.repeat(N+1,4)].astype(np.int32)
    raw=[];padded=[];follow=[]
    for length in range(5):
        raw.append(pack(*raw_counts(s,length)))
        w,count=raw_counts(z,length)
        padded.append(pack(w,count))
        if length:
            # Each distinct leading symbol contributes one continuation.
            suffix=w%(RADIX**length)
            follow.append(pack(suffix,np.ones_like(suffix)))
    follow.append(padded[4])
    return raw,padded,follow


def rows(t,j,code):
    keys,x=t[j]
    h=np.searchsorted(keys,code)
    return x[h].astype(float)if h<len(x)and keys[h]==code else None


def build(text):
    s=encode(text)
    bank=tables(s)
    return predictor(bank),len(s)


def predictor(bank):
    raw,padded,follow=bank
    @lru_cache(None)
    def prior(history):
        context=normalize(history)[-4:]
        linear=None;kneser=None
        value=0
        for j in range(len(context)+1):
            if j:value+=SYMBOLS.index(context[-j])*RADIX**(j-1)
            t=rows(raw,j,value)
            if t is not None:
                v=t[:N]+.1
                linear=v/v.sum()
            base=rows(padded,j,value)
            if base is None:continue
            t=rows(follow,j,value)
            assert t is not None and t.sum()>0
            if j==0:kneser=t/t.sum()
            else:kneser=(np.maximum(0.,t-.1)+.1*np.count_nonzero(base)*kneser)/t.sum()
        q=kneser[:N]
        assert q.sum()>0
        return np.stack([linear,q/q.sum()])
    return prior


def prepare():
    a,z=load()
    corpus=get()
    score,n=build(corpus)
    with zipfile.ZipFile(FILE)as f:
        from prior_verify import parquet
        confirmed=[]
        for l,name in enumerate(NAMES):
            q=parquet('prior_shards/'+name)
            values=np.stack(q.p_lm).astype(float)
            ours=np.stack([score(c)[l]for c in q.context_prefix])
            err=abs(ours-values).max()
            print('verified',name,len(ours),err,flush=True)
            assert err<1.e-10
            confirmed.append(dict(model=name,contexts=len(ours),values=ours.size,
                     max_error=err,trained_characters=n,sha256=SHA))
    # Generate only actual prefixes needed to extend the release. Targets are
    # absent here. Own histories and numeric device histories are separate.
    xn=z['neural'];modes=[('declared',0,1.),('declared',1,1.),('external_check',1,.5)]
    records=[];fingerprint=[];traces=[]
    for mode,l,beta in modes:
        full=a[a.full_file]if mode=='declared'else a
        for feed in ['self','numeric']if mode=='declared'else ['self']:
            all_seen=set();new=set()
            released=set(z['contexts'].tolist())
            output=np.full(len(a),-1,dtype=np.int8)
            for _,g in full.groupby('file'):
                prefix=''
                for j in g.row:
                    all_seen.add(prefix)
                    if prefix not in released:new.add(prefix)
                    p=score(prefix)[l]
                    t=int(np.argmax(beta*xn[j]+np.log(np.maximum(p,1.e-12))))
                    output[j]=t
                    prefix+=SYMBOLS[t if feed=='self'else z['logged'][j]]
            if mode=='declared':
                extra=sorted(new)
                records.append(dict(model=NAMES[l],stream=feed,unique=len(all_seen),additional=len(new),
                             released=len(released),events=len(full),per_query_values=36))
                save(A/f'{l}_{feed}.npz',extra=extra,prob=np.stack([score(c)[l]for c in extra]))
            traces.append(f'{mode}:{NAMES[l]}:{feed}');fingerprint.append(output)
    save(OUT,names=traces,prediction=np.stack(fingerprint))
    tab(784,'calibration',confirmed);tab(784,'supplement',records)
    tab(784,'seal',[digest(list(A.glob('*.npz')))])
    print(records)


if __name__=='__main__':prepare()
