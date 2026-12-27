"""S505. Verify digitized samples and every saved view from the original DAT directly."""
import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from language_inputs import HOME,DATA,field,CH
from typing_edf import EDF
from first_order import BASE,tab

OUT=BASE/'s505out'


def decode_edf(h):
    n=int(h[252:256])
    rect=int(h[236:244])
    dur=float(h[244:252])
    def field_at(k,w=8,typ=float):
        s=256+k*n
        return np.array([typ(h[s+i*w:s+(i+1)*w].strip())for i in range(n)])
    if int(h[184:192])!=256+256*n or rect<1 or dur<=0:raise ValueError('edf header')
    samples=field_at(216,typ=int)
    if n!=32 or len(set(samples))!=1:raise ValueError('unexpected number or rate of signals')
    labels=field_at(0,16,bytes)
    p0,p1,d0,d1=[field_at(q)for q in (104,112,120,128)]
    if not np.all((p1>p0)&(d1>d0)):raise ValueError('invalid range')
    a=np.frombuffer(h,offset=int(h[184:192]),dtype='<i2').reshape(rect,n,samples[0])
    z=a.transpose(0,2,1).reshape(-1,n)
    gain=(p1-p0)/(d1-d0)
    offset=p0-d0*gain
    return z,gain,offset,dict(channels=n,hz=samples[0]/dur,one_record_one_second=int(rect==dur==1),
           unnamed=int(labels.tolist()==[f'Signal_{i+1}'.encode() for i in range(n)]),
           unit_gain=int(np.all(gain==1)and np.all(offset==0)),digital_minmax=int(((z==d0)|(z==d1)).sum()),
           outside_hdr=int(((z<d0)|(z>d1)).sum()),saturated_int16=int(((z==-32768)|(z==32767)).sum()))


def read_other(path):
    b=path.read_bytes()
    h=re.search(rb'HeaderLen=\s*(\d+) SourceCh=\s*(\d+) StatevectorLen=\s*(\d+) DataFormat= (\w+)',b[:256])
    start,n,w=map(int,h.groups()[:3])
    assert h[4]==b'float32' and n==32
    header=b[:start].decode('latin1')
    assert int(field(header,'SamplingRate').split()[0])==256
    for k,value in [('SourceChGain',1),('SourceChOffset',0)]:
        assert list(map(float,field(header,k).split()[1:33]))==[value]*32
    channels=field(header,'ChannelNames').split()[1:]
    z=np.frombuffer(b,offset=start,dtype='u1').reshape(-1,4*n+w)
    sig=z[:,:4*n].view('<f4')
    offset,bit=map(int,re.search(r'\nStimulusBegin\s+1\s+\d+\s+(\d+)\s+(\d+)',header).groups())
    begin=(z[:,4*n+offset]&(1<<bit))>0
    t=np.where(begin&~np.r_[False,begin[:-1]])[0]
    return sig,t,[channels.index(q)for q in CH]


def independent(x,t):
    edges=np.array([round(i*12.8)for i in range(-4,13)])
    ceil=np.array([-((-i*256)//20)for i in range(-4,13)])
    def average(e):
        return np.stack([x[t[:,None]+np.arange(left,right)].mean(1,dtype=float)
                         for left,right in zip(e[:-1],e[1:])],axis=1)
    u=average(edges)
    a=u[:,4:]-u[:,:4].mean(1)[:,None,:]
    a=a@ (np.eye(8)-np.ones((8,8))/8)
    rms=np.linalg.norm(a.reshape(len(a),96),axis=1)/np.sqrt(96)
    post=np.divide(a,rms[:,None,None],out=np.zeros_like(a),where=rms[:,None,None]>0)
    c=average(ceil)
    raw=x[:,3][t[:,None]+np.arange(edges[0],edges[-1])].astype(float)
    return dict(raw=raw-raw[:,:-edges[0]].mean(1,keepdims=True),
                post=post.reshape(-1,96),coarse=c-c[:,:4].mean(1,keepdims=True))


def check(f):
    rel=f.relative_to(EDF)
    X,t,idx=read_other(HOME/rel.with_suffix('.dat'))
    z,gain,offset,out=decode_edf(f.read_bytes())
    assert X.shape==z.shape
    diff=np.abs(X-z*gain-offset)/gain
    r=np.corrcoef(X.T,z.T)
    out.update(key=f.stem,phase='copy'if 'ses-train'in f.name else 'free',samples=len(X),values=X.size,
       exceeded=int((diff>.5).sum()),files_exceeding=int((diff>.5).any()),
       not_clipped=int(((diff>.5)&(z!=-32768)&(z!=32767)).sum()),value_at_half=int((diff==.5).sum()),max_step=diff.max(),
       sumsq=(diff**2).sum(),min_corr=r.diagonal(offset=32).min(),rate_error=int(out['hz']!=256))
    with np.load(DATA/'clock'/(f.stem+'.npz'))as h:
        np.testing.assert_equal(h['tick'],t)
        ok=(t>=51)&(t+154<=len(X))
        np.testing.assert_equal(h['ok'],ok)
    out.update(onsets=len(t),windows=ok.sum())
    with np.load(DATA/'wave'/(f.stem+'.npz'))as waves:
        for k,y in independent(X[:,idx],t[ok]).items():
            v=waves[k];assert v.shape==y.shape
            out[k+'_values']=v.size
            out[k+'_error']=np.max(np.abs(v-y))
            out[k+'_mismatch']=np.sum(~np.isclose(v,y,atol=1.e-6,rtol=2.e-6))
    return out


def run():
    files=sorted(EDF.rglob('*.edf'))
    assert len(files)==105
    with ProcessPoolExecutor(3)as p:d=pd.DataFrame(p.map(check,files))
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/'acquisition.csv',index=False)
    rows=[]
    for phase,items in [('all',d),*d.groupby('phase')]:
        sums=[k for k in d if k not in ['key','phase','sumsq','channels','hz','max_step','min_corr']and (not k.endswith('_error')or k=='rate_error')]
        assert items.channels.eq(32).all()
        rows.append(dict(phase=phase,files=len(items),channels=32,min_hz=items.hz.min(),max_hz=items.hz.max(),
            max_step=items.max_step.max(),rms_step=np.sqrt(items.sumsq.sum()/items['values'].sum()),
            min_corr=items.min_corr.min(),**items[sums].sum().to_dict(),
            **{k:items[k].max()for k in d if k.endswith('_error')and k!='rate_error'}))
    tab(505,'acquisition',rows)
    print(rows[0])


if __name__=='__main__':run()
