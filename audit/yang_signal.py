"""Validate chronology using the first trial of each raw BDF, without extracting whole files.

Only four original channels over an eight-second interval. Partial ranges cannot
certify a member CRC. Full-member size and checksum fields refer to the publisher.
"""
from pathlib import Path
import json,io,sys,hashlib,time,zipfile,requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.signal import butter,sosfiltfilt
from yang_members import Archive,REF,PREFIX,TOTAL,directory,timeline,key
from yang_source import raw,order,channels

def decode(w):
    """BioSemi signed little-endian 24-bit counts."""
    u=np.frombuffer(w,dtype=np.uint8).reshape(-1,3).astype('i4')
    return (u[:,0]+256*u[:,1]+65536*(u[:,2].astype('i1').astype('i4')))

def stream(job):
    base,tail,a,p,d=job
    name=f'C{a}-{p:03}-{d}'
    dest=base/'Yang-Check'/(name+'.npz')
    if dest.exists():
        with np.load(dest) as z:
            if 'clock' in z:return
    original=int(order(base,a,p)[d-1]);evt=key(a,p,original,'evt')
    ev=raw(base,'Yang-Events',f'C{a}-{p:03}-{original}.bdf',evt)
    mark=timeline(ev,a)[0][0]
    at=int(np.rint(mark*1000));sec=at//1000-2
    hdr=256*65;unit=64*3000
    assert sec>=0
    for j in range(6):
        try:
            archive=Archive(REF);archive.offset=REF['size']-len(tail);archive.buffer=tail
            with zipfile.ZipFile(archive) as z:
                info=z.getinfo(PREFIX+evt.replace('evt.bdf','data.bdf'))
                with z.open(info) as data:
                    n=hdr+(sec+9)*unit
                    payload=data.read(n)
                    if len(payload)!=n:raise ValueError
                break
        except (requests.RequestException,ValueError):
            if j==5:raise
            time.sleep(2**j)
    head=payload[:hdr]
    assert head[:8]==b'\xffBIOSEMI' and int(head[184:192])==hdr and int(head[244:252])==1
    from datetime import datetime
    def start(h):return datetime.strptime(h[168:184].decode(),'%d.%m.%y%H.%M.%S')
    clock=(start(head)-start(ev.read_bytes())).total_seconds()
    assert int(head[236:244])*unit+hdr==info.file_size
    lab=[head[256+16*i:256+16*i+16].strip().decode() for i in range(64)]
    ch=raw(base,'Yang-Events','task-motorimagery_channels.tsv')
    assert lab[:59]==pd.read_csv(ch,sep='\t').name.tolist()
    assert lab[42]=='Pz'
    for off,val in [(104,-375000),(112,375000),(120,-8388608),(128,8388607),(216,1000)]:
        assert {int(head[256+off*64+8*k:256+off*64+8*k+8]) for k in range(64)}=={val}
    lead=channels(base)+[42]
    buf=np.frombuffer(payload[-unit*9:],np.uint8).reshape(9,64,3000)
    x=decode(buf[:,lead].copy()).reshape(9,4,1000).transpose(1,0,2).reshape(4,9000)
    begin=at%1000
    signal=x[:,begin:begin+8000]
    np.savez_compressed(dest,x=signal,lead=lead,clock=clock,member=info.filename,size=info.file_size,
        prefix=n,prefix_sha256=hashlib.sha256(payload).hexdigest(),rate=1000,origin=2000)

def rho(x,y):
    # No temporal alignment or trial choice based on correlation.
    x=x-x.mean(-1,keepdims=True);y=y-y.mean(-1,keepdims=True)
    return (x*y).sum(-1)/np.linalg.norm(x,axis=-1)/np.linalg.norm(y,axis=-1)

def evaluate(base,a,p,d):
    name=f'C{a}-{p:03}-{d}'
    with np.load(base/'Yang-Check'/(name+'.npz')) as u:
        x=u['x'].astype(float);n=int(u['prefix']);clock=float(u['clock'])
    # Apply a common 4-30 Hz band offline on both independent measurements.
    # Compare center 3 s and discard both filter edges.
    with np.load(base/'derived'/'validation'/f'C{a}-{p:03}.npz') as u:
        y=u['reference'].astype(float)
    s=sosfiltfilt(butter(4,[4,30],fs=1000,btype='bandpass',output='sos'),x[:3]-x[3])[...,2500:5500:4]
    z=sosfiltfilt(butter(4,[4,30],fs=250,btype='bandpass',output='sos'),y,axis=2)[:,:,125:875,:]
    scores=rho(s[None,:,None,:],z.transpose(0,1,3,2))
    correct=scores[d-1,:,0];within=scores[d-1,:,1];across=scores[d%3,:,0]
    return dict(arm=a,person=p,visit=d,files=1,read=n,header_difference=clock,match=correct.mean(),minimum=correct.min(),
                wrong_trial=within.mean(),wrong_visit=across.mean(),
                better=int(np.all((correct>within)&(correct>across))))

def run(base,dest,workers=4,stop=None):
    folder=base/'Yang-Check';folder.mkdir(exist_ok=True)
    tail=directory()
    jobs=[(base,tail,a,p,d) for a in TOTAL for p in range(1,TOTAL[a]+1) for d in range(1,4)][:stop]
    with ThreadPoolExecutor(workers) as ex:list(ex.map(stream,jobs))
    if dest is None:return
    z=pd.DataFrame([evaluate(base,a,p,d) for _,__,a,p,d in jobs])
    if not stop:
        z.to_csv(folder/'anchors.csv',index=False)
        g=z.groupby('arm');r=g[['files','read','better']].sum()
        for k in ['match','wrong_trial','wrong_visit']:r[k]=g[k].mean()
        r['max_abs_header_seconds']=z.header_difference.abs().groupby(z.arm).max();r['minimum_lead']=g.minimum.min();r['minimum_file']=g.match.min()
        r.to_csv(dest/'anchors.csv')
        print(r.to_string())
        print(z.loc[z.better!=1].head(12).round(4).to_string(index=False))
    else:print(z.round(4).to_string(index=False))

if __name__=='__main__':
    run(Path(sys.argv[1]),None if sys.argv[2]=='-' else Path(sys.argv[2]),*map(int,sys.argv[3:]))
