"""IACKD clock and trajectory audit. All tick positions internally zero based."""
from pathlib import Path
import re, json, sys
import numpy as np
import pandas as pd
import h5py

FS=1024
KEY=['person','hand','run']
SIDE={'left':-1,'right':1}
COLOR={'red':1,'yellow':-1}
ROOT=Path(__file__).resolve().parents[1]

def paths(base,person,hand,run):
    sub=f'sub-{person:02d}';ses=f'run-{run:02d}'; prefix=sub+'_task-ihc_'
    h=hand[0].upper()
    a=base/'IACKD-Meta'/sub/'eeg'/(prefix+'acq-'+hand+'_'+ses)
    b=base/'IACKD-Behavior'/sub/'sourcedata/beh'/(prefix+ses+'_hand-'+hand)
    c=base/'IACKD-Motion'/'derivatives/movement-execution'/sub/'ihc'/(prefix+ses+f'_eeg_leap_{h}{run}.mat')
    d=base/('IACKD-'+sub[4:])/sub/'eeg'/(a.name+'_eeg.eeg')
    return a,b,c,d

def sessions(base):
    for f in sorted((base/'IACKD-Meta').rglob('*_events.tsv')):
        m=re.fullmatch(r'sub-(\d+)_task-ihc_acq-(right|left)_run-(\d+)_events.tsv',f.name)
        yield (int(m[1]),m[2],int(m[3]))

def header(a):
    meta=json.loads(Path(str(a)+'_eeg.json').read_text())
    s=Path(str(a)+'_eeg.vhdr').read_text(encoding='utf-8-sig')
    assert all(x in s for x in ['DataFile='+a.name+'_eeg.eeg','DataFormat=BINARY','DataOrientation=MULTIPLEXED',
            'SamplingInterval=976.5625','BinaryFormat=IEEE_FLOAT_32'])
    ch=pd.read_csv(str(a)+'_channels.tsv',sep='\t')
    r=re.findall(r'^Ch(\d+)=([^,]+),,([^,]+),([^\r\n]+)',s,re.M)
    names=[x[1] for x in r]
    assert names==ch.name.tolist() and len(set(names))==len(names)==int(re.search('NumberOfChannels=(\\d+)',s)[1])
    assert names[-3:]==['VEOG','HEOG','Trigger'] and all(x[3]=='µV' for x in r)
    assert meta['SamplingFrequency']==FS and meta['EEGChannelCount']==len(names)-3 and (ch.sampling_frequency==FS).all()
    # RecordingDuration is the time of the last sample relative to the first.
    return names,np.array([float(x[2]) for x in r]),1+round(meta['RecordingDuration']*FS)

def associate(e,p,h):
    """Only adjacent intervals, retain duplicates and absent ticks."""
    e,p,h=[np.sort(np.asarray(v,dtype=int)) for v in (e,p,h)]
    if not np.all(np.diff(e)>0):raise ValueError('Duplicate executions')
    for i,x in enumerate(e):
        nxt=e[i+1] if i+1<len(e) else np.inf
        prev=e[i-1] if i>0 else -1
        a=p[(p>prev)&(p<x)]
        stop=p[p>x][0] if np.any(p>x) else np.inf
        b=h[(h>x)&(h<min(nxt,stop))]
        yield (int(a[-1]) if len(a)==1 else -1,len(a),int(b[0]) if len(np.unique(b))==1 else -1,
               len(b),len(np.unique(b)),int(stop) if stop<nxt else (-1 if np.isinf(nxt) else int(nxt)))

def events(a,hand):
    names,sc,n=header(a)
    v=Path(str(a)+'_eeg.vmrk').read_text(encoding='utf-8-sig')
    m=np.asarray(re.findall(r'^Mk(\d+)=Stimulus,S\s*(\d+),(\d+),1,0',v,re.M),int)
    assert v.count('\nMk')==len(m) and (m[:,0]==np.arange(1,len(m)+1)).all()
    d=pd.read_csv(str(a)+'_events.tsv',sep='\t')
    assert (d.hand==hand).all()
    d['target']=d.direction.map(SIDE);d['color']=d.ball_color.map(COLOR)
    np.testing.assert_equal(d.color.values,d.congruency.map({'congruent':1,'incongruent':-1}).values)
    for z,k in [('onset','tick'),('duration','dt')]:
        val=d[z]*FS;d[k]=val.round().astype(int)
        np.testing.assert_allclose(val,d[k],atol=1e-6,rtol=0)
    ticks={};counts=dict(ch=len(names),samples=n,markers=len(m),rows=len(d),resolution=float(sc[0]))
    for k in ('premove','execution','hit'):
        t=d.loc[d.trial_type==k,'tick'].to_numpy()
        ticks[k]=t
        q={c:np.count_nonzero(np.isin(t,m[m[:,1]==c,2]-1)) for c in np.unique(m[:,1])}
        code=max(q,key=lambda z:(q[z],z))
        counts.update({k:len(t),k+'_code':code,k+'_ticks':q[code],k+'_ties':sum(v==q[code] for v in q.values()),
                       k+'_single_code':int(len([c for c in q if q[c]==len(t)])==1),k+'_unique':len(np.unique(t)),k+'_raw':sum(m[:,1]==code)})
    e=d[d.trial_type=='execution'][['tick','dt','target','color','hit']].reset_index(drop=True)
    assert (np.diff(e.tick)>0).all()
    e['event']=np.arange(len(e))
    z=associate(e.tick,ticks['premove'],ticks['hit'])
    e[['pre','npre','end','nend','distinct','next']]=pd.DataFrame(z)
    return counts,e

def delta(v):
    x=v[np.isfinite(v)]
    if len(x)<2:return np.nan,np.nan,np.nan
    return x[-1]-x[0],x[0],x[-1]

def readmat(f,o,j,k):
    return (o[k] if o['EEG'].dtype.kind!='O' else f[o[k][j,0]])[()]
def motion(c):
    with h5py.File(c,'r') as f:
        o=f['OUT'];n=1 if o['EEG'].dtype.kind!='O' else len(o['EEG'])
        for j in range(n):
            def get(k):return readmat(f,o,j,k).ravel()
            def label(k):return ''.join(map(chr,get(k).astype(int))).strip('" ')
            x=get('x_mm');b=get('ball_x_pix');t=get('t_ms')
            assert len(x)==len(b)==len(t) and (np.diff(t)>0).all()
            dx,x0,x1=delta(x);db,b0,b1=delta(b)
            d={k:get(k).item() for k in ('a','b','start_res_ms','eeg_seg_idx','lm_trial','cov')}
            yield dict(segment=j,ds=SIDE[label('move_direct')],dc=COLOR[label('ball_color')],dx=dx,db=db,
                x0=x0,x1=x1,b0=b0,b1=b1,t0=t[0],t1=t[-1],step=np.median(np.diff(t)),points=len(t),
                finite_x=np.isfinite(x).sum(),finite_b=np.isfinite(b).sum(),**d)

def behavior(b,hand):
    s=pd.read_csv(str(b)+'_ball.tsv',sep='\t')
    l=pd.read_csv(str(b)+'_leap.tsv',sep='\t')
    assert s.hand.eq(hand).all() and l.hand.eq(hand).all()
    assert s.hit.isin([False,True]).all() and np.isfinite(s.time).all()
    assert s.trial.notna().all() and np.equal(s.trial,s.trial.astype(int)).all()
    l=l[np.isfinite(l.time)&np.isfinite(l.x_mm)]
    counts=dict(frames=len(s),leap=len(l),timerev=(np.diff(l.time)<0).sum(),same_t=(np.diff(l.time)==0).sum(),
               ballrev=(np.diff(s.time)<0).sum(),idrev=(np.diff(s.trial)<0).sum())
    l=l.sort_values('time',kind='stable')
    t=l.time.to_numpy();x=l.x_mm.to_numpy()
    def rows():
        for trial,z in s.groupby('trial',sort=False):
            tt=z.time.to_numpy();ball=z.ball_x_pix.to_numpy();ok=z.hit.to_numpy().astype(bool)
            j=int(np.argmax(ok)) if ok.any() else len(z)-1
            palm=np.interp(tt,t,x,left=np.nan,right=np.nan)
            color=z.ball_color.str.strip('" ').map(COLOR);side=z.move_direct.str.strip('" ').map(SIDE)
            assert color.notna().all() and side.notna().all()
            yield dict(trial=int(trial),start=tt[0],touch=tt[j] if ok.any() else np.nan,last=tt[-1],reversal=(np.diff(ok.astype(int))<0).sum(),
                       first_hit=j if ok.any() else -1,held=ok.sum(),rs=side.iloc[0],rc=color.iloc[0],states=side.nunique()*color.nunique(),
                       rball=ball[j]-ball[0],rpalm=palm[j]-palm[0],ball0=ball[0],palm0=palm[0],
                       ball1=ball[j],palm1=palm[j],n_frames=len(z),r_hit=ok.any(),nf_palm=np.isfinite(palm).sum())
    return counts,pd.DataFrame(rows())

def process(pair):
    base,k=pair
    a,b,c,_=paths(base,*k);n,e=events(a,k[1]);m=pd.DataFrame(motion(c));q,r=behavior(b,k[1])
    return [x.assign(**dict(zip(KEY,k)))for x in (pd.DataFrame([dict(**n,**q,derivatives=len(m),behavior=len(r))]),e,m,r)]
def assemble(base,out):
    from multiprocessing import Pool
    out.mkdir(exist_ok=True,parents=True)
    with Pool(3) as pool:
        chunks=pool.map(process,[(base,k)for k in sessions(base)])
    assert len(chunks)==128
    for key,x in zip(['summary','events','motion','raw'],zip(*chunks)):
        t=pd.concat(x,ignore_index=True);print(key,len(t))
        t.to_csv(out/(key+'.csv'),index=False)

if __name__=='__main__':assemble(*map(Path,sys.argv[1:]))
