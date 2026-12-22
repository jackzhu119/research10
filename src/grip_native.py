"""S247. Verify the original OSF trial tables, mechanical markers and all
NeMAR-derived continuous byte streams without retaining identical copies."""
from pathlib import Path
import sys,re,hashlib,json
from math import comb
from itertools import product
import numpy as np
import pandas as pd
from scipy.io import loadmat
from external_sources import checked,ROOT
from choice_logit import tie_score
from thapa_history import smoothed

GRIPS=['PG','UG','WH']
EMG='DA BB TB ECR ECU EDC FCR FDS FCU APB FDI ADM FPL'.split()
EYE=['VEOG','HEOG']
PHASES=['led_pre','led_post','touch_pre','touch_post','lift_pre','hold','release']

def frame(v):
    if not np.size(v):return -1
    if np.size(v)!=1 or not np.isfinite(v)or int(v)!=v or not 1<=v<=9000:raise ValueError('event')
    return int(v)-1

def interval(start,end,width=500):
    if start<0 or end>9000 or end-start!=width:raise ValueError('outside trial')
    return slice(start,end)
def intervals(q):
    out={'led_pre':interval(q.led-500,q.led),'led_post':interval(q.led,q.led+500),
         'hold':interval(q.off-500,q.off),'release':interval(q.off,q.off+500)}
    if q.touch>=0:
        out['touch_pre']=interval(q.touch-500,q.touch)
        out['touch_post']=interval(q.touch,q.touch+500)
    if q.lift>=0:out['lift_pre']=interval(q.lift-500,q.lift)
    return out

def headers(base,pid,name,labels,frames,epochs,metadata=None):
    p=base/'ms/Prehension-Meta' if metadata is None else metadata
    prefix='sub-%02d'%pid
    stem=prefix+'_task-'+name
    d=p/prefix/'eeg'
    hdr=d/(stem+'_eeg.vhdr')
    text=hdr.read_text(encoding='utf-8-sig')
    for s in ['NumberOfChannels='+str(len(labels)),'DataOrientation=MULTIPLEXED','SamplingInterval=1000',
              'BinaryFormat=IEEE_FLOAT_32','DataFile='+stem+'_eeg.eeg']:assert s in text
    ch=re.findall(r'^Ch(\d+)=([^,]+),,([^,]+),([^\r\n]+)',text,re.M)
    assert [n for i,n,x,u in ch]==labels and all(float(x)==1 and u=='µV'for i,n,x,u in ch)
    c=pd.read_csv(d/(stem+'_channels.tsv'),sep='\t')
    assert c.name.tolist()==labels and c.sampling_frequency.eq(1000).all() and c.units.eq('µV').all()
    assert list(c.type)==['EEG']*62+['EOG']*2+['EMG']*(len(labels)-64)
    meta=json.loads((d/(stem+'_eeg.json')).read_bytes())
    assert meta['SamplingFrequency']==1000 and abs(meta['RecordingDuration']*1000-frames)<1.e-7
    lines=[z.split('=',1)[1].split(',')for z in (d/(stem+'_eeg.vmrk')).read_text().splitlines() if re.match('Mk[0-9]+=',z)]
    segments=[int(r[2])-1 for r in lines if r[0]=='New Segment']
    assert segments==list(range(0,frames,9000))if epochs else segments==[0]
    if not epochs:return
    e=pd.read_csv(d/(stem+'_events.tsv'),sep='\t')
    np.testing.assert_allclose(e.onset*1000,e['sample'],atol=1.e-7,rtol=0)
    expected=list(zip(e.trial_type,e['sample']))
    assert [(r[1],int(r[2])-1)for r in lines if r[0]=='Stimulus']==expected
    assert len(lines)==len(segments)+len(e)
    assert e['sample'].is_monotonic_increasing
    return e

def signal_bytes(x):
    return x.T.astype('<f4').tobytes(order='C')

def load_subject(base,pid,source=None,metadata=None):
    tag=f'GripMat-{pid:02}'
    ref=pd.read_csv(ROOT/'catalog/source_GripMat.csv')
    row=ref[ref.dataset==tag].iloc[0].to_dict()
    path=(base/'ms' if source is None else source)/tag/row['file'];digest=checked(path,row)
    z=loadmat(path,simplify_cells=True);d=z['data']
    assert d['subject']['id']==pid and d['info']['fs']==1000
    ch=[e['labels']for e in d['info']['eeg_channels']]
    assert len(ch)==len(set(ch))==64 and ch[-2:]==EYE
    workspace=z['__function_workspace__'].tobytes()
    text=''.join(c for c in workspace.decode('utf-16le',errors='ignore')if c.isascii()and c.isalpha())
    assert ''.join(EMG)in text and ''.join(GRIPS)in text
    t=d['trials'];n=len(t);rest=d['baseline']['eeg']
    assert rest.shape[0]==64 and np.isfinite(rest).all()
    e=headers(base,pid,'prehension',ch+EMG,n*9000,True,metadata)
    headers(base,pid,'rest',ch,rest.shape[1],False,metadata)
    sha=hashlib.sha256();records=[];witness=[]
    marker=e['sample'].values%9000
    for i,a in enumerate(t):
        assert a['eeg'].shape==(64,9000)and a['emg'].shape==(13,9000)
        assert np.isfinite(a['eeg']).all() and np.isfinite(a['emg']).all()
        raw=signal_bytes(np.vstack([a['eeg'],a['emg']]))
        sha.update(raw)
        b=e[e['sample']//9000==i]
        label=GRIPS[a['task']-1]
        led,touch,lift=map(frame,[a['LEDon_event_frame'],a['touch_event_frame'],a['lift_event_frame']])
        complete=int(a['event_complete_trial'])
        assert b.grip_type.eq(label).all() and b.block_index.eq(a['block']).all() and b.event_complete_trial.eq(complete).all()
        assert led==1999 and b.iloc[0].trial_type=='led_on_'+label and b.iloc[-1].trial_type=='led_off'
        assert b.iloc[0].duration==5 and b.iloc[-1].duration==0
        assert led==marker[b.index[0]] and marker[b.index[-1]]==led+5000
        assert complete in (0,1)
        if complete:
            assert len(b)==4 and b.trial_type.tolist()[1:3]==['object_touch','object_lift']
            assert touch==marker[b.index[1]] and lift==marker[b.index[2]] and led<touch<lift<led+5000
            assert abs(b.iloc[2].duration*1000-(led+5000-lift))<1.e-7
        else:
            if len(b)!=2 or touch>=0 or lift>=0:raise ValueError(('incomplete',pid,i,touch,lift))
        records.append(dict(person=pid,epoch=i,block=int(a['block']),y=a['task']-1,led=led,off=led+5000,
                   touch=touch,lift=lift,complete=complete,epoch_sha=hashlib.sha256(raw).hexdigest(),
                   eeg_sha=hashlib.sha256(a['eeg'].tobytes()).hexdigest(),
                   emg_sha=hashlib.sha256(a['emg'].tobytes()).hexdigest()))
    pins=pd.read_csv(ROOT/'catalog/source_Prehension_motion.csv')
    for kind,pre,h,length in [('task','',sha.hexdigest(),n*9000*77*4),
               ('rest','Rest',hashlib.sha256(signal_bytes(rest)).hexdigest(),rest.shape[1]*64*4)]:
        r=pins[pins.dataset==f'Prehension-{pre}{pid:02}'].iloc[0]
        assert r['bytes']==length and 'sha256:'+h==r.identity
        witness.append(dict(file=r.file,source=row['file'],original=digest,recreated=h,bytes=length,task=kind,
             trial_marks=len(e) if kind=='task' else 0,frames=length//(77*4 if kind=='task' else 64*4)))
    a=pd.DataFrame(records);a['position']=a.groupby('block',sort=False).cumcount()+1
    assert a.block.is_monotonic_increasing and set(a.block)==set(range(1,1+a.block.max()))
    return a,t,rest,ch+EMG,pd.DataFrame(witness)

def run(base,ids):
    dst=base/'s247';dst.mkdir(exist_ok=True)
    for q in ids.split(','):
        x,_,_,_,chk=load_subject(base,int(q))
        x.to_csv(dst/f'g{q}.csv',index=False);chk.to_csv(dst/f'g{q}.sha',index=False)
        print(q,len(x),x.complete.sum(),chk['bytes'].sum())

def quota(y,c=3,per=10):
    y=np.asarray(y,int)
    used=np.eye(c,dtype=int)[y]
    left=per-(np.cumsum(used,axis=0)-used)
    p=left/left.sum(1,keepdims=True)
    if np.min(left)<0 or np.any(p[np.arange(len(y)),y]<=0):raise ValueError('quota violated')
    return p
def expected(m=10):
    """Exact expected optimal prediction under uniform three-class permutation."""
    res=[]
    for i in range(3*m):
        remain=3*m-i
        v=0;total=0
        for a,b in product(range(m+1),repeat=2):
            d=remain-a-b
            if 0<=d<=m:
                weight=comb(m,a)*comb(m,b)*comb(m,d)
                total+=weight;v+=max(a,b,d)*weight
        assert total==comb(m*3,remain)
        res.append(v/total/remain)
    return np.array(res)

def score_history(s):
    p=np.zeros((len(s),3));cases=[]
    for _,g in s.groupby(['person','block']):
        pp=quota(g.y.values);p[g.index]=pp
        cases.append(dict(person=g.person.iloc[0],block=g.block.iloc[0],length=len(g),
             unique=bytes(g.y.values.astype('uint8')),same=(np.diff(g.y.values)==0).sum()))
    c=pd.DataFrame(cases)
    y=s.y.to_numpy(int)
    last=np.full((len(s),3),1/3)
    for pid,g in s.groupby('person'):
        transition=np.zeros((3,3))
        for j,h in g.groupby('block'):
            row=h.index[1:]
            if j<=2:np.add.at(transition,(y[row-1],y[row]),1)
            else:last[row]=smoothed(transition)[y[row-1]]
    s=s.assign(quota=tie_score(p,y),transition=tie_score(last,y),
          nats=np.log(3*p[np.arange(len(p)),y]),remaining=(p>0).sum(-1),expected=expected()[s.position-1])
    return s,c

def complete(base):
    d=base/'s247';out=ROOT/'results/S247';out.mkdir(exist_ok=True)
    s=pd.concat([pd.read_csv(p)for p in sorted(d.glob('g??.csv'))],ignore_index=True)
    w=pd.concat([pd.read_csv(p)for p in sorted(d.glob('g??.sha'))],ignore_index=True)
    assert len(s)==1558 and s.complete.sum()==1394 and len(w)==28 and w.recreated.nunique()==28
    w.to_csv(ROOT/'catalog/grip_reconstruction.csv',index=False)
    a,c=score_history(s);a.to_csv(d/'merged.csv',index=False)
    q=[]
    for name,sel in [('all',a.person>=1),('train',a.block<=2),('held',a.block>2)]:
        g=a[sel];b=c[c.block.isin(g.block.unique())]
        v=g.groupby('person')[['quota','nats','transition']].mean()
        q.append(dict(cohort=name,n=len(g),people=len(v),blocks=len(b),distinct=b.unique.nunique(),full=b.length.eq(30).sum(),
          exact_command_hashes=g.epoch_sha.nunique(),eeg=g.eeg_sha.nunique(),emg=g.emg_sha.nunique(),contacts=g.complete.sum(),
          adjacent=len(g)-len(b),repeat=b.same.sum(),forced=g.remaining.eq(1).sum(),trial_quota=g.quota.mean(),
          trial_expected=g.expected.mean(),person_quota=v.quota.mean(),gain_nats=v.nats.mean(),prior_transition=v.transition.mean() if name=='held'else np.nan))
    a['label']=[GRIPS[j]for j in a.y]
    b=a.groupby(['label']).complete.agg(['size','sum','mean']);b.to_csv(out/'contacts.csv')
    a.groupby(['position']).agg(n=('y','size'),expected=('expected','mean'),observed=('quota','mean'),nats=('nats','mean'),
                    supported=('remaining','mean')).to_csv(out/'positions.csv')
    pd.DataFrame(q).to_csv(out/'support.csv',index=False)
    print(pd.DataFrame(q).round(5).to_string(index=False));print(b.to_string())

if __name__=='__main__':
    if sys.argv[2]=='complete':complete(Path(sys.argv[1]))
    else:run(Path(sys.argv[1]),sys.argv[2])
