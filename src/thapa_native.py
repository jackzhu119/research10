"""S234 and S236. Trial identity precedes feature extraction. Never bridge omissions."""
from pathlib import Path
import sys,re,zlib,hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from thapa_release import verify,ROOT

KEY=['person','day','run']
CHANNELS='Fp1 Fz F3 F7 FT9 FC5 FC1 C3 T7 TP9 CP5 CP1 Pz P3 P7 O1 Oz O2 P4 P8 TP10 CP6 CP2 C4 T8 FT10 FC6 FC2 F4 F8 Fp2 EOGU EOGD EOGL EOGR TRIG X Y Z'.split()
CENTRAL='F3 F4 FC5 FC1 FC2 FC6 C3 C4 CP5 CP1 CP2 CP6 P3 P4'.split()
WINDOWS=['before','early','pre','move','reach']
CH=CHANNELS+['HEOG','VEOG','FRONT','OCC']
def indices(ch,names):
    if len(ch)!=len(set(ch)):raise ValueError('nonunique channels')
    return [ch.index(k)for k in names]

def header(v):
    txt=v.read_text(encoding='utf-8-sig')
    assert 'BinaryFormat=IEEE_FLOAT_32' in txt and 'DataOrientation=MULTIPLEXED' in txt
    c=re.findall(r'^Ch(\d+)=([^,]+),,([^,]+),([^\r\n]+)',txt,re.M)
    fs=1000000/int(re.search(r'SamplingInterval=(\d+)',txt)[1])
    assert fs in (250,1000) and len(c)==int(re.search(r'NumberOfChannels=(\d+)',txt)[1])
    names=[s[1]for s in c]
    return int(fs),names,np.array([float(s[2])for s in c])

def parse(lines):
    """Use the three identifying columns. Allow missing or trailing empty stim_file."""
    assert lines[0].split('\t')==['onset','duration','trial_type','stim_file']
    data=[];item=None;short=extra=0
    for line in lines[1:]:
        row=line.split('\t')
        if len(row)<3 or any(row[4:]):raise ValueError('Unexpected annotation')
        short+=len(row)<4;extra+=len(row)>4
        t=float(row[0]);kind=row[2]
        if kind=='trial_start':
            if item is not None:raise ValueError('nested starts')
            item=dict(cue_s=t,acc_s=np.nan,target=np.nan)
        elif kind=='trial_end':
            if item is None:raise ValueError('unexpected end')
            data.append(dict(**item,end_s=t))
            item=None
        elif re.fullmatch('Tgt[1-4]',kind):
            if item is None or np.isfinite(item['acc_s']):raise ValueError('target outside interval')
            item.update(acc_s=t,target=int(kind[-1]))
        else:raise ValueError('Unrecognized annotation '+kind)
    if item is not None:raise ValueError('unclosed interval')
    return pd.DataFrame(data),short,extra

def read_events(folder,pid,day,r,fileid):
    s=f'sub-{pid:02d}';d=f'ses-{day:02d}'
    pre=f'{s}_{d}_task-reachingandgrasping_run-{fileid:04d}'
    org=folder/'sourcedata'/s/d/'eeg'
    f=org/(pre+'_events.tsv')
    records,short,extra=parse(f.read_text(encoding='utf-8-sig').splitlines())
    fs,names,sc=header(org/(pre+'_eeg.vhdr'))
    s=f'sub-{pid}';d=f'ses-{day-1}'
    b=pd.read_csv(folder/s/d/'eeg'/f'{s}_{d}_task-imagery_run-{r-1}_events.tsv',sep='\t')
    np.testing.assert_array_equal(records.target.dropna(),b.value)
    np.testing.assert_array_equal(b.trial_type,'Tgt'+b.value.astype(str))
    np.testing.assert_allclose(b.onset*fs,b['sample'],atol=1e-6,rtol=0)
    records['converted']=np.nan
    records.loc[records.target.notna(),'converted']=b['sample'].values
    return records,fs,names,sc,dict(short_row=short,extra_col=extra),pre+'_eeg.eeg'

def table(mat):
    raw=mat['dataTable']
    f=pd.DataFrame(raw[1:-1],columns=raw[0].tolist())
    def field(k):
        def coerce(x):
            if isinstance(x,np.ndarray):
                if not x.size:return np.nan
                if k=='EEGFileNumber' and type(x).__name__=='MatlabOpaque':return np.nan
                if x.size==1:x=x.item()
            return pd.to_numeric(x,errors='coerce')
        return f[k].map(coerce)
    names=dict(run='Run',trial='TrialNumber',file_id='EEGFileNumber',discard='TrialDiscardIndex',
          reported='TgtID',cue='TrialStartIndex',move='AccStartIndex',end='TrialEndIndex',
          manual='AccDetectionFlag' if 'AccDetectionFlag'in f else 'AccStartIndexFlag',
          manual_cue='TRIGSTARTDetectionFlag',manual_end='TRIGENDDetectionFlag')
    rows=pd.DataFrame({k:field(key)for k,key in names.items()})
    onehot=np.column_stack([field('Tgt'+str(i))for i in range(1,5)])
    rows['onehot']=(onehot.sum(axis=1)==1)&((onehot.argmax(1)+1)==rows.reported)
    for k in ['run','trial','discard']:
        assert np.equal(rows[k],np.rint(rows[k])).all()
        rows[k]=rows[k].astype(int)
    # Snap only numerical roundoff. A manual onset can be fractional.
    for k in ['cue','move','end']:
        rows[k]=np.where(np.abs(rows[k]-np.rint(rows[k]))<1e-7,np.rint(rows[k]),rows[k])
    assert rows.discard.isin([0,1]).all()
    return rows

def summaries(x,t,fs):
    if not 0<=t<=x.shape[1]-fs//2:raise ValueError('outside recording')
    a=x[:,t:t+fs//2]
    def deriv(left,right):return a[CHANNELS.index(left)]-a[CHANNELS.index(right)]
    y=np.vstack([a,deriv('EOGR','EOGL'),deriv('EOGD','EOGU'),deriv('F7','F8'),deriv('O1','O2')]).astype(float)
    mean=y.reshape(len(CH),5,fs//10).mean(2)
    energy=((y-y.mean(axis=1,keepdims=True))**2).mean(1)
    return mean,np.log1p(energy)

def signals(x,fs,t):
    mean=np.full((len(t),5,len(CH),5),np.nan);power=np.full(mean.shape[:-1],np.nan)
    for i,q in enumerate(t.itertuples()):
        # First sample at or after the possibly fractional one-based onset.
        # The previous half-second slice ends strictly before that sample.
        cue=np.ceil(q.cue)-1;move=np.ceil(q.move)-1
        for j,a in enumerate([cue-fs//2,cue,move-fs//2,move,move+fs//2]):
            if not np.isfinite(a) or a<0 or a+fs//2>x.shape[1]:continue
            assert a==int(a)
            mean[i,j],power[i,j]=summaries(x,int(a),fs)
    return mean,power

def pilot(base,raw,names,sc,file):
    a=next((base/'motion/Thapa-Native').rglob(file))
    x=np.memmap(a,dtype='<f4',mode='r').reshape(-1,len(names))
    d=np.rint(raw.T/np.asarray(sc))
    assert d.shape==x.shape
    out=[]
    for group,ix in [('eeg',range(31)),('eye',range(31,35)),('trig',[35]),('acc',range(36,39))]:
        gap=abs(d[:,ix]-x[:,ix])
        out.append(dict(group=group,samples=gap.size,exact=(gap==0).sum(),largest_adc=gap.max(),
            largest_scaled=np.max(np.abs(raw.T[:,ix]-x[:,ix]*sc[list(ix)]))))
    pd.DataFrame(out).to_csv(base/'s234/pilot.csv',index=False)

def resolve(folder,pid,day,fs,t):
    directory=folder/'sourcedata'/f'sub-{pid:02d}'/f'ses-{day:02d}'/'eeg'
    observed=t[t.cue.notna()&t.end.notna()]
    matches=[]
    for by in sorted(directory.glob('*_events.tsv')):
        b=parse(by.read_text(encoding='utf-8-sig').splitlines())[0]
        if len(b)!=len(observed):continue
        gap=max(np.max(np.abs(observed[k].to_numpy()-fs*b[k+'_s'].to_numpy())) for k in ['cue','end'])
        if gap<=1.000001:matches.append(int(re.search(r'run-(\d+)',by.name)[1]))
    if not matches and (pid,day,t.run.iloc[0])==(10,1,1) and t.file_id.eq(10).all():return 10
    if len(matches)!=1:raise ValueError(('Need unambiguous audio times',pid,day,t.run.iloc[0],matches))
    return matches[0]

def read_session(base,p,catalog,pins):
    meta=verify(p,catalog)
    key=re.match(r'sub-(\d+)_ses-(\d+)_task-',p.name)
    pid,day=map(int,key.groups())
    s=loadmat(p,simplify_cells=True)['data']
    tr=table(s)
    ch=[str(q).strip() for q in s['channelName'].ravel()]
    assert tr.run.nunique()==int(s['numberOfRuns'])==len(s['rawEEG'])
    raw=s['rawEEG']
    scores=[];powers=[];rows=[];audit=[]
    for r,t in tr.groupby('run'):
        # Some EEGFileNumber values use MATLAB MCOS strings, opaque to scipy.
        # Recover by complete start/end timing, never the target sequence.
        file_id=resolve(base/'motion/Thapa-Clock',pid,day,s['fs'],t)
        assert t.file_id.dropna().eq(file_id).all()
        opaque=t.file_id.isna().sum()
        t=t.assign(file_id=file_id)
        ids=[file_id]
        b,fs,names,sc,details,file=read_events(base/'motion/Thapa-Clock',pid,day,r,ids[0])
        present=(t.cue.notna()&t.end.notna()).to_numpy()
        if not present.all():
            # A planned trial may be discarded before a complete pair of cue
            # boundaries exists. Retain it in the MAT sequence as an explicit gap.
            assert t.discard.to_numpy()[~present].all()
            if len(b)!=sum(present):raise ValueError(('slots',p.name,r,len(b),len(t)))
            b=b.set_axis(np.flatnonzero(present)).reindex(range(len(t)))
        if len(b)!=len(t):raise ValueError(('slots',p.name,r,len(b),len(t)))
        assert s['fs']==fs
        a=raw[r-1]
        if a.shape[0]!=len(ch):raise ValueError((p.name,r,len(ch),a.shape))
        y=a[indices(ch,CHANNELS)]
        assert np.isfinite(y).all()
        native=pins[file]
        same_len=a.shape[1]*len(names)*4==native['bytes']
        if pid==day==r==1:pilot(base,y,names,sc,file)
        w=pd.concat([t.reset_index(drop=True),b],axis=1).assign(person=pid,day=day,fs=fs)
        w['cue_diff']=w.cue-w.cue_s*fs
        w['end_diff']=w.end-w.end_s*fs
        w['acc_diff']=w.move-w.acc_s*fs
        w['rt']=(w.move-w.cue)/fs
        w['row']=np.arange(len(w))+1
        w['ordered']=(w.cue<w.move)&(w.move<w.end)&(w.cue>=1)&(w.end<=a.shape[1])
        w['valid_mat']=w.discard.eq(0)&w.ordered&w.onehot
        w['clock_ok']=w[['cue_diff','end_diff','acc_diff']].abs().le(1.000001).all(axis=1)
        w['valid']=w.valid_mat & w.reported.eq(w.target) & w.clock_ok
        w['file']=file
        w['no_overlap']=(w.rt>=.5)&w.valid
        rows.append(w)
        mu,powr=signals(y,fs,w)
        scores.append(mu);powers.append(powr)
        audit.append(dict(person=pid,day=day,run=r,file_id=ids[0],opaque=opaque,frames=a.shape[1],same_len=same_len,fs=fs,
                    header_channels=len(names),stored_channels=len(ch),source_id=meta['sha256'],**details))
    x=pd.concat(rows,ignore_index=True)
    name=base/'s234'/('p%02dd%02d'%(pid,day))
    x.to_csv(name.with_suffix('.csv'),index=False)
    pd.DataFrame(audit).to_csv(name.with_suffix('.runs'),index=False)
    z=name.with_suffix('.npz')
    np.savez_compressed(z,channels=CH,windows=WINDOWS,mu=np.concatenate(scores),power=np.concatenate(powers),
            target=x.reported,run=x.run,trial=x.trial,valid=x.valid,cue=x.cue,move=x.move,end=x.end)
    meta['feature_sha256']=hashlib.sha256(z.read_bytes()).hexdigest()
    pd.DataFrame([meta]).to_csv(name.with_suffix('.sha'),index=False)
    return len(x),x.valid.sum(),len(audit)

def run(base,ids):
    (base/'s234').mkdir(exist_ok=True)
    pins=pd.read_csv(ROOT/'catalog/source_Thapa_clock.csv')
    signals={Path(q['file']).name:q for q in pins[pins.dataset=='Thapa-Native'].to_dict('records')}
    src=pd.read_csv(ROOT/'catalog/source_Thapa_sessions.csv')
    rows=[]
    for row in src.to_dict('records'):
        i=Path(row['file']).parts[2][4:]
        if i not in ids.split(','):continue
        rows.append(read_session(base,base/'motion'/('Thapa-'+i)/row['file'],row,signals))
    print(ids,len(rows),'rows valid runs',np.sum(rows,axis=0))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
