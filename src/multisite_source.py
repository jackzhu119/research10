"""S135. Validate and harmonize external left/right hand imagery recordings.

No controller, classification or scoring in this module. All timings refer to
the recorded cue unless a more specific imagery-onset marker is supplied.
Sources that contain no block boundaries never get invented ones.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from hashlib import sha256,md5,file_digest
import re,struct,zipfile,io,json,tempfile,csv
import numpy as np
import pandas as pd
import h5py
from scipy.signal import butter,sosfilt,sosfilt_zi
from scipy.io import loadmat
ROOT=Path(__file__).resolve().parents[1]
CORE='C3 CZ C4'.split()
WIDE='FC3 FC1 FC2 FC4 C3 C1 CZ C2 C4 CP3 CP1 CPZ CP2 CP4'.split()
GRAZ='FZ FC3 FC1 FCZ FC2 FC4 C5 C3 C1 CZ C2 C4 C6 CP3 CP1 CPZ CP2 CP4 P1 PZ P2 POZ'.split()
LEGACY={'Dreyer':'D','Weibo':'W','OpenBMI':'O','PhysioNet':'S','Cho':'H','Graz':'G'}
NATIVE={'Farabbi':12,'HUST':5,'Pan':14,'Graz2a':9,'Graz2b':9}
HUST_SPIKES={(1,2):[68,85],(3,2):[87],(4,1):[94],(5,2):[32,36]}

@dataclass
class Section:
    visit:int
    run:int
    y:np.ndarray
    wave:np.ndarray
    order:np.ndarray
    phase:str
    flags:np.ndarray|None=None
    events:int=0
    missing_end:int=0

def columns(channels,order=CORE):
    n=[str(v).replace('.','').upper() for v in channels]
    if len(set(n))!=len(n):raise ValueError('Repeated channel')
    return [n.index(x) for x in order]

def sample(x,fs,marks):
    """Continuous run [channel,sample] or separate epochs [trial,channel,sample]."""
    x=np.asarray(x,dtype=float)
    event=np.asarray(marks)
    if x.ndim not in (2,3) or x.shape[-2]!=3 or event.ndim!=1 or not np.issubdtype(event.dtype,np.integer):raise ValueError
    if x.ndim==3 and len(x)!=len(event):raise ValueError
    grid=np.arange(500)*fs
    left=grid//200;right=(grid+199)//200;w=(grid%200)/200
    assert right[-1]<fs*2.5 and len(event)>0 and min(event)>=0
    if x.ndim==2 and not np.all(np.diff(event)>=2.5*fs):raise ValueError('Overlapping epochs')
    if max(event)+right[-1]>=x.shape[-1]:raise ValueError('Missing support')
    if not np.isfinite(x).all():raise ValueError('Nonfinite input requires explicit handling')
    sos=butter(4,[1.,40.],fs=fs,btype='bandpass',output='sos')
    zi=sosfilt_zi(sos).reshape((len(sos),)+(1,)*(x.ndim-1)+(2,))*x[None,...,:1]
    z=sosfilt(sos,x,axis=-1,zi=zi)[0]
    def take(k):
        ix=event[:,None]+k
        if x.ndim==2:return z[:,ix].transpose(1,0,2)
        return z.transpose(0,2,1)[np.arange(len(x))[:,None],ix].transpose(0,2,1)
    return ((1-w)*take(left)+w*take(right)).astype('f4')

def sha(f):
    with f.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()

@lru_cache(maxsize=8)
def table(name):
    with (ROOT/'catalog'/name).open() as f:return list(csv.DictReader(f))
def native_path(base,ds,file):
    if ds=='Graz':p=base/file;index='graz_originals.csv'
    else:p=base/ds/file;index='source_'+ds+'.csv'
    r,=[r for r in table(index) if r['file']==file]
    if p.stat().st_size!=int(r['bytes']) or sha(p)!=r['sha256']:raise ValueError('Bad source '+file)
    return p

def bnci(base,p,study):
    data=[]
    for part,day in enumerate('TE',1):
        f=native_path(base,'Graz',f'{study}{p:02}{day}.mat')
        group=loadmat(f,simplify_cells=True)['data']
        for i,d in enumerate([d for d in group if len(np.atleast_1d(d['trial']))],1):
            assert d['fs']==250 and list(d['classes'][:2])==['left hand','right hand']
            a=study=='A'
            visit=part if a else len(data)+1
            mode='no_feedback' if a else 'screening' if visit<3 else 'feedback'
            channel=columns(GRAZ) if a else [0,1,2]
            assert d['X'].shape[1]==(25 if a else 6)
            time=np.asarray(d['trial']).astype(int)-1+(500 if a else 750)
            y=np.asarray(d['y']).astype(int)
            assert set(y)==set(range(1,5) if a else [1,2])
            select=y<=2
            flags=np.asarray(d['artifacts'])
            assert len(y)==len(time)==len(flags) and set(flags)<={0,1}
            w=sample(d['X'][:,channel].T,250,time)
            data.append(Section(visit,i if a else 1,y[select]-1,w[select],time[select],mode,
                                flags[select].astype(bool),len(y)))
    if len(data)!=(12 if study=='A' else 5):raise ValueError('Sessions')
    return data

def hust(base,p):
    out=[]
    for day in [1,2]:
        name=f'S{p}_session_{day:02}.npz'
        with np.load(native_path(base,'HUST',name),allow_pickle=False) as z:
            assert int(z['srate'])==1000 and int(z['status_column_index'])==64 and int(z['n_blocks'])==10
            channels=columns(z['channel_names'])
            for run in range(1,11):
                x=z[f'block_{run:02}_raw'];m=z[f'block_{run:02}_events']
                ix=np.flatnonzero(x[:,64]!=0)
                np.testing.assert_array_equal(m,np.column_stack((ix,x[ix,64])))
                time,code=m.T
                assert code[0]==240 and code[-1]==241
                j=np.flatnonzero((code==1)|(code==2))
                y=code[j]-1;t=time[j]
                assert np.all(np.bincount(y)==[5,5]) and np.all(code[j-1]==251) and np.all(time[j-1]<t)
                absent=np.flatnonzero(code[j+1]!=252)
                assert absent.tolist()==([3] if (p,day,run)==(3,1,7) else [])
                assert len(absent)==int(z['n_missing_end_markers_per_block'][run-1])
                assert np.all(t+4000<=len(x))
                flags=np.isin(np.arange(1,11)+(run-1)*10,HUST_SPIKES.get((p,day),[]))
                out.append(Section(day,run,y,sample(x[:,channels].T,1000,t),t,'imagery_onset',flags,10,len(absent)))
    return out

def gdf125(u):
    """GDF 1.25 little-endian OpenViBE. Require the published format explicitly."""
    if u[:8]!=b'GDF 1.25':raise ValueError('GDF version')
    h=int.from_bytes(u[184:192],'little')
    n,num,fs,c=struct.unpack_from('<qIII',u,236)
    if (h,num,fs,c)!=(9216,1,250,35):raise ValueError('GDF header')
    field=lambda k,t:np.frombuffer(u,offset=256+k*c,dtype=t,count=c)
    assert (field(216,'<i4')==1).all() and (field(220,'<i4')==17).all()
    units=field(96,'S8')
    if not all(v.strip().split(b'\0')[0]==b'uV' for v in units[:32]):raise ValueError('No voltage unit')
    lo=field(104,'<f8');hi=field(112,'<f8')
    a=field(120,'<i8');b=field(128,'<i8')
    assert np.all(b[:32]>a[:32])
    cal=(hi[:32]-lo[:32])/(b[:32]-a[:32])
    off=lo[:32]-a[:32]*cal
    raw=np.frombuffer(u,offset=h,dtype='<f8',count=n*c).reshape(n,c)
    pos=h+8*n*c
    mode=u[pos]
    rate=int.from_bytes(u[pos+1:pos+4],'little')
    assert mode==1 and rate in (0,250)
    m=int.from_bytes(u[pos+4:pos+8],'little')
    assert len(u)==pos+8+6*m
    t=np.frombuffer(u,offset=pos+8,count=m,dtype='<u4').astype(int)-1
    code=np.frombuffer(u,offset=pos+8+4*m,count=m,dtype='<u2').astype(int)
    assert np.all(np.diff(t)>=0)
    return raw[:,:32].T*cal[:,None]+off[:,None],t,code

def witness_gdf(u,x,t,code):
    import mne
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'trial.gdf';f.write_bytes(u)
        with mne.io.read_raw_gdf(f,preload=False,verbose='ERROR') as b:
            assert b.info['sfreq']==250 and b.n_times==x.shape[1]
            np.testing.assert_array_equal(b.annotations.description.astype(int),code)
            np.testing.assert_array_equal(np.rint(b.annotations.onset*250),t)
            np.testing.assert_allclose(b.get_data(picks=list(range(32)))*1e6,x,rtol=1.e-9,atol=1.e-7)

def farabbi(base,p):
    out=[]
    loc=native_path(base,'Farabbi','chanlocs.locs')
    channels=columns([s.split()[-1] for s in loc.read_text().splitlines() if s.strip()])
    assert channels==[7,23,24]
    with zipfile.ZipFile(native_path(base,'Farabbi',f'{p:02}.zip')) as z:
        group={}
        for name in z.namelist():
            if not name.lower().endswith('.gdf') or 'rest' in name.lower():continue
            d=int(re.search(r'session_(\d)',name)[1])
            stamp=re.search(r'\[([\d.-]+)\]',name)[1]
            group.setdefault(d,[]).append((stamp,name))
        assert sorted(group)==[1,2,3]
        for day,grp in sorted(group.items()):
            assert len(grp)==len(set(a for a,_ in grp))==4
            for run,(_,name) in enumerate(sorted(grp),1):
                phase=re.search(r'(1st|3rd)-person-(online|training)',name.lower())
                u=z.read(name)
                x,t,code=gdf125(u)
                witness_gdf(u,x,t,code)
                j=np.flatnonzero((code==769)|(code==770))
                assert len(j)==40 and (np.bincount(code[j]-769)==[20,20]).all()
                onset=t[j];end=t[code==800]
                assert len(end)==len(j) and np.all(end-onset>=625) and np.all(end[:-1]<onset[1:])
                out.append(Section(day,run,code[j]-769,sample(x[channels],250,onset),onset,'_'.join(phase.groups()),None,len(j)))
    return out

@lru_cache(maxsize=1)
def originals():
    return {r['relative_path']:r for r in table('files.csv')}

def verified_archive(path,meta):
    if not path.is_file() or path.stat().st_size!=int(meta['provider_bytes']) or sha(path)!=meta['sha256']:
        raise ValueError('Original Drive input required: '+meta['key'])
    return path

def pan(base,p):
    def locate(key):
        meta=originals()['Research10-Cloud-Validation/Source-Data/Pan2023-v1.0.0/'+key]
        return verified_archive(base/key,meta)
    out=[]
    with zipfile.ZipFile(locate('Pan2023-Events.zip')) as z:
        for day in [1,2]:
            with zipfile.ZipFile(locate(f'Pan2023-P{p:02}-D{day}.zip')) as f:
                manifest=json.loads(f.read('Native-Timing.json'))
                assert manifest['person']==p and manifest['day']==day and manifest['task_cue_offset']==750
                data=f.read(f'S{p:02}D{day}.mat')
                assert md5(data).hexdigest()==manifest['original_dataverse_checksum']['value']
                assert sha256(data).hexdigest()==manifest['original_sha256']
                with h5py.File(io.BytesIO(data)) as file:
                    x=file['data'][()];y=file['label'][()].ravel()-1
                    assert float(file['fs'][0,0])==250 and x.shape==(120,1750,28)
                np.testing.assert_array_equal(y,manifest['ordered_hands'])
            name=f'sub-{p}/ses-{day-1}/eeg/sub-{p}_ses-{day-1}_task-imagery_run-0_'
            ev=pd.read_csv(io.BytesIO(z.read(name+'events.tsv')),sep='\t')
            events=ev[ev.trial_type.isin(['left_hand','right_hand'])]
            np.testing.assert_array_equal(events.trial_type=='right_hand',y)
            np.testing.assert_array_equal(events['sample'],np.arange(120)*1750+750)
            channels=pd.read_csv(io.BytesIO(z.read(name+'channels.tsv')),sep='\t')
            assert [s.upper() for s in channels.name[channels.type=='EEG']]==manifest['channels']
            chan=columns(manifest['channels'])
            w=sample(x[:,:,chan].transpose(0,2,1),250,np.full(len(y),750))
            out.append(Section(day,1,y.astype(int),w,np.arange(len(y)),'offline',None,len(y)))
    return out

def legacy_index(vault):
    """vault can be a tree of original paths, SHA-named blobs, or an offline lookup."""
    out={};nfiles=0
    for key,meta in originals().items():
        match=re.fullmatch('Research10-Merged/Prepared/(?:(Wave|Cache)-(Cho|Weibo|Dreyer|Graz|PhysioNet)-[0-9]+|Data-O[0-9]+)[.]zip',key)
        if not match:continue
        ds=match[2] or 'OpenBMI'
        path=vault(key,meta['sha256']) if callable(vault) else vault/key
        verified_archive(path,meta)
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith('.npz'):continue
                m=re.fullmatch('(cache|wave)/'+ds+'/'+LEGACY[ds]+'([0-9]+)[.]npz',name)
                if not m:raise ValueError('Unexpected archive member '+name)
                k=ds,int(m[2])
                if m[1] in out.get(k,{}):raise ValueError('Duplicate')
                out.setdefault(k,{})[m[1]]=path,name
        nfiles+=1
    assert nfiles==155 and all(set(m)=={'cache','wave'} for m in out.values()),(nfiles,len(out))
    return out

def load_members(ref):
    def expand(v):
        path,name=v
        with zipfile.ZipFile(path) as z:return np.load(io.BytesIO(z.read(name)),allow_pickle=False)
    with expand(ref['cache']) as c,expand(ref['wave']) as w:
        np.testing.assert_array_equal(c['trial_id'],w['trial_id'])
        assert len(c['trial_id'])==len(set(c['trial_id']))
        for k in ['subject','channels','run','session','trial','hand','task','source_sample','trial_id','source_epoch']:
            if k in w and k in c:np.testing.assert_array_equal(c[k],w[k])
        if 'unit' in w:assert str(w['unit'])=='uV'
        if 'fs_hz' in w:
            assert int(w['fs_hz'])==200
            np.testing.assert_allclose(w['sample_times_seconds'],np.arange(500)/200.,rtol=0.,atol=2.e-7)
        assert list(c['channels'])==WIDE
        z=w['wave'];assert z.shape==(len(c['trial_id']),14,500)
        x=z[:,columns(WIDE)]
        vals=['hand','session','run','trial','task','artifact_flag','onset_sample','source_sequence',
              'event_sample_1based','event_code','source_sample','source_epoch','trial_class','source_class','phase']
        return x,{k:c[k] for k in vals if k in c}

def legacy(ref,ds,p,physio):
    x,c=load_members(ref)
    y=c['hand'];day=c['session'];b=c['run']
    assert set(y)<={0,1,-1} and np.array_equal(y!=-1,c['task']=='MI')
    if ds=='OpenBMI':np.testing.assert_array_equal(y,2-c['event_code'])
    if ds=='Weibo':np.testing.assert_array_equal(y,np.where(np.isin(c['source_class'],[1,2]),c['source_class']-1,-1))
    if ds=='Graz':np.testing.assert_array_equal(y,np.where(c['trial_class']<=2,c['trial_class']-1,-1))
    order=c[dict(Dreyer='source_sample',Weibo='source_epoch',Cho='source_sequence',
                 OpenBMI='event_sample_1based',PhysioNet='onset_sample',Graz='onset_sample')[ds]]
    pairs=list(dict.fromkeys(zip(day,b)))
    if pairs!=sorted(pairs):raise ValueError('Unsorted visits')
    out=[]
    for visit,run in pairs:
        ix=np.flatnonzero((day==visit)&(b==run))
        if not (np.all(np.diff(ix)==1) and np.all(np.diff(order[ix])>0)):raise ValueError('Unsorted events')
        if ds=='PhysioNet':
            with np.load(physio/f'S{p:03}R{run:02}.npz',allow_pickle=False) as v:
                np.testing.assert_array_equal(y[ix],v['code'].astype(int)-1)
                np.testing.assert_array_equal(order[ix],v['start'])
        mask=ix[y[ix]>=0]
        phase=str(c['phase'][ix[0]]) if 'phase' in c else 'archived'
        flags=c.get('artifact_flag',np.zeros(len(y),bool))[mask]
        out.append(Section(int(visit),int(run),y[mask].astype(int),x[mask],order[mask],phase,flags,len(ix)))
    return out
