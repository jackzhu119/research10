"""S187. Validated event-only inputs, with original sample checks where possible."""
from pathlib import Path
import io,zipfile,re
import numpy as np
import pandas as pd
from multisite_source import sha

ROOT=Path(__file__).resolve().parents[1]
BINARY=['NeuRow','Jia','LiuLv','EyeMI']
LEVELS=dict(AlexMI=['feet','rest','right_hand'],Proteus=['mi','sub','word'],
            Upper=['cylindrical','lumbrical','spherical'])
def verified(root):
    for name in ['Designs_metadata','source_FineMarkers']:
        for r in pd.read_csv(ROOT/f'catalog/{name}.csv').itertuples():
            f=root/r.dataset/r.file
            if f.stat().st_size!=r.bytes or sha(f)!=r.sha256:raise ValueError('Source mismatch')

def marker(f,levels):
    a=[s.split(',') for s in f.read_text(errors='replace').splitlines() if s.startswith('Mk')]
    points=[(levels.index(int(r[1][1:])),int(r[2])-1) for r in a if r[1].startswith('S ') and int(r[1][1:]) in levels]
    return np.array(points)

def source_match(folder,p,f,mode,y,t):
    if mode=='Jia':
        src=f.with_name(f.name.replace('_events.tsv','_eeg.vmrk'))
        true=marker(src,[2,3])
    elif mode=='NeuRow':
        i=f'p{p-19:02}' if p>=20 else f'{p:02}'
        cond=f.name.split('_acq-')[1].split('_')[0]
        src,=(folder/'sourcedata'/('sub-'+i)).glob('**/*'+cond+'.vmrk')
        true=marker(src,[7,8])
    else:return False
    np.testing.assert_array_equal(np.stack([y,t],1),true)
    return True

def sitstand(d):
    """Slot IDs indexed only by recorded fixation/rest marker 201."""
    codes=d.value.to_numpy();times=d['sample'].to_numpy()
    starts=np.flatnonzero(codes==201)
    if len(starts)!=240:raise ValueError('Uncertain starts')
    def index(options):
        j=np.flatnonzero(np.isin(codes,options))
        k=np.searchsorted(starts,j,side='right')-1
        if len(set(k))!=len(j) or (k<0).any():raise ValueError('Duplicate')
        out=np.full(len(starts),-1,int);out[k]=j
        return out
    cue=index([1,2,3,4]);decoded=index([101,102,103,104])
    e=pd.DataFrame(dict(start=times[starts],sample=np.where(cue>=0,times[cue],-1),
        action=np.where(cue>=0,codes[cue],-1),online=np.where(decoded>=0,codes[decoded]-100,-1),
        output=np.where(decoded>=0,times[decoded],-1),slot=np.arange(240)%30,run=np.arange(240)//30))
    e['posture']=e.run//4
    e['phase']=np.where(e.run%4==3,'online','offline')
    assert all((e.action<0)|((e.action-1)//2==e.posture))
    assert not ((e.phase=='offline')&(e.online>=0)).any()
    return e

def load(root):
    verified(root)
    for study in BINARY+list(LEVELS)+['SitStand']:
        folder=root/study
        for f in sorted(folder.glob('sub-*/**/*_events.tsv')):
            p=int(re.search(r'sub-P?(\d+)',f.name)[1])
            d=pd.read_csv(f,sep='\t',decimal=',' if study=='SitStand' else '.')
            role=f.name.split('_task-')[1].split('_')[0]
            if study=='SitStand':
                e=sitstand(d)
                for j,g in e.groupby('run'):
                    s='up' if not g.posture.iloc[0] else 'down'
                    x=g[g.action>=0]
                    yield study,p,s+'_'+g.phase.iloc[0],f.name+f'#{j}',2,(x.action%2).to_numpy(),False
                continue
            if study=='NeuRow':role=f.name.split('_acq-')[1].split('_')[0]
            classes=LEVELS.get(study,['left_hand','right_hand'])
            h=d[d.trial_type.isin(classes)]
            y=np.array([classes.index(q) for q in h.trial_type],int)
            if len(y):
                t=h['sample'].to_numpy()
                if not np.all(np.diff(t)>0):raise ValueError(f.name+' chronology')
                checked=source_match(folder,p,f,study,y,t)
                yield study,p,role,f.name,len(classes),y,checked
            else:assert study=='Proteus' and role in ['BaselineOE','BaselineCE']
    with zipfile.ZipFile(root/'Yang/soucedata_events.zip') as z:
        assert z.testzip() is None
        files=sorted(s for s in z.namelist() if s.endswith('.tsv'))
        assert len(set(files))==len(files)==240
        for s in files:
            p=int(re.search(r'sub-(\d+)',s)[1])
            t=pd.read_csv(io.BytesIO(z.read(s)),sep='\t')
            assert np.all(np.diff(t.onset)>0)
            assert t.stim_file.tolist()==['stim1','stim2','stim3']*20
            assert (np.ptp(t.action.to_numpy().reshape(-1,3),axis=1)==0).all()
            yield 'Yang',p,'fine_action',Path(s).name,4,t.action.to_numpy()[1::3]-1,False
