"""S516. Match BCI-FIT BrainVision, BIDS and acquisition clocks before model fitting."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,re,configparser
import numpy as np
import pandas as pd
from first_order import BASE,tab
from fit_bids import SOURCE,ID,objects,checked
from clinical_sources import META
from rotation_decomposition import save
from erp_extract import eeg_view

DATA=BASE/'s516views'
CHECK=BASE/'s516checks'
COMMON=['Cz','P3','Pz','P4']
ALPHABET='<ABCDEFGHIJKLMNOPQRSTUVWXYZ_'
RATE=300


def parse(f):
    st=f.read_text(encoding='utf-8-sig')
    h=configparser.ConfigParser(interpolation=None)
    h.read_string(st[st.index('[Common Infos]'):])
    meta=h['Common Infos']
    assert meta['DataFile']==f.with_suffix('.eeg').name and meta['MarkerFile']==f.with_suffix('.vmrk').name
    assert meta['DataOrientation']=='MULTIPLEXED'and h['Binary Infos']['BinaryFormat']=='IEEE_FLOAT_32'
    interval=float(meta['SamplingInterval'])
    n=int(meta['NumberOfChannels'])
    names=[]
    for j in range(n):
        label,ref,res,unit=h['Channel Infos']['Ch'+str(j+1)].split(',')[:4]
        if float(res)!=.1 or unit not in ('µV','μV'):raise ValueError('scaling')
        names.append(label)
    v=f.with_suffix('.vmrk').read_text(encoding='utf-8-sig')
    record=np.asarray([(int(t)-1,int(code))for code,t in re.findall(r'(?m)^Mk\d+=Stimulus,S\s*(\d+),(\d+),',v)])
    assert len(record)==len(re.findall(r'(?m)^Mk\d+=',v))
    return names,1.e6/interval,record


def detect(t):
    t=np.asarray(t)
    if not len(t):return np.array([],int)
    if not np.all(np.diff(t)>0):raise ValueError('strict onset order')
    # The audited timestamp ranges are separated by a blank > 2s.
    # This identifies inquiries only, not decisions across inquiries.
    return np.cumsum(np.r_[False,np.diff(t)>RATE])


def paired(events):
    table=events
    names=table.trial_type.astype(str)
    isp=names.isin(['target','nontarget'])
    isx=names.isin(list(ALPHABET))
    if not (isp|isx|names.isin(['event','inquiry_preview','preview','bcipy_key_press_space','bcipy_key_press_return'])).all():
        raise ValueError('event field')
    t=table.loc[isx,'sample'].to_numpy(dtype=int)
    if not np.array_equal(table.loc[isp,'sample'].to_numpy(),t):raise ValueError('paired marker mismatch')
    y=names[isp].eq('target').to_numpy()
    code=np.array([ALPHABET.index(k)for k in names[isx]],dtype=np.int8)
    return t,y,code


def extract(job):
    k,row=job
    f=Path(row['file'])
    b=(META/ID/f.parent)/f.stem.removesuffix('_eeg')
    root=SOURCE/ID/f
    checked(root,row)
    who,session,task,run=re.fullmatch(r'sub-P(\d+)_ses-(\d+)_task-([A-Za-z]+)_run-(\d+)_eeg',f.stem).groups()
    phase='copy'if task.endswith('CopyPhrase')else 'cal'
    mode='matrix'if task.startswith('Matrix')else 'rsvp'
    h=json.loads(Path(str(b)+'_eeg.json').read_text(encoding='utf-8-sig'))
    labels,fs,marker=parse(root.with_suffix('.vhdr'))
    channel=pd.read_csv(str(b)+'_channels.tsv',sep='\t',encoding='utf-8-sig')
    assert h['TaskName']==task and np.isclose(fs,RATE) and h['SamplingFrequency']==RATE
    assert len(labels)==h['EEGChannelCount']and labels==channel.name.tolist()
    assert np.allclose(channel.sampling_frequency,RATE)
    table=pd.read_csv(str(b)+'_events.tsv',sep='\t',encoding='utf-8-sig')
    dual=table[['sample','value']].to_numpy(int)
    ix=lambda z:np.lexsort((z[:,1],z[:,0]))
    np.testing.assert_array_equal(marker[ix(marker)],dual[ix(dual)])
    marker_err=np.max(abs(table.onset*fs-table['sample']))
    if marker_err>1.e-6:raise ValueError('BIDS sample mismatch')
    t,y,code=paired(table)
    grp=detect(t)
    x=np.fromfile(root,dtype='<f4').reshape(-1,len(labels)).astype(float)*.1
    assert (not len(t)or len(x)>t[-1])and np.isfinite(x).all()
    dt=abs(h['RecordingDuration']*fs-len(x))
    assert dt<1.001
    # Archive time, roles and signals in three separate views.
    bins=eeg_view(x,dict(tick=t,rate=RATE))
    ok=bins['supported']
    u=x[:,labels.index('Pz')][t[ok,None]+np.arange(-60,180)]
    if len(u):u=u-u[:,:60].mean(1,keepdims=True)
    u=u.astype('float32')
    name=f'{k:03d}.npz'
    save(DATA/'clock'/name,t=t,group=grp,valid=ok)
    save(DATA/'display'/name,code=code)
    save(DATA/'answers'/name,target=y)
    save(DATA/'wave'/name,wave=bins['x'][ok],pz=u,channels=labels,common=np.array([labels.index(q)for q in COMMON]))
    note=dict(file=k,person=int(who),session=int(session),run=int(run),mode=mode,phase=phase,nchan=len(labels))
    inquiries=[]
    for i in range(grp.max(initial=-1)+1):
        r=np.flatnonzero(grp==i)
        v=code[r]
        inquiries.append(dict(**note,inquiry=i,n=len(r),valid=ok[r].sum(),positive=y[r].sum(),
             distinct=len(np.unique(v)),gap_before=t[r[0]]-t[r[0]-1]if r[0]else -1,
             min_gap=np.diff(t[r]).min()if len(r)>1 else -1,max_gap=np.diff(t[r]).max()if len(r)>1 else -1))
    static=np.array_equal(table.loc[table.value.between(1,28),'sample'].to_numpy(),t)
    return dict(**note,n_samples=len(x),rate=RATE,events=len(marker),flashes=len(t),supported=ok.sum(),
         different_code=int(not static),positives=y.sum(),numerical_error=marker_err,duration_error=dt,
         inquiries=len(inquiries),publication=row['identity']),inquiries


def run():
    files=sorted([a for a in objects()if a['file'].endswith('.eeg')],key=lambda a:a['file'])
    with ProcessPoolExecutor(3)as pool:data=list(pool.map(extract,enumerate(files)))
    d=pd.DataFrame([a for a,b in data]);u=pd.DataFrame([r for a,b in data for r in b])
    assert len(d)==371 and not d.duplicated(['person','session','run','mode','phase']).any()
    CHECK.mkdir(exist_ok=True)
    d.to_csv(CHECK/'files.csv',index=False);u.to_csv(CHECK/'inquiries.csv',index=False)
    report=[]
    for (phase,mode),g in d.groupby(['phase','mode']):
        v=u[(u.phase==phase)&(u['mode']==mode)]
        cal=d[(d.phase=='cal')&(d['mode']==mode)]
        covered=g.merge(cal[['person','session','nchan']].drop_duplicates(),on=['person','session','nchan'],how='inner')
        prior=[int(((cal.person==p)&(cal.session<s)).any())for p,s in zip(g.person,g.session)]
        report.append(dict(phase=phase,mode=mode,files=len(g),preview_only=g.flashes.eq(0).sum(),people=g.person.nunique(),visits=g.groupby(['person','session']).ngroups,
            same_visit=len(covered),earlier_visits=sum(prior),sensors7=g.nchan.eq(7).sum(),sensors20=g.nchan.eq(20).sum(),
            sample_rate=g.rate.unique().item(),values=(g.n_samples*g.nchan).sum(),markers=g.events.sum(),different_code=g.different_code.sum(),
            max_sample_error=g.numerical_error.max(),duration_samples_error=g.duration_error.max(),
            flashes=g.flashes.sum(),supported=g.supported.sum(),marked=g.positives.sum(),inquiries=len(v),
            none=v.positive.eq(0).sum(),one=v.positive.eq(1).sum(),many=v.positive.gt(1).sum(),
            duplicates=v.n.ne(v.distinct).sum(),complete=v.valid.eq(v.n).sum(),
            min_size=v.n.min(),max_size=v.n.max(),min_gap=v.min_gap[v.min_gap>0].min(),max_gap=v.max_gap.max(),
            min_break=v.gap_before[v.gap_before>0].min()))
    tab(516,'audit',report)
    tab(516,'inquiries',u.groupby(['phase','mode','n']).agg(inquiries=('file','size'),positive=('positive','sum'),
                  empty=('positive',lambda x:x.eq(0).sum()),supported_windows=('valid','sum')).reset_index())
    print(pd.DataFrame(report).drop(columns=['max_sample_error','duration_samples_error','values']).to_string(index=False))


if __name__=='__main__':run()
