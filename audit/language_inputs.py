"""S502. Inspect BCI2000 release fields separately from any outcome estimation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib,re,sys
from urllib.parse import unquote
import numpy as np
import pandas as pd
from first_order import BASE,tab
from language_acquire import HOME,ID,plan
from erp_extract import read_dat,eeg_view
from rotation_decomposition import save
from bin_control import fixed_map,project

DATA=BASE/'s502views'
AUDIT=BASE/'s502checks'
TAGS=['rc','cb','comb']
PROMPTS=['THE QUICK ','BROWN FOX ']
CH='Fz Cz P1 Pz P2 PO7 PO8 Oz'.split()


def field(s,key):
    m=re.search(r'\b'+key+r'=\s*(.+?)(?:\s*//|[\r\n])',s)
    if not m:raise ValueError(key)
    return m[1].strip()


def codebook(s):
    t=field(s,'TargetDefinitions').split('}',1)[1].split()
    if len(t)!=180:raise ValueError('expected 36 cells')
    values=[unquote(k)for k in t[1::5]]
    if len(set(values))!=36:raise ValueError('nonunique symbols')
    return values


def native(path):
    read=path.read_bytes()
    X,state=read_dat(read)
    header=read[:int(re.search(rb'HeaderLen=\s*(\d+)',read[:256])[1])].decode('latin1')
    width=int(re.search(r'StatevectorLen=\s*(\d+)',header)[1])
    sig=np.frombuffer(read,dtype=np.dtype([('x','<f4',32),('a','u1',width)]),offset=len(header))
    np.testing.assert_array_equal(X,sig['x'])
    # Independently bit-index the state vector with no operator on signed bytes.
    defs={k:(int(size),8*int(address)+int(bit))for k,size,address,bit in re.findall(
                r'(?m)^(\w+)\s+(\d+)\s+\d+\s+(\d+)\s+(\d+)\s*$',header)}
    packed=sig['a']
    b,q=defs['StimulusBegin']
    if b!=1:raise ValueError('unexpected stimulus flag')
    stim=(packed[:,q//8]>>(q%8))&1
    np.testing.assert_array_equal(stim,state['StimulusBegin'])
    t=np.flatnonzero(np.diff(stim.astype(int),prepend=0)==1)
    vector=np.unpackbits(packed[t],axis=1,bitorder='little').astype(np.int64)
    def value(k):
        bits,start=defs[k]
        return vector[:,start:start+bits]@(1<<np.arange(bits))
    for name,u in state.items():np.testing.assert_equal(value(name),u[t])
    masks=[]
    for name in ('StimulusCode1','StimulusCode2','StimulusCode3'):
        bits,start=defs[name]
        if bits!=32:raise ValueError('unexpected word length')
        masks.append(vector[:,start:start+bits])
    visible=np.column_stack(masks).astype(bool)
    if visible[:,36:].any():raise ValueError('unexpected display dimension')
    mask=visible[:,:36]
    phase=state['PhaseInSequence']==2
    start=np.flatnonzero(np.diff(phase.astype(int),prepend=0)>0)
    finish=np.flatnonzero(np.diff(phase.astype(int),append=0)<0)+1
    if len(start)!=len(finish):raise ValueError('phase events')
    packets=np.searchsorted(start,t,side='right')-1
    packets[~phase[t]]=-1
    y=state['StimulusType'][t].astype(bool)
    h=int(field(header,'InterpretMode').split()[0])
    ch=field(header,'ChannelNames').split()[1:]
    assert len(ch)==len(set(ch))==32 and np.isfinite(X).all()
    mode=TAGS[int(field(header,'FlashingParadigm').split()[0])]
    assert h in [1,2] and (h==2)==('ses-train' in path.name)
    person=int(path.name[4:6])
    run=int(re.search(r'run-(\d+)',path.name)[1])
    cue=None;prompt=-1
    if h==2:
        chars=codebook(header)
        requested=unquote(field(header,'TextToSpell').split()[0])
        prompt=PROMPTS.index(requested)
        cue=np.array([chars.index(s)for s in requested])
        if len(cue)!=len(start)or mode!=re.search(r'task-(\w+)_run',path.name)[1]:
            raise ValueError('calibration record length or task')
    return dict(x=X[:,[ch.index(q)for q in CH]],t=t,mask=mask,trial=packets,events=len(start),
        cue=cue,y=y,phase='copy'if h==2 else 'free',person=person,run=run,condition=mode,prompt=prompt)


def digest(x):
    a=np.ascontiguousarray(x)
    return hashlib.sha256(a.tobytes()).hexdigest()


def extract(z):
    path=HOME/ID/z['file']
    if 'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()!=z['identity']:raise ValueError('acquisition')
    v=native(path)
    meta={k:v[k]for k in ['phase','person','run','condition','prompt']}
    name=path.stem
    meta['key']=name
    X,t=v['x'],v['t']
    A=v['mask'];Y=v['y'];C=v['trial']
    box=eeg_view(X,dict(tick=t,rate=256))
    grid,q,_,_=fixed_map(256)
    support=box['supported']
    assert np.array_equal(support,(t>=-grid[0])&(t+grid[-1]<=len(X)))
    epochs=X[t[support,None]+np.arange(grid[0],grid[-1])]
    feature=project(epochs,q,True)[0]
    raw=epochs[:,:,CH.index('Pz')].astype(float)
    raw=(raw-raw[:,:q[4]].mean(1,keepdims=True)).astype('float32')
    save(DATA/'wave'/(name+'.npz'),raw=raw,post=feature,coarse=box['x'][support])
    save(DATA/'clock'/(name+'.npz'),tick=t,trial=C,ok=support)
    summary=[]
    for j in range(v['events']):
        ix=C==j
        x=A[ix];b=Y[ix]
        n=len(x)
        if v['cue']is None:
            candidates=matches=code=-1
            status='no_prompt'
        else:
            codes=np.flatnonzero((x==b[:,None]).all(0))
            candidates=len(codes);code=v['cue'][j]
            matches=int(np.array_equal(x[:,code],b))
            status='matched'if n and candidates==matches==1 else 'unresolved'
        ts=t[ix]
        summary.append(dict(**meta,trial=j,n=n,kept=(ix&support).sum(),candidates=candidates,code=code,
            consistent=matches,positive=b.sum(),mask_min=x.sum(1).min()if n else 0,mask_max=x.sum(1).max()if n else 0,
            visits_min=x.sum(0).min()if n else 0,visits_max=x.sum(0).max()if n else 0,answer=status,
            mask_sha=digest(x),clock_sha=digest(np.diff(ts).astype('<i4')),
            min_dt=np.diff(ts).min()if n>1 else -1,max_dt=np.diff(ts).max()if n>1 else -1))
    values=dict(display=A)
    if v['cue']is not None:values.update(cue=v['cue'],flags=Y)
    save(DATA/'design'/(name+'.npz'),**values)
    return summary,dict(**meta,events=len(t),outside=(C<0).sum(),kept=support.sum(),trials=v['events'],
        file_hash=z['identity'][7:],pz_hash=digest(X[:,3]),schedule_hash=digest(A),
        positive=int(Y.sum()),timing_hash=digest(np.diff(t).astype('<i4')),wave_hash=digest(box['x']))


def run():
    with ProcessPoolExecutor(3)as p:rows=list(p.map(extract,plan()))
    commands=pd.DataFrame([z for v,_ in rows for z in v]);d=pd.DataFrame([u for _,u in rows])
    assert len(d)==105 and d.key.is_unique
    AUDIT.mkdir(exist_ok=True)
    commands.to_csv(AUDIT/'packets.csv',index=False);d.to_csv(AUDIT/'files.csv',index=False)
    report=[]
    for (phase,mode),v in d.groupby(['phase','condition']):
        u=commands[(commands.phase==phase)&(commands.condition==mode)]
        test=u[u.n>=2]
        shared=(u.groupby('mask_sha').person.transform('nunique')>1)
        other=(u.groupby('mask_sha').prompt.transform('nunique')>1)
        report.append(dict(phase=phase,mode=mode,people=v.person.nunique(),files=len(v),
            annotated=len(u),empty=(u.n==0).sum(),single=(u.n==1).sum(),eligible=len(test),events=v.events.sum(),
            supported=v.kept.sum(),outside=v.outside.sum(),target_marked=v.positive.sum(),
            matched=(u.answer=='matched').sum(),unresolved=(u.answer=='unresolved').sum(),
            unique_candidates=(u.candidates==1).sum(),different_streams=v.pz_hash.nunique(),
            distinct=test.mask_sha.nunique(),other_people=(shared&(u.n>=2)).sum(),
            other_prompt=(other&(u.n>=2)).sum()if phase=='copy'else np.nan,
            min_exposure=test.visits_min.min(),max_exposure=test.visits_max.max(),
            min_gap=test.min_dt.min(),max_gap=test.max_dt.max()))
    tab(502,'packets',report)
    print(pd.DataFrame(report).to_string(index=False))


if __name__=='__main__':run()
