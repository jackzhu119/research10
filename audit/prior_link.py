"""Reconcile every native test file with the third-party analytic stream."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import re
import numpy as np,pandas as pd
from posterior_edf import manifest,read
from prior_verify import BASE,ROOT,SYMBOLS,selection,receipt,tab,digest,DATA
from erp_extract import parse_edf
from device_panels import read_again,rows,verify
from panel_clock import truth,frame,inputs

BATCH=BASE/'s781physical'
RECORDS=BATCH/'events.csv'
JOIN=BATCH/'matched.csv'
SUMMARY=BATCH/'files.csv'
HEADERS=['%s_%s_%s'%('Sp'if s==' 'else s,i//6+1,i%6+1)for i,s in enumerate(SYMBOLS)]


def extended(blob,buttons):
    """Direct state boundaries for a variable number of rows, including stubs."""
    keys=['StimulusBegin','CurrentTarget','StimulusType','PhaseInSequence','SelectedTarget',
          'FakeFeedback','SelectedColumn','SelectedRow']
    q=read_again(blob,buttons+keys)
    phase=q['PhaseInSequence'];s=q['SelectedTarget'];gate=q['StimulusBegin']
    xy=lambda a:tuple(map(int,a.rsplit('_',2)[1:]))
    ordered=sorted(buttons,key=xy)
    assert list(map(xy,ordered))==[(i//6+1,i%6+1)for i in range(len(ordered))]
    delta=np.diff((phase==2).astype(int),prepend=0,append=0)
    begin=np.flatnonzero(delta==1);end=np.flatnonzero(delta==-1)
    assert len(begin)==len(end)
    t=np.flatnonzero(np.diff(gate,prepend=0)>0)
    m=np.stack([q[b][t]for b in ordered],1)
    assert np.isin(m,[0,1]).all()
    r=[];y=[];sel=[];reason=[];j=np.full(len(t),-1)
    flags=q['StimulusType'][t]
    for i,(first,last,until)in enumerate(zip(begin,end,np.r_[begin[1:],len(phase)])):
        have=(t>=first)&(t<last);j[have]=i
        a=np.unique(q['CurrentTarget'][t[have]])
        key=int(a[0])-1 if len(a)==1 else -1
        post=np.unique(s[last:until]);post=post[post>0]
        obs=s[first:until]
        pos=np.unique(obs[obs>0])
        on=np.flatnonzero(obs)
        seen=int(first+on[0])if len(on)else -1
        trigger=q.get('FakeFeedback')
        over=-2 if trigger is None else int(trigger[first:until].max(initial=0))
        ta=bool(0<=key<len(buttons) and np.array_equal(m[have,key],flags[have]) and m[have].any(1).all())
        r.append(dict(selected_at=seen,exposures=int(have.sum()),post_values=len(post),
             selection_phase=-1 if seen<0 else phase[seen],override=over,selected_active=(s[first:last]>0).any(),
             output_unique=pos[0]if len(pos)==1 else -1,last=t[have][-1]if have.any()else -1))
        y.append(key);sel.append(int(post[0])-1 if len(post)==1 else -1);reason.append('usable'if ta else 'unknown')
    assert (j>=0).all()
    return r,dict(mask=m,tick=t,trial=j),dict(cue=y,selected=sel,status=reason,flags=flags),q

def separate(pair):
    p,h=pair;blob=read(pair);g=p.split('/')[1][-1]
    n=int(blob[252:256]);names=[blob[k:k+16].decode().strip()for k in range(256,256+16*n,16)]
    buttons=[q for q in names if re.search(r'_\d+_\d+$',q)]
    same=set(buttons)==set(HEADERS)
    assert len(buttons)in [36,42] and set(HEADERS[:-1])<=set(buttons)
    if same:
        s=[];signal,x,y=parse_edf(blob,s)
        o=read_again(blob,['SelectedTarget','SelectedColumn','SelectedRow','StimulusType','CurrentTarget'])
    else:
        s,x,y,o=extended(blob,buttons)
    assert x['mask'].shape[1]==len(buttons)
    t=x['tick'];j=x['trial'];m=x['mask']
    assert np.all(j>=0)
    np.testing.assert_array_equal(o['StimulusType'][t],y['flags'])
    events=[];count=0;stubs=0
    for a,u in enumerate(s):
        if u['exposures']==0:
            stubs+=1
            assert y['cue'][a]<0 and y['selected'][a]<0
            continue
        count+=1;target=y['cue'][a];sel=y['selected'][a];idx=u['selected_at']
        cols=(o['SelectedRow'][idx],o['SelectedColumn'][idx])if idx>=0 else (-1,-1)
        valid=(idx>=0 and 0<=sel<len(buttons) and u['output_unique']==sel+1 and u['selection_phase']==3
               and u['post_values']==1 and u['last']<idx and not u['selected_active'] and u['override']==0)
        coord=valid and min(cols)>0
        mismatch=coord and ((sel//6+1,sel%6+1)!=cols)
        if valid:assert o['SelectedTarget'][idx]==sel+1
        ok=y['status'][a]=='usable'
        if ok:
            np.testing.assert_array_equal(m[j==a,target],y['flags'][j==a])
            assert (o['CurrentTarget'][t[j==a]]==target+1).all()
        events.append(dict(panel=g,relative_path=p,trial_number=count,physical_trial=a+1,code=target,
                     native_output=sel,valid=int(valid),coordinate=int(coord),conflict=int(mismatch),
                     instruction=int(ok),standard=int(same),extra_flashes=int(m[j==a,36:].any(1).sum()),
                     extra_output=int(sel>=36),extra_intent=int(target>=36),events=u['exposures'],override=u['override']))
    meta=dict(panel=g,relative_path=p,sha256=h,stubs=stubs,commands=count,keys=len(buttons))
    return meta,events


def old():
    verify('L')
    for a in rows('L'):
        if a['phase']!='Test':continue
        p=a['path'];d=frame(a);y,r=truth(a);x=inputs(a)
        np.testing.assert_array_equal(r,x['mask'][np.arange(len(r)),y[x['trial']]])
        assert x['mask'].shape[1]==36 and len(y)==len(d)
        items=[]
        for i,s in enumerate(d.itertuples()):
            items.append(dict(panel='L',relative_path=p,trial_number=i+1,physical_trial=s.recorded_phase+1,
                 code=y[i],native_output=s.code,valid=int(s.valid),coordinate=int(s.coordinate_known),
                 conflict=int(s.coordinate_mismatch),instruction=1,standard=1,extra_flashes=0,extra_output=0,extra_intent=0,events=s.exposures,override=s.override))
        yield dict(panel='L',relative_path=p,sha256=a['sha256'],
                stubs=int(d.recorded_phase.max()+1-len(y)),commands=len(y),keys=36),items


def source():
    BATCH.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3)as pool:
        m=list(pool.map(separate,manifest(),chunksize=2))
    m+=list(old())
    w=pd.DataFrame([u for t,v in m for u in v]);r=pd.DataFrame([t for t,v in m])
    assert len(r)==667 and not r.relative_path.duplicated().any() and len(w)==r.commands.sum()
    w.to_csv(RECORDS,index=False);r.to_csv(SUMMARY,index=False)
    return w,r


def match(w,r):
    receipt()
    s=selection()
    ix=['relative_path','trial_number']
    a=s[ix+['study','target_code','archive_selected_symbol','n_flashes','n_flashes_dropped',
            'position_in_phrase','calibration_fallback']].copy()
    a['ix']=np.arange(len(s));a['released_code']=a.target_code-1
    a['released_selected']=[SYMBOLS.index(c)for c in a.archive_selected_symbol]
    z=w.merge(a.drop(columns='archive_selected_symbol'),on=ix,how='outer',validate='one_to_one',indicator=True)
    assert not z._merge.eq('right_only').any()
    z['in_model']=z._merge.eq('both')
    z['target_equal']=z.in_model&(z.code==z.released_code)
    z['output_equal']=z.in_model&(z.native_output==z.released_selected)
    z['count_equal']=z.in_model&(z.events==z.n_flashes+z.n_flashes_dropped)
    z['aligned']=z.in_model&(z.position_in_phrase==z.trial_number-1)
    group=z.groupby('relative_path')
    z['covered']=group.in_model.transform('all')
    z['full']=(z.covered&group.aligned.transform('all')&group.target_equal.transform('all')
             &group.instruction.transform('all'))
    z['device']=z['full']&group.output_equal.transform('all')&group.valid.transform('all')
    z['coordinates']=z['device']&group.coordinate.transform('all')&~group.conflict.transform('any')
    z.to_csv(JOIN,index=False)
    records=[]
    for g,b in z.groupby('panel'):
        files=r[r.panel==g]
        m=b[b.in_model]
        assert m.study.eq('Study'+g).all() and b.trial_number.min()==1
        checked=m[m.full]
        records.append(dict(panel=g,files=len(files),stubs=files.stubs.sum(),native=files.commands.sum(),
                buttons=files['keys'].min(),max_buttons=files['keys'].max(),nonstandard_files=m.loc[m.standard==0,'relative_path'].nunique(),
                enlarged_actions=(m.standard==0).sum(),aux_flashes=m.extra_flashes.sum(),
                aux_targets=m.extra_intent.sum(),aux_outputs=m.extra_output.sum(),in_release_files=m.relative_path.nunique(),released=len(m),
                omitted=len(b)-len(m),intent_match=m.target_equal.sum(),output_match=m.output_equal.sum(),
                flash_count_match=m.count_equal.sum(),verified_instruction=m.instruction.sum(),
                usable_output=m.valid.sum(),coordinate_available=m.coordinate.sum(),conflict=m.conflict.sum(),
                fallback=m.calibration_fallback.sum(),complete_files=checked.relative_path.nunique(),
                complete_commands=len(checked),numeric_eligible=m.device.sum(),coordinate_eligible=m.coordinates.sum()))
    s=pd.DataFrame(records)
    tab(781,'resolution',records);tab(781,'readout',[digest([RECORDS,SUMMARY,JOIN])])
    print(s.T.to_string())
    print('offending targets',len(z[z.in_model&~z.target_equal]),'output mismatch',len(z[z.in_model&~z.output_equal]))


if __name__=='__main__':match(*source())
