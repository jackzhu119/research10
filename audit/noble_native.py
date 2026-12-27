"""S486. Unconverted acquisition files for EEG, codes and intended coordinates."""
import io,sys,re,zipfile,json,html,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from noble_download import DIR
from speller_download import FOLDER
from whole_run_views import eeg,mark
from instruction_positions import OUT as OLD,STUDY
from first_order import BASE,tab
from appliance_eeg import idx,interval
from rotation_decomposition import save

OUT=BASE/'s486out'


def logs(text):
    split=re.split(r'(\d+)\s*electrode set',text,flags=re.I)
    panel={}
    for index in range(1,len(split),2):
        channel=int(split[index])
        results=re.findall(r'Run\s+(\d+):\s*Spelling accuracy:\s*\[([^\]]*)\]',split[index+1],re.I)
        assert [int(q[0]) for q in results]==[10,5,3]
        for rep,values in results:
            series=np.fromstring(values,sep=' ')
            if len(series)!=int(rep)or not np.isin(series,np.arange(0,101,20)).all():
                raise ValueError('invalid performance series')
            if (channel,int(rep))in panel:raise ValueError('duplicated result')
            panel[channel,int(rep)]=series/100
    assert len(panel)==12
    return panel


def raw_markers(T,reps):
    """Separate the instructed tuple from the stimulus stream by independent masks."""
    a=T[:,1].astype(int)
    cue=[];keys=[];physical=[]
    beginnings=np.nonzero(a==32777)[0]
    end=np.nonzero(a==32774)[0]
    assert len(beginnings)==len(end)==5
    for low,high in zip(beginnings,end):
        z=a[low:high]
        ids=z[(z>=33025)&(z<=33036)]-33025
        assert len(ids)==12*reps+2
        intent=np.sort(ids[:2])
        shown=ids[2:]
        flags=z[np.isin(z,[33285,33286])]==33285
        assert len(flags)==len(shown)==np.sum(z==32779)
        active=shown[flags].reshape(reps,2)
        np.testing.assert_array_equal(np.sort(active,axis=1),np.tile(intent,(reps,1)))
        np.testing.assert_array_equal(np.sort(shown.reshape(reps,12),axis=1),np.tile(np.arange(12),(reps,1)))
        assert 0<=intent[0]<6<=intent[1]<12
        cue.append(intent);keys.append(int(6*intent[0]+intent[1]-6));physical.append(shown)
    return np.array(keys),np.array(physical),np.array(cue)


def one(p):
    person=int(p.stem.split('-')[-1])
    results=[];schedules=[];details={}
    with zipfile.ZipFile(p)as a:
        folder=p.stem+'/'
        info=logs(a.read(folder+'log.txt').decode('utf-8-sig'))
        for (ch,rep),report in info.items():
            ordinal={3:1,5:2,10:3}[rep]
            run=folder+f'run-{rep}-raw-{ch}.mat'
            b=loadmat(io.BytesIO(a.read(run)),squeeze_me=True)
            M=b['stims']
            assert b['samplingFreq']==500 and len(b['channelNames'])==ch
            keys,display,cues=raw_markers(M,rep)
            s=f'sub-{person:02d}/eeg/sub-{person:02d}_task-p300speller_acq-{ch}ch_run-{ordinal:02d}'
            T=pd.read_csv(FOLDER/STUDY/(s+'_events.tsv'),sep='\t')
            A,sites=eeg(STUDY,s)
            assert sites==list(b['channelNames'])
            np.testing.assert_array_equal(b['samples'].astype('float32'),A)
            np.testing.assert_array_equal(T.value,M[:,1])
            duration_err=float(abs(T.duration.to_numpy()-M[:,2]).max())
            assert duration_err<=5.001e-7
            time_err=float(abs(M[:,0]-T.onset.to_numpy()).max())
            assert time_err<=5.001e-7
            codes,ticks=mark(FOLDER/STUDY/(s+'_eeg.vmrk'))
            np.testing.assert_array_equal(codes,M[:,1])
            anchor=np.rint(500*M[:,0]).astype(int)
            native_delta=int(np.sum(ticks!=anchor))
            with np.load(OLD/('acq%d_repeat%d.npz'%(ch,rep)))as prior:
                np.testing.assert_array_equal(prior[str(person)+'_key'],keys)
                np.testing.assert_array_equal(prior[str(person)+'_order'],display)
            label=f'{ch}_{rep}_'
            details.update({label+'keys':keys,label+'physical':display,label+'cues':cues,
                            label+'log':report})
            # Incorrect feedback markers are a separate empirical check; they
            # never enter any design prediction or fitted event scorer.
            incorrect=int(np.sum(codes==898))
            implied=int(np.rint(5*np.sum(1-report)))
            results.append(dict(person=person,channels=ch,repeats=rep,
                  commands=len(keys),rows=len(codes),flashes=display.size,
                  timing_err=time_err,duration_err=duration_err,anchor_discrepancy=native_delta,
                  sample_values=A.size,unique=len(set(keys)),raw_log_last=report[-1],
                  incorrect_markers=incorrect,logged_errors=implied,log_error_delta=incorrect-implied))
            for j,(answer,pattern)in enumerate(zip(keys,display)):
                schedules.append(dict(person=person,channels=ch,repeats=rep,ordinal=j,
                         key=answer,pattern=hashlib.sha256(pattern.astype('u1').tobytes()).hexdigest()))
    save(OUT/('archive-%02d.npz'%person),**details)
    return results,schedules


def run():
    doc=json.loads((DIR/'author.json').read_text())['metadata']
    text=' '.join(html.unescape(re.sub('<[^>]*>',' ',doc['description'])).split())
    assert 'run-[x]-raw-[y] DANCE' in text
    allrows=[];physical=[]
    for file in sorted((DIR/'original').glob('Subject-*.zip')):
        a,b=one(file)
        allrows+=a;physical+=b
    r=pd.DataFrame(allrows);u=pd.DataFrame(physical)
    assert len(r)==120 and len(u)==600
    code=u.query('person==1 and channels==4 and repeats==3').sort_values('ordinal').key.to_numpy()
    assert len(code)==5
    u['hit']=u.key==code[u.ordinal]
    u['new']=(u.person!=1)&(u.channels!=4)&(u.repeats!=3)
    test=u[u.new]
    overlap=test.pattern.isin(u[(u.person==1)&(u.channels==4)&(u.repeats==3)].pattern)
    assert len(test)==270
    r.to_csv(OUT/'checks.csv',index=False)
    u.to_csv(OUT/'schedule.csv.gz',index=False)
    rows=[]
    for (c,n),d in [(('all','all'),r),*r.groupby(['channels','repeats'])]:
        hit=d.groupby('person').raw_log_last.mean().to_numpy()
        I=idx('logged',[0]*len(hit),seed=486)
        rows.append(dict(channels=c,repeats=n,people=len(hit),files=len(d),
            commands=int(d.commands.sum()),**interval(hit,I)))
    summary=dict(sources=r.person.nunique(),files=len(r),commands=len(u),markers=int(r.rows.sum()),
         flashes=int(r.flashes.sum()),native_values=int(r.sample_values.sum()),sample_mismatch=0,
         coordinate_mismatch=0,raw_time_max=r.timing_err.max(),duration_max=r.duration_err.max(),anchor_differences=r.anchor_discrepancy.sum(),
         author_log_incorrect=r.logged_errors.sum(),error_marks=r.incorrect_markers.sum(),
         error_count_mismatch=int((r.log_error_delta!=0).sum()),distinct_displays=u.pattern.nunique(),
         prompt_symbols=u.key.nunique(),fixed_matches=int(u.hit.sum()),disjoint_people=test.person.nunique(),
         disjoint_cases=len(test),disjoint_matches=int(test.hit.sum()),exact_display_overlap=int(overlap.sum()))
    tab(486,'validation',[summary]);tab(486,'logged',rows)
    print(summary);print(rows[0])


if __name__=='__main__':run()
