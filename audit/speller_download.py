"""Retrieve S483 raw EEG from the named release. No labels in the selection criterion."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,hashlib,os
import pandas as pd
from public_spellers import PINS,FOLDER,rows
from external_sources import retrieve
from first_order import BASE,tab

RAW=BASE/'s483raw'
NEW=('nm001791','nm000262','nm000272')
FS=dict(zip(NEW,(500,256,250)))


def manifests(g):
    if g not in NEW:raise ValueError('unregistered source')
    for q in rows(g):
        k=q['file']
        if not k.startswith('sub-')or not k.endswith(('_eeg.eeg','_eeg.vhdr','_eeg.edf')):continue
        if g=='nm000272'and '_acq-calib_'not in k:continue
        if not q['identity'].startswith('sha256:'):raise ValueError('unverified source')
        yield q


def streams(g):
    return sorted([q['file'].rsplit('_eeg.',1)[0]for q in manifests(g)
                   if q['file'].endswith(('.eeg','.edf'))])


def get(g,limit=False):
    a=list(manifests(g))
    if limit:
        s=streams(g)[0]
        a=[v for v in a if v['file'].startswith(s+'_eeg.')]
    assert a
    with ThreadPoolExecutor(5)as pool:
        x=list(pool.map(retrieve,[(RAW,t)for t in a]))
    assert len(x)==len(a)
    data=pd.DataFrame(x)
    print(g,len(data),data.bytes.sum(),flush=True)
    if not limit:
        data.to_csv(RAW/(g+'.csv'),index=False)
        n=len(streams(g))
        assert n=={'nm001791':120,'nm000262':280,'nm000272':60}[g]
        return dict(dataset=g,version=PINS[g],rate=FS[g],recordings=n,
                files=len(data),size=data.bytes.sum(),sha256_list=hashlib.sha256(
                             '\n'.join(data.sha256).encode()).hexdigest())


def census():
    results=[]
    for g in PINS:
        t=sorted((FOLDER/g).glob('sub-*/**/*_events.tsv'))
        allmarks=0;selected=0;targets=0;included=0;people=set()
        for p in t:
            a=pd.read_csv(p,sep='\t')
            allmarks+=len(a)
            if g not in NEW or (g=='nm000272'and '_acq-calib_'not in p.name):continue
            people.add(p.name.split('_')[0])
            included+=1
            if g=='nm001791':
                selected+=int((a.value==32779).sum())
                targets+=int((a.value==33285).sum())
                assert ((a.value==32779)==a.trial_type.str.endswith('VisualStimulationStart')).all()
                assert (a.value==32779).sum()==a.value.isin((33285,33286)).sum()
            else:
                assert a.trial_type.isin(['NonTarget','Target']).all()
                selected+=len(a);targets+=int((a.trial_type=='Target').sum())
        assert g not in NEW or included==len(streams(g))
        reasons={'nm001791':'OpenViBE actual visual onset, no cue marks as input',
                 'nm000262':'Single option, also released under ds003190, counted once',
                 'nm000272':'Calibration only. No target flags in public inference events',
                 'nm001156':'Code meanings not documented, no per-flash target key',
                 'nm001783':'Classifier output not an instruction key'}
        results.append(dict(dataset=g,tables=len(t),rows=allmarks,files=included,
                  subjects=len(people),flashes=selected,positive=targets,scope=reasons[g]))
    tab(483,'screen',results)


if __name__=='__main__':
    census()
    records=[get(g,'first'in sys.argv)for g in NEW]
    if 'first'not in sys.argv:tab(483,'signals',records)
