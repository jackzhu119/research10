"""S607. Preserve real run and class boundaries before counting transitions."""
import numpy as np
import pandas as pd
import json
from concurrent.futures import ThreadPoolExecutor
from scipy.io import loadmat
from rest_sources import BASE,MAN,MI,digest,HOST,CHECK,VIEWS,ROOT
from event_designs import object_row
from external_sources import retrieve,checked

STORE=BASE/'s607source'


def plan():
    f=BASE/'s573screen'/(MI+'-manifest.json')
    assert digest(f)==MAN
    v=HOST+MI+'/v1.0.5/'
    out=[object_row(row,v,MI,'10.1093/gigascience/giz002','GPL-3.0')
         for row in json.loads(f.read_text())if row['path'].endswith('_events.tsv')
         and 'acq-test_run-4' in row['path']]
    assert len(out)==108 and len({q['file']for q in out})==108
    return out


def acquire():
    items=plan()
    with ThreadPoolExecutor(5) as ex:
        entries=list(ex.map(retrieve,[(STORE,row)for row in items]))
    print('files and bytes',len(entries),sum(r['bytes']for r in entries))


def transitions(k,y):
    meta=json.loads((CHECK/(k+'.json')).read_text())
    n=len(y)
    with np.load(VIEWS/'inputs'/(k+'.npz'))as d:
        assert np.array_equal(d['ordinal'],np.arange(1,n+1))
        runs=d['run'] if 'run' in d else np.ones(n)
    assert runs.shape==y.shape
    can=np.diff(runs)==0
    label='within_run'
    diff=np.nan
    if k.startswith('lee-'):
        _,p,s,phase=k.split('-')
        assert phase=='test'
        stem=f'sub-{int(p)}/ses-{s}/'
        r,=[r for r in plan()if r['file'].startswith(stem)]
        path=STORE/MI/r['file']
        checked(path,r)
        x=pd.read_csv(path,sep='\t')
        assert n==len(x)==100 and set(x.trial_type)=={'left_hand','right_hand'}
        np.testing.assert_array_equal(y,x.trial_type=='right_hand')
        np.testing.assert_array_equal(x.value,y+1)
        t=x['sample'].to_numpy()
        assert (np.diff(t)>4000).all()
        dt=[t[0]-meta['first'],t[-1]-meta['last']]
        assert dt[0]==dt[1] and abs(dt[0])<=1
        diff=int(dt[0])
        label='test_record'
    elif k.startswith('graz-'):
        _,p,s=k.split('-')
        file=BASE/'external'/('A'+p+'TE'[int(s)-1]+'.mat')
        assert digest(file)==meta['legacy_sha']
        raw=loadmat(file,simplify_cells=True)['data'][-6:]
        yy=np.concatenate([w['y'].astype(int)for w in raw])
        at=np.flatnonzero(yy<=2)
        np.testing.assert_array_equal(y,yy[at]-1)
        np.testing.assert_array_equal(runs,at//48+1)
        can&=np.diff(at)==1
        label='consecutive_hand_trials'
    elif k.startswith('cho-'):
        label='sequence_only'
    else:
        assert runs.max()>1
    return can,runs,label,diff


if __name__=='__main__':acquire()
