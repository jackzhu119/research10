"""S653. The quota extraction and decoder count passes are separate.
Never send trial links, labels or a task score into the bounds algorithm.
"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from direct_six import PRIOR,HERE,OLD,IND,GROUPS,VIEWS,CHECK
from shu_archive import TS,sha
from shu_predict import read,aggregate,save,keys

QUOTA=BASE/'s653quota'
COUNTS=BASE/'s653pairs'
DATASETS=list(GROUPS)+['WBCIC_2C']


def group(tag):
    if tag=='WBCIC_2C':return [k for k in keys(2)if k.split('-')[1]!='001']
    return sorted(f.stem for f in OLD.glob(GROUPS[tag]+'.npz'))


def tally(k):
    if k.startswith('C2-'):
        f=TS/'truth'/(k+'.npz')
        assert sha(f)==json.loads((TS/'meta'/(k+'.json')).read_text())['truth']
        label='hand'
    else:
        f=VIEWS/'labels'/(k+'.npz')
        assert sha(f)==json.loads((CHECK/(k+'.json')).read_text())['truth']
        label='y'
    with np.load(f,allow_pickle=False)as z:t=np.bincount(z[label].astype(int))
    assert t.shape==(2,)and min(t)>0
    save(QUOTA/f.name,totals=t)


def paired(k):
    if k.startswith('C2-'):
        before=read(k)['masked_task']>0
        with np.load(HERE/(k+'.npz'))as z:after=z['six']>0
    else:
        with np.load(PRIOR/(k+'.npz'))as z:
            before=z['zero']>0
            after=z['six']>0
    assert before.shape==after.shape and len(before)==7
    counts=np.stack([np.bincount(row,minlength=4)for row in 2*before+after]).reshape(7,2,2)
    # A single fixed offset cannot move outputs in both directions.
    assert np.all(counts[:,0,1]*counts[:,1,0]==0)
    save(COUNTS/(k+'.npz'),counts=counts)


def sources():
    # Only digests of previously sealed predictions are needed in the second pass.
    frame=pd.read_csv(ROOT/'results/S650/seal.csv').set_index('dataset')
    for ds in DATASETS:
        paths=([HERE/(k+'.npz')for k in keys(2)]if ds=='WBCIC_2C'else
                [PRIOR/(k+'.npz')for k in group(ds)])
        assert aggregate(paths)==frame.loc[ds,['files','size','sha256']].to_dict()
    row=pd.read_csv(ROOT/'results/S633/seal.csv').query("panel==2 and view=='fixed'").iloc[0]
    assert aggregate([BASE/'s633pred'/(k+'.npz')for k in keys(2)])==row[['files','size','sha256']].to_dict()


def seal(write=False):
    rows=[]
    for ds in DATASETS:
        for view,folder in [('quota',QUOTA),('predictions',COUNTS)]:
            paths=[folder/(k+'.npz')for k in group(ds)]
            rows.append(dict(dataset=ds,view=view,**aggregate(paths)))
    if write:tab(653,'seal',rows)
    else:assert pd.read_csv(ROOT/'results/S653/seal.csv').to_dict('records')==rows


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='seal':
        seal(True)
    else:
        if mode=='paired':sources()
        f={'quota':tally,'paired':paired}[mode]
        for ds in DATASETS:
            for k in group(ds):f(k)
