"""S750: equal-time EEG fits for the published ds005028 copy records."""
from hashlib import file_digest
from pathlib import Path
import os,json
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from language_inputs import DATA
from flash_lda import moments,head,margin

FOLDER=BASE/'s750fixed'
DESIGNS={'rc':12,'cb':18,'comb':11}
IDS=range(1,12)
LIMIT=110


def path(i,c):return FOLDER/f'hold-{i:02}-{c}.npz'


def verify(write=False):
    a=sorted(p for p in DATA.glob('*/*')if p.is_file())
    assert len(a)==315
    if 'R10_RECEIPTS'in os.environ:
        f=Path(os.environ['R10_RECEIPTS'])/'Language-Boxes-502'
        m=json.loads(f.with_suffix('.json').read_text())
        rec=json.loads(f.with_suffix('.reassembled').read_text())
        assert rec['originals']==len(a)and rec['verified_volumes']==len(m['groups'])
        checks={BASE/t['source']:t['sha256']for g in m['groups']for t in g}
        for p in a:
            with p.open('rb')as v:assert file_digest(v,'sha256').hexdigest()==checks[p]
    if write:tab(750,'inputs',[digest(a)])
    else:assert digest(a)==pd.read_csv(ROOT/'results/S750/inputs.csv').to_dict('records')[0]


def data(i,g,stage,read=False):
    v=sorted((DATA/'clock').glob(f'sub-{i:02}_ses-train_task-{g}_run-*_eeg.npz'))
    assert len(v)==2
    f=v[stage];phase=int(f.name.split('run-')[1][0])
    assert phase in range(1+3*stage,4+3*stage)
    n=DESIGNS[g];size=n*10
    with np.load(f)as z:
        assert z['ok'].all()
        np.testing.assert_array_equal(z['trial'],np.repeat(np.arange(10),size))
        t=z['tick'].reshape(10,size)
        np.testing.assert_array_equal(np.diff(t),32)
        assert (t[1:,0]-t[:-1,-1]>=205).all()
    with np.load(DATA/'wave'/f.name)as z:x=z['coarse'][:,4:,:].astype(float)
    x-=x.mean(2,keepdims=True)
    with np.load(DATA/'design'/f.name)as z:
        a=z['display'].astype(int).reshape(10,size,36)
        if read:
            q=z['cue'].astype(int)
            y=z['flags'].astype(int)
            np.testing.assert_array_equal(y,a[np.arange(10),:,q].ravel())
    assert np.isfinite(x).all()and x.shape==(size*10,12,8)and np.isin(a,[0,1]).all()
    np.testing.assert_array_equal(a.reshape(10,10,n,36).sum(2),2)
    assert all(len(np.unique(u[:n].T,axis=0))==36 for u in a)
    res=dict(design=a,run=phase,grid=t,x=x.reshape(10,size,-1))
    if read:res.update(answer=q,truth=y)
    return res


def seal():return digest([path(i,g)for i in IDS for g in DESIGNS])


def main():
    verify(True)
    for i in IDS:
        d=[data(i,g,0,True)for g in DESIGNS]
        x=np.concatenate([q['x'].reshape(-1,96)for q in d]);y=np.concatenate([q['truth']for q in d])
        assert x.shape==(4100,96)and y.sum()==600
        model=head(moments(x,y))
        assert {a['run']for a in d}=={1,2,3}
        assert all(np.array_equal(a['answer'],d[0]['answer'])for a in d)
        for k,g in enumerate(DESIGNS):
            v=data(i,g,1)
            assert v['run']==d[k]['run']+3
            score=margin(model,v['x'])
            assert score.shape==v['design'].shape[:2]
            save(path(i,g),scores=score,weight=model[0],bias=model[1],position=v['run']-3)
    tab(750,'seal',[seal()]);print(seal())


if __name__=='__main__':main()
