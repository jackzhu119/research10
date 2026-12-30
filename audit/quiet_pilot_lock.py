"""S720. Fit only on other studies. Write and seal predictions before comparing losses."""
from functools import lru_cache
import numpy as np,pandas as pd
import quiet_transfer as qt
from quiet_risk import rates,ErrorCurve
from quiet_pilot import design,MODELS,COLUMNS,fit,predict,subset
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s720risk'
GROUPS=qt.PANEL+qt.MDM
RAW=[(g,h)for g,h,m in qt.combos()if m=='raw']


@lru_cache(None)
def records(g,h):
    keys=qt.study(g)
    assert len(set(keys))==len(keys)
    arr=[]
    for k in keys:
        with np.load(qt.path(g,h,'raw',k))as z:
            q=z['quiet'].astype(int);p=z['task'].astype(int)
        y=qt.labels(g,k).astype(int)
        b=len(q)
        assert b==(20 if g in qt.MDM else 10)and len(p)==len(y)>b
        arr.append((k,design(q,p[:b],y[:b]),q,y[b:],p[b:]))
    return arr


def train(g,h):
    inp=[v for other in qt.donors(g)for v in records(other,h)]
    keys=[r[0]for r in inp]
    assert len(set(keys))==len(inp) and set(keys).isdisjoint(qt.study(g)) and g not in qt.donors(g)
    return np.stack([r[1]for r in inp]),np.stack([rates(y,p)for k,d,q,y,p in inp]),np.stack([r[2]for r in inp])


def path(g,h,k):
    return OUT/f'{g}-{h}-{k}.npz'


def seal(g,h):
    return digest([path(g,h,k)for k in qt.study(g)])


def verify():
    m=pd.read_csv(ROOT/'results/S720/seal.csv')
    assert list(zip(m.panel,m['head']))==RAW
    for r in m.itertuples():
        a=seal(r.panel,r.head)
        assert a=={k:getattr(r,k)for k in a}


def main():
    qt.check();qt.confirm_sources()
    rows=[];seals=[]
    for g,h in RAW:
        x,y,q=train(g,h)
        gold=ErrorCurve.fit(q,y)
        beta={}
        meta=dict(panel=g,head=h,donors='+'.join(qt.donors(g)),training=len(x),windows=q.shape[1])
        for name,cols in MODELS.items():
            b=fit(x,y,name)
            if name=='quiet':
                np.testing.assert_allclose(b,[gold.left,gold.right,gold.slope],atol=1.e-10,rtol=0)
            mat=subset(x,name).reshape(-1,len(b))
            pred=predict(x,name,b)
            assert np.max(abs(mat.T@(y-pred).ravel()))<1e-9
            rank=np.linalg.matrix_rank(mat)
            beta[name]=b
            rows.append(dict(**meta,model=name,rank=rank,parameters=len(cols),
                             **{COLUMNS[c]:w for c,w in zip(cols,b)}))
        for k,d,_,_,_ in records(g,h):
            pred=np.stack([predict(d,m,b)for m,b in beta.items()])
            save(path(g,h,k),models=list(MODELS),probability=pred)
        seals.append(dict(**meta,**seal(g,h)))
    tab(720,'seal',seals);tab(720,'models',rows)
    verify()
    print('Sealed',len(rows),'models',sum(r['files']for r in seals),'prediction records',
          sum(r['rank']<r['parameters']for r in rows),'redundant designs')


if __name__=='__main__':main()
