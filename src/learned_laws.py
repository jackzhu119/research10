"""Read frozen discovery outputs in native axis order without using arm labels."""
import numpy as np
import pandas as pd
from blind_sparse import Center
from wide_data import ROOT,LABELS
from terminal_order import MODELS,trajectories

def center(rows):
    a=rows.sort_values('axis')
    assert list(a.axis)==['x','y'] and a.ref.nunique()==1
    w=a[LABELS].values.astype(int)
    assert np.isin(w,[-1,0,1]).all()
    assert (a.axis==a.source_axis).all() or a.ref.iloc[0]!='own'
    return Center(a.ref.iloc[0],w)

def stieger():
    x=pd.read_csv(ROOT/'results/S51/weights.csv')
    return center(x[(x.dataset=='Stieger')&x.selected])

def forenzo(split,single=False):
    x=pd.read_csv(ROOT/'results/S52/weights.csv')
    q=x[(x.split==split)&(x.design=='shared')&(x.method==('Single' if single else 'Mixture'))]
    assert (q.ties==1).all()
    out=[center(z) for _,z in q.groupby('cluster')]
    assert len(out)==(1 if single else 5)
    return out

def projection(block,model,stop=None):
    return [u.astype(float)@model.w.T for u in block.steps[:stop]]

def choose(block,models):
    if len(models)==1:return 0,np.array([0.])
    warm=np.flatnonzero(block.run==2)[0]
    end=warm+25
    # No observations from run three. Keep terminal motion only during calibration.
    x=np.concatenate(block.steps[:end]).astype(float)
    w=np.stack([m.w for m in models])
    raw=(x@w.reshape(-1,x.shape[1]).T).reshape(len(x),len(w),2)
    packets=np.split(raw,block.n[:end].cumsum()[:-1])
    loc=[i*len(MODELS)+MODELS.index(v.ref) for i,v in enumerate(models)]
    z=np.array([a.sum(axis=0)[loc] for a in trajectories(packets,block.command[:end],warm)])
    r=abs(z[block.n[warm:end]<151]).max(2)
    if len(r)<2:raise ValueError('No event pairs')
    i,j=np.triu_indices(len(r),1)
    den=r[i]+r[j]
    loss=np.mean(np.divide(r[i]-r[j],den,out=np.zeros_like(den),where=den>0)**2,axis=0)
    if sum(loss==loss.min())!=1:raise ValueError('Ambiguous calibration')
    return int(loss.argmin()),loss
