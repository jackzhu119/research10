"""S137. Researcher-hosted MI4 at frozen revision, stored order within each phase.
Wang J, Yao L, Wang Y. doi:10.1109/TNSRE.2025.3591254. ODC-BY.
"""
from pathlib import Path
from functools import lru_cache
from scipy.io import loadmat
import numpy as np
import pandas as pd
from multisite_source import native_path,sample,columns,Section

@lru_cache(maxsize=1)
def verify(base):
    loc=native_path(base,'ZJU','62channels_gNautilus.ced')
    x=pd.read_csv(loc,sep='\t')
    np.testing.assert_array_equal(x.Number,np.arange(1,63))
    channel=columns(x.labels)
    if channel!=[27,29,31]:raise ValueError('Montage mismatch')
    readme=native_path(base,'ZJU','README.md').read_text()
    assert '| 1          | left-hand MI' in readme and '| 2          | right-hand MI' in readme
    native_path(base,'ZJU','experimental_protocol.png')
    return channel

def zju(base,p):
    channel=verify(base)
    output=[]
    for day in (1,2):
        for j,mode in enumerate(['calibration','feedback'],1):
            f=native_path(base,'ZJU',f'sub-{p:02}/s{day}_{mode}.mat')
            z=loadmat(f,simplify_cells=True)
            x=z['EEG_data'];y=np.array(z['labels'],int)
            n=240 if mode=='calibration' else 160
            assert x.shape==(62,1280,n) and y.shape==(n,) and np.isfinite(x).all()
            np.testing.assert_array_equal(np.bincount(y),[0]+[n//4]*4)
            sel=np.nonzero(y<=2)[0]
            w=sample(x[channel,:,:][:,:,sel].transpose(2,0,1),256,np.full(len(sel),256))
            output.append(Section(day,j,y[sel]-1,w,sel,mode,None,n))
    return output
