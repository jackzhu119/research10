"""S662. Accept only anonymously inferred full chains and clip counts."""
from yagan_signal import Y,BASE,M,G,verify,save,tab,digest
from temporal_folds import blind
import numpy as np

PLAN=BASE/'s662plan'
OUT=BASE/'s662check'


def build():
    verify('hidden')
    for i in range(2,19):
        with np.load(Y/'hidden'/f'p{i:02d}.npz')as z:
            obs=z['observed']
            count=len(z['fold'])
        assert obs.shape[1]==M
        p={}
        for k,n in [('cycle',G),('character',M)]:
            p[k],p[k+'_unit']=blind(count,obs,n,seed=[662,i,n])
        save(PLAN/f'p{i:02d}.npz',**p)
    tab(662,'seal',[dict(component='plans',**digest(list(PLAN.glob('*.npz'))))])


if __name__=='__main__':build()
