"""S145. Preserve the official HGD split and use the unmodified S144 algorithm."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from multisite_source import sha
from mi_four_eval import loads,forecast,records,summarize

def run(root,folder,dest):
    folder.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    samples=[];conf=[];rec=[]
    for p,v in loads(root):
        train=v['split']=='train';test=v['split']=='test'
        assert test.sum()==160 and (train|test).all() and np.flatnonzero(train).max()<np.flatnonzero(test).min()
        for task in ('task','pre'):
            x=v[task]
            f=forecast(x[train],v['y'][train],x[test])
            path=folder/f'{task}-{p:02}.npz'
            np.savez_compressed(path,**f,y=v['y'][test],train=np.flatnonzero(train),test=np.flatnonzero(test))
            rec.append(dict(person=p,split=task,day=1,file=path.name,sha256=sha(path),bytes=path.stat().st_size))
            a,b=records(p,1,task,v['y'][test],f)
            samples+=a;conf+=b
    assert len(samples)==14*2*5*6
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(samples),pd.DataFrame(conf),dest,'task')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
