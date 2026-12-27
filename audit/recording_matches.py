"""S502. Compare raw object, full schedule and Pz signatures with all S380 views."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from language_inputs import DATA,AUDIT,digest,CH


def signature(x):
    if not len(x)>=32 or x.ndim!=2 or x.shape[1]!=16:raise ValueError('prefix support')
    a=x[:32].astype(float).ravel()
    a-=a.mean()
    return a/np.linalg.norm(a) if np.linalg.norm(a)>0 else a


def prior():
    seen=set()
    for receipt in sorted((BASE/'s380views').glob('*-??/receipt.csv')):
        if receipt.parent.name.endswith('-00'):continue
        group=receipt.parent.name.split('-')[0]
        for row in pd.read_csv(receipt).itertuples():
            if row.sha256 in seen:raise ValueError('duplicate reference file')
            seen.add(row.sha256)
            name=str(receipt.parent/f'{row.index:03d}')
            with np.load(name+'-s.npz')as z:
                col=z['channels'].tolist().index('Pz')
                v=z['mask'].astype(bool)
                t=z['tick']
            with np.load(name+'-x.npz')as z:
                x=z['x'][z['supported'],:,col]
            yield group,digest(v),digest(np.diff(t).astype('<i4')),row.sha256,digest(x),signature(x)


def check():
    frame=pd.read_csv(AUDIT/'files.csv')
    Y=[]
    for k in frame.key:
        with np.load(DATA/'wave'/(k+'.npz'))as z:x=z['coarse'][:,:,CH.index('Pz')]
        Y.append((digest(x),signature(x)))
    old=list(prior())
    h=np.vstack([s for _,s in Y])
    payload=[]
    for kind in sorted(set(r[0]for r in old)):
        m=[r for r in old if r[0]==kind]
        z=np.vstack([r[5]for r in m])
        payload.append(dict(other=kind,current=len(frame),reference=len(z),
           file_match=int(frame.file_hash.isin([r[3]for r in m]).sum()),
           mask_match=int(frame.schedule_hash.isin([r[1]for r in m]).sum()),
           timing_match=int(frame.timing_hash.isin([r[2]for r in m]).sum()),
           pz_match=len(set(v[0]for v in Y)&set(r[4]for r in m)),
           maximum_abs_r=float(np.max(abs(h@z.T)))))
    tab(502,'comparison',payload)
    print(pd.DataFrame(payload).round(4).to_string(index=False))


if __name__=='__main__':check()
