"""S728 input preparation. A whitelisted view for each held set.
Archived targets are used for integrity checks and reference folds only.
"""
from pathlib import Path
import numpy as np,pandas as pd
from first_order import tab,BASE,ROOT
from rotation_decomposition import save
from typing_packets import digest
from phase_transfer import check,SRC
from lead_choice import JOBS,NAMES,GIP,locked,path
from lead_outcome import task
from lead_dense import OUT as DENSE
from command_gain import NAMES as RULES,learn,predict

HISTORY=['DL','EL','TV','BS','eye','won','Lee','cb','comb','rc']
OTHER=list(NAMES)+list(GIP)
ALL=HISTORY+OTHER
OUT=BASE/'s728forecast'


def panel(g,assessment):
    if g in HISTORY:
        f=SRC/(g+'.npz')
        check(f,648,'panel',g)
        with np.load(f)as d:
            u,h,t,y=[d[n].astype(int)for n in ['person','phase','position','target']]
            a=d['design'][:,0]
            if not assessment or g=='BS':return u,h,t,y,a
            e=d['eeg']
            np.testing.assert_allclose(e.sum(1),1.,atol=1e-10)
            return u,h,t,y,a,e[np.arange(len(y)),y]
    results=[]
    for job in [j for j in JOBS if j[0]==g]:
        (n,k,R,_,_,_,x,z),_,_=locked(job)
        a,y,_=task(job,n,k,R,z)
        assert a.shape==(len(y),n*R,36)
        u=np.full(len(y),job[1]);l=np.arange(len(y))
        data=[u,np.full(len(y),job[2]),l,y,a[:,0]]
        if assessment:
            with np.load(path(job,DENSE))as f:credit=f['dense'][0]
            assert len(credit)==len(y)
            data.append(credit)
        results.append(data)
    return tuple(np.concatenate(v)for v in zip(*results))


def filename(g,arm):
    return OUT/(g+'-'+str(arm)+'.npz')


def seal():
    return digest([filename(g,i)for g in ALL for i in [0,1]])


def verify():
    assert seal()==pd.read_csv(ROOT/'results/S728/seal.csv').to_dict('records')[0]


def main():
    log=[]
    for g in ALL:
        u,h,t,y,f=panel(g,False)
        for k in range(2):
            ref=np.unique(u)[k::2]
            a=np.isin(u,ref)
            winner,quality=learn(u[a],h[a],t[a],y[a],f[a])
            z,s=predict(u[a],h[a],t[a],y[a],u[~a],h[~a],t[~a],f[~a])
            assert len(z)==sum(~a)
            np.testing.assert_allclose(z.sum(2),1.)
            save(filename(g,k),forecast=z,covered=s,person=u[~a],phase=h[~a],
                 position=t[~a],index=np.flatnonzero(~a),rule=winner,rule_names=RULES)
            log.append(dict(panel=g,reverse=k,reference=len(ref),test=len(np.unique(u[~a])),
                   queries=len(z),K=z.shape[-1],coverage=s.mean(),policy=RULES[winner],
                   **dict(zip(RULES,quality))))
    tab(728,'training',log)
    tab(728,'seal',[seal()])
    verify()
    print('Sealed disjoint forecasts for',len(log),'splits and',sum(r['queries']for r in log),'commands')

if __name__=='__main__':main()
