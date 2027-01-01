"""S748. Blind warning design: only EEG evidence, memberships, issued action.
Permitted template for the last (access-positive) comparator only.
"""
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from rank_ladder import path,OUT as PAIRED,fc,SCORES,ROSTER,competitors,verified

from command_review import support,review

OUT=BASE/'s748alerts'
KINDS=['oas','xdawn']
ALERTS=['early','full','issued','disagree','script']
PEOPLE=list(ROSTER['Won'])


def name(i):
    return OUT/f'review-{i:02}.npz'


def signals(i):
    job=('Won',i,1)
    m=[];a=[]
    for visit in range(8,12):
        f=f'won_{i:03d}_{visit:02d}.npz'
        with np.load(BASE/'s624views/input'/f)as z:m.append(z['design'])
        with np.load(BASE/'s624views/scoring'/f)as z:a.extend(z['observed'])
    u=np.concatenate(m).astype(int)
    observed=np.asarray(a,int)
    assert u.shape==(28,180,36) and observed.shape==(28,)
    assert np.all(u.reshape(28,15,12,36).sum(2)==2)and np.all(u.sum(-1)==6)
    with np.load(path(job,SCORES))as z:
        assert z['kinds'].tolist()==KINDS
        s=z['full'].reshape(2,28,180)
    return u,observed,s


def prepared(i):
    a,observed,s=signals(i)
    # No target, subject slot, candidate name, history or reference prompt.
    cells=[]
    for x in s:
        for r in (5,15):
            score=np.einsum('nt,ntu->nu',x[:,:12*r],a[:,:12*r])
            direct=np.array([z[m.T.nonzero()[1]].reshape(36,2*r).sum(1)
                            for z,m in zip(x[:,:12*r],a[:,:12*r])])
            np.testing.assert_allclose(score,direct,atol=1e-10,rtol=1e-11)
            if r==5:early=support(score)
        unlabelled=support(score)
        shown=support(score,observed)
        disagree=1-review(score)[np.arange(len(observed)),observed]
        cells.append([early,unlabelled,shown,disagree])
    return np.array(cells).reshape(2,4,4,7),a,observed


def seal():
    return digest([name(i)for i in PEOPLE])


def main():
    verified()
    from phase_transfer import check
    check(BASE/'s624views/input',624,'view','input')
    for i in PEOPLE:
        z,a,o=prepared(i)
        # Isolate scripted alarm. It requires allowed access to peer assignments.
        _,_,m=competitors(('Won',i,1),a)
        script=1-review(m[3])[np.arange(len(o)),o]
        full=np.concatenate([z,np.broadcast_to(script.reshape(4,7),(2,1,4,7))],1)
        plan=review(full)
        assert np.allclose(plan.sum(-1),1.)
        save(name(i),risk=full,plan=plan,issued=o,names=ALERTS,heads=KINDS)
    tab(748,'seal',[seal()]);print(seal())


if __name__=='__main__':main()
