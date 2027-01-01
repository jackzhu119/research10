"""S740. Set the physical frame outside the recipient study.
The source readers here use historical calibration data only.
"""
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from rotation_decomposition import save
from typing_packets import digest
import lead_choice as old
from lead_transfer import pairs
from lead_external import sites
import lead_external_lock as bi
import longitudinal_fit as bci
from shared_frame import SITES,EDGES,FRAMES,PAIRS,panel_order,learn,prescribe,from_three,label

PANEL=('Lee','GIPSA','BCIAUT','BI2015a')
DIR=BASE/'s740layout'
N=(52,20,14,42)


def name(g):return DIR/(g+'.npz')


def historical(g):
    if g=='BI2015a':
        bi.verify()
        site=sites()
        z=[]
        for i in bi.STUDY:
            with np.load(bi.file(i,bi.PAIR))as a:
                p=panel_order(site,a['pairs'])
                z.append(a['rank'][0,p])
        return np.array([z])
    if g=='BCIAUT':
        bci.verify()
        p=panel_order(bci.SITES,bci.EDGES)
        z=[]
        for i in bci.PEOPLE:
            with np.load(bci.file(i,1))as a:z.append(a['rank'][p])
        return np.array([z])
    assert g in ('Lee','GIPSA')
    old.check(old.VOTE)
    z=[]
    for direction in pairs(g):
        a=[]
        for t,_ in direction:
            with np.load(old.path(t,old.VOTE))as f:
                p=panel_order(old.names(t),f['pairs'])
                assert f['columns'][-1]=='command'
                a.append(f['scores'][:,:, -1].mean(0)[p])
        z.append(a)
    return np.array(z)


def seal():
    return digest([name(g)for g in PANEL])


def verify():
    assert seal()==pd.read_csv(ROOT/'results/S740/seal.csv').iloc[0].to_dict()


def freeze():
    bank={g:historical(g)for g in PANEL}
    rows=[];stats=[]
    for i,g in enumerate(PANEL):
        donors=[k for k in PANEL if k!=g]
        plan=learn([bank[k]for k in donors])
        j=plan['frame'];a=plan['constant'];b=plan['within']
        z=bank[g];w=prescribe(z,j);p=EDGES[j]
        assert w.shape==(2 if g=='GIPSA'else 1,N[i],6)
        # Emulate a setup that contains no signal outside the chosen frame.
        masked=np.full_like(z,.5);masked[...,p]=z[...,p]
        np.testing.assert_array_equal(prescribe(masked,j),w)
        np.testing.assert_array_equal(w[...,p],from_three(z[...,p],j))
        save(name(g),rank=z,choice=w,sites=SITES,donors=donors,**plan)
        rows.append(dict(panel=g,donor_studies=len(donors),donor_people=sum(bank[k].shape[1]for k in donors),
            people=z.shape[1],directions=z.shape[0],frame=label(FRAMES[j]),fixed=label(PAIRS[a]),
            within=label(PAIRS[b]),agreements=w[...,a].mean(),ties=int(((w>0).sum(-1)>1).sum()),
            active_pairs=int((w.sum((0,1))>0).sum()),masked_changes=0))
        for mode,arr,keys in [('pair',plan['pair_auc'],PAIRS),('frame',plan['frame_auc'],FRAMES)]:
            for k,h in zip(keys,arr):stats.append(dict(panel=g,mode=mode,contacts=label(k),donor_auc=h))
    tab(740,'selection',rows)
    tab(740,'donor_scores',stats)
    tab(740,'seal',[seal()])
    verify()
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':freeze()
