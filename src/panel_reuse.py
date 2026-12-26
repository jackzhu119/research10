"""S333a. Reconstruction reuse sensitivity on intact Kaneshiro orders."""
from dataclasses import replace
import numpy as np
import pandas as pd
from order_external import load,run_person,summarize,BASE,ROOT
def split(d):
    train=set(map(tuple,d.s[d.first]))
    repeat=np.array([tuple(r)in train for r in d.s])&~d.first
    yield 'all',~d.first
    yield 'unseen',~(d.first|repeat)
    if not repeat.any():yield 'no_overlap_people',~d.first
    yield 'repeated',repeat
def subset(d,test):
    assert not (d.first&test).any() and np.any(test)
    q=d.first|test
    return replace(d,x=d.x[q],y=d.y[q],s=d.s[q],first=d.first[q]).verify()
def run():
    assert (ROOT.parent/'scratch/drive/jobs/Views-nm000263-331.reassembled').exists()
    out=[]
    for j in range(1,6):
        for i in range(2):
            for _,d in load(BASE,'nm000263',j,i):
                for tag,f in split(d):
                    if not f.any():continue
                    for u in run_person(subset(d,f)):
                        if u['stage']=='first' and not u['reverse']:
                            out.append(dict(study=tag,person=f'{j}-{i}',**u))
    z=pd.DataFrame(out)
    z.to_csv(BASE/'s333out/reuse.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    t=summarize(z)
    r=t[(t.response=='post')&(t.method=='guarded')]
    v=r[r['size']==72].set_index('study')
    assert v.at['repeated','groups']==81 and v.at['no_overlap_people','n']==7
    assert v.at['all','groups']==v.loc[['repeated','unseen'],'groups'].sum()
    a=pd.read_csv(ROOT/'results/S333/nm000263.csv')
    a=a[(a.response=='post')&(a.method=='guarded')&~a.reverse&(a.stage=='first')]
    np.testing.assert_allclose(a['mean'],r[r.study=='all']['mean'])
    t.to_csv(ROOT/'results/S333/reuse.csv',index=False)
    print(r[['study','size','n','mean','median','positive','risk','groups']].round(5).to_string(index=False))
if __name__=='__main__':run()
