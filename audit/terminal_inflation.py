"""Separate apparent early gain, final performance and agreement with device."""
from collections import defaultdict
import numpy as np,pandas as pd
from layout_readout import rankauc,recall,paired,correct
from terminal_eval import answers
from terminal_access import (clk,FOCUS,ROOT,BASE,tab,OUT,METHODS,BUDGET,seal,included,digest)
from evidence_rotation import split_max

SAVE=BASE/'s761read'


def read(panels=clk.PANELS,ref="S761/seal"):
    raw=defaultdict(list)
    all_cases=[]
    sealed=pd.read_csv(ROOT/f'results/{ref}.csv').set_index('panel')
    for g in panels:
        assert seal(g)==sealed.loc[g].to_dict()
        for a in included(g):
            with np.load(clk.name(a,OUT))as z:
                assert z['names'].tolist()==METHODS
                q=z['probability'];v=z['stream'];idx=z['index'];n=z['position'];c=z['evidence']
                after=z['after']
                np.testing.assert_array_equal(q[:,0],split_max(c))
                mask=z['mask'];original=z['clock_credit']
                factor=float(z['coefficient'])
                np.testing.assert_array_equal(q[:,-1],split_max(c+factor*mask))
                assert z['requires_future_end'].all()
            y,b,o=answers(a)
            assert q.shape[:3]==(2,4,len(y))
            b=b[idx]
            assert len(v)==len(b)==n.sum()
            ph=a['phase'];cond=a['condition'];i=a['person']
            p=0
            for j,k in enumerate(n):
                assert k>=3
                for h,key in enumerate(BUDGET):
                    m=3 if h==0 else k
                    t=b[p:p+m];s=v[p:p+m]
                    raw[g,ph,cond,i,key].append(np.stack([t,s]))
                    rec=dict(panel=g,phase=ph,condition=cond,person=i,budget=key,file=a['index'],action=j,
                        after=after[j],events=m,targets=int(t.sum()),recall=recall(t,s),
                        clock_alone=original[j,y[j]])
                    for r,name in enumerate(METHODS):
                        pred=q[h,r,j]
                        rec[name]=pred[y[j]]
                        if ph=='Test':rec[name+'_match']=pred[o[j]]
                    if ph=='Test':rec['logged']=int(y[j]==o[j])
                    all_cases.append(rec)
                p+=k
    d=pd.DataFrame(all_cases)
    auc=[]
    for (g,ph,c,i,key),v in raw.items():
        y,s=np.concatenate(v,axis=1)
        a,m=rankauc(y,s)
        auc.append(dict(panel=g,phase=ph,condition=c,person=i,budget=key,auc=a,eligible_pairs=m))
    return d,pd.DataFrame(auc)


def main(panels=clk.PANELS,ref="S761/seal",save=SAVE,num=761,focus=FOCUS):
    d,e=read(panels,ref)
    save.mkdir(exist_ok=True)
    d.to_csv(save/'commands.csv',index=False);e.to_csv(save/'auc.csv',index=False)
    assert d.shape[0]==2*((5478+1506)if num==761 else (948+641))
    primary=[];ablation=[];diagnostic=[]
    for (g,ph,c,t),r in d.groupby(['panel','phase','condition','budget']):
        b=r.groupby('person').mean(numeric_only=True)
        a=e[(e.panel==g)&(e.phase==ph)&(e.condition==c)&(e.budget==t)]
        assert len(b)==len(a)
        meta=dict(panel=g,phase=ph,condition=c,budget=t)
        desc=dict(**meta,people=len(b),commands=len(r),no_display=r.after.sum(),
             auc_people=int(a.auc.notna().sum()),auc=a.auc.mean(),early_or_final_events=r.events.sum(),
             with_positive=r.recall.notna().sum(),target_recall=b.recall.mean(),
             **{k:b[k].mean()for k in METHODS+['clock_alone']})
        if ph=='Test':desc.update({k:b[k].mean()for k in [s+'_match'for s in METHODS]+['logged']})
        diagnostic.append(desc)
        for end in ['']+(['_match']if ph=='Test'else []):
            for control in ['eeg','first','last']:
                u='clock'+end;v=control+end
                diff=r[u]-r[v]
                vals=b[u]-b[v]
                s=dict(**meta,endpoint='logged_agreement'if end else'intended',
                    control=control,commands=len(r),exposed=b[u].mean(),baseline=b[v].mean(),
                    improved_credit=diff.clip(lower=0).sum(),spoiled_credit=-diff.clip(upper=0).sum(),
                    **paired(vals,761))
                if (g,c)in focus and ph=='Test'and not end and control=='eeg':primary.append(s.copy())
                s.pop('p');ablation.append(s)
    assert len(primary)==2*len(focus) and sum(r['commands']for r in primary)==2*(2934 if num==761 else 948)
    correct(primary)
    for k,r in [('primary',primary),('comparison',ablation),('levels',diagnostic),
                ('readout',[digest(list(save.glob('*.csv')))])]:tab(num,('eeg_'if num==762 else '')+k,r)
    print(pd.DataFrame(primary)[['panel','condition','budget','exposed','baseline','change','lo','hi','wins','losses',
          'ties','holm']].round(6).to_string(index=False))
    print(pd.DataFrame(diagnostic).query("phase=='Train' or condition in ['PB','RC','CBGazeNo','CB']")[
          ['panel','phase','condition','budget','auc','eeg','first','last','clock','clock_alone',
           'eeg_match','clock_match']].round(4).to_string(index=False))


if __name__=='__main__':main()
