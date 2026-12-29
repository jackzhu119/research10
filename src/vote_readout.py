"""S621. Separate a score change with fixed decisions from functional gain."""
from vote_forecast import np,pd,OUT,S605,BASE,ROOT,tab,HEADS,FORMS,fingerprint
from unlit_score import target_map
from openbmi_table import instruction
from board_records import TRUTH
from rest_compare import assess,holm

DEST=BASE/'s621readout'


def read():
    assert fingerprint()==pd.read_csv(ROOT/'results/S621/seal.csv').iloc[0].to_dict()
    labels=target_map()
    result=[]
    for q in pd.read_csv(S605/'record.csv').itertuples():
        if q.panel=='Lee':y=instruction('test')
        elif q.setting==0:y=labels[q.panel,q.person,q.visit]
        else:
            with np.load(TRUTH/(q.key+'.npz'))as t:y=t['y']
        with np.load(OUT/'keys'/(q.key+'.npz'))as u:z=dict(u)
        ix=np.arange(len(y))
        choice=z['choice'][ix,:,y]
        rank=z['candidate'][ix,:,y]
        auc=z['auc'][ix,:,:,y]
        safe=z['safe'][ix,:,:,y]
        r=z['rank_selection'][ix,:,:,y]
        assert auc.shape==safe.shape==r.shape==(q.n,3,2)
        assert (r[safe]==1).all()
        for j,h in enumerate(HEADS):
            a,g,b=auc[:,:,j].T
            data=dict(head=h,panel=q.panel,i=q.person,key=q.key,trial=ix,
                    choice=choice[:,j],candidate=rank[:,j],native=a,grouped=g,minimal=b,
                    mask_only=g-a,centering=b-g,delta=b-a)
            for l,m in enumerate(FORMS):
                data[m+'_safe']=safe[:,l,j].astype(int)
                data[m+'_ranksum']=r[:,l,j]
            result.append(pd.DataFrame(data))
    t=pd.concat(result,ignore_index=True)
    assert len(t)==2*5324
    DEST.mkdir(exist_ok=True)
    t.to_csv(DEST/'estimates.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return t


def analyze(t):
    old=pd.read_csv(ROOT/'results/S619/metrics.csv')
    levels=[];effects=[];sums=[]
    for (k,h),a in t.groupby(['panel','head']):
        g=a.groupby('i').mean(numeric_only=True)
        main=dict(panel=k,head=h,commands=len(a))
        if k in ['Lee','als']and h=='legacy':
            q=old[old.panel==k].set_index('method')
            np.testing.assert_allclose([g.choice.mean(),g.native.mean()],[q.loc['eeg','choice'],q.loc['eeg','auc']],atol=1.e-11)
            main['svd_mean_diff']=g.minimal.mean()-q.loc['minimal','auc']
        for col in ['delta','mask_only','centering']:
            info=assess(g[col].values,621)
            effects.append(dict(**main,metric=col,**info))
        levels.append(dict(**main,n=len(g),choice=g.choice.mean(),candidate=g.candidate.mean(),
                  native=g.native.mean(),grouped=g.grouped.mean(),minimal=g.minimal.mean(),delta=g.delta.mean(),
                  positive=(a.delta>1.e-12).sum(),negative=(a.delta< -1.e-12).sum(),equal=(abs(a.delta)<=1.e-12).sum()))
        for form in FORMS:
            sums.append(dict(**main,n=len(g),form=form,certified=a[form+'_safe'].sum(),ranksum=g[form+'_ranksum'].mean()))
    scores=pd.DataFrame(effects)
    tab(621,'effects',scores);tab(621,'rank_check',sums)
    z=pd.DataFrame(levels)
    tab(621,'levels',z)
    family=scores[(scores['head']=='legacy')&(scores.metric=='delta')&~scores.panel.isin(['Lee','als'])].copy()
    assert len(family)==7
    family['holm']=holm(family.p_sign.values)
    tab(621,'primary',family)
    print(z[['panel','head','commands','choice','candidate','native','grouped','minimal','delta']].round(6).to_string(index=False))
    print(family[['panel','n','mean','lo','hi','better','worse','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    analyze(read())
