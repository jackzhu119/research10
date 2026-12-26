"""S381. Schedule-only scores for identifiable masks, separately for each condition.
No target, output, filename or status argument in the observer itself.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from functools import lru_cache
from first_order import BASE,tab
from appliance_eeg import idx,interval

VIEWS=BASE/'s380views'
OUT=BASE/'s381out'


@lru_cache(None)
def neighborhood(r,c):
    grid=np.column_stack(np.unravel_index(np.arange(r*c),(r,c)))
    D=np.abs(grid[:,None]-grid[None]).max(2)
    return D==1


def scores(a,shape):
    """All columns correspond to physical grid locations, not inferred labels."""
    r,c=shape;k=r*c
    if a.ndim!=2 or a.shape[1]!=k or not len(a) or not np.isin(a,[0,1]).all():raise ValueError('mask')
    n=a.sum(0,dtype=int)
    N=neighborhood(r,c)
    absent=n==0
    mismatch=(N!=absent[None]).sum(axis=1)
    return dict(suppression=-mismatch,neighbor_mean=-(N@n)/N.sum(1),most=n,least=-n,
                first=a[0].astype(float))


def pmf(score):
    h=np.isclose(score,score.max(),rtol=0,atol=1.e-12)
    return h/h.sum()


def fetch(g,pilot=False):
    folders=sorted(VIEWS.glob(g+'-[0-9][0-9]'))
    for p in folders:
        if (p.name.endswith('-00')!=pilot)or not (p/'receipt.csv').is_file():continue
        for row in pd.read_csv(p/'receipt.csv').itertuples():
            sr=row.source.split('/')
            if not sr[1]=='Study'+g:raise ValueError(sr[:2])
            patient,day,phase,condition=sr[2:6]
            q=p/('%03d-s.npz'%row.index)
            with np.load(q) as a:
                t,lab,w,shape=[a[x]for x in ('tick','trial','mask','shape')]
            with np.load(p/('%03d-y.npz'%row.index)) as a:
                cue,selected,status,flags=[a[x]for x in ('cue','selected','status','flags')]
            meta=dict(g=g,person=patient,session=day,phase=phase,condition=condition,discovery=int(row.pilot),
                    folder=p.name,index=row.index,file_hash=row.sha256)
            for j,s in enumerate(status):
                ix=lab==j
                k=w.shape[1]
                if s=='usable':assert np.array_equal(w[ix,cue[j]],flags[ix])
                item=dict(**meta,trial=j,length=ix.sum(),k=k,status=s,
                        cue=int(cue[j]),selected=int(selected[j]))
                yield item,w[ix],tuple(shape)


def run(g,pilot=False):
    data=[];coverage=[]
    for meta,w,shape in fetch(g,pilot):
        n=len(w);k=meta['k'];x=meta['cue'];y=meta['selected']
        coverage.append(meta)
        if meta['status']!='usable':continue
        for label,b in [('first',1),('prefix17',17),('full',n)]:
            if n<b:continue
            a=w[:b]
            q=scores(a,shape)
            row=dict(**meta,budget=label,observed=b,first_prob=a[0].mean(),first_contains=a[0,x],
                  any_unseen=int((a.sum(0)==0).any()),unseen=int((a.sum(0)==0).sum()),
                  min_mismatch=-q['suppression'].max(),selection_known=0<=y<k,
                  selected_correct=int(y==x) if 0<=y<k else np.nan)
            for name,score in q.items():
                p=pmf(score)
                row[name]=p[x]
                row[name+'_selection']=p[y] if 0<=y<k else np.nan
                row[name+'_n_best']=(p>0).sum()
                row[name+'_rank']=(np.sum(score<score[x])+.5*(np.sum(score==score[x])-1))/(k-1)
            data.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    D=pd.DataFrame(data);R=pd.DataFrame(coverage)
    tag=g+('-pilot' if pilot else '')
    D.to_csv(OUT/(tag+'.csv'),index=False)
    R.to_csv(OUT/(tag+'-audit.csv'),index=False)
    print(g,'files/trials',R.file_hash.nunique(),len(R))
    print(D[D.budget=='full'].groupby(['phase','condition'])[['unseen','min_mismatch','suppression','most','least','most_selection']].mean().round(4).to_string())


def summary(groups):
    models=['suppression','neighbor_mean','most','least','first']
    results=[];counts=[];errors=[];paired=[];pilot=[];matched=[]
    for g in groups:
        a=pd.read_csv(OUT/(g+'-audit.csv'))
        d=pd.read_csv(OUT/(g+'.csv'))
        assert not a.duplicated(['file_hash','trial']).any()
        for (phase,condition),u in a.groupby(['phase','condition']):
            counts.append(dict(study=g,phase=phase,condition=condition,people=u.person.nunique(),files=u.file_hash.nunique(),
                n=len(u),usable=int((u.status=='usable').sum()),events=u.length.sum(),pilot_trials=u.discovery.sum(),
                duplicate_files=u[['folder','index']].drop_duplicates().shape[0]-u.file_hash.nunique()))
        for (phase,condition,budget),z in d.groupby(['phase','condition','budget']):
            k=z.k.iloc[0]
            assert z.k.nunique()==1
            base=dict(study=g,phase=phase,condition=condition,budget=budget,k=k)
            allp=z.groupby('person')
            for target,scorelist in [('instruction',models),('selection',[m+'_selection'for m in models])]:
                if target=='selection' and phase!='Test':continue
                for name in scorelist:
                    person=allp[name].mean().dropna()
                    if person.empty:continue
                    i=idx(g,[g]*len(person),seed=381)
                    results.append(dict(**base,readout=name,people=len(person),trials=z[name].count(),
                       micro=z[name].mean(),ties=z[name.replace('_selection','')+'_n_best'].mean(),
                       **interval(person.to_numpy(),i)))
            if budget=='full':
                for kind,w in [('all',z),('without_pilot_files',z[z.discovery==0]),('without_pilot_people',z[~z.person.isin(a[a.discovery==1].person)])]:
                    if not len(w):continue
                    pilot.append(dict(**base,subset=kind,people=w.person.nunique(),blocks=len(w),
                      zero_mismatch=int((w.min_mismatch==0).sum()),
                      unique=int((w.suppression_n_best==1).sum()),mean_unseen=w.unseen.mean(),
                      **{q:w.groupby('person')[q].mean().mean() for q in models}))
            if phase=='Test':
                wrong=z[z.selected_correct==0]
                for model in ('most','least','suppression'):
                    if len(wrong):
                        p=wrong.groupby('person')[[model,model+'_selection']].mean()
                        errors.append(dict(**base,people=len(p),trials=len(wrong),model=model,instruction=p[model].mean(),
                               selection=p[model+'_selection'].mean(),**interval((p[model+'_selection']-p[model]).to_numpy(),idx(g,[g]*len(p),seed=381))))
        for b,q in d.groupby('budget'):
            for cond,ref,metric in [('SUP','CBP','suppression'),('AD','CB','most'),('ADdiff','CB','most')]:
                if cond not in set(q.condition):continue
                for name in ([metric,metric+'_selection'] if g in ('K','M') else [metric]):
                    h=q.pivot_table(index='person',columns=['phase','condition'],values=name)
                    contrast={}
                    for phase in ('Train','Test'):
                        if (phase,cond) not in h or (phase,ref) not in h:continue
                        contrast[phase]=h[phase,cond]-h[phase,ref]
                    if len(contrast)==2:contrast['Train_minus_Test']=contrast['Train']-contrast['Test']
                    for stage,v in contrast.items():
                        v=v.dropna()
                        if not len(v):continue
                        if name.endswith('_selection') and stage!='Test':continue
                        paired.append(dict(study=g,budget=b,contrast=cond+'_minus_'+ref,phase=stage,metric=name,people=len(v),
                            positive=int((v>1e-10).sum()),negative=int((v<-1e-10).sum()),**interval(v.to_numpy(),idx(g,[g]*len(v),seed=381))))
            if g in ('K','M'):
                # Offline sensitivity at an identical prefix count for both conditions.
                # No prefix is used as if the physical stimulus sets were exchangeable.
                for name,r in q.groupby('condition'):
                    if b=='prefix17':
                        m=r[r.phase=='Test']
                        matched.append(dict(study=g,condition=name,study_test=int((d[(d.budget=='full')&(d.phase=='Test')].condition==name).sum()),
                           prefix_eligible=len(m),median_length=m.length.median(),mean_first_set_size=(m.first_prob*m.k).mean()))
    for name,r in [('coverage',counts),('readout',results),('wrong_device',errors),('paired',paired),('pilot',pilot),('budget',matched)]:
        if r:tab(381,name,r)


if __name__=='__main__':
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:run(g.rstrip('*'),g.endswith('*'))
