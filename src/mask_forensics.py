"""S385. Forensics of the published recording structure. No human identifiers in output."""
import re
from hashlib import sha256
import numpy as np
import pandas as pd
from marker_masks import fetch, VIEWS, BASE, tab, neighborhood
from appliance_eeg import idx, interval

OUT=BASE/'s385out'


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def exact(a,shape):
    """A log-only rule. Do not condition on any cue or feedback state."""
    n=a.sum(axis=0)
    f=(n==0)
    N=neighborhood(*shape)
    matches=np.flatnonzero((N==f).all(1))
    return matches


def run(expected=347):
    rows=[];h={}
    for m,a,shape in fetch('O'):
        key=m['folder'],m['index']
        if key not in h:
            d=VIEWS/m['folder']
            r=pd.read_csv(d/'receipt.csv').set_index('index').loc[m['index']]
            no=int(re.search(r'(\d+)\.edf$',r.source,re.I)[1])
            p=d/('%03d'%m['index'])
            with np.load(str(p)+'-x.npz')as b:
                wave=digest(b['x']);supported=int(b['supported'].all())
            with np.load(str(p)+'-s.npz')as b:
                order=digest(b['mask'])
                time=digest(np.diff(b['tick']))
            with np.load(str(p)+'-y.npz')as b:
                message=digest(b['cue'])
                selection=digest(b['selected'])
                agree=(b['cue']==b['selected']).mean()
            h[key]=dict(no=no,source=r.sha256,wave=wave,order=order,clock=time,
                  message=message,selection=selection,supported=supported,output_agrees=agree)
        m={**m,**h[key], 'early':int(m['folder'] in ['O-01','O-02','O-03'])}
        if not len(a):continue
        for k,v in [('full',a),('prefix17',a[:17])]:
            if len(v)<17 and k=='prefix17':continue
            z=exact(v,shape)
            b=(len(z)==1)
            ok=m['status']=='usable'
            q=m['cue'];sel=m['selected']
            c=(z[0]==q) if b and ok else np.nan
            score=c if b else 1/a.shape[1]
            o=(sel==q)if sel>=0 and ok else np.nan
            rows.append(dict(**m,budget=k,n_events=len(v),absent=int((v.sum(0)==0).sum()),
                    mask_size=v.sum(1).mean(),unique=int(b),ambiguous=int(len(z)>1),
                    correct=c if ok else np.nan,with_fallback=score if ok else np.nan,output=o))
    if expected and len(h)!=expected:raise ValueError(('incomplete',len(h),expected))
    d=pd.DataFrame(rows)
    d['previous_person']=d.person.isin(d[d.early==1].person)
    byfile=d[d.budget=='full'].groupby(['folder','index'])
    files=byfile.first().reset_index()
    files['flag']=byfile['unique'].max().to_numpy()
    files['n']=byfile.size().to_numpy()
    files['complete_rule']=byfile['unique'].min().to_numpy()
    files['test_exception']=(files.phase=='Test')&(files.flag==1)
    for col in ('source','order','clock','wave','message','selection'):
        files[col+'_reused']=files.duplicated([col],keep=False)
        files[col+'_train_match']=files[col].isin(files.loc[files.phase=='Train',col])
    assert len(files)==len(h)and files.source.nunique()==len(h)
    OUT.mkdir(parents=True,exist_ok=True)
    d.to_csv(OUT/'blocks.csv',index=False)
    files.to_csv(OUT/'file.csv',index=False)
    groups=[];diag=[];pos=[]
    for kind,df in [('all',d),('first105',d[d.early==1]),('remaining',d[d.early==0]),
                    ('new_person',d[~d.previous_person])]:
        for (phase,cond,budget),v in df.groupby(['phase','condition','budget']):
            q=v[v.status=='usable']
            u=q.groupby('person').with_fallback.mean()
            groups.append(dict(phase=phase,condition=cond,budget=budget,set=kind,persons=v.person.nunique(),
              files=v.source.nunique(),blocks=len(v),usable=len(q),seen=int((v.absent==0).sum()),
              exact=v.unique.sum(),ambiguous=v.ambiguous.sum(),identified=q.unique.sum(),
              correct=int(q.correct.sum()),wrong=int(q.correct.eq(False).sum()),
              flagged_files=q[q.unique==1].source.nunique(),flagged_people=q[q.unique==1].person.nunique(),
              **interval(u.to_numpy(float),idx('O',['O']*len(u),seed=385))))
    for (phase,cond,flag),z in files.groupby(['phase','condition','flag']):
        q=d[(d.budget=='full')&d.source.isin(z.source)]
        diag.append(dict(phase=phase,condition=cond,flag=flag,persons=z.person.nunique(),files=len(z),
            all_flagged=int(z.complete_rule.sum()),blocks=len(q),episodes_with_output=q.output.count(),
            output_agrees=q.output.mean(),min_events=q.n_events.min(),max_events=q.n_events.max(),
            min_run=z.no.min(),max_run=z.no.max(),all_supported=int(z.supported.sum()),
            **{x:int(z[x].sum())for x in z if x.endswith(('_reused','_train_match'))}))
    for (phase,cond,run),v in files.groupby(['phase','condition','no']):
        pos.append(dict(phase=phase,condition=cond,run=run,files=len(v),trials=v.n.sum(),
                        exact_files=v.flag.sum(),unique_wave=v.wave.nunique(),distinct_texts=v.message.nunique()))
    tab(385,'exact',groups);tab(385,'files',diag);tab(385,'placement',pos)
    print(pd.DataFrame(groups).query("budget=='full' and condition=='SUP'")[['phase','set','persons','files','blocks','exact','wrong','flagged_people']].to_string(index=False))
    print(pd.DataFrame(diag).iloc[:,:12].to_string(index=False))


if __name__=='__main__':run()
