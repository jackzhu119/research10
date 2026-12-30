"""S638. Metadata crosswalk and a fixed-window physiology diagnostic.
Do not use these checks to shift epochs or choose a class interpretation.
"""
from collections import Counter
from pathlib import Path
import hashlib,sys,json,re
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from keyboard_clocks import files,signature
from keyboard_predict import material,read,join,PILOT,VIEW,inventory
from keyboard_windows import GUARD,source_eye,EYE
from eye_metadata import LOGS,HOME
from rest_compare import holm,assess
from order_external import physical

OUT=BASE/'s638verify'


def text_rows(path):
    t=path.read_text(encoding='utf-16')
    frames=re.findall(r'\*\*\* LogFrame Start \*\*\*(.*?)\*\*\* LogFrame End \*\*\*',t,re.S)
    for text in frames:
        items=[a.split(': ',1)for a in text.splitlines()if ': 'in a]
        row={k.strip():v.strip() for k,v in items}
        if 'TrialCount'in row:yield row


def record(path,events):
    rolls=list(text_rows(path));out=[]
    assert [int(r['TrialCount'])for r in rolls]==list(range(1,51))
    e=events[events.trial!='n/a'].copy()
    e['n']=e.trial.astype(int)
    e=e[e.n.between(1,50)]
    for v,r in enumerate(rolls,1):
        q=e[e.n==v]
        mask=q.trial_type.str.startswith('flash_')
        y=r['Let'+str(v)];seq=r['Seq'+str(v)]
        word=r['Word'+str(v)]
        assert word[(v-1)%5]==y and len(word)==5
        assert r['SeqNb']==seq
        assert all(x.get('Let'+str(v))==y and x.get('Seq'+str(v))==seq for x in rolls)
        assert len(q[mask])in [0,18]
        clocks=dict(zip(q.trial_type,q['sample'].astype(int)))
        def latency(a,b,n):
            if a not in clocks or b not in clocks:return np.nan
            return clocks[b]-clocks[a]-int(r['localTime'+n])
        def equal(field,value):
            s=q[field][q[field]!='n/a']
            if not len(s):return np.nan
            return int((s.astype(str)==str(value)).all())
        labels=q.loc[mask,'trial_type'].eq('flash_target').to_numpy()
        other=np.asarray([y in a.split()for a in q.loc[mask,'flashed_symbols']],bool)
        later=e[(e.n==v+1)&e.trial_type.eq('target_cue')]
        if len(later):clocks['upcoming']=int(later['sample'].iloc[0])
        delta=dict(fix=latency('target_cue','blank_screen','F'),blank=latency('blank_screen','sequence_start','B'),
            sequence=latency('sequence_start','random_break','SV'),
            break_ms=latency('random_break','upcoming','RB'))
        out.append(dict(trial=v,flashes=len(labels),matched_roles=(other==labels).sum(),
             letter=equal('target_symbol',y),word=equal('word',word),
             sequence_index=equal('sequence',int(seq.removesuffix('.mpg').removeprefix('newSeq'))),
             observed_RB=clocks.get('upcoming',np.nan)-clocks.get('random_break',np.nan),
             local_RB=int(r['localTimeRB']),local_B=int(r['localTimeB']),**delta))
    return pd.DataFrame(out)


def check():
    papers=pd.read_csv(ROOT/'catalog/eye_log_source.csv')
    e=source_eye()
    table=papers.merge(e[e.kind=='events.tsv'],on=['i','visit'],validate='1:1',suffixes=('_release','_bids'))
    rows=[]
    for _,r in table.iterrows():
        path=LOGS/r.file_release
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        f=EYE/r.dataset/r.file_bids
        events=pd.read_table(f,keep_default_na=False)
        d=record(path,events)
        rows.append(d.assign(i=int(r.i),v=int(r.visit),part='pilot'if r.i==1 else 'held'))
    c=pd.concat(rows,ignore_index=True)
    c.to_csv(OUT/'logs.csv',index=False)
    counts=[];clocks=[]
    for label,d in [('all',c),('held-primary',c[(c.v==1)&(c.i!=1)&(c.trial>20)]),
             ('later-ordinal',c[c.trial>40])]:
        r=dict(segment=label,records=len(d[['i','v']].drop_duplicates()),trials=len(d),
               flashes=d.flashes.sum(),role_match=d.matched_roles.sum())
        for k in ['letter','word','sequence_index']:
            r[k+'_known']=d[k].count()
            r[k+'_match']=d[k].sum()
        counts.append(r)
        for k in ['fix','blank','sequence','break_ms']:
            u=d[k].dropna()
            corr=d.observed_RB.corr(d.local_RB)if k=='break_ms'else np.nan
            clocks.append(dict(segment=label,part=k,elapsed_minus_local_ms=u.median(),n=len(u),
                           lo=u.min(),p05=u.quantile(.05),p95=u.quantile(.95),hi=u.max(),correlation=corr))
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(clocks).head(4).to_string(index=False))
    tab(638,'match',counts);tab(638,'timings',clocks)


def common(a,seed):
    # Real Pz epoch-mean-centered profiles. Rotate one trace as a whole
    # for each person. The original 12-bin average profile is never shifted.
    a=np.asarray(a);n,w=a.shape
    assert w==12
    x=a-a.mean(1,keepdims=True)
    rms=lambda v:np.sqrt(np.mean(v*v,axis=-1))
    norm=rms(x)
    assert np.all(norm>0)
    v=x/norm[:,None]
    obs=rms(v.mean(0))
    offsets=np.random.default_rng(seed).integers(0,w,(10000,n))
    null=[]
    for b in np.split(offsets,100):
        shuffled=v[np.arange(n)[None,:,None],(b[:,:,None]+np.arange(w))%w]
        null.extend(rms(shuffled.mean(1)))
    return dict(rms=obs,null_mean=np.mean(null),null_975=np.quantile(null,.975),
           p_rotation=(1+np.sum(np.asarray(null)>=obs-1e-12))/10001)


def inspect(task):
    s,i,v=task;k=join(*task)
    q=material(VIEW[s],k);a=q['design'][~q['train']]
    target=read(VIEW[s]/'scoring'/k)['answer']
    y=a[np.arange(len(a)),:,target].astype(bool)
    wave=read(GUARD/'native'/k)['wave'].astype(float)
    t=read(GUARD/'timing'/k)['tick']
    assert t.shape==y.shape and wave.shape[0]==y.size
    fs=1000 if s=='eye'else 512
    times=(np.arange(13)*fs+19)//20
    assert wave.shape[1]==times[-1]
    pz=wave.reshape(*t.shape,-1)
    b=np.stack([pz[:,:,a:c].mean(-1)for a,c in zip(times,times[1:])],-1)
    z=pz[:,:,times[6]:times[10]].mean(-1)-pz[:,:,:times[2]].mean(-1)
    n=len(t);m=int(y.sum(1)[0])
    pos=z[y].reshape(n,m)
    neg=z[~y].reshape(n,-1)
    delta=pos.mean(1)-neg.mean(1)
    rank=np.mean((pos[:,:,None]>neg[:,None,:])+.5*(pos[:,:,None]==neg[:,None,:]),axis=(1,2))
    assert m*6==t.shape[1]
    profile=b.mean((0,1))
    # Check every physical overlap, including tails shorter than four samples.
    # Permute the rows first. Truth clocks only order these integrity comparisons.
    ix=np.random.default_rng([638,i,v]).permutation(len(wave))
    u=wave[ix];on=t.ravel()[ix]
    links=physical(on,wave.shape[1]+3)
    count=0;bad=0
    for j,l,gap in links:
        diff=u[j,gap:]!=u[l,:-gap]
        bad+=int(diff.sum());count+=len(diff)
    assert not bad
    rec=dict(person=i,visit=v,commands=n,test=y.size,sd_epoch=wave.std(1).mean(),
        constant=(np.ptp(wave,axis=-1)==0).sum(),overlaps=len(links),compared=count,errors=bad,
        effect=delta.mean(),auc=rank.mean())
    for a,c in [('all',profile),('pos',b[y].mean(0)),('neg',b[~y].mean(0))]:
        for j,item in enumerate(c):rec[a+str(j)]=item-c.mean()
    return rec


def signal():
    signature()
    tests=[];profiles=[]
    for s in ('eye','won'):
        inventory(s)
        u=pd.DataFrame([inspect(j) for j in files(s)if j[1]!=PILOT[s]])
        u.to_csv(OUT/(s+'_pz.csv'),index=False)
        d=u.groupby('person').mean()
        lock=common(d[['all'+str(j)for j in range(12)]].values,638)
        for j in range(12):
            profiles.append(dict(study=s,ms_start=50*j,
                **{k:d[k+str(j)].mean()for k in ['all','pos','neg']}))
        tests.append(dict(study=s,commands=u.commands.sum(),flashes=u.test.sum(),
            constant=u.constant.sum(),within_epoch_sd=d.sd_epoch.mean(),auc=d.auc.mean(),
            overlaps=u.overlaps.sum(),samples=u.compared.sum(),mismatches=u.errors.sum(),
            **assess(d.effect.to_numpy(),638),**lock))
    v=pd.DataFrame(tests)
    v['holm']=holm(v.p_sign)
    print(v.round(6).to_string(index=False))
    tab(638,'pz',v);tab(638,'traces',profiles)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for arg in sys.argv[1:]:{'signal':signal,'check':check}[arg]()
