"""S614. Compare a public trigger table's data and frozen physiological contrasts.
No hand-classifier output is referenced in this module.
"""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import hashlib,json,re,sys
import numpy as np
import pandas as pd
import zipfile
from quiet_panel import M
from tess_features import prepared,record,Parts,BASE,ROOT,tab,save
from tess_gdf import FS
from rest_sources import causal
from rest_compare import assess,holm

OUT=BASE/'s614phys'
NAMES='C3 FC1 FC5 CP1 CP5 C4 FC2 FC6 CP2 CP6'.split()
BANDS={'mu':(8.,12.),'beta':(13.,30.)}


def blob(v):return hashlib.sha1(b'blob '+str(len(v)).encode()+b'\x00'+v).hexdigest()


def compare_course():
    tree=json.loads((M/'hw_tree.json').read_text())
    assert tree['sha']=='ed9429ffd14b26c391ae363a9cd767af6bc1e40b' and not tree['truncated']
    sheet=next(q for q in tree['tree']if q['path']=='BCI_HW1_spatial_filtering.pdf')
    assert sheet['sha']==blob((M/'course.pdf').read_bytes())=='cbd6329df13e21c83ee5ce96d3471453a5033401'
    docs=[e for e in tree['tree']if e['path'].startswith('MI_data_scripts/')and
                 e['path'].endswith(('.log','.gdf','_probabilities_log.txt'))]
    assert len(docs)==12
    targets=set(e['size']for e in docs)
    found=[]
    with zipfile.ZipFile(Parts(1))as z:
        files=z.infolist()
        manifest={j:blob(z.read(e))for j,e in enumerate(files)if e.file_size in targets}
        for e in docs:
            tail=re.search(r's\d+_r\d+_\d{4}_\d\d_\d\d_\d{6}.*$',e['path'])[0]
            clock=[j for j,t in enumerate(files)if t.filename.endswith(tail)]
            same_name=[j for j,t in enumerate(files)if t.filename.split('/')[-1]==e['path'].split('/')[-1]]
            exact=[j for j,k in manifest.items()if k==e['sha']]
            found.append(dict(type=e['path'].rsplit('.',1)[-1],clock_candidates=len(clock),entire_basename=len(same_name),
               bytes=e['size'],verified=int(len(exact)==1 and exact[0] in clock),exact_count=len(exact),
               same_size=int(any(files[j].file_size==e['size']for j in clock)),
               matching_entry=exact[0]if len(exact)==1 else -1,hash=e['sha']))
    f=pd.DataFrame(found)
    OUT.mkdir(exist_ok=True)
    f.to_csv(OUT/'course_match.csv',index=False)
    out=f.groupby('type').agg(files=('bytes','count'),bytes=('bytes','sum'),clock=('clock_candidates','sum'),
      basename_exact=('entire_basename','sum'),size_match=('same_size','sum'),
      byte_match=('verified','sum'),manifest_matches=('exact_count','sum')).reset_index()
    tab(614,'documents',out)
    print(out.to_string(index=False),flush=True)


def make(r):
    a,x,names,t,c=record(r.d,r.j)
    assert a['sha256']==r.sha256 and all(names.count(k)==1 for k in NAMES)
    ch=[names.index(k)for k in NAMES]
    y=x[:,ch].transpose(1,0,2).reshape(2,5,-1).astype(float)
    lap=y[:,0]-y[:,1:].mean(1)
    v=causal(lap,FS,(1.,40.))
    if r.d==1 and r.kind=='online':
        ix=int(r.start_ordinal)
        t,c=t[ix:],c[ix:]
    trigger=np.flatnonzero(np.isin(c,[769,770]))
    first=np.flatnonzero(np.isin(c,[7691,7701]))
    prior=np.flatnonzero(c==768)
    stop=np.flatnonzero(np.isin(c,[7692,7693,7694,7702,7703,7704]))
    assert len(trigger)==len(first)==len(prior)==len(stop)>0
    baseline=t[trigger]-2*FS;onset=t[trigger];start=t[first]
    assert np.array_equal(c[first]//10,c[trigger])
    support=(t[prior]<onset)&(onset<start)&(start<t[stop])
    if not support.all():
        # A native offline record contains a start marker 575 samples
        # before the cue it would have to follow. Do not invent a time.
        assert r.kind=='offline' and not r.ordered and (r.d,r.j) in [(1,90),(3,6)]
        if r.d==1:assert np.array_equal((start-onset)[~support],[-575])
        print('Excluded an invalid offline time order',r.d,(start-onset)[~support],flush=True)
        trigger,prior,stop,baseline,onset,start=[a[support] for a in
               (trigger,prior,stop,baseline,onset,start)]
    assert baseline.min()>=0
    phases=dict(cue=(onset,FS))
    if r.kind=='offline':
        phases['late']=(start+FS*2,FS*2)
        assert (t[stop]>=start+4*FS).all()
    else:
        assert (start>=onset+FS).all()or (r.d==1 and r.cut_cue==1)
        phases['execution']=(start,FS)
    data=dict(code=c[trigger],fixation=t[prior],cue_tick=onset,execution_tick=start,end_tick=t[stop])
    rows=[]
    for label,hz in BANDS.items():
        z=causal(v,FS,hz)
        def power(ix,n):
            w=z[:,ix[:,None]+np.arange(n)].var(2)
            assert np.isfinite(w).all()and (w>0).all()
            return np.log(w[0])-np.log(w[1])
        before=power(baseline,2*FS)
        data['baseline_'+label]=before
        for k,(tick,n)in phases.items():
            during=power(tick,n)
            data[k+'_'+label]=during
            for j in range(len(trigger)):
                rows.append(dict(code=r.code,d=r.d,person=r.person,kind=r.kind,day=r.day,phase=k,band=label,
                         trial=j,trigger=int(c[trigger[j]]),before=before[j],during=during[j],
                         difference=during[j]-before[j],after_stop=int(t[stop[j]]<tick[j]+n),
                         fixation_difference=int(t[prior[j]]-baseline[j])))
    save(OUT/f'd{r.d}'/(r.code+'.npz'),**data)
    return rows


def build(d):
    w=prepared(d)
    blocks=w[((w.kind=='offline')&(d!=2))|((w.kind=='online')&w.eligible)]
    with ProcessPoolExecutor(2)as ex:
        records=list(ex.map(make,[SimpleNamespace(**v)for v in blocks.to_dict(orient='records')]))
    q=pd.DataFrame([line for rows in records for line in rows])
    q.to_csv(OUT/f'energy{d}.csv',index=False)
    print('complete',d,len(blocks),q.person.nunique(),len(q),flush=True)


def effect(d):
    a=pd.read_csv(OUT/f'energy{d}.csv')
    reports=[];inputs=[]
    returnees=set(prepared(2).query('kind=="online"').person)
    matched=pd.read_csv(OUT/'course_match.csv')
    z=prepared(1)
    exercise=set(z[z.j.isin(matched.matching_entry)&(z.kind=='online')].person)
    for (kind,phase,band),g in a.groupby(['kind','phase','band']):
        inputs.append(dict(arm=d,kind=kind,phase=phase,band=band,runs=g.code.nunique(),n=g.person.nunique(),
             trials=len(g),ending_early=g.after_stop.sum(),clock_min=g.fixation_difference.min(),
             clock_max=g.fixation_difference.max()))
        for sample,w in [('all',g),('no_returnees',g[~g.person.isin(returnees)]),
                         ('no_exercise_or_returnees',g[~g.person.isin(exercise|returnees)])]:
            if not len(w)or(d!=1 and sample!="all"):continue
            for field in ['difference','before','during']:
                k=w.groupby(['person','trigger'])[field].mean().unstack()
                assert np.isfinite(k[[769,770]]).all().all()
                reports.append(dict(arm=d,kind=kind,phase=phase,band=band,sample=sample,metric=field,
                        **assess((k[770]-k[769]).values,614)))
    tab(614,'events'+str(d),inputs)
    t=pd.DataFrame(reports)
    tab(614,'lateral'+str(d),t)
    p=t[(t.metric=='difference')&(t['sample']=='all')&
        (((t.kind=='offline')&(t.phase=='late'))|((t.kind=='online')&(t.phase=='cue')))].copy()
    assert len(p)==(2 if d==2 else 4)
    p['holm']=holm(p.p_sign.values)
    tab(614,'primary'+str(d),p)
    print(p[['kind','phase','band','n','mean','lo','hi','better','worse','holm']].round(5).to_string(index=False))


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='course':compare_course()
        elif cmd.startswith('build'):build(int(cmd[-1]))
        else:effect(int(cmd[-1]))
