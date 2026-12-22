"""S218. Acquire only the 126 E-Prime acquisition logs and cross-check list structure."""
import sys,json,re,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from eye_releases import RELEASE,HOST,ROOT,DOI,object_row,save,retrieve,fetch

def acquire(base,n=6):
    selected=[]
    for st,(ds,ver,h) in RELEASE.items():
        prefix=HOST+ds+'/'+ver+'/'
        raw=fetch(prefix+'manifest.json',base/'research/nemar'/ds/'manifest.json')
        assert hashlib.sha256(raw).hexdigest()==h
        parent=base/'ocular'/('Log'+st)
        src=json.loads(raw)
        a,=[q for q in src if q['path']=='sourcedata/sourcedata_provenance.json']
        target=object_row(a,prefix,parent.name,DOI,'CC0')
        retrieve((base/'ocular',target))
        proof=json.loads((parent/target['file']).read_text())
        assert proof['license']=='CC0' and proof['doi']==DOI
        lookup={'sourcedata/'+i['file']:i for i in proof['files']}
        v=[a for a in src if re.fullmatch('sourcedata/S[0-9]+/Sess[0-9]+/'+st+'[0-9]+(?:bis)?_eprime.txt',a['path'])]
        assert len(v)==63
        rows=[object_row(i,prefix,parent.name,DOI,'CC0') for i in v]
        with ThreadPoolExecutor(n) as pool:b=list(pool.map(retrieve,[(base/'ocular',i)for i in rows]))
        for i in b:
            a=lookup[i['file']]
            assert a['bytes']==i['bytes'] and a['sha256']==i['sha256']
        selected.extend(b)
    path=ROOT/'catalog/source_EyeLists.csv'
    if path.exists():pd.testing.assert_frame_equal(pd.DataFrame(selected),pd.read_csv(path))
    else:save(path,selected)
    print(len(selected),len({a['sha256'] for a in selected}),sum(i['bytes'] for i in selected))
    return selected

def read(text):
    out=[]
    for s in text.split('*** LogFrame Start ***')[1:]:
        frame=s.split('*** LogFrame End ***',1)[0]
        fields=dict((k.strip(),v.strip()) for k,v in (a.split(':',1) for a in frame.splitlines() if ':' in a))
        if fields.get('Running')!='TrialList':continue
        row={k:int(fields[k])for k in ['TrialList','TrialList.Cycle','TrialList.Sample','TrialCount','Stimulus.OnsetTime','Stimulus.OnsetToOnsetTime','randomTime']}
        if fields['Image'].lower() not in ['right.png','left.png']:raise ValueError('Unknown hand')
        out.append(dict(**row,side=int(fields['Image'].lower()=='right.png')))
    return pd.DataFrame(out)

def audit(base,rows,private):
    private.mkdir(parents=True,exist_ok=True)
    out=[];perms=[]
    for rec in rows:
        st=rec['dataset'][-2:]
        f=base/'ocular'/rec['dataset']/rec['file']
        p=int(f.parent.parent.name[1:]);d=int(f.parent.name[4:])
        stem=f'{st}-{p:02}-{d}'
        x=read(f.read_text(encoding='utf-16'))
        with np.load(base/'s216'/(stem+'.npz')) as a:z=dict(a)
        idx=x.TrialList.to_numpy()
        image=x.side.to_numpy()
        np.testing.assert_array_equal(x.TrialCount,np.arange(1,41))
        np.testing.assert_array_equal(x['TrialList.Sample'],x.TrialCount)
        cycle=x['TrialList.Cycle'].to_numpy()
        np.testing.assert_array_equal(cycle,np.arange(40)//10+1)
        np.testing.assert_array_equal(np.sort(idx.reshape(4,10),axis=1),np.tile(np.arange(1,11),(4,1)))
        np.testing.assert_array_equal(image,1-idx%2)
        extra=40-len(z['y'])
        assert extra==int(stem=='ME-04-1')
        np.testing.assert_array_equal(z['y'],image[extra:])
        np.testing.assert_array_equal(z['image'],image[:40-extra])
        onset=x['Stimulus.OnsetTime'].to_numpy()
        duration=x['Stimulus.OnsetToOnsetTime'].to_numpy()
        drift=onset[extra:]-z['cue']
        dif=duration[extra:]-z['duration']
        for b,w in enumerate(idx.reshape(4,10)):
            perms.append(dict(task=st,person=p,day=d,cycle=b+1,permutation='-'.join(map(str,w)),signs=''.join(map(str,(1-w%2)))))
        out.append(dict(task=st,person=p,day=d,logged=len(x),aligned=len(z['y']),extra=extra,
             span=int(np.ptp(drift)),max_step=int(np.max(abs(np.diff(drift)))),median_step=float(np.median(abs(np.diff(drift)))),
             max_duration_error=int(max(abs(dif))),duration_exact=int(sum(dif==0))))
        np.savez_compressed(private/(stem+'.npz'),index=idx,cycle=cycle,side=image,relative=onset-onset[0],
             duration=duration,random_ms=x.randomTime.to_numpy(),extra=extra)
    a=pd.DataFrame(out);b=pd.DataFrame(perms)
    a.to_csv(private/'clocks.csv',index=False);b.to_csv(private/'lists.csv',index=False)
    return a,b

def report(a,b,output):
    output.mkdir(exist_ok=True,parents=True);s=[]
    for st,q in a.groupby('task'):
        v=b.loc[b.task==st]
        s.append(dict(task=st,sessions=len(q),logged=q.logged.sum(),matched=q.aligned.sum(),unrecorded=q.extra.sum(),
             lists=len(v),unique_permutations=v.permutation.nunique(),distinct_sides=v.signs.nunique(),
             median_onset_span_ms=q.span.median(),max_onset_span_ms=q.span.max(),
             max_adjacent_step_error_ms=q.max_step.max(),max_duration_error_ms=q.max_duration_error.max()))
    tab=pd.DataFrame(s);tab.to_csv(output/'lists.csv',index=False);print(tab.to_string(index=False))
    print(a.nlargest(4,'max_step').to_string(index=False))
if __name__=='__main__':
    root=Path(sys.argv[1]);report(*audit(root,acquire(root),root/'s218lists'),Path(sys.argv[2]))
