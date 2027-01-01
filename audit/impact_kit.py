"""Build a self-contained Chinese offline tool plus study tables and tested Python APIs."""
import argparse,ast,csv,hashlib,json,re,sys,zipfile,shutil,tempfile
from pathlib import Path
import numpy as np
from first_order import ROOT,BASE
from count_ledger import Ledger
from count_selection import compare
from protocol_review import HEAD
from bipolar_choice import choose

KIT=ROOT/'audit/impactkit'
DEST=BASE/'deliver'
CORE='quiet_risk quiet_pilot protocol_review count_selection portable_masks directional_margin precision_cache refinement bipolar_choice reserve_site command_gain fold_counterbalance'.split()
CORE+='deadline_review failure_tradeoff shared_frame assignment_audit return_risk waveform_groups tree_units choice_ladder command_review absent_choice gaze_grid review_alignment role_transport evidence_rotation stop_clock stop_bonus stop_curve continuation grid_identity dry_code cyclic_history fresh_schedule context_centroid context_factor prior_device prefix_credit prefix_symmetry suffix_replay'.split()
SKIP={'numpy','scipy','sklearn','mne'}
BAD=re.compile(r'/workspace/|/dev/shm/|/tmp/|drive\.google\.com|docs\.google|file://|X-Amz-|access_token=|/home/agent/|\.googleusercontent\.com',re.I)
DENY=set('i person person_id id participant subject trial key start path code uri source_id filename file'.split())
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def get(n,key):
    with (ROOT/f'results/S{n}/{key}.csv').open()as f:
        return list(csv.DictReader(f))


def fixture():
    """Synthetic data deliberately illustrating misleading count priority."""
    rng=np.random.default_rng(730)
    a=[];b=[]
    B=12;R=5;n=12;k=2
    for i in range(B):
        targets={int(v)for v in rng.choice(n,2,replace=False)}
        for j in range(R):
            for t,q in enumerate(rng.permutation(n)):
                y=int(q in targets)
                a.append([y,0,int(rng.integers(5)),i*R+j,i,q,0,i*2000+(j*12+t)*25])
    rows=np.array(a,int)
    y,_,f,c,*_=rows.T
    d=Ledger(y,f,c,n,k)
    noise=rng.normal(size=len(y))
    A=.7*y+noise
    B=.15*y+noise+d.q*500
    result=compare(y,f,c,n,k,A,B)
    assert result['ordinary']['second_weight']==1
    assert result['matched']['second_weight']==result['estimate']['second_weight']==0
    def events(score):
        return HEAD+'\n'+''.join(','.join(map(str,[r[0],float(v),*r[2:]]))+'\n'for r,v in zip(a,score))
    c=['person,phase,position,target,first,eeg']
    for i in range(1,9):
        for j,target in enumerate([1,0,3,2,1,3,0,2]):
            first=(i+2*j)%4
            eeg=int((j+i)%5!=0)
            c.append(f'{i},0,{j},{target},{first},{eeg}')
    quota=['person,fold,q0,q1,q2,q3']+[f'{i+1},{i//4},1,1,1,1'for i in range(8)]
    record=['person,fold,t0,t1,t2,t3']+[','.join(map(str,[i+1,i,*[(i+q)%4 for q in range(4)]]))for i in range(8)]
    return dict(a=events(A),b=events(B),quota='\n'.join(quota)+'\n',record='\n'.join(record)+'\n',command='\n'.join(c)+'\n')


def arrays(folder):
    rng=np.random.default_rng(732)
    n=720
    y=np.tile([1,1]+[0]*10,n//12)
    x=rng.normal(size=(n,5,12))
    x[y==1,1,5]+=1.08;x[y==1,3,6]+=.72;x[y==1,0,5]-=.55
    c=np.arange(n)//60;names=np.array(['FZ','CZ','P3','PZ','P4'])
    np.savez_compressed(folder/'Sites.npz',x=x,y=y,command=c,sites=names)
    edges,v,_=choose(x,y,c,seed=725)
    t='site1,site2,auc\n'+''.join(f'{names[i]},{names[j]},{score:.16g}\n'for (i,j),score in zip(edges,v.mean(0)))
    labels=np.tile([0,1],30)
    names=np.array(['FC1','FC2','C3','CZ','C4','CP1','CP2'])
    hist=rng.normal(size=(60,7,80));hist[labels==1,2]*=1.28;hist[labels==0,4]*=1.35
    m=np.array([[1,1,0,1,1,1,1],[1,1,0,0,1,1,1]],bool)
    np.savez_compressed(folder/'History.npz',x=hist,y=labels,sites=names,masks=m)
    np.savez_compressed(folder/'Retained.npz',x=rng.normal(size=(12,6,80)),sites=names[m[0]])
    return t


def browser(top):
    example=fixture()
    example['deadline']="case,display,original,alternative,intent,issued\n1,1100/0011,1|0|0|0,0.5|0.5|0|0,1,1\n2,1100/0011,0|0|0.5|0.5,0.5|0.5|0|0,1,4\n3,1100/0011,1|0|0|0,1|0|0|0,1,1\n4,1100/0011,0.5|0.5|0|0,0.5|0.5|0|0,2,2\n5,1100/1010,0|0|1|0,0|1|0|0,-,2\n6,-,0.25|0.25|0.25|0.25,-,-,-\n"
    (top/'Examples/Replay.csv').write_text(example['deadline'])
    example['site']=arrays(top/'Examples')
    for k,file in zip(('a','b','command','site','quota','record'),('ModelA','ModelB','Commands','Sites','Quota','Records')):
        (top/'Examples'/(file+'.csv')).write_text(example[k])
    commands=[dict(panel=r['panel'],rule=r['rule'],n=int(r['n']),commands=int(r['commands']),
                   **{k:float(r[k])for k in ['reference','eeg','mean','lo','hi','holm']})for r in get(728,'primary')]
    assert len(commands)==14
    pilot=[dict(panel=r['panel'],n=int(r['n']),**{k:float(r[k])for k in ['mean','donor_lo','donor_hi','holm']})
        for r in get(720,'primary')if r['model']=='joint']
    source={r['head']:r for r in get(703,'models')if r['head']==r['stream']}
    source['mdm']=next(r for r in get(685,'curves')if r['route']=='raw')
    curves={k:{t:float(v[t])for t in ['training','left','right','slope']}for k,v in source.items()}
    data=json.dumps(dict(commands=commands,pilot=pilot,examples=example,curves=curves),
                    allow_nan=False,ensure_ascii=True,separators=(',',':'))
    assert '<'not in data
    assert get(708,'seal')[0]['javascript_sha256']==SHA(KIT/'Audit.js')
    assert get(729,'code')[0]['sha256']==SHA(KIT/'Command.js')
    assert get(736,'code')[0]['sha256']==SHA(KIT/'Cue.js')
    assert get('791QA','software')[0]['js']==SHA(KIT/'Deadline.js')
    assert get('791QA','software')[0]['python']==SHA(ROOT/'src/deadline_review.py')
    body=(KIT/'Start.html').read_text()
    for token,name in dict(CSS='Style.css',SPLIT='Audit.js',COMMAND='Command.js',
                           CUE='Cue.js',DEADLINE='Deadline.js',REVIEW='Review.js',PORTAL='Portal.js').items():
        assert body.count('@@'+token+'@@')==1
        body=body.replace('@@'+token+'@@',(KIT/name).read_text())
    body=body.replace('@@DATA@@',data)
    assert '@@'not in body
    (top/'Start.html').write_text(body)
    # Standalone JS implementations for headless tests.
    for name in ['Audit.js','Command.js','Cue.js','Review.js','Deadline.js']:
        shutil.copyfile(KIT/name,top/'audit'/'impactkit'/name)


def imports(p):
    deps=set()
    for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node,ast.ImportFrom):deps.add(node.module.split('.')[0])
        if isinstance(node,ast.Import):deps.update(a.name.split('.')[0]for a in node.names)
    return deps-sys.stdlib_module_names-SKIP


def collect(top):
    for name in ['Examples','Tools','Checks','Results','Protocols','Sources','audit/impactkit']:
        (top/name).mkdir(parents=True)
    for name in ['Run.py','Verify.py','Guide.txt']:
        shutil.copyfile(KIT/name,top/name)
    (top/'requirements.txt').write_text('numpy>=1.26\nscipy>=1.12\nscikit-learn>=1.4\nmne==1.11.0\n')
    needed=set(CORE);done=set()
    while needed-done:
        name=sorted(needed-done)[0]
        p=ROOT/f'src/{name}.py'
        needed.update(imports(p));done.add(name)
        shutil.copyfile(p,top/'Tools'/p.name)
    for name in sorted(needed):
        p=ROOT/f'tests/test_{name}.py'
        if p.exists()and imports(p)<=needed:
            shutil.copyfile(p,top/'Checks'/p.name)
    shutil.copyfile(ROOT/'catalog/impact_datasets.csv',top/'Sources/Datasets.csv')
    for name in ['impact_scope.tsv','final_prior.tsv','primary_checks.csv','impact_screen.csv','conditional_methods.csv']:
        shutil.copyfile(ROOT/'catalog'/name,top/'Sources'/name)
    for n in [376,378,475,480,530,552,648,649,651,*range(654,794)]:
        for p in sorted((ROOT/'results').glob(f'S{n}*/*.csv')):
            if n==376 and p.stem!='coverage':continue
            if n==378 and p.stem not in ('commands','paired'):continue
            if n==475 and p.stem not in ('primary','accuracy'):continue
            if n==530 and p.stem not in ('auc','coverage'):continue
            if n==552 and p.stem not in ('tests','access'):continue
            if n==648 and p.stem not in ('raw','coverage','position'):continue
            with p.open()as f:
                r=csv.DictReader(f)
                forbidden=set(r.fieldnames)&DENY
                if n==670 and p.stem=='software':forbidden.discard('file')
                if n==752 and p.stem=='comparison':forbidden.discard('start') # start method
                assert not forbidden,(p,forbidden)
                rows=list(r)
                assert rows,p
            q=top/'Results'/p.parent.name/p.name
            q.parent.mkdir(exist_ok=True)
            if n==724 and p.stem=='coverage':
                # Omit the single pilot's row from the download.
                with q.open('w',newline='')as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]))
                    w.writeheader();w.writerows(row for row in rows if row['pilot']=='0')
            else:shutil.copyfile(p,q)
        for p in sorted((ROOT/'protocols').glob(f'S{n}*.json')):
            json.loads(p.read_text())
            shutil.copyfile(p,top/'Protocols'/p.name)
    browser(top)
    for p in top.rglob('*'):
        if p.is_file():
            assert p.name.isascii()and not p.is_symlink()
            if p.suffix=='.npz':
                assert p.parent.name=='Examples'
                with np.load(p,allow_pickle=False)as z:
                    for key in z.files:assert z[key].dtype.kind in 'Uifbu'
            else:assert not BAD.search(p.read_text()),p
    return len(needed)


def create(report=None):
    DEST.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=BASE)as d:
        top=Path(d)/'Impact';top.mkdir()
        modules=collect(top)
        if report is not None:
            assert report.name=='Report.html' and not report.is_symlink()
            text=report.read_text(encoding='utf-8')
            assert not BAD.search(text) and 'id="records"' in text
            shutil.copyfile(report,top/report.name)
        files=sorted(p for p in top.rglob('*')if p.is_file())
        manifest=top/'SHA256.txt'
        manifest.write_text(''.join(SHA(p)+'  '+p.relative_to(top).as_posix()+'\n'for p in files))
        out=DEST/'Impact.zip'
        with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as pkg:
            for f in [manifest]+files:
                obj=zipfile.ZipInfo('Impact/'+f.relative_to(top).as_posix(),(2027,1,1,0,0,0))
                obj.external_attr=0o100644<<16
                pkg.writestr(obj,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
        with zipfile.ZipFile(out)as z:
            assert z.testzip()is None and len(z.namelist())==len(set(z.namelist()))==len(files)+1
        print('files',len(files)+1,'modules',modules,'size',out.stat().st_size,'sha256',SHA(out))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report',type=Path,help='Include the separate private Report.html in this copy')
    create(ap.parse_args().report)
