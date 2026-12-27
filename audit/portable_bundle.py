"""Rebuild and independently smoke-test a small NumPy-only offline audit kit.
Only synthetic examples, selected aggregate checks, tests and source files.
"""
import csv,hashlib,io,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
import numpy as np
from first_order import BASE,ROOT
from sequence_audit import experiment
from bci_audit import replay
from paired_choices import example

FILES=['bci_audit.py','conditional_choices.py','sequence_audit.py','paired_choices.py']
TESTS=['test_bci_audit.py','test_paired_choices.py','test_conditional_choices.py']
CHECKS={
    'Order':{376:'coverage exceptions',378:'commands paired',394:'accuracy paired',
             446:'coverage filenames matched_auc matched_primary repeat script_integrity training_lengths training_prefix format_sensitivity',
             451:'primary',454:'primary bi2014b_responses bi2015b_responses',
             460:'bi2014b_primary bi2015b_primary',461:'bi2014b_primary bi2015b_primary',
             468:'bi2015b_identity pulse_audit',473:'primary accuracy changes allocation allocation_scores'},
    'Overlap':{462:'primary accuracy checks',463:'accuracy primary',464:'engineered ordinary',
             465:'primary accuracy',466:'primary accuracy decisions',467:'stability',469:'primary accuracy',
             470:'real grouping constraints',471:'technical held verification lee sources',
             472:'primary accuracy seeds replay cyclic',474:'primary parity diagnostics',
             475:'primary accuracy changes checks replay held_integrity'}}
DEST=BASE/'deliver'/'Audit.zip'
def decisions():
    """One three-arm row per *matched* comparison. Do not pool reused recipients."""
    out=[]
    def row(stage,table,**where):
        with (ROOT/'results'/('S%d'%stage)/(table+'.csv')).open()as f:
            r,=[a for a in csv.DictReader(f)if all(a[k]==str(v)for k,v in where.items())]
        return r
    def append(stage,task,unit,n,groups,k,base,scope,mech,arm,delta):
        e,c,j=(float(v['estimate'])for v in arm)
        assert abs(j-e-float(delta['estimate']))<1e-9
        out.append(dict(stage=stage,task=task,unit=unit,units=n,decisions=groups,
             endpoint='within_12_AUC'if not k else ('stored_pair_accuracy'if k==36 else 'command_accuracy'),
             candidates=k or '',base_model=base,evaluation=scope,auxiliary=mech,
             auxiliary_only=c,eeg_only=e,combined=j,combined_minus_eeg=delta['estimate'],
             conditional_ci025=delta['ci025'],conditional_ci975=delta['ci975']))
    L=dict(g='LCD',passes=10)
    append(378,'Lee_LCD','participant',60,1796,4,'OAS','58_personal_2_other_calibrations','order',
           [row(378,'commands',**L,model=v)for v in ['eeg','order','joint']],
           row(378,'paired',**L,contrast='joint_minus_eeg'))
    for dev in ['LCD','BS','PC','VR']:
        a=[row(462,'accuracy',tag=dev,model=v)for v in ['eeg','schedule_real','joint_real']]
        append(462,'Lee_'+dev if dev in ['LCD','BS']else 'Cattan_'+dev,'participant',
               a[0]['people'],a[0]['n'],int(a[0]['k']),'OAS','person_held','overlap',a,
               row(462,'primary',tag=dev,contrast='gain'))
    for dev in ['PC','VR']:
        for name,only,combined in [('intervals_with_stop','clock12','joint12'),('overlap','hidden','joint_hidden')]:
            a=[row(466,'accuracy',device=dev,model=v)for v in ['svm',only,combined]]
            append(466,'Cattan_'+dev,'participant',20,240,36,'xDAWN_SVM','person_held',name,a,
                   row(466,'primary',device=dev,left=combined,right='svm'))
    for name in ['explicit','hidden']:
        a=[row(469,'accuracy',observer='partner',metric='auc',method=v)
           for v in ['erp',name+'_only',name+'_joint']]
        append(469,'BI2014b_partner','pair',18,724,0,'BI2015a_OAS','pair_held',name,a,
            row(469,'primary',observer='partner',metric='auc',contrast=name))
    for dev in ['LCD','BS','PC','VR']:
        lee=dev in ['LCD','BS']
        for mode in ['explicit','hidden']:
            a=[row(475,'accuracy',tag=dev,model=v)for v in ['eeg',mode,'joint_'+mode]]
            scope='overlap'if mode=='hidden'else ('first_id'if lee else 'intervals_with_stop')
            append(475,('Lee_'if lee else 'Cattan_')+dev,'participant',a[0]['people'],a[0]['n'],
                int(a[0]['k']),'EEGNet_8_2','person_held',scope,a,
                row(475,'primary',tag=dev,left='joint_'+mode,right='eeg'))
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(out)
    return f.getvalue().encode()

def npz(**kw):
    b=io.BytesIO()
    np.savez_compressed(b,**kw)
    return b.getvalue()

def demo():
    rng=np.random.default_rng(470)
    data=experiment(470,36,4,passes=3,scheme='coupled',jitter=0,alpha=1.)
    p=rng.random(data.order.shape).argsort(1)
    ticks=np.take_along_axis(data.ticks,p,axis=1)
    route=np.eye(4)[np.take_along_axis(data.order,p,axis=1)].astype('uint8')
    epoch=np.stack([replay(t,160,1,rng)for t in ticks])
    return npz(epoch=epoch,route=route,target=data.cue,person=data.family,ticks=ticks,
               eeg=np.zeros_like(ticks,float),context=(ticks==0).astype(float))

def build(path,examples_only=False):
    z={k:(ROOT/'src'/k).read_bytes()for k in FILES}
    z['verify.py']=(ROOT/'audit'/'check_portable.py').read_bytes()
    for k in TESTS:
        v=(ROOT/'tests'/k).read_text()
        v=v.replace("sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))\n",'')
        z[k]=v.encode('utf-8')
    z['requirements.txt']=b'numpy>=1.24\n'
    z['Example.npz']=demo()
    z['Paired.npz']=npz(**example())
    z['Examples.json']=json.dumps(dict(synthetic=True,python='3.10+',packages=['numpy'],
        input_schema='python bci_audit.py --help',commands=['python verify.py','python bci_audit.py Example.npz',
        'python conditional_choices.py','python paired_choices.py Paired.npz','python -m unittest discover'],
        expected=dict(example_hidden=1.0,paired_difference_joint=(1.+1/900)/2),
        examples_are_research_data=False,includes_person_level_records=False),indent=2).encode()
    if not examples_only:
        z['Decisions.csv']=decisions()
        for section,stages in CHECKS.items():
            for stage,tables in stages.items():
                for key in tables.split():
                    name='S%d/%s.csv'%(stage,key)
                    data=(ROOT/'results'/name).read_bytes()
                    rows=list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
                    assert rows and not set(rows[0]).intersection(['person','subject','file','url','path','source_path','drive_id'])
                    assert b'/workspace/'not in data and b'/dev/shm/'not in data
                    z[section+'/'+name]=data
    z['SHA256.txt']=''.join(hashlib.sha256(data).hexdigest()+'  '+name+'\n' for name,data in sorted(z.items())).encode()
    path.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path,'w')as out:
        for name,v in sorted(z.items()):
            entry=zipfile.ZipInfo(name,(2026,12,27,0,0,0))
            entry.compress_type=zipfile.ZIP_DEFLATED
            entry.external_attr=0o100644<<16
            out.writestr(entry,v)
    return path

def verify(path):
    with tempfile.TemporaryDirectory(dir=BASE)as folder,zipfile.ZipFile(path)as z:
        a=Path(folder)
        assert z.testzip()is None and len(z.namelist())==len(set(z.namelist()))
        for name in z.namelist():
            t=Path(name)
            assert not t.is_absolute()and '..'not in t.parts and name.isascii()
        z.extractall(a)
        hashes={h[1]:h[0] for h in [s.split('  ',1) for s in (a/'SHA256.txt').read_text().splitlines()]}
        assert set(hashes)==set(z.namelist())-{'SHA256.txt'}
        for name,h in hashes.items():assert hashlib.sha256((a/name).read_bytes()).hexdigest()==h
        env={k:v for k,v in os.environ.items()if not k.startswith(('R10','PYTHON'))and k not in ['SHM','BASE']}
        def run(*args):
            p=subprocess.run([sys.executable,'-E','-s','-B',*args],cwd=a,env=env,capture_output=True,text=True)
            if p.returncode:raise RuntimeError(p.stderr[-1000:])
            return p
        print(json.loads(run('verify.py').stdout))
        test=run('-m','unittest','discover')
        assert 'OK'in test.stderr
        d=json.loads(run('bci_audit.py','Example.npz').stdout)
        for key in ['hidden','first','clock_noise']:assert d[key]['unit_mean']==1
        v=json.loads(run('bci_audit.py').stdout)['synthetic_only']
        assert v['crossed']['hidden']['unit_mean']==.25
        q=json.loads(run('conditional_choices.py').stdout)
        assert q['crossed_correct']['hit']==1
        b=json.loads(run('paired_choices.py','Paired.npz').stdout)
        assert abs(b['difference']['joint']-(1+1/900)/2)<1.e-12
        print(path.name,len(hashes)+1,'members',path.stat().st_size,'bytes',hashlib.sha256(path.read_bytes()).hexdigest())
        print(test.stderr.strip().splitlines()[-3:], 'all examples passed')
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='build':verify(build(DEST))
    elif cmd=='test':verify(build(DEST.with_name('Examples.zip'),True))
    elif cmd=='verify':verify(Path(sys.argv[2]))
    else:raise ValueError('build, test or verify')
