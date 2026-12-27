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
             465:'primary',466:'primary accuracy decisions',467:'stability',469:'primary accuracy',
             470:'real grouping constraints',471:'technical held verification lee sources',
             472:'primary accuracy seeds replay cyclic',474:'primary parity diagnostics'}}
DEST=BASE/'deliver'/'Audit.zip'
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
    for k in TESTS:
        v=(ROOT/'tests'/k).read_text()
        v=v.replace("sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))\n",'')
        z[k]=v.encode('utf-8')
    z['requirements.txt']=b'numpy>=1.24\n'
    z['Example.npz']=demo()
    z['Paired.npz']=npz(**example())
    z['Examples.json']=json.dumps(dict(synthetic=True,python='3.10+',packages=['numpy'],
        input_schema='python bci_audit.py --help',commands=['python bci_audit.py Example.npz',
        'python conditional_choices.py','python paired_choices.py Paired.npz','python -m unittest discover'],
        expected=dict(example_hidden=1.0,paired_difference_joint=(1.+1/900)/2),
        examples_are_research_data=False,includes_person_level_records=False),indent=2).encode()
    if not examples_only:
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
