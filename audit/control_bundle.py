"""Build one portable, private verification kit with no individual EEG or labels."""
import hashlib
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import zipfile
import pandas as pd

from first_order import BASE,ROOT
from whole_input import folder,TAGS
from control_verify import controls


SOURCES={
    'Audit.zip':'ab949abd9ac3d0569ff707114cc9c637bdd87ef2097a416b04a16365e6ffada2',
    'Replay.zip':'b139b5864be6e732a0f9ff16fbb4ece361bacdb8da0f0d715089be381121733c'
}
BASELINE={476:['clock','disjoint'],477:['real','reflected']}
TABLES=['primary','accuracy','checks','effects']
MORE=['waveforms','frozen','precision','strict_signs']


def overview():
    out=[]
    for tag in TAGS:
        row={'tag':tag,'unit':'participant','endpoint':'stored_pair' if tag in ['PC','VR'] else 'command'}
        for stage in [477,476]:
            q=pd.read_csv(ROOT/f'results/S{stage}/accuracy.csv')
            for arm in BASELINE[stage]:
                for model in ['neural','explicit','hidden']:
                    z,=q[(q.tag==tag)&(q.arm==arm)&(q.model==model)].itertuples()
                    row.update(people=z.people,decisions=z.n,candidates=z.k)
                    row[arm+'_'+model]=z.estimate
        out.append(row)
    return pd.DataFrame(out).to_csv(index=False,float_format='%.12g').encode()


def fields():
    labels=[
        ('Overview.csv','One row per condition. All accuracy columns are rates between 0 and 1.'),
        ('LCD','Lee four-choice LCD tasks. Bootstrap stratified by DL, EL and TV.'),
        ('BS','Lee six-choice comparison. No gain expected simply from temporal recoverability.'),
        ('PC / VR','Cattan stored pairs of group codes in two sessions of the same 20 participants. No physical-symbol accuracy.'),
        ('neural','Fixed real-trained EEGNet on independently averaged candidates. Clean stimulus routing retained.'),
        ('explicit','Same neural logits combined with first stimulus identity for Lee or internal and terminal intervals for Cattan.'),
        ('hidden','Same neural logits combined with measured overlap of shuffled epochs. No explicit onset times.'),
        ('real','Real inputs. Original order-free groups of 12 for the PC and VR overlap measurement.'),
        ('reflected','Repeat reflection within each code. This reversible diagnostic preserves each code mean.'),
        ('clock','Entire waveform replaced by Gaussian noise cut at the actual sample onsets. No repetition boundaries for the detector.'),
        ('disjoint','Same Gaussian bank, no sample sharing. The explicit comparator still receives the actual design.'),
        ('S476','Clock minus disjoint for the complete hidden model. Average 16 draws within each participant.'),
        ('S477','Real minus reflected for the complete hidden model. See precision.csv for exact inverse checks.'),
        ('whole','Overlap on one shuffled bag without any grouping. Equivalent to hidden for S476.'),
        ('Audit/Decisions.csv','The columns auxiliary_only, eeg_only and combined describe the three separate readouts. Rates for AUC and accuracy must not be pooled.'),
        ('Controls','Two-sided sign tests over people. Separate four-test Holm families. Intervals condition on fitted models. Repeated measurements are not independent studies.'),
        ('Verify.py','Run python Verify.py in the extracted folder with Python 3.10 or later and NumPy 1.24 or later.')
    ]
    return pd.DataFrame(labels,columns=['key','meaning']).to_csv(index=False).encode()


def build(path):
    entries={}
    for name,h in SOURCES.items():
        p=BASE/'deliver'/'readback'/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        with zipfile.ZipFile(p)as z:
            for v in z.namelist():
                entries[p.stem+'/'+v]=z.read(v)
    assert entries['Audit/Decisions.csv']==entries['Replay/Decisions.csv']
    entries['Verify.py']=(ROOT/'audit/control_verify.py').read_bytes()
    entries['Overview.csv']=overview()
    entries['Fields.csv']=fields()
    entries['requirements.txt']=b'numpy>=1.24\n'
    for stage in (476,477):
        for tag in TAGS:
            src=folder(stage==477)/'histograms'/(tag+'.npz')
            entries[f'Controls/S{stage}/{tag}.npz']=src.read_bytes()
        for table in TABLES+(MORE if stage==477 else []):
            entries[f'Controls/S{stage}/{table}.csv']=(ROOT/f'results/S{stage}/{table}.csv').read_bytes()
        entries[f'Controls/S{stage}/protocol.json']=(ROOT/f'protocols/S{stage}.json').read_bytes()
    entries['Controls/S477/precision.json']=(ROOT/'protocols/S477_precision.json').read_bytes()
    for name in ['paired_waveform','exact_reflection']:
        entries['Controls/'+name+'.py']=(ROOT/'src'/(name+'.py')).read_bytes()
        entries['Controls/test_'+name+'.py']=(ROOT/'tests'/('test_'+name+'.py')).read_bytes()
    entries['Replay/outcome_replay.csv']=(ROOT/'results/S475/outcome_replay.csv').read_bytes()
    entries['SHA256.txt']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(entries.items())).encode()
    with zipfile.ZipFile(path,'w') as z:
        for k,v in sorted(entries.items()):
            info=zipfile.ZipInfo(k,(2026,12,27,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,v)


def verify(path):
    with zipfile.ZipFile(path)as z, tempfile.TemporaryDirectory(dir=BASE)as temp:
        names=z.namelist()
        assert z.testzip()is None and len(set(names))==len(names)
        assert all(not Path(p).is_absolute()and '..'not in Path(p).parts and p.isascii()for p in names)
        z.extractall(temp)
        root=Path(temp)
        assert set(names)=={'SHA256.txt',*(q.split('  ',1)[1] for q in (root/'SHA256.txt').read_text().splitlines())}
        assert (root/'Overview.csv').read_bytes()==overview()
        assert (root/'Fields.csv').read_bytes()==fields()
        assert (root/'Verify.py').read_bytes()==(ROOT/'audit/control_verify.py').read_bytes()
        clean={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','R10'))and k not in ['SHM','BASE']}
        p=subprocess.run([sys.executable,'-E','-s','-B','Verify.py'],cwd=root,env=clean,capture_output=True,text=True)
        if p.returncode:raise RuntimeError(p.stderr[-1400:])
        print(p.stdout.strip(),flush=True)
        print(p.stderr.strip().splitlines()[-3:],flush=True)
        assert 'Ran 6 tests' in p.stderr and 'Ran 18 tests'in p.stderr
        assert len(controls(root))==8
        print(len(names),path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    mode,p=sys.argv[1:]
    if not __debug__:raise RuntimeError('enable assertions')
    assert mode in ('build','verify')
    if mode=='build':build(Path(p))
    verify(Path(p))
