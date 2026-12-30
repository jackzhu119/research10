"""Build the verified user-only offline evidence kit, without participant rows."""
import os,hashlib,subprocess,csv,ast,sys,zipfile,tempfile,json,shutil,re
from pathlib import Path
import numpy as np
from first_order import ROOT,BASE

KIT=ROOT/'audit/kit'
CORE='quiet_forecast quota_check position_plan rest_state mi_replay surviving_trial bipolar_centroid pair_discriminant feedback_audit causal_join opportunity vote_audit flash_certificate layout_expectation prefix_votes partition_repair checker_repair rank_guard spatial_speller tie_audit edf_guard bci_audit_cli display_audit fold_expectation role_link role_exposure design_pairs visit_match rank_vote pair_utility command_support counter_schedule'.split()
TABLES={"570":"primary","574":"primary","575":"primary","578":"primary","585":"primary","590":"pair","606":"primary effects","607":"primary effects levels","619":"metrics primary","620":"design primary","621":"audit effects levels primary","622":"prediction","623":"eye_effects eye_invariance primary","624":"won_effects won_invariance won_observed step_effects step_invariance step_observed","625":"effects levels permutation","626":"clock split status","627":"eye_target multiplicity won_target","628":"comparisons primary restrictions","629":"effects primary","630":"effects primary","631":"effects primary","632":"design direct","633":"integrity levels effects primary replication owner","634":"primary replication owner effects levels","635":"schedule byvisit","636":"check expected","637":"comparison counts primary levels","638":"match pz timings traces","639":"primary direction","640":"portability calibration gaps","641":"estimate primary change check","642":"replay sites","643":"primary forward contrasts","644":"access levels primary","645":"primary levels changes"}
SHA=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
DEST=BASE/'deliver'
DEFER=('633','634','635','642','643','646','647')
TABLES.update({'376':'coverage erasure','378':'commands paired','379':'reconstruction','394':'accuracy paired identification'})
TABLES['648']='ordering coverage concentration estimates online position raw'
TABLES['649']='absolute items characters small allocation'
TABLES['647']='primary effects flows'
TABLES['650']='bank primary projection seal'
TABLES['651']='direct solver phases small'
TABLES['652']='primary levels sides early coverage'
TABLES['653']='limits classification recipients recall linked replication small'
TABLES['633']+=' population'
TABLES['646']='primary calibration carry clocks matching schedule'


def collect(top,dev):
    from shutil import copyfile
    for p in ('Tools','Checks','Results','Models','Layouts','Sources','Plan'):
        (top/p).mkdir()
    for f in ('Examples.py','Verify.py','Guide.txt','Schedule.html','Recall.html'):
        copyfile(KIT/f,top/f)
    modules=set(CORE);deps={}
    def imports(f):
        d=set()
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node,ast.ImportFrom):d.add(node.module.split('.')[0])
            if isinstance(node,ast.Import):d.update(a.name.split('.')[0]for a in node.names)
        return d-sys.stdlib_module_names-{'numpy','scipy'}
    while modules!=set(deps):
        for name in sorted(modules-set(deps)):
            p=ROOT/('src/'+name+'.py')
            deps[name]=imports(p)
            copyfile(p,top/'Tools'/p.name)
            modules.update(deps[name])
    for name in sorted(modules):
        p=ROOT/('tests/test_'+name+'.py')
        if p.is_file()and imports(p)<=modules:copyfile(p,top/'Checks'/p.name)
    assert len(modules)==40
    print('core',len(modules),'tests',len(list((top/'Checks').glob('*.py'))))
    for item in ('s650model/model6.npz','s592model/model7.npz','s592model/model14.npz','s611model/bipolar.npz','s628model/moments.npz'):
        p=BASE/item
        assert p.exists()
        with np.load(p,allow_pickle=False)as q:
            assert not set(q)-{'tri','scale','d','channels','names','centers','means','triangle','count'}
            for k in q.files:assert q[k].dtype.kind in 'biufU'
        copyfile(p,top/'Models'/p.name)
    for src in 'forenzo_usage.csv rest_checks.csv method_sources.tsv layout_literature.csv comparator_scope.tsv comparator_use.tsv'.split():
        copyfile(ROOT/'catalog'/src,top/'Sources'/src)
    boards=[]
    for j,p in enumerate(sorted((BASE/'s632sol').glob('*.npz'))):
        with np.load(p,allow_pickle=False)as q:
            assert set(q)=={'source','edits','timing'}
            assert all(t.shape==(18,36)and np.isin(t,[0,1]).all()for t in q.values())
            boards.append([[''.join(map(str,row))for row in q[k]]for k in ('source','edits')])
            assert hashlib.sha256(q['source'].astype('u1').tobytes()).hexdigest()==p.stem
        copyfile(p,top/'Layouts'/f'Board{j+1:02d}.npz')
    assert len(boards)==40
    for num,files in TABLES.items():
        if dev and num in DEFER:continue
        folder=top/'Results'/('S'+num);folder.mkdir()
        for k in files.split():
            f=ROOT/'results'/('S'+num)/(k+'.csv')
            with f.open()as a:
                rec=csv.DictReader(a)
                assert not set(rec.fieldnames)&set('i person person_id id participant subject trial key start path code uri source_id filename file'.split()),f
                assert len(list(rec))>0
            assert not re.search('drive.google.com|/workspace/|/dev/shm/|X-Amz-',f.read_text(),re.I)
            copyfile(f,folder/f.name)
        f=ROOT/'protocols'/('S'+num+'.json')
        if f.exists():
            assert not re.search('drive.google.com|/workspace/|/dev/shm/|X-Amz-',f.read_text(),re.I)
            copyfile(f,top/'Plan'/f.name)
    if dev and not (KIT/'Start.html').is_file():out='<html>test</html>'
    else:
        from evidence_page import render
        out=render(boards,dev)
    (top/'Start.html').write_text(out,encoding='utf-8')


def isolated(top,*cmd):
    env=dict(os.environ)
    for k in ('PYTHONPATH','SHM','BASE','PYTHONSTARTUP'):env.pop(k,None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    w=subprocess.run([sys.executable,'-s','-B',*cmd],cwd=top,env=env,capture_output=True,text=True)
    if w.returncode:
        print(w.stdout[-440:],w.stderr[-2100:])
        raise RuntimeError(cmd)
    return w.stdout,w.stderr


def smoketest(top):
    u,l=isolated(top,'Verify.py')
    print(u[-550:],l[-240:])
    with tempfile.TemporaryDirectory(dir=BASE)as d:
        safe=str(Path(d)/'folds.npz')
        item=isolated(top,'Tools/display_audit.py','Data/Split.npz','--width','600','--out',safe)[0]
        r=json.loads(item)
        assert r['proposed']['forced_mean']==r['proposed']['exposed_rows']==0
        part=isolated(top,'Tools/design_pairs.py','Data/Size.npz')[0]
        assert abs(json.loads(part)['balanced']['auc'][0]-.5)<1.e-12
        model=str(Path(d)/'state.npz')
        a=isolated(top,'Tools/mi_replay.py','prepare','Models/model7.npz','Data/Rest.npz',model,'--rest-ready')
        b=isolated(top,'Tools/mi_replay.py','predict',model,'Data/Fault.npz','--missing','C3')
        assert json.loads(a[0])['ready_for_loss']and len(json.loads(b[0])['hand'])==1
        for n,quiet,extra,count in [(6,'Rest6',['--missing','C3'],1),(7,'Rest',[],29)]:
            state=str(Path(d)/f'pool{n}.npz')
            model=f'Models/model{n}.npz'
            info=json.loads(isolated(top,'Tools/rest_state.py','prepare',model,'Data/'+quiet+'.npz',state,*extra)[0])
            assert info['sites']==n and info['values']==count
            with np.load(state,allow_pickle=False)as obj:assert obj['values'].size==count
            result=json.loads(isolated(top,'Tools/rest_state.py','predict',model,state,'Data/Fault.npz','--missing','C3')[0])
            assert len(result['hand'])==1 and np.isfinite(result['margin']).all()
            if n==7:
                np.testing.assert_allclose(result['margin'],json.loads(b[0])['margin'],atol=1.e-11,rtol=0)
                assert result['hand']==json.loads(b[0])['hand']
        o=json.loads(isolated(top,'Tools/pair_utility.py','Data/Pairs.npz')[0])['parts']['opposite']['change']
        assert o['both']==o['wrong']==.5 and o['signed']==0.
        swap=json.loads(isolated(top,'Tools/command_support.py','Data/Choice.npz')[0])
        assert swap['position']['means']['ballot_excess']==0
        planned=str(Path(d)/'private.npz')
        stats=json.loads(isolated(top,'Tools/counter_schedule.py','Data/Cues.npz','--seed','71','--out',planned)[0])
        assert stats['balanced']['information']==0 and stats['balanced']['max_range']==0
        with np.load(planned)as z:assert z['items'].shape==(8,8)
        protected=str(Path(d)/'assigned.npz')
        design=json.loads(isolated(top,'Tools/position_plan.py','Data/Options.npz','--seed','651','--out',protected)[0])
        assert design['global_hits']==5 and design['balanced_hits']==6 and design['items']==18
        with np.load(protected)as z:assert z.files==['items'] and z['items'].shape==(9,2)
        check=json.loads(isolated(top,'Tools/quota_check.py','Data/Totals.json')[0])
        assert check['absolute_gap_reduction']==dict(low=.22,high=.22,sign='positive')
        assert check['ba_change']==dict(low=-.11,high=.11,sign='undetermined')
        call=json.loads(isolated(top,'Tools/quiet_forecast.py','Models/model6.npz',str(Path(d)/'pool6.npz'))[0])
        assert call['site']=='C3'and call['lower_recall']in ('left','right')
        print('standalone CLI checks passed')


def build(dev):
    DEST.mkdir(exist_ok=True)
    out=DEST/('Preview.zip'if dev else'Evidence.zip')
    with tempfile.TemporaryDirectory(dir=BASE)as tag:
        top=Path(tag)
        collect(top,dev)
        isolated(top,'Examples.py','--export','Data')
        files=sorted(f for f in top.rglob('*')if f.is_file())
        (top/'SHA256SUMS').write_text(''.join(SHA(f)+'  '+f.relative_to(top).as_posix()+'\n'for f in files))
        with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8)as z:
            for f in [top/'SHA256SUMS',*files]:
                rel=f.relative_to(top).as_posix()
                assert re.fullmatch('[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*',rel)and '..'not in rel
                z.writestr(zipfile.ZipInfo(rel,(2026,12,30,0,0,0)),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
    with tempfile.TemporaryDirectory(dir=BASE)as td,zipfile.ZipFile(out)as z:
        assert z.testzip()is None and len(z.namelist())==len(set(z.namelist()))
        z.extractall(td)
        smoketest(Path(td))
        # Damaged content must be detected before loading examples.
        f=Path(td)/'Tools'/'display_audit.py'
        f.write_bytes(f.read_bytes() + b'\n')
        b=subprocess.run([sys.executable,'-I','-B','Verify.py'],cwd=td,capture_output=True,text=True)
        assert b.returncode and 'Hash mismatch' in b.stderr
    print(out.name,len(files)+1,out.stat().st_size,SHA(out),flush=True)


if __name__=='__main__':build('--development'in sys.argv)
