"""Check digests, numerical fixtures and portable unit tests (offline)."""
import sys,json,hashlib,tempfile,csv,unittest,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def checks():
    rows=(ROOT/'SHA256.txt').read_text(encoding='utf8').splitlines()
    for row in rows:
        expected,path=row.split('  ',1)
        p=ROOT/path
        if (not p.resolve().is_relative_to(ROOT)or not p.is_file()or
              hashlib.sha256(p.read_bytes()).hexdigest()!=expected):
            raise ValueError('File changed or missing: '+path)
    print('Verified',len(rows),'files')


def examples():
    import numpy as np
    import Run
    from protocol_review import forecast,parse
    q=ROOT/'Examples'
    d=Run.replay(q/'Replay.csv')['summary']
    assert (d['cases'],d['paired'],d['changes'],d['hidden'],d['intent_gain'])==(6,5,3,2,0)
    pred=forecast(12,5,12,2,5)
    assert pred['wholeBlock']==[15,15,10,10,10]and pred['exposed']==10
    assert abs(pred['rows']['minimum'][1]-47/72)<1e-12
    z=Run.command(q/'Commands.csv',4)
    assert z['rule']=='position'and z['test_people']==4 and z['baseline']==1
    assert Run.quiet('1110111011')['first_to_check']=='left'
    choice=Run.bipolar(q/'Sites.npz')
    assert choice['pairs']==10 and len(choice['options']['protected'])>=1
    with tempfile.TemporaryDirectory()as folder:
        d=Path(folder);out=d/'Grouped.csv'
        k=d/'Assigned.csv'
        z=Run.layout(q/'Quota.csv',k)
        assert z['gap']==0 and Run.layout(k)['reflected_credit']==.25
        assert Run.layout(q/'Records.csv')['reflected_credit']==1.
        try:Run.layout(q/'Records.csv',d/'Changed.csv')
        except ValueError:pass
        else:raise AssertionError('Existing orders must be read-only')
        a=Run.audit(q/'ModelA.csv',12,2,100,q/'ModelB.csv',out)
        assert a['before']['forced']>0 and a['after']['covered']==a['after']['forced']==a['after']['touch']==0
        assert parse(Run.read(out))['score']is None
        assert a['selection']['ordinary']['second_weight']==1
        assert a['selection']['matched']['second_weight']==a['selection']['estimate']['second_weight']==0
        for name in ['tangent','csp']:
            p=d/(name+'.npz')
            Run.compile_mask(q/'History.npz',p,name)
            z=Run.score(q/'Retained.npz',p)
            assert z['checked']==12
    print('Synthetic examples passed')


def evidence():
    report=ROOT/'Report.html'
    if report.exists():
        text=report.read_text(encoding='utf-8')
        rows=json.loads(text.split('id="records">',1)[1].split('</script>',1)[0])
        assert rows and set(re.findall('data-key="([^"]+)"',text))==set(rows)
        for name,values in rows.items():
            assert re.fullmatch(r'S[0-9]+[A-Z]*/[a-z0-9_]+[.]csv',name),name
            with (ROOT/'Results'/name).open(encoding='utf-8-sig',newline='')as f:
                assert list(csv.reader(f))==values,name
        print('Embedded report tables matched',len(rows))
    def read(n,key):
        with (ROOT/'Results'/('S'+str(n))/(key+'.csv')).open(encoding='utf-8')as f:
            return list(csv.DictReader(f))
    x=read(728,'primary')
    y=[r for r in x if float(r['reference'])==1.]
    assert (len(x),len(y),sum(int(t['commands'])for t in y))==(14,9,3148)
    assert sum(int(r['commands'])for r in x)==4499
    assert sum(int(r['commands'])for r in read(729,'implementation'))==9542
    a=read(720,'primary')
    assert sum(int(t['n'])for t in a if t['model']=='joint')==349
    assert [r['panel']for r in a if r['model']=='joint'and float(r['holm'])<.05]==['WBCIC_2C']
    assert [r['panel']for r in read(730,'primary')if float(r['holm'])<.05]==['Lee']
    assert sum(int(v['commands'])for v in read(793,'loss')if v['budget']=='half')==6312
    assert len(read(792,'primary'))==4
    assert sum(int(v['tested'])for v in read('791QA','deadline'))==23832
    z=read(722,'validation')
    assert sum(int(t['fits'])for t in z)==379200 and sum(int(t['credit_changes'])for t in z)==0
    assert sum(int(r['commands'])for r in read(723,'primary'))==6666
    assert read(724,'controls')[0]['units']=='1884'
    assert len(read(731,'globally_balanced'))==60
    assert len(read(732,'actual'))==70
    assert sum(int(r['linear_programs'])for r in read(731,'linear_programs'))==6430
    assert sum(int(r['scalar_checks'])for r in read(733,'expectations'))==126800
    assert read(736,'code')[0]['generations']=='74'
    print('Aggregate evidence passed')


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    checks()
    evidence()
    examples()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'Checks'))
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():sys.exit(1)
    print('OK. No private participant data required.')
