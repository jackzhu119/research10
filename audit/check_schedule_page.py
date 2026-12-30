"""Offline tests for the independent browser implementation on synthetic inputs."""
import os,tempfile,sys,zipfile,shutil
from pathlib import Path
from playwright.sync_api import sync_playwright
import numpy as np
from counter_schedule import evaluate
from position_plan import check_plan

base=Path(os.environ['SHM'])
dest=base/'ui30';dest.mkdir(exist_ok=True)
with zipfile.ZipFile(base/'deliver'/(sys.argv[1]+'.zip'))as z:
    html=z.read('Schedule.html').decode()
    assert b'id="support"'in z.read('Start.html')and 'href="Start.html#support"'in html
with tempfile.TemporaryDirectory(dir=base)as temp,sync_playwright()as pw:
    browser=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium'),args=['--disable-background-networking'])
    c=browser.new_context(offline=True,viewport={'width':1320,'height':950},accept_downloads=True)
    p=c.new_page()
    err=[];connections=[]
    p.on('pageerror',lambda e:err.append(str(e)[:200]))
    p.on('request',lambda x:connections.append(x.url.split(':',1)[0]))
    p.on('console',lambda m:err.append(m.text[:160])if m.type=='error'else None)
    p.set_content(html)
    assert not err,err
    def grab():
        assert p.locator('#download').is_enabled(),p.locator('#status').inner_text()
        txt=p.locator('#planned').text_content()
        return np.array([s.split()for s in txt.strip().splitlines()])
    def emit(a):
        return '\n'.join(' '.join(row)for row in a)
    def bychar(a):
        return np.array([[list(v)for v in line]for line in a])
    def measure(a,b,char=False):
        stats=evaluate(bychar(a)if char else a,bychar(b)if char else b)
        stats2=check_plan(bychar(a)if char else a,bychar(b)if char else b)
        floor=p.locator('#floor').inner_text()
        goal=stats2['balanced_hits'];lower=stats2['global_hits']
        assert f"保持均衡时最少可猜中 {goal} / {a.size}"in floor
        assert f"最少可猜中 {lower} / {a.size}"in floor
        rows=p.locator('#matrix tr').all()
        assert len(rows)==(5 if char else 3)
        assert abs(float(rows[2].locator('td').nth(3).inner_text().rstrip('%'))/100-goal/a.size)<.000051
        for j,k in enumerate(['information','support','oracle','information','oracle'][:len(rows)]):
            before,after= ('original','balanced')if j<3 else ('character_before','character_after')
            for idx,name in enumerate((before,after),1):
                value=float(rows[j].locator('td').nth(idx).inner_text().split(' ')[0].rstrip('%'))
                if k!='information':value/=100
                assert abs(value-stats[name][k])<.000051
    def width():
        assert p.evaluate('()=>document.body.scrollWidth<=document.documentElement.clientWidth')
    width()
    p.screenshot(path=dest/'schedule.png')
    x=np.array([r.split()for r in p.locator('#data').input_value().splitlines()])
    measure(x,grab())
    p.locator('#word').click()
    x=np.array([r.split()for r in p.locator('#data').input_value().splitlines()])
    b=grab()
    measure(x,b,True)
    with p.expect_download(timeout=8000)as down:p.locator('#download').click()
    download=down.value
    assert download.suggested_filename=='Plan.txt'
    loc=Path(temp)/'Plan.txt'
    download.save_as(loc)
    assert loc.read_text(encoding='utf-8')==emit(b)+'\n'
    for w in (375,768,900,1350):
        p.set_viewport_size({'width':w,'height':1100})
        width()
        if w==375:
            p.evaluate('()=>scrollTo(0,0)')
            p.screenshot(path=dest/'schedule_mobile.png')
    for x in ['only','AA B\nBB CC','A B C\nD E','', 'AA BB\n\nBB CC']:
        p.locator('#data').fill(x)
        assert p.locator('#download').is_disabled()
        p.locator('#generate').click()
        assert p.locator('#download').is_disabled()
        assert p.locator('#planned').inner_text()==''
    p.locator('#sample').click()
    rng=np.random.default_rng(649)
    fixed=[(2,1,1),(3,2,1),(3,3,5),(54,28,36),(11,10,16),(15,30,4),(52,36,36),(30,30,36)]
    m=0
    for n,l,k in fixed+[(rng.integers(2,24),rng.integers(2,26),rng.integers(2,40))for _ in range(27)]:
        x=np.array([['K'+str(int(i))for i in row]for row in rng.integers(k,size=(n,l))])
        p.locator('#data').fill(emit(x))
        assert p.locator('#download').is_disabled()
        p.locator('#generate').click()
        measure(x,grab())
        m+=1
    # Verify each actual quota table in JS with anonymous integer IDs.
    # No test answers or resulting tables are stored in the kit.
    actual=0
    for f in sorted((base/'s649schedule').glob('*.npz')):
        with np.load(f)as z:d=z['items']
        arrays=[d]+([d.reshape(len(d),-1)]if d.ndim==3 else [])
        for block in arrays:
            i=np.unique(block.reshape(len(d)*block.shape[1],-1),axis=0,return_inverse=True)[1]
            x=np.array([['Q'+str(int(l))for l in row]for row in i.reshape(block.shape[:2])])
            p.locator('#data').fill(emit(x))
            p.locator('#generate').click()
            measure(x,grab())
            actual+=1
    assert actual==27
    p.locator('#data').fill('右 左 👋\n☀ 右 ☀\n右 ☀ 左')
    p.locator('#generate').click()
    assert sorted(grab()[0])==sorted(['右','左','👋'])
    p.locator('#data').fill('<b> a\nb </b>')
    p.locator('#generate').click()
    assert p.locator('#planned b').count()==0 and '<b>'in p.locator('#planned').inner_text()
    assert not err,err
    assert all(k=='blob'for k in connections),connections
    print('Verified both examples, Unicode, literal text, invalidation, %d synthetic and 27 masked reference designs and downloaded Plan.txt. No network calls.'%m)
    browser.close()
