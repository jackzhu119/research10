"""Offline interactive browser tests from a newly extracted artifact."""
from pathlib import Path
import tempfile,shutil,zipfile,sys,os,json,csv
import numpy as np
from playwright.sync_api import sync_playwright,expect
from first_order import BASE
from protocol_review import inspect,parse,forecast
from count_selection import compare
from reserve_site import policy
from bipolar_choice import choose

OUT=BASE/'validation'/'impactcheck'
OUT.mkdir(exist_ok=True,parents=True)


def test_browser(c,top,small):
    p=c.new_page()
    errors=[];network=[]
    p.on('pageerror',lambda exc:errors.append(str(exc)))
    p.on('console',lambda msg:errors.append(msg.text[:180])if msg.type=='error'else None)
    p.on('request',lambda r:network.append(r.url.split(':')[0]))
    p.set_content((top/'Start.html').read_text(),wait_until='load')
    assert not errors,errors
    assert p.locator('.page:visible').count()==1
    assert not p.locator('.error').count(),p.locator('.error').all_inner_texts()
    w='small'if small else'wide'
    p.screenshot(path=str(OUT/f'evidence-{w}.png'))
    def overflow():
        assert p.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1'),p.url
        assert not errors,errors
    overflow()
    assert p.locator('#evidence option').count()==14
    p.select_option('#evidence','pc')
    assert '93.33%'in p.inner_text('#evidence-chart')
    p.select_option('#evidence','vr')
    assert '86.67%'in p.inner_text('#evidence-chart')
    def route(n):
        p.click('nav a[href="#'+n+'"]')
        p.locator('#'+n).wait_for(state='visible')
        overflow()
    def invalid(q):
        assert p.locator('#'+q+'-out .error').count()==1,q
    def download(button,name):
        with p.expect_download()as event:p.click('#'+button)
        d=event.value
        assert d.suggested_filename==name
        return Path(d.path()).read_text()
    def load(k,file):
        p.set_input_files('#'+k,str(top/'Examples'/file))
    route('deadline')
    fixture=(top/'Examples/Replay.csv').read_text()
    assert download('time-template','Replay.csv')==fixture
    assert '三次判决改变' in p.inner_text('#time-out')
    from deadline_review import analyze
    original=analyze(fixture)
    assert p.evaluate('x=>DeadlineAudit.analyze(x)',fixture)==original
    lines=download('time-result','Audit.csv').splitlines()
    assert len(lines)==7
    assert sum(int(r['witness']or 0)for r in csv.DictReader(lines))==3
    assert not any('<'in row for row in lines)
    p.fill('#time-data',fixture+fixture.splitlines()[1]);p.click('#time-go');invalid('time')
    p.fill('#time-data',fixture.replace('0.5','0.8',1));p.click('#time-go');invalid('time')
    p.fill('#time-data',fixture.replace('0011','0A11',1));p.click('#time-go');invalid('time')
    p.fill('#time-data',fixture.replace('0011','0001',1).replace('1,1100','0,1100'));p.click('#time-go');invalid('time')
    p.fill('#time-data',fixture.splitlines()[0]+'\n'+fixture.splitlines()[-1]);p.click('#time-go')
    assert '没有成对' in p.inner_text('#time-out')
    load('time-upload','Replay.csv');expect(p.locator('#time-data')).to_have_value(fixture)
    p.click('#time-go');overflow()
    p.screenshot(path=str(OUT/f'replay-{w}.png'))
    route('prompt')
    original=(top/'Examples/Commands.csv').read_text()
    assert download('cmd-template','Commands.csv')==original
    assert '100.00%'in p.inner_text('#cmd-out')
    p.fill('#cmd-data',original+original.splitlines()[1]+'\n')
    assert p.inner_text('#cmd-out')==''
    p.click('#cmd-go');invalid('cmd')
    load('cmd-upload','Commands.csv')
    expect(p.locator('#cmd-data')).to_have_value(original)
    p.select_option('#reverse','1');p.click('#cmd-go')
    assert '历史同位置众数'in p.inner_text('#cmd-out')
    route('layout')
    p.click('#layout summary')
    assert download('cue-template','Quota.csv')==(top/'Examples/Quota.csv').read_text()
    assert download('record-template','Records.csv')==(top/'Examples/Records.csv').read_text()
    p.click('#layout summary')
    assert p.locator('#cue-build').count()==1
    p.screenshot(path=str(OUT/f'layout-{w}.png'))
    a=download('cue-build','Assigned.csv')
    assert a==download('cue-build','Assigned.csv')
    body=np.array([[int(x)for x in row]for row in list(csv.reader(a.splitlines()))[1:]])
    assert body.shape==(8,6)
    for j in range(2):
        d=body[body[:,1]==j,2:]
        assert np.array_equal(np.sort(d,axis=1),np.tile(np.arange(4),(4,1)))
        assert np.array_equal(np.sort(d,axis=0),np.tile(np.arange(4)[:,None],(1,4)))
    p.click('#cue-record')
    assert '100.00%'in p.inner_text('#cue-out') and p.locator('#cue-build').count()==0
    p.locator('#cue-out').screenshot(path=str(OUT/f'cue-{w}.png'))
    load('cue-upload','Quota.csv')
    expect(p.locator('#cue-data')).to_have_value((top/'Examples/Quota.csv').read_text())
    p.click('#cue-go')
    assert p.locator('#cue-build').is_visible()
    p.fill('#cue-data','person,fold,q0,q1\n1,1,1,1\n2,0,2,2')
    assert p.locator('#cue-build').count()==0
    p.click('#cue-go');invalid('cue')
    p.click('#cue-demo')
    overflow()
    route('design')
    assert '0.65278'in p.inner_text('#plan-out')
    assert p.locator('#plan-out .tape').nth(1).locator('b').all_text_contents()==['15','15','10','10','10']
    p.fill('#k','13');p.click('#plan-go');invalid('plan')
    p.click('#plan-reset')
    for args in [(12,5,12,2,5),(27,3,6,1,5),(16,4,13,2,3),(7,1,2,1,5)]:
        r=p.evaluate('a=>SplitAudit.forecast(...a)',args);g=forecast(*args)
        for name,x in g['rows'].items():np.testing.assert_allclose(r['rows'][name],x,atol=1.e-13,rtol=0)
        np.testing.assert_allclose(r['stratified'],g['stratified'],atol=1.e-13,rtol=0)
    route('fold')
    assert (top/'Examples/ModelA.csv').read_text()==download('event-template','ModelA.csv')
    assert (top/'Examples/ModelB.csv').read_text()==download('other-template','ModelB.csv')
    ra=p.input_value('#event-a');rb=p.input_value('#event-b')
    a=parse(ra);b=parse(rb)
    result=p.evaluate('args=>EvaluatePair(args[0],args[1],12,2,100)',[ra,rb])
    ref=compare(a['truth'],a['fold'],a['cycle'],12,2,a['score'],b['score'])
    for k,v in result.items():
        b0=ref['ordinary'if k=='eeg'else k]
        assert v['weight']==b0['second_weight']
        np.testing.assert_allclose([v['first'],v['second']],b0['auc'],rtol=0,atol=1e-13)
    assert result['eeg']['weight']==1 and result['matched']['weight']==0
    revised=download('repair','Grouped.csv');z=parse(revised)
    assert z['score']is None
    for k in ['cycle','command','run','start','slot','truth']:np.testing.assert_array_equal(z[k],a[k])
    r=inspect(z,12,2,100)
    assert all(r[k]==0 for k in ['splitBlocks','forced','touch','covered'])
    p.locator('#fold-out').screenshot(path=str(OUT/f'fold-{w}.png'))
    lines=rb.splitlines();lines[1],lines[2]=lines[2],lines[1]
    p.fill('#event-b','\n'.join(lines));assert p.locator('#repair').count()==0
    p.click('#fold-go');invalid('fold')
    p.click('#remove-b');p.click('#fold-go')
    assert p.locator('#repair').is_visible()
    p.fill('#event-a',revised);p.click('#fold-go');assert not p.locator('#fold-out .error').count()
    p.fill('#event-a','<script>unsafe()</script>');p.click('#fold-go');invalid('fold')
    p.click('#fold-demo')
    route('quiet')
    assert '左侧提示'in p.inner_text('#quiet-out')
    p.fill('#bits','01'*5);p.click('#quiet-go')
    assert '无方向差异'in p.inner_text('#quiet-out')
    p.select_option('#curve','mdm');p.click('#quiet-go');invalid('quiet')
    p.fill('#bits','1'*20);p.click('#quiet-go')
    assert '246'in p.inner_text('#quiet-out')
    p.fill('#bits','1'*9+'x');p.click('#quiet-go');invalid('quiet')
    p.click('#quiet-demo')
    route('sites')
    tab=download('site-template','Sites.csv')
    assert tab==(top/'Examples/Sites.csv').read_text()
    got=p.evaluate('x=>SiteAudit.parse(x)',tab)['results']
    with np.load(top/'Examples/Sites.npz')as d:
        edges,v,_=choose(d['x'],d['y'],d['command'],seed=725)
        t,ix,u=policy(edges,v.mean(0))
        answer=list(d['sites'][t[u['protected']>0,2]])
    assert sorted(a for r in got for a in r['protect'])==sorted(answer)
    p.fill('#site-data',tab+tab.splitlines()[1]+'\n');p.click('#site-go');invalid('site')
    p.fill('#site-data','site1,site2,auc\nA,B,1\nA,C,1\nB,C,1\n');p.click('#site-go')
    assert p.locator('#anchor option').count()==3
    p.select_option('#anchor','2')
    assert not p.locator('#site-out .error').count()
    p.click('#site-demo')
    route('home')
    assert not network and not errors,(network,errors)
    print(w,'eight pages, layout, offline, numerical, downloads and errors passed')
    p.close()


def main(zipfile_path):
    with tempfile.TemporaryDirectory(dir=OUT)as q:
        with zipfile.ZipFile(zipfile_path)as z:
            assert z.testzip()is None
            z.extractall(q)
        with sync_playwright()as pw:
            b=pw.chromium.launch(headless=True,executable_path=shutil.which('chromium'),
                 args=['--disable-background-networking'])
            for w,h in [(1336,971),(390,844)]:
                c=b.new_context(offline=True,viewport={'width':w,'height':h},accept_downloads=True)
                c.set_default_timeout(6000)
                test_browser(c,Path(q)/'Impact',w<500)
                c.close()
            print('Chromium',b.version)
            b.close()

if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else BASE/'deliver/Impact.zip')
