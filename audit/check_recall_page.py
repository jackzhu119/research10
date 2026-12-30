"""Cross-check the integer JS envelope in the offline quota calculator."""
import os,sys,shutil,zipfile,itertools
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from quota_check import bounds
from quota_source import seal,group,DATASETS,QUOTA,COUNTS

base=Path(os.environ['SHM'])
dest=base/'ui30';dest.mkdir(exist_ok=True)
if sys.argv[1]=='draft':
    html=(Path(__file__).parent/'kit/Recall.html').read_text(encoding='utf-8')
else:
    with zipfile.ZipFile(base/'deliver'/(sys.argv[1]+'.zip'))as z:
        html=z.read('Recall.html').decode()
        assert b'id="rest"'in z.read('Start.html')and 'href="Start.html#rest"'in html
def tests():
    for n in range(2,9):
        for c in itertools.combinations_with_replacement(range(n+1),3):
            for r in range(1,n):yield 'small',[n-r,r,*np.diff([0,*c,n]).tolist()]
    rng=np.random.default_rng(653)
    for _ in range(3000):
        n=int(rng.integers(2,600))
        x=int(rng.integers(1,n))
        q=rng.multinomial(n,rng.dirichlet(np.ones(4)))
        yield 'random',[x,n-x,*q.tolist()]
    seal()
    for ds in DATASETS:
        for k in group(ds):
            with np.load(QUOTA/(k+'.npz'))as z:r=z['totals'].tolist()
            with np.load(COUNTS/(k+'.npz'))as z:
                for t in z['counts']:yield 'reference',r+t.ravel().tolist()

with sync_playwright()as s:
    browser=s.chromium.launch(headless=True,executable_path=shutil.which('chromium'),args=['--disable-background-networking'])
    c=browser.new_context(offline=True,viewport={'width':1320,'height':970})
    p=c.new_page()
    errors=[];requests=[]
    p.on('pageerror',lambda x:errors.append(str(x)[:120]))
    p.on('request',lambda x:requests.append(x.url.split(':',1)[0]))
    p.set_content(html)
    assert p.locator('#headline').inner_text()=='能确认差距缩小'
    assert [a.inner_text()for a in p.locator('.metric strong').all()]==['+34.00','+12.00','+22.00','−11.00 至 +11.00']
    p.screenshot(path=dest/'recall.png')
    p.locator('#uneven').click()
    assert p.locator('#headline').inner_text()=='差距变化无法确定'
    for w in [375,768,900,1350]:
        p.set_viewport_size({'width':w,'height':1250})
        assert p.evaluate('()=>document.body.scrollWidth<=document.documentElement.clientWidth')
        if w==375:p.screenshot(path=dest/'recallmobile.png')
    for s in ['00','2','1.0','-7','+5','','<b>']:
        p.locator('#l').fill(s)
        assert p.locator('#results').is_hidden()and p.locator('#metrics').text_content()==''
    p.locator('#even').click()
    assert p.locator('#results').is_visible()
    vals=list(tests())
    from collections import Counter
    print(Counter(k for k,_ in vals),flush=True)
    for start in range(0,len(vals),250):
        batch=[v for _,v in vals[start:start+250]]
        answers=p.evaluate('(list)=>list.map(v=>range(v).map(s=>s.map(String)))',batch)
        for v,r in zip(batch,answers):
            a=bounds(v[0],v[1],[v[2:4],v[4:]])
            for (lo,hi,den),expected in zip(r,a.values()):
                assert int(lo)/int(den)==expected['low']and int(hi)/int(den)==expected['high']
    assert not requests and not errors,(requests,errors)
    print('All exact extrema match. Input validation and offline rendering passed.')
    browser.close()
