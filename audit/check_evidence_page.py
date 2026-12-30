"""No network. Test the local kit, including every synthetic keyboard choice."""
import sys,zipfile,shutil,hashlib,tempfile,json,os
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from role_exposure import solve

BASE=Path(os.environ['SHM'])
FILE=BASE/'deliver'/(sys.argv[1]+'.zip')
folder=BASE/'ui30'
folder.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=BASE)as tmp,sync_playwright()as worker:
    top=Path(tmp)
    with zipfile.ZipFile(FILE)as z:
        assert z.testzip()is None
        z.extractall(top)
    pagefile=(top/'Start.html').resolve()
    chrom=worker.chromium.launch(headless=True,executable_path=shutil.which('chromium'),args=['--disable-background-networking'])
    c=chrom.new_context(viewport={'width':1320,'height':890},device_scale_factor=1,offline=True)
    page=c.new_page()
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)[:250]))
    page.on('console',lambda m:errors.append(m.text[:250])if m.type=='error'else None)
    page.set_content(pagefile.read_text(encoding='utf-8'),wait_until='load')
    assert page.locator('#keys button').count()==36
    assert page.locator('#board option').count()==40
    assert page.locator('#slots .slot').count()==18
    links=page.locator('a').evaluate_all('as=>as.map(a=>a.getAttribute("href"))')
    for s in links:
        if s.startswith('#'):assert page.locator(s).count()==1
        elif s.startswith('https://doi.org/'):pass
        else:assert (top/s).resolve().is_relative_to(top)and(top/s).is_file(),s
    def width():
        sizes=page.evaluate('()=>[document.documentElement.clientWidth,document.body.scrollWidth]')
        assert sizes[0]==sizes[1],sizes
    width()
    page.screenshot(path=folder/'overview.png')
    page.evaluate("()=>document.getElementById('support').scrollIntoView({behavior:'instant'})")
    assert page.locator('#support table').count()==2
    page.screenshot(path=folder/'matched.png')
    assert page.locator('#support a[href="Schedule.html"]').count()==1
    page.evaluate("()=>document.getElementById('keyboard').scrollIntoView({behavior:'instant'})")
    page.screenshot(path=folder/'lab.png')
    if sys.argv[1]!='Preview':
        assert page.locator('#rest a[href="Recall.html"]').count()==1
        assert page.locator('#rest table').count()>=7
        for j,f in [(0,'forecast'),(1,'quota')]:
            page.evaluate('''(n)=>document.querySelectorAll('#rest article')[n].scrollIntoView({behavior:'instant'})''',j)
            page.screenshot(path=folder/(f+'.png'))
        for sector in ['rest','loss']:
            page.evaluate("""(id)=>document.querySelector('#'+id+' article:last-of-type').scrollIntoView({behavior:'instant'})""",sector)
            page.screenshot(path=folder/(sector+'.png'))
        assert page.locator('#rest table').count()>=3
        assert page.locator('#loss table').count()>=2
    page.locator('#fix').click()
    assert page.locator('#distinct').inner_text()=='36 / 36'
    page.locator('#block').click()
    assert page.locator('#forced').inner_text()=='0 / 18'
    assert page.locator('#fold').is_disabled()
    page.locator('#row').click()
    page.locator('#src').click()
    for size in (375,768,900,1350):
        page.set_viewport_size({'width':size,'height':850})
        width()
        if size==375:
            page.evaluate("()=>window.scrollTo({top:0,behavior:'instant'})")
            page.screenshot(path=folder/'mobile.png')
    vals=page.evaluate("""()=>{
        let data=[];
        for(let b=0;b<40;b++){
          $('board').value=b;
          for(let mode of [false,true]){
            fixed=mode;
            for(let key of keys){
              target=key;
              for(let part=0;part<6;part++){
                $('fold').value=part%5;
                blocked=part===5;update();
                let pred=Array.from($('slots').children).map(el=>el.lastChild.textContent).join('');
                data.push([$('distinct').textContent,$('candidates').textContent,$('forced').textContent,pred]);
              }
            }
          }
        }
        return data
    }""")
    assert len(vals)==40*2*36*6
    pos=0;fold=np.array([0,4,1,2,2,3,2,0,4,0,3,1,4,0,1,1,2,3])
    for f in sorted((top/'Layouts').glob('*.npz')):
        with np.load(f)as z:
            for mode in ('source','edits'):
                a=z[mode];n=len(np.unique(a.T,axis=0))
                for j in range(36):
                    for b in range(6):
                        visible=fold!=b if b<5 else np.zeros(18,bool)
                        q,r=solve(a,visible,a[visible,j])
                        pred=''.join('?'if t<0 else str(t)for t in q)
                        ans=[f'{n} / 36',str(len(r)),f'{np.sum((q>=0)&~visible)} / {np.sum(~visible)}',pred]
                        assert ans==vals[pos],(pos,ans,vals[pos])
                        pos+=1
    assert not errors,errors
    print('validated states',pos,'active links',len(links),'viewport widths 375 768 900 1320 1350')
    print('sha256',hashlib.sha256(FILE.read_bytes()).hexdigest())
    chrom.close()
