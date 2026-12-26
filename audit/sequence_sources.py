"""S345. Trace public data citations from studies in S34 and S35 searches."""
from measure_source import BASE,ROOT
import pandas as pd
import re,requests
from pathlib import Path
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
D=BASE/'research/s345links'
def choose():
    t=pd.concat([pd.read_csv(BASE/f'research/search{k}/{f}.csv')for k,f in [(34,'all'),(35,'all')]])
    a=t[(t.engine=='epmc')&t.pmc.notna()].drop_duplicates('pmc')
    yes=a.title.str.contains(r'congruency|conflict adaptation|Stroop|congruence|conflict control|flanker|stimulus repetition|feature integration',case=False,na=False)
    no=a.title.str.contains(r'suicide|parkinson|clinical|children|childhood|disorder|addiction|depression|patholog|patient|obsess|illness|impaired|schizo|disease|deficit|adolescent|autism|aging|epilepsy',case=False,na=False)
    return a[yes&~no].reset_index(drop=True)
def article(r):
    p=D/(r.pmc+'.xml')
    log=dict(pmc=r.pmc,doi=r.doi,title=r.title,year=r.year)
    try:
        if not p.exists():
            x=requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/'+r.pmc+'/fullTextXML',timeout=40)
            x.raise_for_status();ET.fromstring(x.content);p.write_bytes(x.content)
        t=ET.fromstring(p.read_bytes())
        body=t.find('body')
        raw=' '.join((body if body is not None else t).itertext())
        ext=' '.join(v for e in t.iter()for k,v in e.attrib.items()if 'href'in k)
        text=raw+' '+ext
        links=sorted(set(re.findall(r'(?:osf\.io/|10\.17605/OSF\.IO/)[A-Za-z0-9]{4,8}|(?:zenodo\.org/records?/|10\.5281/zenodo\.)[0-9]+|github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+|10\.6084/m9\.figshare\.[0-9]+|10\.5061/dryad\.[a-z0-9.]+|10\.7910/DVN/[a-z0-9]+|doi\.org/10\.17[0-9]+/[a-z0-9\-./]+',text,flags=re.I)))
        log.update(status='xml',source_links='|'.join(links),
         multi=len(re.findall(r'(?:four|4|six|6)[ -](?:choice|colors?|colours?|alternative|response|direction)',raw,re.I)),
         mention=len(re.findall('stimulus repetition|feature integration|feature repetition|partial repetition',raw,re.I)))
    except requests.RequestException as e:log.update(status=str(getattr(e.response,'status_code',type(e).__name__)))
    except ET.ParseError:log.update(status='xml_error')
    return log
def run():
    D.mkdir(exist_ok=True)
    a=choose()
    with ThreadPoolExecutor(3)as ex:b=pd.DataFrame(list(ex.map(article,a.itertuples())))
    b.to_csv(D/'metadata.csv',index=False)
    b.drop(columns='source_links').to_csv(ROOT/'catalog/sequence_source_screen.csv',index=False)
    print('sources',b.status.value_counts().to_dict())
    v=b[b.source_links.fillna('').str.len()>0]
    for _,q in v.sort_values(['multi','mention'],ascending=False).iterrows():
        print(q.pmc,int(q.multi),int(q.mention),q.title[:45],q.source_links[:116])
if __name__=='__main__':run()
