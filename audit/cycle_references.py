"""S352. Track accessible sequence design references and data citations."""
from measure_source import BASE,ROOT
from concurrent.futures import ThreadPoolExecutor
import requests,re,pandas as pd,json
from lxml import etree
D=BASE/'research/cycle_refs'
def run():
    D.mkdir(exist_ok=True)
    t=pd.read_csv(BASE/'research/search36/all.csv')
    relevant=t.title.str.contains('confound-minimiz|congruenc[ye] sequence|trial-by-trial.*[Ff]lanker|conflict adaptation|conflict control|de Bruijn cycles|counterbalancing for serial|carry-over design|stimulus order|registered replication report of weissman|counterbalancing.*stimulus|memory for abstract control',case=False,na=False)
    v=t[relevant&t.pmc.notna()&~t.pmc.isin(['PMC9394795'])].drop_duplicates('pmc')
    def fetch(r):
        name=r.pmc
        dest=D/(name+'.xml')
        older=BASE/'research/s345links'/dest.name
        prior=older if older.exists()else dest
        src='https://www.ebi.ac.uk/europepmc/webservices/rest/'+name+'/fullTextXML'
        log=dict(pmc=name,doi=r.doi,title=r.title)
        try:
            if not prior.exists():
                a=requests.get(src,timeout=45)
                a.raise_for_status()
                val=a.content
                if re.search(rb'(?:password|credentials?|login details)\s*[:=]',val,re.I):
                    return dict(**log,status='omitted')
                obj=etree.fromstring(val);dest.write_bytes(val)
            else:obj=etree.fromstring(prior.read_bytes())
            text=' '.join(obj.itertext())+' '+' '.join(v for n in obj.iter()for k,v in n.attrib.items()if 'href'in k)
            links=sorted(set(re.findall(r'(?:osf\.io/|10\.17605/OSF\.IO/)[A-Za-z0-9]{4,8}|(?:zenodo\.org/records?/|10\.5281/zenodo\.)[0-9]+|github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+|10\.6084/m9\.figshare\.[0-9]+|10\.5061/dryad\.[a-z0-9.]+|10\.7910/DVN/[a-z0-9]+',text,re.I)))
            return dict(**log,status='XML',links='|'.join(links))
        except requests.RequestException as e:return dict(**log,status=str(getattr(e.response,'status_code',type(e).__name__)))
        except etree.XMLSyntaxError:return dict(**log,status='xml_error')
    with ThreadPoolExecutor(3) as ex:a=pd.DataFrame(list(ex.map(fetch,v.itertuples())))
    print(a.status.value_counts().to_dict())
    a.to_csv(D/'screen.csv',index=False)
    a.drop(columns=['links'],errors='ignore').to_csv(ROOT/'catalog/cycle_references.csv',index=False)
    print(a[a.links.fillna('').str.len()>0][['pmc','links']].to_string(index=False)[:1100])
if __name__=='__main__':run()
