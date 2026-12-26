"""Verify access to public archives and locate open response matrices."""
import requests,os,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
queries={'mouse':'https://api.figshare.com/v2/articles/6845348',
'nist':'https://www.itl.nist.gov/div898/handbook/mpc/section6/mpc62.htm',
'handbook':'https://www.itl.nist.gov/div898/handbook/datasets/',
'things':'https://api.osf.io/v2/nodes/anp5v/',
'mousePaper':'https://api.crossref.org/works/10.1038/s41586-019-1346-5',
'thingsPaper':'https://api.crossref.org/works/10.1016/j.neuroimage.2022.119754',
'brain':'https://api.brain-map.org/api/v2/data/query.json?criteria=model::OphysExperiment,rma::options[num_rows$eq1]'}
def read(t):
 k,url=t
 root=Path(os.environ['SHM'])/'research/s306source'
 root.mkdir(parents=True,exist_ok=True)
 try:
  file=root/(k+('.html'if k in ('nist','handbook')else '.json'))
  if not file.exists():
   r=requests.get(url,timeout=35);print(k,r.status_code,len(r.content))
   if not r.ok:return
   if file.suffix=='.json':r.json()
   file.write_bytes(r.content)
  if file.suffix=='.html':
   data=file.read_text(errors='replace')
   print(k,re.findall('(?si)<title>(.*?)</title>',data)[:1],[v for v in re.findall('(?i)href="([^"]*)"',data)if any(s in v.lower()for s in ['gage','gauge','file','mpc62'])][:15])
  else:
   q=json.loads(file.read_bytes())
   if k=='mouse':
    print(q.get('title'),q.get('license'),len(q.get('files',[])),[(f['id'],f['name'],f['size'])for f in q.get('files',[])][:13])
    print(q.get('description','')[:520])
   if k=='things':print(q.get('data',{}).get('attributes',{}).get('title'))
   if k.endswith("Paper"):print(q['message'].get('title'))
 except Exception as e:print(type(e).__name__,k)
if __name__=='__main__':
 with ThreadPoolExecutor(4)as pool:list(pool.map(read,queries.items()))
