"""Targeted title and abstract checks for the sampling result with OpenAlex."""
from pathlib import Path
import json,sys,time
import requests,pandas as pd
queries=[
 '("unbiased estimators" OR "unbiased estimation") AND ("symmetric distributions" OR "symmetric distribution") AND ("functionals" OR "mean" OR "location parameter")',
 '("unbiased estimation" OR "unbiased estimators") AND ("symmetric family" OR "symmetric about" OR "symmetry center")',
 '("U-statistics" OR "unbiased estimation") AND ("degree" OR "powers of the mean") AND "symmetric distributions"',
 '"unbiased estimation" AND ("powers of the mean" OR "power of the mean" OR "powers of a mean")',
 '("unbiasedly estimable" OR "estimability") AND ("functional equation" OR "polynomial") AND ("distribution" OR "nonparametric")',
 '("unbiased estimation" OR "unbiased estimator") AND ("symmetric population" OR "symmetric populations" OR "symmetrically distributed") AND ("moment" OR "polynomial" OR "functions")',
 '("nonparametric unbiased estimation" OR "unbiased estimation of functionals")',
 '("polynomial functional" OR "degree of a functional" OR "polynomial functionals") AND ("unbiased estimation" OR "unbiased estimator")',
 '("unbiased estimation" OR "unbiased estimator") AND ("harmonic polynomial" OR "harmonic polynomials" OR "trace-free tensor")',
 '("unbiased estimation" OR "unbiased estimator") AND ("sign symmetry" OR "central symmetry" OR "centrally symmetric")',
 '("symmetric distributions" OR "symmetric distribution") AND ("unbiased estimation" OR "unbiasedly estimable") AND ("mean" OR "center" OR "moments")',
 '("Fréchet" AND "functional equation") AND ("polynomial" AND "differences")',
 '("superposition" OR "ridge functions") AND ("finite differences" OR "difference operators") AND "polynomial"',
 '("cubic" OR "quintic") AND "estimator" AND ("symmetric errors" OR "symmetric error distribution") AND ("unbiased" OR "robust")',
 '("unbiased estimator" OR "unbiased estimation") AND ("powers of the arithmetic mean" OR "power of expectation" OR "powers of expectation" OR "functions of a mean")']
def read(dst,q,i):
    p=dst/f'oa{i}.json'
    if not p.exists():
        args={'filter':'title_and_abstract.search:'+q,'select':'id,doi,display_name,publication_year,abstract_inverted_index,cited_by_count,authorships','per_page':100}
        r=requests.get('https://api.openalex.org/works',params=args,timeout=45)
        if not r.ok:
            print(i,r.status_code,r.text[:100]);r.raise_for_status()
        p.write_bytes(r.content)
        time.sleep(.6)
    x=json.loads(p.read_text())
    rows=[]
    for w in x['results']:
        if not w.get('display_name'):continue
        a=w.get('abstract_inverted_index')or{}
        rows.append(dict(query=i,title=w['display_name'].strip(),year=w['publication_year'],
           doi=(w.get('doi')or'').removeprefix('https://doi.org/'),oa=w['id'].rsplit('/',1)[-1],
           authors=' '.join((v['author'].get('display_name')or'') for v in w['authorships'][:5]),
           abstract=' '.join(word for j,word in sorted((j,word)for word,pos in a.items() for j in pos))))
    return x['meta']['count'],rows
def run(dst):
    dst.mkdir(exist_ok=True,parents=True)
    rows=[];counts=[];bad=0
    for i,q in enumerate(queries):
        try:
            n,u=read(dst,q,i)
            rows.extend(u);counts.append(dict(q=q,n=n,retained=len(u)))
            bad=0
        except Exception as e:
            counts.append(dict(q=q,error=str(e)[:50]));bad+=1
            if bad>=2:break
    if not rows:raise ValueError('empty')
    a=pd.DataFrame(rows).drop_duplicates('oa')
    a=a[~a.title.str.lower().duplicated()].reset_index(drop=True)
    a.to_csv(dst/'full.csv',index_label='id')
    root=Path(__file__).resolve().parents[1]
    a.drop(columns=['abstract','authors']).to_csv(root/'catalog/estimation_search.csv',index_label='id')
    (root/'protocols/search25.json').write_text(json.dumps(dict(date_utc='2026-12-26',source='OpenAlex',field='title_and_abstract.search',
        limit=100,queries=counts,unique=len(a),purpose='Targeted prior-art and related methods screen only.'),indent=1)+'\n')
    print(len(rows),len(a),[v.get('n')for v in counts])
if __name__=='__main__':run(Path(sys.argv[1]))
