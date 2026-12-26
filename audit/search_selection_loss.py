"""S363. Check selection, balance and nonsmooth utility in restricted sequences."""
from measure_source import BASE,ROOT
from search_schedule import clean
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests,json

terms=[
 'design for control of selection bias Blackwell Hodges',
 'truncated binomial design selection bias optimal guessing allocation',
 'restricted randomization truncated binomial random allocation rule selection bias Efron',
 'predictability allocation trial design optimal guessing selection bias correct guesses',
 'biased coin randomization probability correct prediction balance treatment assignment',
 'counting with partial feedback complete feedback prediction card guessing Diaconis Graham',
 'optimal selection fixed number observations uniform distribution sequential selection near optimal',
 'sequential selection uniform random variables regret logarithmic correction candidate hiring',
 'multiple secretary problem non regular distributions regret cusp degeneracy',
 'stochastic online allocation degenerate fluid policy regret regularity nondegenerate',
 'generalized allocation entropy optimal guessing dynamic programming constrained random sequences',
 'asymptotic logarithmic regret unknown distributions multisecretary beyond nondegeneracy',
 'certainty equivalent aggregation online allocation nondegeneracy regret continuum',
 'hypergeometric bridge control discrete martingale asymptotic optimal transport',
 'online fair resource allocation allocation proportion fluid re-solving regret',
 'information projection log loss regret sequential prediction hypergeometric prior constrained allocation',
 'unpredictable sequences with finite balance exact unconditional treatment sequences allocation restricted randomization'
]
def search(z):
    i,q,d=z;f=d/f'{i}.json'
    try:
        if not f.exists():
            r=requests.get('https://api.crossref.org/works',params={'query.title':q,'rows':30,
                'select':'title,DOI,abstract,published,author'},timeout=45)
            r.raise_for_status();r.json();f.write_bytes(r.content)
        t=json.loads(f.read_bytes())['message']['items']
        v=[dict(i=i,rank=n+1,title=clean((x.get('title')or [''])[0]),doi=x.get('DOI',''),
             lead=(x.get('author')or [{}])[0].get('family',''),
             year=str(x.get('published',{}).get('date-parts',[[None]])[0][0]),abstract=clean(x.get('abstract','')))for n,x in enumerate(t)]
        return dict(term=q,n=len(t)),v
    except Exception as e:return dict(term=q,error=type(e).__name__),[]
def run():
    d=BASE/'research/search39';d.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as ex:v=list(ex.map(search,[(i,q,d)for i,q in enumerate(terms)]))
    t=pd.DataFrame(sum([r for _,r in v],[]))
    a=t.drop_duplicates('doi').reset_index(drop=True)
    a.to_csv(d/'all.csv',index_label='id')
    a.drop(columns='abstract').to_csv(ROOT/'catalog/selection_loss_search.csv',index_label='id')
    (ROOT/'protocols/search39.json').write_text(json.dumps(dict(date_utc='2026-12-26',queries=[q for q,_ in v],
      engine='Crossref title',raw=len(t),unique=len(a),scope='Focused precedent screen, no claim of priority.'),indent=1)+'\n')
    print(len(t),len(a))
    for i,r in a[a.title.str.contains('truncated binomial|control of selection bias|nondegeneracy|random allocation rule|correct guess|selection bias in|optimal biased coin|allocation predictability|card guessing|optimal selection of|biased-coin design|multi.secretary|multisecretary',case=False,na=False)].iloc[:40].iterrows():print(i,r.lead,r.doi,r.title[:74])
if __name__=='__main__':run()
