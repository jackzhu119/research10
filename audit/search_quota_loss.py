"""S361. Check online selection, dynamic allocation, randomization and minimax regret."""
from measure_source import BASE,ROOT
from search_schedule import clean
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests,json
terms=[
 'Logarithmic Regret in Multisecretary and Online Linear Programs',
 'Online Selection of Randomly Arriving Candidates',
 'optimal sequential selection random variables uniform logarithmic regret',
 'dynamic stochastic knapsack logarithmic regret',
 'certainty equivalent policy regret revenue management continuous demand constant regret',
 'regularized online allocation target inventory randomization regret',
 'sequential assignment problem fluid diffusion correction',
 'online resource allocation regularity logarithmic regret',
 'small regret dynamic pricing re solving heuristic constant regret',
 'balanced randomization selection bias dynamic programming predictability',
 'optimal restricted randomization entropy treatment allocation exact balance',
 'probability matching allocation randomness balance sequential clinical trials',
 'asymptotic optimality randomized sampling without replacement prediction',
 'online allocation multiple resources logarithmic regret stochastic matching dynamic programming',
 'Bayes selector multisecretary regret Arlotto Bray',
 'optimal finite horizon dynamic resource allocation certainty equivalent approximation',
 'logarithmic regret online packing dual heuristic certainty equivalent',
 'online decision threshold hiring uniform distribution optimal policy Bruss',
 'Harmonic mean propensity score generalized overlap weights multiple treatments',
 'distributional strong approximation bounded losses online stochastic assignment'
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
    d=BASE/'research/search38';d.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3)as ex:v=list(ex.map(search,[(i,q,d)for i,q in enumerate(terms)]))
    t=pd.DataFrame(sum([r for _,r in v],[]))
    a=t.drop_duplicates('doi').reset_index(drop=True)
    a.to_csv(d/'all.csv',index_label='id')
    a.drop(columns='abstract').to_csv(ROOT/'catalog/quota_loss_search.csv',index_label='id')
    (ROOT/'protocols/search38.json').write_text(json.dumps(dict(date_utc='2026-12-26',queries=[q for q,_ in v],
      engine='Crossref title',raw=len(t),unique=len(a),scope='Focused precedent screen, no claim of priority.'),indent=1)+'\n')
    print(len(t),len(a))
    for i,r in a[a.title.str.contains('multisecretary|logarithmic regret|constant regret|online selection of|sequential selection of|multiple secretary|online stochastic knapsack|dynamic knapsack|multi-secretary|biased.coin design|randomization.*entropy',case=False,na=False)].iloc[:36].iterrows():print(i,r.lead,r.doi,r.title[:73])
if __name__=='__main__':run()
