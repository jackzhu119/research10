"""Publish only bibliographic and acquisition information from the bounded screens."""
import csv,hashlib,json
from xml.etree import ElementTree
from first_order import BASE,ROOT
from score_literature import LOC,SEARCH

CAT=ROOT/'catalog'
M=BASE/'s608meta'
disposition={
'10811218':'Paper explicitly says eyes-open and eyes-closed recordings not obtained.',
'10903645':'No confirmed 21 s uninterrupted raw pretask baseline in the material checked.',
'11388714':'Emotiv Epoc X 14-lead montage lacks the seven required physical motor sites.',
'11930978':'Included S633-635. WBCIC original source, markers and first two pretask intervals. Rest state names inferred from timing.',
'11978869':'Motor breaks alone are too short. Independent P300 task used in S623, S625-627 and S632.',
'12144169':'Eight arm and joint actions, no matched binary left vs right imagery schedule confirmed.',
'12184508':'Included S608-618 for clock, label and command audits. Polarity ambiguity retained.',
'12209182':'Arm and leg actions. Independent pretask 21 s recording not established.',
'13424360':'Seven-second resting trials intermixed with affected-hand or sixth-finger imagery.',
'13458765':'Movement directions of a unilateral limb, not binary left vs right hands.',
'13737117':'Inter-run breaks documented. Continuous pretask rest recording not established.',
'13820785':'Cognitive and motor task contrasts. Paired left vs right hand imagery unconfirmed.',
'13864673':'NETBCI has separate rest but contrasts right hand vs rest.',
'8016873':'Previously studied feedback benchmark. Single-trial normalization baseline insufficient for new 21 s quiet replication.',
'8414415':'Pre-task and idle conditions discussed. No newly verified independent raw 21 s calibration source in this screen.',
'9436944':'Released epoched processed data insufficient on its own for original pretask resting EEG.'
}


def write(name,fields,rows,sep='\t'):
    with (CAT/name).open('w',newline='')as f:
        out=csv.writer(f,delimiter=sep,lineterminator='\n')
        out.writerow(fields.split())
        out.writerows(rows)


def collect():
    search={}
    for i in range(len(SEARCH)):
        block=json.loads((LOC/f'pm{i}.json').read_text())
        records=block['resultList']['result']
        assert len(records)==block['hitCount']
        for record in records:
            k=record.get('doi','').lower()or record['source']+':'+record['id']
            title=' '.join(record['title'].split())
            if k not in search:search[k]=[set(),record.get('pubYear'),title]
            search[k][0].add(str(i))
    rows=[(k,'|'.join(sorted(idx)),year,t)for k,(idx,year,t)in sorted(search.items())]
    print('queries, hits, deduplicated by DOI or database record',len(SEARCH),sum(len(v[0])for v in search.values()),len(rows))
    write('score_prior.tsv','doi_or_entry search_zero_based year title',rows)
    rows=[]
    for code,note in sorted(disposition.items()):
        z=M/f'p{code}.xml';m=ElementTree.parse(z)
        doi=m.find('.//article-id[@pub-id-type="doi"]').text
        title=' '.join(''.join(m.find('.//article-title').itertext()).split())
        rows.append(('PMC'+code,doi,title,note,hashlib.sha256(z.read_bytes()).hexdigest()))
    write('quiet_screen.csv','id doi title assessment xml_sha256',rows,',')
    print('full texts',len(rows))


if __name__=='__main__':collect()
