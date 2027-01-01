"""Conservative nearest-work register for the final research decision.

Queries are frozen by identity. No abstract-length or result-count priority claim.
"""
import pandas as pd
from first_order import ROOT,BASE
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
from shutil import copyfile

# Dataset/analysis matches and explicit exclusions. No full-text claim
# for bibliographic search results that expose only titles or abstracts.
ITEMS="""10B|D4-11|S745 S755|视觉拼写中的注视依赖已有研究。这里分开闪烁前注视、脑电与联合输入。
10B|D7-2|S750 S773 S790|原始在线布局比较已有。只主张同一截止时刻重放以及区分自由拼写输出和意图。
10B|D7-1|S757 S759 S769|自适应布局已有人优化。固定角色证据后换编码隔离几何作用，无法推出神经增强。
10B|D5-8|S746 S764|校准到正确率的映射不可移植已有直接结果。聚焦同一动作的可用信息和排名变化。
10B|T01-13|S786 S787|干湿电极动态采集已有测试。数据再分析不构成独立临床招募。
10B|T01-15|S785 S787|动态停止和实际通信率的证据归原作者。当前只探查提前看到终点的后果。
10B|T01-20|S760 S789|早停判决已有方法。检查提前读到实现的停止时刻，不提出新的停止规则。
10B|T01-22|S781 S784|语言融合和迁移均有先例。评价自身反馈与正确历史的差别。
10B|T04-30|S757 S759 S769|表现预测和概率式布局已有。分开真实固定时长、角色得分移植及记录指令。
10B|P01-4|S781 S782|预印本已区分先验和脑电贡献。只能主张不同审计对象与附加核验。
10B|P01-6|S781 S784|预印本已比较固定及自适应融合。同源分析不能另算复现人群。
10B|PS1-3|S781 S784|作者公开数据和程序已含自身反馈对照。增量在物理指令对齐、首错可识别性和缺失上下文核验。
10B|P06-5|S774 S779|噪声替代检验已有。这里固定当前响应，改变历史对齐并重新拟合同族模型。
10B|Z1-13|S790 S791|滤波可能改变早期成分已有报道。这里只量化决策级时间依赖和带符号成绩差异。
10B|Z1-27|S790 S791|通用滤波规范是先例。不能将已知非因果滤波包装成新发现。
10B|Z3-2|S757 S769|时序参数本身影响拼写。布局独立贡献须固定时间和区分在线结果。
10A|R4-2|S675 S792|运动想象能力预测已有研究。预测个体已拟合分类器的分侧错误和复测增量。
10A|Z4-3|S739 S743 S792|静息功率预测已有研究。这里比较同一人的过去实测与当日输出。
10C|R1-5|S718 S740|个体和公共通道选择已有比较。保留选点分布后重新分配给其他人，另与固定优选对比较。
10C|R7-8|S719 S793|个体内及个体间电极选择已有题名先例。比较同一对位置下校准量差异。
10C|R5-1|S740 S741|跨库通道选择已用于情绪识别。只讨论本研究的留出研究和指令端点。
10C|Z8-20|S719 S793|一次校准的拼写设计已有题名先例。不能声称首个免校准方案。
10C|Z7-12|S710 S712|逐位计算早退有先例。区别在保留电极的固定解码器和误差界。
10C|Z6-3|S710 S712|预印本已做高低位渐进权重。这里是独立舍入半精度值的闭区间、判决界及按需补传。"""
def run():
    catalog=ROOT/'catalog'
    parts=['s750papers','s741prior','s770lit','s770context','finalPrior']
    hist=[]
    for t in parts:
        a=pd.read_csv(BASE/t/'records.csv').rename(columns={'query':'key'}).fillna('')
        a['pool']=t
        hist.append(a)
    data=pd.concat(hist,ignore_index=True)
    data['token']=data.key+'-'+data['rank'].astype(str)
    assert not data.token.duplicated().any()
    rows=[]
    for q in ITEMS.splitlines():
        g,k,ids,note=q.split('|')
        x=data[data.token==k].iloc[0]
        assert x.doi.startswith('10.')
        mode='abstract'if len(str(x.abstract))>30 else 'title'
        if k=='D7-2':
            r=ET.parse(BASE/'s750papers/PMC11790102.xml')
            assert x.doi in [z.text for z in r.findall('.//article-id')]
            mode='article methods'
        if k=='T04-30':
            r=ET.parse(BASE/'s754prior/pb_ncbi')
            assert x.doi in [z.text for z in r.findall('.//article-id')]
            mode='article methods'
        if k=='PS1-3':
            assert int(pd.read_csv(ROOT/'results/S781/source.csv').iloc[0].disagreements)==0
            mode='code and data'
        rows.append(dict(line=g,token=k,doi=x.doi,access=mode,title=x.title.strip(),series=ids,scope=note))
    for label,k,doi,s,note in [
        ('hybrid',0,'10.1088/1741-2552/aa776b','S755 S756','P300 与眼动联合已有直接方案。强调任务许可与分开报告。'),
        ('error',0,'10.1109/tnsre.2014.2374471','S748 S753','既有拼写错误探测方法。现有记录只评估固定复核容量的优先次序。')]:
        x=json.loads((BASE/'s754prior'/label).read_text())['resultList']['result'][k]
        assert x['doi']==doi and len(x['abstractText'])>30
        rows.append(dict(line='10B',token=label,doi=doi,access='abstract',title=x['title'].strip(),series=s,scope=note))
    out=pd.DataFrame(rows)
    assert out.doi.nunique()==len(out)
    out.to_csv(catalog/'final_prior.tsv',index=False,sep='\t')
    copyfile(BASE/'s750papers/requests.csv',catalog/'action_queries.csv')
    z=pd.concat([pd.read_csv(catalog/(n+'_queries.csv'))for n in ['action','frame','stop','context','final']])
    assert z.key.nunique()==len(z)
    print(z.status.value_counts().to_dict(),len(data),data[data.doi!=''].doi.str.lower().nunique(),len(out))
    former=pd.read_csv(catalog/'impact_scope.tsv',sep='\t').doi.str.lower()
    print('earlier, combined unique',len(former),len(set(former)|set(out.doi.str.lower())))
    print(out.access.value_counts())
if __name__=='__main__':run()
