"""Self-contained local display from aggregate evidence, no network resources."""
from html import escape
from pathlib import Path
import csv,json,re
from first_order import ROOT

names={'PhysioNet1_MI':'PhysioNet','Lee1_test':'OpenBMI · 第一天','Dreyer1_MI':'Dreyer','Cho1_MI':'Cho'}
def rows(n,table,**where):
    with (ROOT/f'results/S{n}/{table}.csv').open()as f:
        return [r for r in csv.DictReader(f)if all(r[k]==str(v)for k,v in where.items())]

def one(*a,**kw):
    r,=rows(*a,**kw)
    return r

def pp(v,n=2):
    return ('{:+.'+str(n)+'f}').format(100*float(v)).replace('-','−')

def rate(v):
    return f'{float(v)*100:.2f}%'

def auc(v):
    return f'{float(v):.4f}'

def ci(r,n=2):
    return pp(r['mean'],n)+' ['+pp(r['lo'],n)+', '+pp(r['hi'],n)+']'

def pv(v):
    return '<0.001'if float(v)<.001 else f'{float(v):.3f}'

def table(headers,body,highlight=None):
    h=''.join('<th scope="col">'+escape(s)+'</th>'for s in headers)
    def line(r):
        assert len(r)==len(headers)
        return '<tr>'+''.join(('<td class="hi">'if j==highlight else'<td>')+escape(str(k))+'</td>'for j,k in enumerate(r))+'</tr>'
    return '<div class="scroll" tabindex="0"><table><thead><tr>'+h+'</tr></thead><tbody>'+''.join(line(r)for r in body)+'</tbody></table></div>'

def files(*items):
    return '<div class="files">'+''.join(f'<a href="Results/S{n}/{s}.csv">S{n} · {t}</a>'for n,s,t in items)+'</div>'

def render(boards,dev):
    u=(ROOT/'audit/kit/Start.html').read_text()
    d=dict(BOARDS=json.dumps(boards,separators=(',',':')),VISITS='',STREAM='',REPLLINK='')
    top=[];measures=[];layout=[]
    for s,ds in [('eye','Eye-BCI'),('won','Won')]:
        r=one(637,'primary',study=s)
        t=one(639,'primary',study=s)
        inc,impact=map(float,[r['mean'],t['mean']])
        assert inc>0 and impact>0
        top.append(f"""<div class="card"><div class="row"><strong>{ds}</strong><span class="chip">{r['n']} 人</span></div>
<div class="row"><div><span class="label">显式利用刺激规则和训练标签</span><br><small>保持脑电分数不变</small></div><span class="stat mark">{pp(inc,2)}</span></div>
<div class="track rust"><i style="width:{inc*200:.5f}%"></i></div>
<div class="row"><div><span class="label">普通分类器</span><br><small>只给脑电特征，配对替换训练片段</small></div><span class="stat good">{pp(impact,3)}</span></div>
<div class="track"><i style="width:{impact*200:.5f}%"></i></div>
<div class="caption">普通分类器的 95% 区间为 {pp(t['lo'],3)} 到 {pp(t['hi'],3)}。</div></div>""")
        row=one(626,'split',study=s,group='held',fold='rows')
        blocked=one(626,'split',study=s,group='held',fold='component')
        prior=one(640,'calibration',panel=s,type='uniform')
        true=one(640,'calibration',panel=s,type='observed')
        safe=one(640,'portability',panel=s,condition='command')
        assert safe['exposed_rows']==blocked['leaked']=='0'and float(safe['auc_optimal'])==.5
        layout.append([ds,f"{int(row['rows']):,}",rate(prior['coverage']),rate(true['coverage']),
            f"{int(row['leaked']):,} → 0",auc(r['auc_eeg'])+' → '+auc(r['auc_joint'])])
        measures.append([ds,t['n'],auc(t['independent']),auc(t['sibling']),ci(t,3),pv(t['holm'])])
    for s,ds in [('Lee','OpenBMI'),('ds005028','ds005028')]:
        t=one(644,'primary',panel=s)
        measures.append([ds,t['n'],auc(t['independent']),auc(t['sibling']),ci(t,3),pv(t['holm'])])
    d['REPLLINK']='<a href="Results/S644/primary.csv">S644 · 外部复核</a>'
    detail=[]
    for panel,name in [('eye','Eye-BCI'),('won','Won'),('Lee','OpenBMI'),('ds005028','ds005028')]:
        r=one(645,'primary',panel=panel)
        detail.append([name,f"{int(float(r['commands'])):,}",rate(r['donor']),rate(r['own']),ci(r),rate(r['rule']),rate(r['full'])])
    d['CHOICE']=table(['来源','指令数','替换后','同指令','差值 [95% 区间]','仅规则 · 跨折','整条留出 · 脑电'],detail,4)
    d['TOP']=''.join(top)
    d['MODEL']=table(['来源','人数','替换后 AUC','同指令 AUC','同指令增量 [95% 区间]','校正 p'],measures,4)
    d['SPLIT']=table(['来源','保留行数','预测可推断','实际可推断','分组前后 · 共享行','显式利用规则前后 AUC'],layout)
    e=[]
    for p,tag in [('cb','棋盘式'),('comb','组合式')]:
        for m,name in [('original','原评测'),('balanced','重叠加权'),('same_size','同数量比较')]:
            r=one(641,'estimate',panel=p,type='observed',method=m)
            e.append([tag,name,auc(r['size']),auc(r['legacy']),auc(r['local']),rate(r['pair_fraction'])])
    d['SIZE']=table(['布局','算法','仅数量 AUC','原脑电 AUC','局部脑电 AUC','保留对数比例'],e,2)
    e=[];loss=[]
    for ds,label in names.items():
        if ds!='Cho1_MI':
            base=dict(dataset=ds,head='mdm6')
            a=one(629,'effects',**base,part='opposite',reference='other')
            b=[one(629,'effects',**base,part=m,reference='zero')for m in ('opposite','same','all')]
            e.append([label,a['n'],pp(a['mean']),*[pp(t['mean'])for t in b]])
        pair=[one(631,'effects',dataset=ds,site='all',metric=k,reference='peer')for k in ('agreement','ba')]
        loss.append([label,pair[0]['n'],ci(pair[0]),ci(pair[1])])
    d['REST']=table(['记录','人数','交替 · 对比他人','交替 · 对比零校准','重复 · 对比零校准','全部 · 对比零校准'],e,3)
    d['LOSS']=table(['记录','人数','一致率变化 [95% 区间]','平衡准确率变化 [95% 区间]'],loss)
    if not dev:
        v=[]
        for tag,label in [('lee','OpenBMI'),('shu','WBCIC · 二分类')]:
            x=one(643,'forward',study=tag,sites='six',metric='opposite')
            a,b=[one(643,'primary',study=tag,contrast=k)for k in ('other_visit','extra')]
            v.append([label,x['n'],rate(x['previous']),rate(x['current']),pp(x['delta']),pp(a['effect'])+' / '+pv(a['holm']),pp(b['effect'])+' / '+pv(b['holm'])])
        d['VISITS']='<article><h3>换一天采集，校准值还能用吗？</h3><p>六通道交替指令。前两列成功率只用上一访与本次数据。后两列回顾性地互换所有人的校准记录，检验换日后还剩多少个人优势，以及当次匹配能否再贡献额外收益。</p>'
        d['VISITS']+=table(['来源','人数','沿用上次','重新采集','刷新差值','跨访本人优势 / p','当次额外优势 / p'],v,4)
        d['VISITS']+='<p class="caption">差值和优势均为百分点。p 经四次检验校正。跨访优势比较本人另一次静息与他人另一次静息。当次额外优势为当次本人优势减去跨访本人优势。两项均为关联，不用于判定生理因果。WBCIC 的首段静息按标记与采集流程定位，睁眼或闭眼状态仍有解释限制。</p>'+files((630,'primary','前后访次'),(633,'primary','新来源'),(643,'primary','交叉对照'),(643,'forward','实际先后顺序'))+'</article>'
        m=one(642,'replay',panel=2,group='held',interval='all')
        q=one(642,'replay',panel=2,group='held',interval='during')
        w=one(642,'replay',panel=3,group='held',interval='all')
        d['STREAM']=f"""<article><h3>单次指令进行中丢失电极</h3><p>WBCIC 二分类主分析。保留剩余通道的滤波状态和累积统计量，与从一开始就只接收这六路任务信号的离线实现逐项核对。</p>
<div class="details"><div><strong>{int(m['tests']):,}</strong><span>试次与缺失位置组合</span></div><div><strong>{int(m['distinct']):,}</strong><span>覆盖的输入故障时刻</span></div><div><strong>{int(m['changed']):,}</strong><span>改变的输出动作</span></div></div>
<p>{m['people']} 人，共 {int(m['trials']):,} 条指令。其中 {int(q['tests']):,} 次模拟故障在最后 1 秒特征窗内发生。最大分数差 {float(m['max_error']):.2e}。另一个三分类面板只回放其中左右手任务，{int(w['tests']):,} 次检验有 {int(w['changed']):,} 次不一致，未与主分析合并。</p>
<p class="caption">个人静息状态需 61 个浮点数。六通道处理时的可变数值数组共 1,104 字节，不含分类模型、固定系数、输入块和临时内存。已知丢失位置，要求剩余通道与参考正常。</p>"""
        tests=[]
        for r in rows(634,'primary'):
            tag='一致率'if r['metric']in ('agreement','agree')else'平衡准确率'
            method={'spline':'球面插值','refit':'六通道重训','shape':'他人空间参数','peer':'他人空间参数'}.get(r['method'],r['method'])
            tests.append([tag,method,rate(r['own']),rate(r['control']),ci(r),pv(r['holm'])])
        d['STREAM']+=table(['WBCIC · 二分类','参照','个人补偿','参照表现','差值 [95% 区间]','校正 p'],tests)
        d['STREAM']+=files((634,'primary','外部补偿对照'),(642,'replay','分时回放'),(642,'sites','逐电极核对'))+'</article>'
    refs={'Eye-BCI':'10.1038/s41597-025-04861-9','Won':'10.1038/s41597-022-01509-w','OpenBMI':'10.1093/gigascience/giz002','ds005028':'10.1371/journal.pone.0303390','WBCIC':'10.1038/s41597-025-04826-y','Dreyer':'10.1038/s41597-023-02445-z','PhysioNet':'10.13026/C28G6P','Forenzo &amp; He':'10.1184/R1/23677098.v1','重叠加权':'10.1093/aje/kwy201'}
    d['SOURCES']=' '.join(f'<a href="https://doi.org/{doi}">{title}</a>'for title,doi in refs.items())
    for k,t in d.items():
        assert u.count('@@'+k+'@@')==1,k
        u=u.replace('@@'+k+'@@',t)
    assert '@@'not in u
    return u
