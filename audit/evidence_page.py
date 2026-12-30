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
    labels={k:one(376,'coverage',g=k,phase='Q')for k in ['DL','EL','TV']}
    total=sum(int(r['blocks'])for r in labels.values())
    assert total==1796 and sum(int(r['first_correct'])for r in labels.values())==total
    assert all(one(376,'erasure',g=k,phase='Q',prefix_hidden=1)['accuracy_ties']=='1'for k in labels)
    past=one(379,'reconstruction',g='LCD',method='Cz_exact')
    audio=one(379,'reconstruction',g='BS',method='Cz_exact')
    assert int(past['command_hits'])==int(past['paths'])==total
    assert int(audio['paths'])==int(audio['n'])==420 and int(audio['command_hits'])==65
    compare=[]
    for budget,title in [('all','全 10 轮'),('early8','前 8 轮'),('tail8','后 8 轮')]:
        k=[one(394,'accuracy',g='LCD',model=m,budget=budget)for m in ['order','eeg','joint']]
        r=one(394,'paired',g='LCD',budget=budget,model='joint',reference_budget=budget,reference='eeg')
        assert all(int(m['blocks'])==total and int(m['people'])==60 for m in k)
        if budget=='all':
            for model,x in zip(['order','eeg','joint'],k):
                assert abs(float(one(378,'commands',g='LCD',passes=10,model=model)['estimate'])-float(x['estimate']))<1.e-10
        compare.append([title,*[rate(m['estimate'])for m in k],pp(r['estimate'])+' ['+pp(r['ci025'])+', '+pp(r['ci975'])+']'])
    r=one(394,'paired',g='LCD',budget='tail8',model='eeg',reference_budget='early8',reference='eeg')
    s=one(378,'commands',g='LCD',passes=10,model='sym_joint')
    d['APPLIANCE']=f"""<article><h3>只看第一个刺激，能不能知道目标？</h3>
<p>门锁、电灯、电视三组四选一任务共 60 份参与者记录。完整测试块中，刺激日志的首个编号有 <strong>{total:,} / {total:,}</strong> 次等于指示目标。删掉第一项，第一轮其余三项仍能反推出缺的编号。</p>"""
    d['APPLIANCE']+=table(['训练与测试','仅顺序','脑电汇总','联合输入','联合减脑电 · 百分点 [95% 区间]'],compare,4)
    d['APPLIANCE']+=f"""<p>每行均在相同的 1,796 个指令上评测，按人平均。脑电分类器看不到顺序，输出按候选编号汇总。联合模型额外使用位置。在完整十轮中，将联合模型的位置贡献平均化，准确率为 {rate(s['estimate'])}。后八轮与前八轮的脑电汇总差为 {pp(r['estimate'])} 个百分点，区间 [{pp(r['ci025'])}, {pp(r['ci975'])}]。</p>
<details><summary>为什么打乱片段仍不够</summary><p>单通道 Cz 的相邻窗口共享原始样本。打乱后仍能复原这 1,796 个测试块的顺序。蓝牙音箱六选一的 420 个块也全部复原，但首项只命中 65 个目标。要从时间顺序推断目标，还要看实验脚本如何安排目标。</p>
<p>这里测到的是同一批记录中提供顺序信息前后的差值。要估计重新随机化实验的实际效果，还须独立安排刺激次序与目标，重新采集脑电。编码和采集条件不同，不能套用同一扣分值。</p></details>"""
    d['APPLIANCE']+=files((376,'coverage','完整测试块'),(376,'erasure','移除首项'),(378,'commands','三种输入'),(379,'reconstruction','重建顺序'),(394,'paired','等轮数对照'),(394,'identification','重新采集的估计范围'))+'</article>'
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
            v.append([label,x['eligible_people']+' / '+x['n'],x['updates'],rate(x['previous']),rate(x['current']),pp(x['delta']),pp(a['effect'])+' / '+pv(a['holm']),pp(b['effect'])+' / '+pv(b['holm'])])
        d['VISITS']='<article><h3>同一个人换次采集，旧校准还有用吗？</h3><p>六通道，要求连续两次不同的手部指令都判对。按发布编号只保留时间向前的相邻访次，计算重采前后差值。后两列在全体留出者中交换每个人的整组校准记录。</p>'
        d['VISITS']+=table(['来源','向前人数 / 总人数','更新次数','沿用上次','重新采集','差值','跨访本人优势 / p','当次额外优势 / p'],v,5)
        d['VISITS']+='<p class="caption">差值和优势均为百分点。p 经四次检验校正。跨访本人优势比较本人另一次静息与他人另一次静息。当次额外优势为当次本人优势减去跨访本人优势。这两列允许双向互换，只检验关联。不能归因于特定生理机制。</p>'+files((630,'primary','前后访次'),(633,'primary','发布编号'),(643,'primary','交叉对照'),(643,'forward','编号向前子集'))+'</article>'
        diag=[]
        for tag,label in [*list(names.items())[:3],('WBCIC_2C','WBCIC · 二分类')]:
            values={r['metric']:r for r in rows(647,'effects',dataset=tag,reference='zero',part='opposite')}
            c=values['both'];w=values['wrong'];p=values['pattern'];a=values['signed']
            diag.append([label,c['n'],pp(c['mean']),pp(w['mean']),pp(p['mean'],2),
                         pp(a['mean'])+' / '+pv(a['holm']),pp(values['timing_residual']['mean'])])
        d['VISITS']+='<article><h3>连续两次都对，是否也更容易两次都错？</h3><p>要求左右手交替时，只有两种输出会切换手别。一种方向正确，另一种方向完全反了。把两次都对的比例减去两次都错的比例，得到下表的方向净值。每项变化都以六通道不校准为参照。</p>'
        d['VISITS']+=table(['来源','人数','两次全对','两次全错','输出切换','方向净值 / p','偏离重排'],diag,5)
        d['VISITS']+='<div class="note">两次全对的变化 = 输出切换变化的一半 + 方向净值变化的一半。净值按全部交替指令对计算，分母包含两次只对一次的情形。这个恒等式不假定两次错误和两次成功的实际代价相等。</div>'
        d['VISITS']+='<p class="caption">单位为百分点，方向净值的 p 在 12 项检验内校正。偏离重排是全对率变化减去保持每段内各手正确次数、随机交换同手结果时的期望变化。WBCIC 此表使用全部访问，下一表只用时间向前且跨日期的紧邻访问。</p>'+files((647,'primary','切换和错误'),(647,'effects','交替与重复'),(647,'flows','个体内变化'))+'</article>'
        c=one(646,'clocks',panel=2,group='held')
        v=[]
        for head,label in [('masked','六通道'),('intact','七通道')]:
            for control,ref in [('previous','沿用上次'),('zero','不校准')]:
                x=one(646,'primary',panel=2,head=head,reference=control)
                v.append([label,ref,rate(x['control']),rate(x['current']),ci(x),pv(x['holm'])])
        d['VISITS']+=f"""<article><h3>按记录时间重排，限定跨日期使用</h3>
<p>WBCIC 二分类的 {c['persons']} 名留出者中，有 {c['same_order']} 人的三次记录按编号先后采集。脑电与事件文件在 {c['order_agreement']} 人身上的排序一致。改按文件时钟取紧邻的前一次，{c['adjacent']} 次更新中有 {c['different_dates']} 次跨记录日期，涉及 {c['date_people']} 人。与上表是同一批数据。</p>"""
        d['VISITS']+=table(['通道','参照','参照表现','本次静息','差值 [95% 区间]','校正 p'],v,4)
        r=[one(646,'calibration',panel=2,scope='across_dates',head='masked',reference='zero',measure=k)for k in ('same','all','ba')]
        a,b=[one(646,'matching',label='file_time',contrast=k)for k in ('other_visit','extra')]
        d['VISITS']+=f"""<p>同一批六通道记录与不校准相比，重复同手的两次全对率变化 {pp(r[0]['mean'])}，全部相邻指令变化 {pp(r[1]['mean'])}，单条指令平衡准确率变化 {pp(r[2]['mean'])} 个百分点。重排后跨访本人优势为 {pp(a['effect'])}，当次额外优势为 {pp(b['effect'])} 个百分点。</p>
<p class="caption">两套排序在查看效果前分别锁定。比较先在每人内平均，区间来自按人重采样，p 为双侧符号检验经四次校正。文件时钟只能核对记录先后。首段静息按标记与采集流程定位，睁眼或闭眼状态仍有解释限制。三分类面板仅补充评估连续的左右手指令。</p>"""
        d['VISITS']+=files((646,'clocks','时钟核对'),(646,'primary','跨日期'),(646,'calibration','完整指标'),(646,'matching','两种排序'),(646,'schedule','前次顺序'),(646,'carry','补偿沿用'))+'</article>'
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
            method={'spline':'球面插值','masked':'六通道重训','off_diagonal':'他人空间参数','shape':'他人空间参数','peer':'他人空间参数'}.get(r['method'],r['method'])
            tests.append([tag,method,rate(r['own']),rate(r['control']),ci(r),pv(r['holm'])])
        d['STREAM']+=table(['WBCIC · 二分类','参照','个人补偿','参照表现','差值 [95% 区间]','校正 p'],tests)
        d['STREAM']+=files((634,'primary','外部补偿对照'),(642,'replay','分时回放'),(642,'sites','逐电极核对'))+'</article>'
    refs={'门锁':'10.82901/nemar.nm000208','电灯':'10.82901/nemar.nm000223','电视':'10.82901/nemar.nm000213','蓝牙音箱':'10.82901/nemar.nm000204','Eye-BCI':'10.1038/s41597-025-04861-9','Won':'10.1038/s41597-022-01509-w','OpenBMI':'10.1093/gigascience/giz002','ds005028':'10.1371/journal.pone.0303390','WBCIC':'10.1038/s41597-025-04826-y','WBCIC · 原始数据':'10.25452/figshare.plus.22671172.v5','Dreyer':'10.1038/s41597-023-02445-z','PhysioNet':'10.13026/C28G6P','Forenzo &amp; He':'10.1184/R1/23677098.v1','重叠加权':'10.1093/aje/kwy201'}
    d['SOURCES']=' '.join(f'<a href="https://doi.org/{doi}">{title}</a>'for title,doi in refs.items())
    for k,t in d.items():
        assert u.count('@@'+k+'@@')==1,k
        u=u.replace('@@'+k+'@@',t)
    assert '@@'not in u
    return u
