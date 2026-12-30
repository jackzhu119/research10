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
    d=dict(BOARDS=json.dumps(boards,separators=(',',':')),FORECAST='',VISITS='',STREAM='',REPLLINK='')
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
    controls=[]
    for tag,label in [('DL','门锁'),('EL','电灯'),('TV','电视'),('BS','蓝牙音箱'),('eye','Eye-BCI'),('won','Won'),('Lee','OpenBMI'),('cb','ds005028 · 棋盘'),('comb','ds005028 · 组合'),('rc','ds005028 · 行列')]:
        r=one(648,'position',panel=tag)
        p=one(648,'coverage',panel=tag,match='same_first')
        controls.append([label,r['n'],f"{int(r['commands']):,}",rate(r['support']),
           f"{int(p['discordant']):,} / {int(p['pairs']):,}",rate(r['eeg_own'])if r['eeg_own']else'—',
           pp(r['eeg_excess'])if r['eeg_excess']else'—'])
    wr=one(648,'online')
    d['SUPPORT']=f"""<section id="support"><div class="eyebrow">10B　/　TEST DESIGN</div>
<h2>同一个位置，有没有人收到不同的目标？</h2>
<p>让两个人在同一测试位置互换目标，保留各自的预测不变。若两人收到的目标完全相同，任何模型的命中率都不会变。先看这种对照有多少有效配对，再看正确率下降多少。</p>
<article><h3>9,032 条实际指令的位置对照</h3>
<p>Won 有 {wr['ordered_agreement']} / {wr['people']} 人抄写顺序完全一致。另一人的第二、三段对调，四段内容不变。复查 {wr['files_rechecked']} 份原始文件后，{int(wr['role_bits']):,} 个标记与 {wr['targets_verified']} 个目标字相符。实际在线命中 {wr['online_hits']} / 1,512，固定位置模板命中 {wr['template_hits']}。两个分数衡量的能力不同。</p>"""
    d['SUPPORT']+=table(['记录','人数','指令','目标不同','再限相同首组 · 不同 / 总配对','脑电命中','换目标后下降'],controls,3)
    d['SUPPORT']+='<p class="caption">命中率与降幅均按人对等权，降幅以百分点计。第四列是按位置互换能造成的最大绝对变化。第五列另要求最早记录的点亮候选集合相同。最后两列使用仅匹配位置的全体配对。横杠表示此处未计算。三种 ds005028 布局共用 11 人。</p>'
    d['SUPPORT']+='<details><summary>为什么高分仍可能无法验证新文本</summary><p>OpenBMI 的 95,472 次配对，以及 ds005028 三种布局的 3,300 次配对，目标全部相同。只使用指令位置的查表程序和真实脑电分类器都可能得高分。该对照无法把两者区分开。三种家电任务的目标经常不同，但同时限定首项后，5,002 次配对也全部相同。</p><p>换目标后的降幅还可能来自参与者、刺激顺序等差异，不能直接解释成脑电的贡献。每个相同位置对两个方向分别计算命中率再平均，多次使用同一人的记录不增加独立样本量。</p></details>'
    d['SUPPORT']+=files((648,'coverage','配对范围'),(648,'position','互换目标'),(648,'estimates','人对重采样'),(648,'concentration','逐人移除'),(648,'online','原记录复核'))+'</article>'
    plans=[]
    for tag,label in [('won','Won'),('Lee','OpenBMI'),('cb','ds005028 · 三种布局各自计算')]:
        if tag=='cb':
            for m in ['observed','intact_runs','within_run']:
                keys=['oracle','information','support']
                assert len({tuple(one(649,'absolute',panel=g,plan=m)[k]for k in keys)for g in ['cb','comb','rc']})==1
        views=[one(649,'absolute',panel=tag,plan=m)for m in ['observed','intact_runs','within_run']]
        m=one(651,'phases',panel=tag)
        assert abs(float(m['within_phase'])-float(views[-1]['oracle']))<1.e-10
        plans.append([label,*[rate(r['oracle'])for r in views],rate(m['free_balanced']),rate(m['free_unrestricted'])])
    d['SUPPORT']+='<article><div class="row"><h3>采集前可以改进多少？</h3><div class="files"><a href="Schedule.html">打开本地排程工具 ↗</a></div></div>'
    d['SUPPORT']+='<p>以下是基于真实指令清单的排程模拟。保留每个人的项目及次数。整段移动保持文字顺序。段内重排只改变同一段内的提示次序。跨段重排要求所有提示相互独立，还要允许改变各段的内容。后两种都不适用于保留原文的抄写任务。</p>'
    d['SUPPORT']+=table(['来源','原查表率','整段移动','段内均衡','跨段均衡','跨段仅限配额'],plans,4)
    d['SUPPORT']+='<p class="caption">假设看到整份标签表，每个位置都猜最常出现的字符。位置包含段号。末列只需各人总次数相同，其他均衡要求均放宽。这是脚本的统计特性，没有移动或重贴已采脑电，也没有估计脑电准确率会改变多少。</p>'
    cert=rows(651,'solver')
    assert len(cert)==54 and all(u['status']=='INFEASIBLE'for u in cert)
    stats=rows(651,'small')
    assert all(r['inventories']==r['certified']for r in stats)
    original=[r for r in rows(651,'direct')if r['unit']!='pool']
    assert len(original)==22 and all(abs(float(r['balanced'])-float(r['S649']))<1e-11 for r in original)
    assert sum(int(r['balanced_hits'])>int(r['global_hits'])for r in original)==5
    a=one(651,'direct',panel='won',unit='pool')
    d['SUPPORT']+=f'''<p>以 Won 的 1,512 项为例。如果仅用于独立提示，跨段均衡后按位置最多猜中 {a['balanced_hits']} 项。只追求最低查表率还可少猜中 {int(a['balanced_hits'])-int(a['global_hits'])} 项，但必须放松均衡约束。一种这样的排法让位置互信息从 {float(a['balanced_bits']):.4f} 增至 {float(a['alternate_bits']):.4f} 比特。工具默认保留均衡。</p>'''
    d['SUPPORT']+='<div class="note">采集时先隔离训练和测试人群，再分别安排任务。新文本测试需要新的文本。无论文字怎样排列，如果首个刺激始终是目标，就必须单独改动刺激安排。</div>'
    d['SUPPORT']+='<details><summary>固定次数时如何减少位置暴露</summary><p>使用二分图边着色，将每种项目在任意两个位置的出现人数之差控制在一人以内。这样同时最小化重复碰面次数和项目与位置的经验互信息。整段移动时保证只针对整段，字符本身仍可能被预测。在此基础上用整数流再最小化各位置最多出现的项目人数之和。另算一次仅受个人配额限制的理论最低值。二者之间有差距时，降低查表率必须放弃原来的位置均衡。</p><p>共穷举 621,086 种小规模排程，核对 20,222 组配额。原有 22 份排程恰好都达到均衡前提下的最低查表率，其中 5 份仅按配额限制时可以更低。连同 5 项跨段设计，独立整数规划复核共 54 个最低值。和独立随机平移的比较，使用每个位置的精确期望。若有人能看到同一测试组的其他答案、配额或先前内容，仍可能倒推出目标。</p></details>'
    d['SUPPORT']+=files((649,'absolute','绝对位置'),(649,'characters','保留整段'),(649,'allocation','逐组核验'),(651,'direct','查表率下界'),(651,'phases','段间条件'),(651,'solver','独立求解'),(651,'small','小规模穷举'))+'</article></section>'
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
    forecast=[];drift=[]
    for tag,title in [('OpenBMI','OpenBMI'),('WBCIC_2C','WBCIC · 二分类')]:
        r=one(652,'levels',panel=tag,window='all',task='current')
        p=one(652,'primary',panel=tag,task='current',comparison='previous_rest')
        gap=one(652,'primary',panel=tag,task='drift')
        a=one(652,'levels',panel=tag,window='all',task='drift')
        t=one(652,'levels',panel=tag,window='early',task='current')
        forecast.append([title,r['people'],r['updates'],rate(r['hit']),rate(r['historical_rest']),
              pp(p['difference'])+' ['+pp(p['low'])+', '+pp(p['high'])+']',rate(r['cross'])])
        drift.append([title,rate(r['best_constant']),rate(r['historical_labels']),rate(r['balanced']),
              rate(t['hit']),rate(a['hit']),rate(gap['comparison_rate'])])
    assert max(float(u['holm'])for u in rows(652,'primary'))<=.000101
    d['FORECAST']="""<article><h3>只读静息脑电，预判未校准模型的偏差</h3>
<p>假设采集前已知哪一路缺失。用其余六路估计一个偏移量，正值预判左手召回率更低，负值预判右手召回率更低。把预判和还没有用该偏移校准的模型比较。分数是偏差方向的命中率，不是解码单条指令的正确率。</p>"""
    d['FORECAST']+=table(['来源','人数','跨次更新','本次静息','上次静息','差值 · 百分点 [95% 区间]','他人静息'],forecast,3)
    d['FORECAST']+='<p>用同一个人末次与首次静息的差值，还可预测右手召回率减左手召回率的变化方向。两次采集之间差距可能改变，但不一定交换较弱的手别。</p>'
    d['FORECAST']+=table(['来源','总猜同一侧','上次真实错误','两方向等权','前20条','预测首末变化','他人首末变化'],drift,5)
    d['FORECAST']+='<p class="caption">总猜同一侧取事后最佳方向。上次真实错误需要曾有逐条标签。前 20 条只作描述。个人内七个模拟位置等权，更新先在本人内平均，再在人群间平均，方向相同计 1、相反计 0、持平计 0.5。与上次静息的差值用双侧符号检验，对他人静息及首末差异按完整个人轨迹置换。两来源共六项检验，Holm 校正后 p 均不超过 0.0001。</p>'
    d['FORECAST']+='<div class="note">现有数据的进一步复核。模型更常漏掉某一侧不能用来判断人的运动功能。单人的预判仍会出错，不用于自动控制。</div>'
    d['FORECAST']+=files((652,'primary','方向检验'),(652,'levels','完整对照'),(652,'sides','分左右手'),(652,'early','前 20 条'))+'</article>'
    sources={'PhysioNet1_MI':'PhysioNet','Lee1_test':'OpenBMI · 第一次','Lee2_test':'OpenBMI · 第二次',
         'Cho1_MI':'Cho','Dreyer1_MI':'Dreyer','Graz1_MI':'Graz · 第一次','Graz2_MI':'Graz · 第二次','WBCIC_2C':'WBCIC · 二分类'}
    tab=[];total=determined=correct=zero_ba=0
    for ds,label in sources.items():
        b=one(653,'classification',panel=ds,metric='absolute_gap_reduction')
        t=one(653,'linked',panel=ds,measure='absolute_gap_reduction')
        acc=one(653,'linked',panel=ds,measure='ba_change')
        r=one(653,'recipients',panel=ds)
        c=one(653,'recall',panel=ds)
        determined+=int(b['sign_known']);total+=int(b['tests'])
        correct+=int(t['decisive'])-int(t['errors'])
        zero_ba+=int(acc['decisive'])
        tab.append([label,r['records'],r['balanced'],b['sign_known']+' / '+b['tests'],
                    r['positive']+' / '+r['tests'],pp(c['mean']),pp(acc['observed'])])
    assert total==3633 and determined==correct==3610 and zero_ba==266
    d['FORECAST']+=f"""<article><div class="row"><h3>校准后，漏判差距真的缩小了吗？</h3><div class="files"><a href="Recall.html">打开本地计数核验工具 ↗</a></div></div>
<p>当左右指令数相等，右手召回率减左手召回率恰好等于两倍的判右比例减一。数量不等时，保留两类实际指令总数和前后判断的四格表，计算未知答案配对允许的范围。</p>
<div class="details"><div><strong>{total:,}</strong><span>记录与缺失位置组合</span></div><div><strong>{determined:,}</strong><span>可判缩小、扩大或不变</span></div><div><strong>{total-determined}</strong><span>仅计数无法确定</span></div></div>
<p>接回逐条目标后，所有明确判断均吻合。“左右等量”表示实际保留的两类指令数相同的记录数。“可判”按缺失位置逐次检查。“确定缩小”按每人各位置及访问的平均结果核对。最后两列接回逐条标签后计算，单位为百分点。</p>"""
    d['FORECAST']+=table(['来源','记录','左右等量','可判 / 总比较','确定缩小 / 人数','绝对差距减少','平衡准确率变化'],tab,5)
    d['FORECAST']+='<p class="caption">真实指令总数来自回顾性清点，不能假设丢失指令后仍旧平衡。每个缺失位置的范围可单独达到，不同位置合并后的范围可能偏宽。相同数据还可复原上表的本人方向预测与首末变化成绩。多次记录不能重复计作不同人。</p>'
    d['FORECAST']+='<div class="note">计数不能证明平衡准确率提高。3,633 组中只有 266 组能从计数确定平衡准确率的变化，全部为不变。其余需要真实指令与模型输出的逐条对应。</div>'
    d['FORECAST']+=files((653,'classification','计数范围'),(653,'recipients','按人汇总'),(653,'linked','逐条复核'),(653,'recall','真实差距'),(653,'limits','预判复核'),(653,'small','穷举核验'))+'</article>'
    if not dev:
        v=[]
        for tag,label in [('lee','OpenBMI'),('shu','WBCIC · 二分类')]:
            x=one(643,'forward',study=tag,sites='six',metric='opposite')
            a,b=[one(643,'primary',study=tag,contrast=k)for k in ('other_visit','extra')]
            v.append([label,x['eligible_people']+' / '+x['n'],x['updates'],rate(x['previous']),rate(x['current']),pp(x['delta']),pp(a['effect'])+' / '+pv(a['holm']),pp(b['effect'])+' / '+pv(b['holm'])])
        d['VISITS']='<article><h3>同一个人换次采集，旧校准还有用吗？</h3><p>六通道，要求连续两次不同的手部指令都判对。按发布编号只保留时间向前的相邻访次，计算重采前后差值。后两列在全体留出者中交换每个人的整组校准记录。</p>'
        d['VISITS']+=table(['来源','向前人数 / 总人数','更新次数','沿用上次','重新采集','差值','跨访本人优势 / p','当次额外优势 / p'],v,5)
        d['VISITS']+='<p class="caption">差值和优势均为百分点。p 经四次检验校正。跨访本人优势比较本人另一次静息与他人另一次静息。当次额外优势为当次本人优势减去跨访本人优势。这两列允许双向互换，只检验关联。不能归因于特定生理机制。</p>'+files((630,'primary','前后访次'),(633,'primary','发布编号'),(643,'primary','交叉对照'),(643,'forward','编号向前子集'))+'</article>'
        diag=[];shares=[]
        for tag,label in [*list(names.items())[:3],('WBCIC_2C','WBCIC · 二分类')]:
            values={r['metric']:r for r in rows(647,'effects',dataset=tag,reference='zero',part='opposite')}
            c=values['both'];w=values['wrong'];p=values['pattern'];a=values['signed']
            assert abs(2*float(c['mean'])-float(p['mean'])-float(a['mean']))<1.e-10
            shares.append(50*float(p['mean'])/float(c['mean']))
            diag.append([label,c['n'],pp(c['mean']),pp(w['mean']),pp(p['mean'],2),
                         pp(a['mean'])+' / '+pv(a['holm']),pp(values['timing_residual']['mean'])])
        d['VISITS']+='<article><h3>连续两次都对，是否也更容易两次都错？</h3><p>要求左右手交替时，只有两种输出会切换手别。一种方向正确，另一种方向完全反了。把两次都对的比例减去两次都错的比例，得到下表的方向净值。每项变化都以六通道不校准为参照。</p>'
        d['VISITS']+=table(['来源','人数','两次全对','两次全错','输出切换','方向净值 / p','偏离重排'],diag,5)
        d['VISITS']+='<div class="note">两次全对的变化 = 输出切换变化的一半 + 方向净值变化的一半。净值按全部交替指令对计算，分母包含两次只对一次的情形。这个恒等式不假定两次错误和两次成功的实际代价相等。</div>'
        d['VISITS']+=f'<p>四个来源中，输出切换变化的一半占全对率增量的 {min(shares):.1f}% 至 {max(shares):.1f}%。同时也更常出现两次全错。这里按恒等式拆分观察值，无法从中推出生理因果。</p>'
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
<p class="caption">逐折输出使用 61 个个人浮点数。六通道处理时的可变数值数组共 1,104 字节，不含分类模型、固定系数、输入块和临时内存。已知丢失位置，要求剩余通道与参考正常。</p>"""
        tests=[]
        for r in rows(634,'primary'):
            tag='一致率'if r['metric']in ('agreement','agree')else'平衡准确率'
            method={'spline':'球面插值','masked':'六通道重训','off_diagonal':'他人空间参数','shape':'他人空间参数','peer':'他人空间参数'}.get(r['method'],r['method'])
            tests.append([tag,method,rate(r['own']),rate(r['control']),ci(r),pv(r['holm'])])
        d['STREAM']+=table(['WBCIC · 二分类','参照','个人补偿','参照表现','差值 [95% 区间]','校正 p'],tests)
        r=one(634,'primary',method='masked',metric='ba')
        assert float(r['lo'])<0<float(r['hi'])and int(r['better'])+int(r['worse'])==50
        d['STREAM']+=f'''<p>相对六通道重训，平衡准确率在 {r['better']} 人身上较高，{r['worse']} 人较低。方向的双侧符号检验校正后 p 为 {pv(r['holm'])}。按人重采样的平均差区间为 [{pp(r['lo'],3)}, {pp(r['hi'],3)}] 个百分点，包含零。存在方向上的不利信号，平均损失的幅度仍有不确定性。</p><p class="caption">本表比较一致率时，球面插值使用相同的静息平均输出约束。他人空间参数一项使用置换检验，另外两项使用符号检验。三项一起做 Holm 校正。</p>'''
        d['STREAM']+=files((634,'primary','外部补偿对照'),(642,'replay','分时回放'),(642,'sites','逐电极核对'))+'</article>'
        data=rows(650,'primary')
        previous=rows(650,'projection')
        assert all(int(r['changed'])==0 for r in data+previous)
        traces=[]
        for which,code,label in [(data,'six_S633','静息起即六路 · 直接解码'),
             (data,'lost_S634','静息七路 · 任务时剩六路'),
             (data,'pooled_S634','仅压缩个人参数 · 固定输入'),
             (data,'stream_all_S642','中途失效 · 与六路任务波形比较'),
             (previous,'six_S628','历史协方差 · 六路直接解码'),
             (previous,'lost_S606','历史协方差 · 静息完整后失效')]:
            group=[r for r in which if r['comparison']==code]
            num=sum(int(r['decisions'])for r in group)
            delta=sum(int(r['changed'])for r in group)
            records=sum(int(r['records'])for r in group)
            assert len(group)==(4 if which is data else 7)and num==7*(37190 if which is data else 48798)
            traces.append([label,records,f'{num:,}',delta,f"{max(float(r['max_error'])for r in group):.2e}"])
        d['STREAM']+='''<article><h3>开始采静息时，实际有几路？</h3>
<p>若预先缺一路，只把实测六路交给对应模型。若七路均在，先用完整静息估计空间关系，任务中失去一路时再补偿。两条路径按已知的采集条件事先选择。每条路径与自己的原实现核对。</p>
<div class="details"><div><strong>1 个数</strong><span>静息六路 · 固定缺失位置</span></div><div><strong>29 个数</strong><span>静息七路 · 允许随后失去一路</span></div><div><strong>0 次</strong><span>对照原实现的判决变化</span></div></div>
<p>只保留五折平均分所需的个人系数。七路时包括一个对称矩阵的 21 项和八个偏移量，共 232 字节。六路时只保存一个偏移量，另需选择相应的固定模型。系数数量不含模型、标识信息、滤波状态与临时内存。</p>'''
        d['STREAM']+=table(['复核方法','记录数','比较次数','变化次数','分数最大绝对差'],traces,3)
        d['STREAM']+='''<p class="caption">前四行沿用 WBCIC 两个面板的所有手部试次，含试运行样本。对六路波形先剔除缺失通道的数字采样，再转为物理量并滤波。后两行覆盖 PhysioNet、OpenBMI、Cho、Dreyer 与 Graz 的历史协方差。各行共享数据。只有工程一致性核对，不能将样本数当作人数或新增的临床证据。</p>
<div class="note">离线复核工具为 <code>Tools/rest_state.py</code>。两种采集情形的命令及输入说明见 <a href="Guide.txt">Guide.txt</a>。</div>'''
        d['STREAM']+=files((650,'primary','逐面板核对'),(650,'projection','五个历史来源'),(650,'bank','固定模型与个人系数'))+'</article>'
    refs={'门锁':'10.82901/nemar.nm000208','电灯':'10.82901/nemar.nm000223','电视':'10.82901/nemar.nm000213','蓝牙音箱':'10.82901/nemar.nm000204','Eye-BCI':'10.1038/s41597-025-04861-9','Won':'10.1038/s41597-022-01509-w','OpenBMI':'10.1093/gigascience/giz002','ds005028':'10.1371/journal.pone.0303390','WBCIC':'10.1038/s41597-025-04826-y','WBCIC · 原始数据':'10.25452/figshare.plus.22671172.v5','Cho':'10.1093/gigascience/gix034','Graz · BNCI 001-2014':'10.3389/fnins.2012.00055','Dreyer':'10.1038/s41597-023-02445-z','PhysioNet':'10.13026/C28G6P','Forenzo &amp; He':'10.1184/R1/23677098.v1','重叠加权':'10.1093/aje/kwy201'}
    d['SOURCES']=' '.join(f'<a href="https://doi.org/{doi}">{title}</a>'for title,doi in refs.items())
    for k,t in d.items():
        assert u.count('@@'+k+'@@')==1,k
        u=u.replace('@@'+k+'@@',t)
    assert '@@'not in u
    return u
