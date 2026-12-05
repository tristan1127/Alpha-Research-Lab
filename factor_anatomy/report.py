"""Streaming private tables and an evidence-linked report; no winner selection."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from data_pipeline.sources.common import digest, fingerprint, read_json, save_bytes, save_json
from data_pipeline.sources.datasets import verify_id
from . import evidence, metrics as m, statistics as stats
from .formulas import PROOF_RULES
from .runner import cells, checked_result, clean, exclusive, selection_gate


def align(records, *, moments=False):
    dates = np.unique(np.concatenate([row['dates'] for group in records for row in group]))
    outputs = []
    for group in records:
        if moments:
            k = group[0]['sums'].shape[0]
            result = {'n':np.zeros((len(group),len(dates))), 'sums':np.zeros((len(group),k,len(dates))),
                      'cross':np.zeros((len(group),k,k,len(dates)))}
            for i,row in enumerate(group):
                columns = np.searchsorted(dates,row['dates'])
                for key in result:
                    result[key][i][...,columns] = row[key]
        else:
            result = np.full((len(group),len(dates)),np.nan)
            for i,row in enumerate(group):
                result[i,np.searchsorted(dates,row['dates'])] = row['values']
        outputs.append(result)
    return outputs


def primary(p, root):
    contrasts = []
    for study in p['scaling_sources']:
        source = next(x for x in p['sources'] if x['name'] == study)
        seeds = source['seeds']
        def selected(arm,seed):
            return checked_result(root/'select'/study/f'{arm}-seed{seed}'/'result.json',p)['views']['full']
        def evaluated(arm,seed):
            return checked_result(root/'evaluate'/study/f'{arm}-seed{seed}'/'result.json',p)['views']['full']
        for control in 'CD':
            values, moments = [], []
            available = True
            for arm in ('A',control):
                numbers, group = [], []
                for seed in seeds:
                    plan = selected(arm,seed)
                    item = plan['pool_diversity'].get('equal_top20',{}).get('position',{}).get('pearson',{}).get('spectrum',{})
                    numbers.append(item.get('effective_rank'))
                    file = root/'select'/study/f'{arm}-seed{seed}'/'full-rank-moments.npz'
                    if not file.exists():
                        available = False
                    else:
                        with np.load(file,allow_pickle=False) as data:
                            group.append({k:data[k] for k in data.files})
                values.append(numbers)
                moments.append(group)
            contrast = {'hypothesis':'H1','study':study,'comparison':f'A-{control}',
                        'endpoint':'Selection Top20 position effective rank',
                        **stats.compare(*values,seeds,p['config'],align(moments,moments=True) if available else None,rank=True)}
            contrasts.append(contrast)
        for method, right, endpoint, hypothesis in [('deduplicated_top20','equal_top20','net','H2'),
                  ('cluster_top20','equal_top20','net','H2'),('equal_top1','fixed_long','adjusted','H3')]:
            values, records = [], []
            for key in (method,right):
                numbers, group = [], []
                for seed in seeds:
                    cell = evaluated('A',seed)
                    outcome_key = f'legacy100_common/{key}'
                    row = cell['outcomes'][outcome_key]
                    numbers.append(row.get('portfolio' if endpoint == 'net' else 'market_adjusted',{}).get('mean_daily'))
                    with np.load(root/'evaluate'/study/f'A-seed{seed}'/'full-series.npz',allow_pickle=False) as data:
                        key_in_file = f'{outcome_key}/{endpoint}'
                        group.append({'dates':data['dates'],'values':data[key_in_file] if key_in_file in data.files else np.full(len(data['dates']),np.nan)})
                values.append(numbers)
                records.append(group)
            contrasts.append({'hypothesis':hypothesis,'study':study,'comparison':f'A {method}-{right}',
                'endpoint':f'Development legacy-common {endpoint} daily portfolio mean',
                **stats.compare(*values,seeds,p['config'],align(records))})
    stats.adjust_family(contrasts,p['config']['primary_family_size'])
    return contrasts


def diversity_rows(identity, pools):
    for pool, layers in pools.items():
        for layer, values in layers.items():
            overlap = np.asarray(values['overlaps'])
            for method in ('pearson','spearman'):
                row = values[method]
                yield {**identity,'pool':pool,'layer':layer,'correlation':method,
                    'mean_absolute_correlation':row['mean_absolute_correlation'], 'finite_pairs':row['finite_pairs'],
                    'expected_pairs':row['expected_pairs'], 'minimum_overlap':int(overlap.min()), 'maximum_overlap':int(overlap.max()),
                    'cluster_count':len(row['clusters']), 'clusters':row['clusters'], **row['spectrum']}


def unavailable_diversity(identity, choices):
    for pool,choice in choices.items():
        if choice['status'] != 'ok':
            for layer in m.LAYERS:
                for method in ('pearson','spearman'):
                    yield {**identity,'pool':pool,'layer':layer,'correlation':method,'status':choice['status']}


def answers_from_results(p, contrasts, structure, aggregates, alignment):
    text = {str(i):[] for i in range(1,7)}
    def fmt(value):
        return 'NA' if value is None else f'{value:.5g}'
    for study in p['scaling_sources']:
        row = next((x for x in structure if x['source']==study and x['arm']=='A' and x['scope']=='probe_final_draws'),None)
        if row:
            features = sorted(row['features'].items(),key=lambda x:-x[1])[:4]
            operators = sorted(row['operators'].items(),key=lambda x:-x[1])[:4]
            text['1'].append(f"{study} A 最终探针的主要特征：{features}；主要算子：{operators}。次数包含全部抽样及重复，完整结构/子树见 CSV。")
        for contrast in (x for x in contrasts if x['study']==study and x['hypothesis'] in ('H1','H2')):
            pair = contrast.get('paired',{})
            time_ci = contrast.get('synchronized_blocks',{}).get('20',{}).get('seed_and_time_ci95')
            text['2'].append(f"{study} {contrast['comparison']}：{contrast['endpoint']} 配对差 {fmt(pair.get('mean'))}，"
                              f"seed 区间 {pair.get('seed_bootstrap_ci95')}，20 日联合区间 {time_ci}；{contrast['status']}。")
        rows = [x for x in aggregates if x['source']==study and x['arm']=='A' and x['view']=='full'
                and x['stage']=='development' and x['cohort']=='legacy100_common']
        baseline = next((x for x in rows if x['method']=='fixed_long'),None)
        for row in (x for x in rows if x['method'] in ('equal_top1','equal_top20')):
            means = {k:row[k]['mean'] for k in ('reward','mean_exposure','mean_abs_exposure','ex_post_beta',
                     'mean_ts_spearman_ic','cross_section_rank_ic','market_adjusted_mean_daily')}
            text['3'].append(f"{study} {row['method']}："+', '.join(f'{k}={fmt(v)}' for k,v in means.items())+
                              f"；可用 seed {row['available_seeds']}/{row['expected_seeds']}。")
            if baseline and row['reward']['mean'] is not None:
                text['4'].append(f"{study} {row['method']} Reward 相对固定做多的均值差 "
                                  f"{fmt(row['reward']['mean']-baseline['reward']['mean'])}。")
        for endpoint in ('portfolio','market_adjusted'):
            observed = [x['spearman'] for x in alignment if x['source']==study and x['arm']=='A' and x['view']=='full'
                        and x['cohort']=='legacy100_common' and x['diagnostic'].endswith(' '+endpoint) and x['spearman'] is not None]
            text['4'].append(f"{study} Selection Reward 与 Development {endpoint} 的候选排序 Spearman，"
                              f"跨 seed 描述均值 {fmt(float(np.mean(observed)) if observed else None)}，有效 seed={len(observed)}。")
    text['2'].append('这些结果区分表达式与实际信号多样性；H2 不可用或区间跨零时，不能认定去冗余改善已建立。H1/H2 也不构成冗余导致 Top20 落后的因果证明。')
    text['3'].append('Beta 是内生等权市场代理下的估计；Selection Beta 在 Development 固定，ex-post Beta 另列。结合 IC 与残差均值判断，不把残差直接称为 Alpha。')
    text['4'].append('Reward 等权平均截断的逐资产 Sharpe-like 分数，数学上区别于实际固定权重组合收益和市场调整收益。上述排序关系衡量观察到的错配程度，不由单个负值证明 Reward 是唯一瓶颈。')
    robust_gain = [x for x in contrasts if x['hypothesis']=='H2' and all(
        x.get('synchronized_blocks',{}).get(str(length),{}).get('seed_and_time_ci95') is not None and
        x['synchronized_blocks'][str(length)]['seed_and_time_ci95'][0] > 0 for length in p['config']['block_lengths'])]
    mismatch = [x['spearman'] for x in alignment if x['arm']=='A' and x['view']=='full' and x['source'] in p['scaling_sources']
                and x['cohort']=='legacy100_common' and x['diagnostic'].endswith(' market_adjusted') and x['spearman'] is not None]
    if robust_gain:
        priority = '优先复核候选筛选/组合模块的信号去冗余：至少一个预设 H2 对比在两个块长的联合区间均为正；这是下一轮验证方向，仍须结合 Holm 家族与全部负面结果。'
    elif mismatch and np.mean(mismatch) <= 0:
        priority = '优先设计 Reward 与评价目标的对齐验证：当前 A/full 的 Selection Reward 与 Development 市场调整收益排序描述均值非正。先验证目标与风险暴露，再考虑生成器结构变化。'
    else:
        priority = '现有预设诊断尚不足以唯一指定需要修改的生产模块。优先保留候选/组合/评价分层证据并补充独立验证；不因熵下降直接修改 Transformer 或 Entropy Control。'
    text['5'].append(priority+' 性能优化优先级另由 performance-profile 的真实阶段与微基准共同判断；本阶段不实施重构。')
    unavailable = sum(x['status']!='ok' for x in contrasts)
    text['6'].append(f'10 项主要检验中 {unavailable} 项不可用；其余区间只能反映既有面板下的 seed/市场时间不确定性。'
                    '无法建立新独立 OOS、可执行盈利、完整风险调整 Alpha、无幸存者偏差的历史股票池或单资产迁移失败的唯一因果解释。Development 已被反复使用。')
    return {key:'\n\n'.join(value) for key,value in text.items()}


def summarize_outcome(identity, outcome):
    rows = outcome.get('assets',[])
    def mean(field):
        values = [row[field] for row in rows if row.get(field) is not None]
        return float(np.mean(values)) if values else None
    return {**identity,'cohort':outcome['cohort'],'method':outcome['method'],'status':outcome['status'],
            'reward':outcome.get('reward'),'portfolio_mean_daily':outcome.get('portfolio',{}).get('mean_daily'),
            'portfolio_sharpe':outcome.get('portfolio',{}).get('sharpe'),
            'gross_mean_daily':outcome.get('gross_portfolio',{}).get('mean_daily'),
            'portfolio_observations':outcome.get('portfolio',{}).get('observations'),
            'market_adjusted_mean_daily':outcome.get('market_adjusted',{}).get('mean_daily'),
            'selection_beta':outcome.get('frozen_beta_fit',{}).get('beta'),
            'ex_post_beta':outcome.get('beta_fit',{}).get('beta'),
            'cross_section_rank_ic':outcome.get('cross_section_ic',{}).get('mean_rank_ic'),
            'mean_exposure':mean('mean_exposure'),'mean_abs_exposure':mean('mean_abs_exposure'),
            'mean_cost':mean('mean_cost'),'mean_turnover':mean('mean_turnover'),
            'mean_ts_pearson_ic':mean('pearson_ic'),'mean_ts_spearman_ic':mean('spearman_ic'),
            'scorable_assets':sum(row['status']=='ok' for row in rows),'asset_count':len(rows),
            'required':outcome.get('required'),'available':outcome.get('available')}


def build(protocol):
    wall,cpu = time.perf_counter(),time.process_time()
    path = Path(protocol).expanduser().resolve()
    p,root = evidence.checked(path),path.parent
    with exclusive(root):
        selection_gate(p,root)
        expected = {str(Path('evaluate')/name/f'{arm}-seed{seed}'/'result.json') for name,_,_,arm,seed in cells(p)}
        for stage in ('diagnose','evaluate'):
            receipt = read_json(root/f'{stage}-complete.json')
            if set(receipt['files']) != {s.replace('evaluate/',stage+'/',1) for s in expected}:
                raise ValueError("Report requires every preregistered cell, including failures")
            for file,sha in receipt['files'].items():
                if digest(root/file) != sha:
                    raise ValueError("Completed diagnostic evidence changed")
        if (root/'factor-anatomy-report.json').exists():
            result = read_json(root/'factor-anatomy-report.json')
            verify_id(result,'report_id')
            for file,sha in result['delivery_files'].items():
                if digest(root/file) != sha:
                    raise ValueError("Final delivery changed")
            return result
        micro = read_json(root/'micro-profile.json')
        if micro.get('code') != p['code'] or micro.get('optimizer_steps') != 0 or micro.get('candidate_generations') != 0:
            raise ValueError("Microprofile code or no-training binding differs")
        identities = ['source','arm','seed','stage','view']
        fields = {
            'factor-formulas.csv':identities+['scope','record_index','frozen_reward','tokens','expression','canonical','shape','length','depth','max_stack','operator_lookback','features','operators','subexpressions','repeated_subexpressions'],
            'factor-diversity.csv':identities+['pool','layer','correlation','mean_absolute_correlation','finite_pairs','expected_pairs','minimum_overlap','maximum_overlap','status','joint_observations','constant_factors','effective_rank','participation_rank','eigenvalues','cluster_count','clusters'],
            'exposure-attribution.csv':identities+['cohort','kind','formula_index','method','symbol','observations','status','score','mean_net','mean_gross','mean_cost','mean_turnover','mean_exposure','mean_abs_exposure','long_fraction','short_fraction','flat_fraction','pearson_ic','spearman_ic','ex_post_beta'],
            'ensemble-comparison.csv':identities+['cohort','method','status','reward','portfolio_mean_daily','portfolio_sharpe','gross_mean_daily','portfolio_observations','market_adjusted_mean_daily','selection_beta','ex_post_beta','cross_section_rank_ic','mean_exposure','mean_abs_exposure','mean_cost','mean_turnover','mean_ts_pearson_ic','mean_ts_spearman_ic','scorable_assets','asset_count','required','available']}
        counts, summaries, alignment, structure, stages = Counter(), [], [], defaultdict(lambda:defaultdict(Counter)), []
        with ExitStack() as streams:
            writers = {}
            for name,columns in fields.items():
                file = root/(name+'.building')
                stream = streams.enter_context(file.open('w',newline=''))
                writers[name] = csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
                writers[name].writeheader()
            def write(name,row):
                row = clean(row)
                writers[name].writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
                counts[name] += 1
            for source,_,_,arm,seed in cells(p):
                selection_path = root/'select'/source/f'{arm}-seed{seed}'/'result.json'
                selection = checked_result(selection_path,p)
                for view,plan in selection['views'].items():
                    identity = dict(zip(identities,[source,arm,seed,'selection',view]))
                    pools = {'selection/shortlist':plan['shortlist_diversity'],
                             **{f'selection/{k}':v for k,v in plan['pool_diversity'].items()}}
                    for row in diversity_rows(identity,pools):
                        write('factor-diversity.csv',row)
                    for row in unavailable_diversity(identity,{f'selection/{k}':v for k,v in plan['choices'].items()}):
                        write('factor-diversity.csv',row)
                stages.append({k:selection[k] for k in ('stage','source','arm','seed','wall_seconds','cpu_seconds','peak_rss_bytes')})
                for stage in ('diagnose','evaluate'):
                    output = root/stage/source/f'{arm}-seed{seed}'/'result.json'
                    result = checked_result(output,p,binding=digest(selection_path))
                    stages.append({k:result[k] for k in ('stage','source','arm','seed','wall_seconds','cpu_seconds','peak_rss_bytes')})
                    identity = dict(zip(identities,[source,arm,seed,'training' if stage=='diagnose' else 'development','all']))
                    if stage == 'diagnose':
                        for row in result['anatomy']['formulas']:
                            write('factor-formulas.csv',{**identity,**row})
                        for scope,frequency in result['anatomy']['frequencies'].items():
                            key = (source,arm,scope)
                            for field in ('features','operators','shape'):
                                structure[key][field].update(frequency[field])
                    for view,findings in result['views'].items():
                        identity = {**identity,'view':view}
                        for row in diversity_rows(identity,findings['diversity']):
                            write('factor-diversity.csv',row)
                        for row in unavailable_diversity(identity,findings['outcomes']):
                            write('factor-diversity.csv',row)
                        for outcome in findings['outcomes'].values():
                            summary = summarize_outcome(identity,outcome)
                            summaries.append(summary)
                            write('ensemble-comparison.csv',summary)
                            for asset in outcome.get('assets',[]):
                                write('exposure-attribution.csv',{**identity,'cohort':outcome['cohort'],'kind':'ensemble',
                                      'method':outcome['method'],**asset})
                        factor_groups = defaultdict(list)
                        for factor in findings['factors']:
                            factor_groups[factor['cohort']].append(factor)
                            for asset in factor['assets']:
                                write('exposure-attribution.csv',{**identity,'cohort':factor['cohort'],'kind':'factor',
                                      'formula_index':factor['formula_index'],**asset})
                        if stage == 'evaluate':
                            rewards = np.asarray(selection['views'][view]['selection_rewards'])
                            for cohort,factors in factor_groups.items():
                                factors.sort(key=lambda x:x['formula_index'])
                                for field in ('portfolio','market_adjusted'):
                                    observed = np.array([x[field]['mean_daily'] if x[field]['mean_daily'] is not None else np.nan for x in factors])
                                    rho,n = m.corr(rewards,observed,2,rank=True)
                                    alignment.append({**identity,'cohort':cohort,'diagnostic':'Selection reward vs Development '+field,
                                                      'spearman':rho,'overlap':n,'expected':len(rewards),'exploratory':True})
        for name in fields:
            temporary = root/(name+'.building')
            # A crash before the final report may leave completed identical CSVs.
            if (root/name).exists():
                if digest(root/name) != digest(temporary):
                    raise ValueError("Partial report differs; do not overwrite history")
            else:
                os.link(temporary,root/name)
            temporary.unlink()
        contrasts = primary(p,root)
        groups = defaultdict(list)
        for row in summaries:
            groups[tuple(row[k] for k in ('source','arm','stage','view','cohort','method'))].append(row)
        aggregates = []
        metrics = ['reward','portfolio_mean_daily','market_adjusted_mean_daily','mean_exposure','mean_abs_exposure',
                   'ex_post_beta','mean_ts_spearman_ic','cross_section_rank_ic','mean_cost','mean_turnover']
        for key,rows in groups.items():
            output = dict(zip(('source','arm','stage','view','cohort','method'),key))
            output.update(expected_seeds=len(rows),available_seeds=sum(r['status']=='ok' for r in rows))
            for metric in metrics:
                values = [r[metric] for r in rows if r.get(metric) is not None]
                output[metric] = {'n':len(values),'mean':float(np.mean(values)) if values else None,
                                  'std':float(np.std(values,ddof=1)) if len(values)>1 else None}
            aggregates.append(output)
        structure_rows = [{**dict(zip(('source','arm','scope'),key)),
                           **{field:dict(values.most_common()) for field,values in value.items()}} for key,value in structure.items()]
        performance = {'code':p['code'],'microprofile':micro,
                       'committed_cells':stages,'report_wall_seconds_before_publication':time.perf_counter()-wall,
                       'report_cpu_seconds_before_publication':time.process_time()-cpu,
                       'scope':'cell timings exclude cached panel loads; stage receipts include them; replay of interrupted uncommitted cells is not measured',
                       'stage_receipts':{stage:read_json(root/file) for stage,file in [('select','selection-freeze.json'),
                                        ('diagnose','diagnose-complete.json'),('evaluate','evaluate-complete.json')]}}
        performance_path = root/'performance-profile.json'
        if not performance_path.exists():
            save_json(performance_path,clean(performance))
        answers = answers_from_results(p,contrasts,structure_rows,aggregates,alignment)
        result = {'protocol_id':p['protocol_id'],'git_commit':p['git_commit'],'code':p['code'],'exploratory_only':True,
                  'answers':answers,'primary_hypotheses':contrasts,'aggregate':aggregates,'per_seed':summaries,
                  'structure_by_source_arm_scope':structure_rows,'reward_alignment':alignment,
                  'source_audit':'source-audit.json','detailed_results':'select/, diagnose/, evaluate/ (bound per-cell JSON and NPZ)',
                  'proof_rules':PROOF_RULES,'delivery_row_counts':dict(counts),'limitations':[
                      'Development 2021-2023 repeatedly used; not a new independent OOS test',
                      'Stooq personal noncommercial authorization; restricted raw/derived data stay private and offline',
                      'Survivorship/revision/identity bias; adjustment algorithm/actions/delistings not independently certified',
                      'Adjusted-open return and hypothetical 3bps costs; no cash/shares, borrow, financing or executable fills',
                      'No future fill; report pairwise overlaps; spectra use joint support, not a repaired pairwise matrix',
                      'Fixed-roster portfolio only on complete dates with identical signal/entry/maturity intervals; missing dates remain missing',
                      'Market proxy is fixed legacy training roster, includes some target assets; no risk-free series or sector/style controls',
                      'Selection beta fixed for Development; holdouts use transported common-asset beta, ex-post beta separately descriptive',
                      'All primary family members retained (Holm family=10); other analyses exploratory; no iid-asset inference',
                      'All cache/probe structures read; signal correlations concern all frozen shortlists, not the quadratic full training cache',
                      'Reference views duplicate upstream evidence and are never independent replicates']}
        lines = ['# Phase 5A-6 — Factor Anatomy & Mechanism Diagnosis','',
                 '已完成冻结规则下的诊断；本报告不启动 Phase 5B、不修改模型、不宣称可交易 Alpha。',
                 f"协议 `{p['protocol_id']}`；代码提交 `{p['git_commit']}`。",'',
                 '## 六个研究问题','']
        questions = ['AlphaGPT 学到了哪些类型的公式？','Top-20 表现不佳是否与信号冗余有关？',
                     '表现来自市场敞口还是预测信息？','Reward 是否存在目标错配？','未来应优先修改哪个模块？','哪些结论仍无法建立？']
        for question,answer in answers.items():
            lines += [f'### {question}. {questions[int(question)-1]}',answer,'']
        lines += ['## 预先指定的主要检验','',
                  '| 来源 | 假设 | 对比 | 状态 | 配对差均值 | Seed 95% CI | Holm p（家族 10） |',
                  '| --- | --- | --- | --- | --- | --- | --- |']
        for row in contrasts:
            pair = row.get('paired',{})
            lines.append(f"| {row['study']} | {row['hypothesis']} | {row['comparison']} | {row['status']} | {pair.get('mean')} | {pair.get('seed_bootstrap_ci95')} | {pair.get('holm_p_two_sided')} |")
            for length,ci in row.get('synchronized_blocks',{}).items():
                lines.append(f"\n{row['study']} {row['comparison']}，同步 {length} 日块：时间区间 {ci.get('time_only_ci95')}，seed+时间区间 {ci.get('seed_and_time_ci95')}，状态 {ci['status']}。\n")
        lines += ['', '## 所有方法与负面结果','',
                  '| 来源 | 臂 | 时段 | 视图 | 资产组 | 方法 | 可用/应有 seed | Reward | 组合日均净收益代理 | 市场调整后日均 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for row in aggregates:
            lines.append('| '+' | '.join(str(row[k]) for k in ('source','arm','stage','view','cohort','method'))+
                f" | {row['available_seeds']}/{row['expected_seeds']} | {row['reward']['mean']} | {row['portfolio_mean_daily']['mean']} | {row['market_adjusted_mean_daily']['mean']} |")
        lines += ['', '## 解释范围与证据位置','',
                  '完整表达式见 factor-formulas.csv；四层相关性和秩见 factor-diversity.csv；逐资产持仓、成本、IC 与 Beta 见 exposure-attribution.csv。',
                  '逐日截面 IC 保存在各单元 NPZ；市场状态、收益/风险贡献、完整矩阵与重叠数量在 JSON。最终 JSON 绑定这些分片的阶段清单。',
                  '所有缺失和失败均保留。未完成或候选不足的组合不能自动减小 K。所有统计都是探索性证据。','']
        lines.extend('- '+x for x in result['limitations'])
        save_bytes(root/'factor-anatomy-report.md', ('\n'.join(lines)+'\n').encode())
        result['delivery_files'] = {name:digest(root/name) for name in [*fields,'performance-profile.json','factor-anatomy-report.md']}
        result['report_id'] = fingerprint(clean(result))
        save_json(root/'factor-anatomy-report.json',clean(result))
        return result
