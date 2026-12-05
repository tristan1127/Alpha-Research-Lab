"""Whitelisted aggregates only; fixed four-test family and fixed-ensemble blocks."""
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from data_pipeline.sources.common import digest, read_json, save_bytes, save_json
from factor_anatomy.runner import checked_result, clean, exclusive
from factor_anatomy.statistics import adjust_family, block_weights
from joint_research.report import paired, interval
from . import evidence
from .runner import selection_gate, usage, elapsed

REPORT_FILES = ('phase5a7-report.md','phase5a7-report.json','candidate-capacity.csv','ensemble-summary.csv','performance-profile.json')
LIMITATIONS = [
    'Selection 2018–2020 is already exposed; all results are exploratory diagnostics, not fresh confirmation.',
    'No training, new proposals, Development, 58-asset holdout or dates from 2024 onward are part of v1.',
    'Greedy capacity depends on order. A failure does not prove no feasible Top-20 exists; witness capacity is a lower bound.',
    'Connected components include graph chaining; component count is not maximum independent-set size.',
    'Logical budgets count failed formulas. SHA-256 samples cached unique formulas, not historical proposal probabilities.',
    'Canonical equivalence uses only the original finite-input, identical-mask proof rules; no rewritten expressions are evaluated.',
    'Matched K is a separate Selection-determined comparison across all five methods and all three arms; it is not Top-20.',
    'Reward averages bounded per-asset scores including penalties. Portfolio proxies require fixed-roster, same-interval complete dates.',
    'Market adjustment uses the fixed legacy 80-asset proxy and Selection beta, not CAPM alpha or executable account returns.',
    'Synchronized circular blocks hold lists, order, positions, weights, beta and costs fixed; they do not measure candidate-selection uncertainty.',
    'Exact sign flips are symmetry-based reference p-values, not randomized causal effects. Missing seeds are never deleted.',
    'Caches are bounded unions, not exhaustive cache audits; observed concentration cannot establish generation-wide collapse.'
]


def primary(results, cfg):
    seeds = cfg['seeds']
    def endpoint(arm, seed, pool):
        row = results.get(f'{arm}-seed{seed}')
        if row is None:
            return None
        n = row['plan']['pools'][pool]['methods']['correlation_greedy']['capacity']
        return min(20,n) if n is not None else None
    broad, small = cfg['budgets'][-1],cfg['budgets'][0]
    specs = [(f'T{broad} A-C',('A',f'T_{broad}'),('C',f'T_{broad}')),
             (f'T{broad} A-D',('A',f'T_{broad}'),('D',f'T_{broad}')),
             (f'A T{broad}-T{small}',('A',f'T_{broad}'),('A',f'T_{small}')),
             (f'A H{broad}-T{broad}',('A',f'H_{broad}'),('A',f'T_{broad}'))]
    out = []
    for name, left, right in specs:
        a, b = ([endpoint(arm, seed, pool) for seed in seeds] for arm,pool in (left,right))
        missing = any(x is None for x in a+b)
        row = {'name':name, 'status':'unavailable_missing_seed' if missing else 'ok', 'seeds':seeds,
               'left':a, 'right':b, 'differences':[x-y if x is not None and y is not None else None for x,y in zip(a,b)],
               'family_size_including_unavailable':4, 'bootstrap_replicates':cfg['bootstrap_replicates']}
        if not missing:
            row['paired'] = paired(a,b,seeds,replicates=cfg['bootstrap_replicates'],seed=cfg['bootstrap_seed'])
        out.append(row)
    adjust_family(out,4)
    return out


def fixed_draws(arrays, length, cfg):
    """Fixed-ensemble returns and effective rank on common per-date moments."""
    days, k = len(arrays['dates']), arrays['sums'].shape[0]
    if days < length:
        return None
    samples = []
    for weights in block_weights(days,length,cfg['bootstrap_replicates'],cfg['bootstrap_seed']):
        result = []
        for key in ('net','adjusted'):
            good = np.isfinite(arrays[key])
            count = weights @ good.astype(float)
            mean = (weights @ np.where(good,arrays[key],0.))/np.maximum(count,1)
            mean[count < cfg['minimum_overlap']] = np.nan
            result.append(mean)
        n = weights @ arrays['n']
        sums = weights @ arrays['sums'].T
        cross = np.einsum('bd,ijd->bij',weights,arrays['cross'],optimize=True)
        cov = cross-sums[:,:,None]*sums[:,None,:]/np.maximum(n[:,None,None],1)
        sd = np.sqrt(np.diagonal(cov,axis1=-2,axis2=-1).clip(min=0))
        denom = sd[:,:,None]*sd[:,None,:]
        corr = np.divide(cov,denom,out=np.zeros_like(cov),where=(denom>0)&(sd[:,:,None]>1e-14)&(sd[:,None,:]>1e-14)).clip(-1,1)
        eigen = np.linalg.eigvalsh(corr).clip(min=0)
        probs = np.divide(eigen,eigen.sum(1,keepdims=True),out=np.zeros_like(eigen),where=eigen.sum(1,keepdims=True)>1e-12)
        logs = np.zeros_like(probs)
        np.log(probs,out=logs,where=probs>0)
        rank = np.exp(-(probs*logs).sum(1))
        rank[eigen.sum(1)<1e-12] = 0
        rank[n < cfg['minimum_overlap']] = np.nan
        result.extend([rank, rank/k])
        samples.append(np.stack(result,axis=1))
    return np.concatenate(samples)


def uncertainty(results, root, cfg):
    """All A-C/A-D fixed-K and matched-K comparisons; no reselection.

    A shared union calendar and identical RNG draws synchronize every ensemble.
    One replicate cache per pool bounds memory and reuses identical ensembles.
    """
    calendars = []
    for name, row in results.items():
        if row['arrays']:
            with np.load(root/'select'/name/next(iter(row['arrays'])),allow_pickle=False) as z:
                calendars.append(z['dates'])
    calendar = np.unique(np.concatenate(calendars)) if calendars else np.array([],dtype='U10')
    all_keys = sorted(next(iter(results.values()))['choices'])
    output = []
    for pool in sorted({k.split('/')[0] for k in all_keys}):
        cache, support = {}, {}
        def draws(name, choice, length):
            key = (name,choice['ensemble_id'],length)
            if key not in cache:
                with np.load(root/'select'/name/f"ensemble-{choice['ensemble_id']}.npz",allow_pickle=False) as z:
                    columns = np.searchsorted(calendar,z['dates'])
                    arrays = {'dates':calendar}
                    for field in ('net','adjusted','n','sums','cross'):
                        value = z[field]
                        fill = np.nan if field in ('net','adjusted') else 0.
                        arrays[field] = np.full((*value.shape[:-1],len(calendar)),fill)
                        arrays[field][...,columns] = value
                cache[key] = fixed_draws(arrays,length,cfg)
                support[key] = np.stack([np.isfinite(arrays['net']),np.isfinite(arrays['adjusted']),arrays['n']])
            return cache[key]
        for key in (k for k in all_keys if k.startswith(pool+'/')):
            for control in ('C','D'):
                entry = {'choice':key,'comparison':f'A-{control}','exploratory':True,'blocks':{}}
                pairs = [(f'A-seed{s}',f'{control}-seed{s}') for s in cfg['seeds']]
                if any(results[name]['choices'][key]['status'] != 'ok' for pair in pairs for name in pair):
                    entry['status'] = 'unavailable_missing_seed_or_candidates'
                    output.append(entry)
                    continue
                entry['status'] = 'ok'
                for length in cfg['block_lengths']:
                    if len(calendar) < length:
                        entry['blocks'][str(length)] = {'status':'unavailable_calendar_length'}
                        continue
                    deltas = []
                    for left,right in pairs:
                        lc,rc = results[left]['choices'][key],results[right]['choices'][key]
                        delta = draws(left,lc,length)-draws(right,rc,length)
                        a,b = support[left,lc['ensemble_id'],length],support[right,rc['ensemble_id'],length]
                        common = np.minimum(a,b)
                        counts = np.concatenate([w @ common.T for w in block_weights(len(calendar),length,
                            cfg['bootstrap_replicates'],cfg['bootstrap_seed'])])
                        for i,field in enumerate((0,1,2,2)):
                            delta[counts[:,field] < cfg['minimum_overlap'],i] = np.nan
                        deltas.append(delta)
                    delta = np.stack(deltas,axis=1)
                    rng = np.random.default_rng(cfg['joint_seed'])
                    indices = rng.integers(len(pairs),size=delta.shape[:2])
                    joint = np.take_along_axis(delta,indices[:,:,None],axis=1).mean(1)
                    fixed = delta.mean(1)
                    entry['blocks'][str(length)] = {metric: {'status':'ok' if np.isfinite(fixed[:,i]).all() and np.isfinite(joint[:,i]).all()
                        else 'unavailable_resampled_support',
                        'time_only_ci95':interval(fixed[:,i]) if np.isfinite(fixed[:,i]).all() else None,
                        'seed_and_time_ci95':interval(joint[:,i]) if np.isfinite(joint[:,i]).all() else None}
                        for i,metric in enumerate(('net_mean','adjusted_mean','effective_rank','effective_rank_over_k'))}
                    entry['blocks'][str(length)].update(replicates=cfg['bootstrap_replicates'],calendar_dates=len(calendar))
                output.append(entry)
    return output


def aggregate_rows(results):
    capacities, ensembles = [], []
    for name, result in results.items():
        plan = result['plan']
        for pool, view in plan['pools'].items():
            for method, seq in view['methods'].items():
                capacities.append({'arm':result['arm'],'seed':result['seed'],'pool':pool,'method':method,
                    'matched_prefix':plan['matched_prefix'],'cache_count':plan['cache_count'],**view['counts'],
                    **view['position_pairs'],**view['graph'],'capacity':seq['capacity'],
                    'capacity_capped20':min(20,seq['capacity']) if seq['capacity'] is not None else None,
                    'status':seq['status'],'witness_status':view['witness']['status'],
                    'witness_preserved':view['witness']['preserved'],
                    'witness_lower_bound':view['witness']['feasible_capacity_lower_bound']})
        for key, choice in result['choices'].items():
            pool,method,analysis = key.split('/')
            row = {'arm':result['arm'],'seed':result['seed'],'pool':pool,'method':method,'analysis':analysis,
                   'k':choice['required'],'capacity':choice['capacity'],'status':choice['status']}
            if choice['status']=='ok':
                s = result['ensembles'][choice['ensemble_id']]
                row.update(reward=s['reward'],scorable_assets=s['scorable_assets'],**s['equal_asset_means'],
                           net_portfolio_mean=s['net_portfolio']['mean_daily'],adjusted_mean=s['market_adjusted']['mean_daily'],
                           portfolio_days=s['net_portfolio']['observations'],selection_beta=s['selection_beta']['beta'],
                           cross_section_rank_ic=s['cross_section_ic']['mean_rank_ic'],effective_rank_over_k=s['effective_rank_over_k'])
                for layer, diag in s['diversity'].items():
                    for kind in ('pearson','spearman'):
                        row.update({f'{layer}_{kind}_{field}':diag[kind][field] for field in ('mean_absolute_correlation','finite_pairs','expected_pairs')})
                        row.update({f'{layer}_{kind}_{field}':diag[kind]['spectrum'].get(field) for field in ('effective_rank','participation_rank','joint_observations','constant_factors')})
            ensembles.append(row)
    return capacities,ensembles


def csv_bytes(rows):
    stream = StringIO()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def checked_report(root,p):
    receipt = read_json(root/'shareable'/'report-commit.json')
    if receipt['protocol_id'] != p['protocol_id'] or set(receipt['files']) != set(REPORT_FILES):
        raise ValueError('Report protocol mismatch')
    for name,sha in receipt['files'].items():
        if digest(root/'shareable'/name) != sha:
            raise ValueError('Shareable report changed')
    return read_json(root/'shareable'/'phase5a7-report.json')


def build(protocol):
    path = Path(protocol).expanduser().resolve()
    p,root = evidence.checked(path),evidence.output_dir(path.parent)
    with exclusive(root):
        gate = selection_gate(p,root)
        if (root/'shareable'/'report-commit.json').exists():
            return checked_report(root,p)
        start = usage()
        results = {name:checked_result(root/'select'/name/'result.json',p) for name in p['cells']}
        capacities,ensembles = aggregate_rows(results)
        contrasts = primary(results,p['config'])
        blocks = uncertainty(results,root,p['config'])
        report = clean({'schema':evidence.SCHEMA,'protocol_id':p['protocol_id'],'source_protocol_id':p['source']['protocol_id'],
            'candidate_lists_hash':p['candidate_lists_hash'],'code':p['code'],'git_commit':p['git_commit'],
            'approved_audit_sha256':p['approved_audit_sha256'],'stage':'selection','range':p['range'],
            'expected_cells':30,'completed_cells':len(results),'primary_contrasts':contrasts,
            'candidate_capacity':capacities,'ensembles':ensembles,'exploratory_fixed_ensemble_uncertainty':blocks,
            'limitations':LIMITATIONS,'statistical_rules':{k:p['config'][k] for k in ('bootstrap_replicates','bootstrap_seed','joint_seed','block_lengths','primary_family_size')}})
        folder = root/'shareable'
        folder.mkdir(exist_ok=True)
        if any(f.name not in REPORT_FILES for f in folder.iterdir()):
            raise ValueError('Unexpected file in shareable output; do not publish private artifacts')
        # Crash before the receipt leaves an unpublished generation. Replace only
        # these five owned files; committed generations are never overwritten.
        for filename in REPORT_FILES:
            (folder/filename).unlink(missing_ok=True)
        save_json(folder/'phase5a7-report.json',report)
        save_bytes(folder/'candidate-capacity.csv',csv_bytes(capacities))
        save_bytes(folder/'ensemble-summary.csv',csv_bytes(ensembles))
        lines = ['# Phase 5A-7 — Selection-only candidate diversity', '',
                 f"Protocol: `{p['protocol_id']}`. All {len(results)}/30 cells committed.", '',
                 '| Primary diagnostic | Mean | Median | Exact p | Holm p (family 4) |', '|---|---:|---:|---:|---:|']
        for row in contrasts:
            stat = row.get('paired',{})
            lines.append('| '+row['name']+' | '+' | '.join(str(stat.get(k,'unavailable')) for k in ('mean','median','exact_sign_flip_p_two_sided','holm_p_two_sided'))+' |')
        lines += ['', 'Every seed, failed combination, filtering stage, fixed K and matched K is retained in the two aggregate CSVs and JSON.',
                  'The JSON also records all ten primary paired differences and seed intervals, four-layer selected-ensemble diagnostics, and synchronized 20/60-day intervals.', '', *['- '+x for x in LIMITATIONS]]
        save_bytes(folder/'phase5a7-report.md',('\n'.join(lines)+'\n').encode())
        profile = {'protocol_id':p['protocol_id'],'cells':{name:r['performance'] for name,r in results.items()},
                   'last_selection_invocation':gate['performance'],'panel_load':gate['panel_load'],
                   'report':elapsed(start),'units':'seconds, bytes, OS input/output block counters',
                   'measurement_scope':'Committed work only; interrupted uncommitted work is not reconstructible. RSS is process high-water.'}
        save_json(folder/'performance-profile.json',clean(profile))
        files = {f:digest(folder/f) for f in REPORT_FILES}
        if sum((folder/f).stat().st_size for f in files) > 32*2**20:
            raise RuntimeError('Compact aggregate report exceeded 32 MiB; not committed')
        save_json(folder/'report-commit.json',{'protocol_id':p['protocol_id'],'files':files})
        return report
