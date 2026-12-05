"""One writer, bounded scratch, immutable per-cell commits and validated resume."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from data_pipeline.sources.common import digest, fingerprint, read_json, save_json
from factor_anatomy import metrics as m
from factor_anatomy.runner import checked_result, exclusive, publish
from joint_research import runner as legacy
from joint_research.features import MaskedStackVM
from joint_research.scoring import score_positions, aggregate
from . import evidence, selection


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {'wall_seconds': time.perf_counter(), 'cpu_seconds': time.process_time(),
            'peak_rss_bytes': legacy.peak_bytes(), 'input_blocks': r.ru_inblock, 'output_blocks': r.ru_oublock}


def elapsed(start):
    now = usage()
    return {k: now[k] if k == 'peak_rss_bytes' else now[k]-start[k] for k in now}


def limits(root, config):
    scratch = sum(p.stat().st_size for p in (root/'scratch').rglob('*') if p.is_file())
    if scratch > config['max_scratch_gib']*2**30 or legacy.peak_bytes() > config['max_rss_gib']*2**30:
        raise RuntimeError('Resource limit reached; committed cells remain valid')
    return scratch


@contextmanager
def settings(p):
    previous = torch.get_num_threads()
    torch.set_num_threads(p['config']['threads'])
    try:
        with legacy.settings({**p['source']['config'], 'device': 'cpu', 'threads': p['config']['threads']}):
            yield
    finally:
        torch.set_num_threads(previous)


def panels(p):
    source = p['source']
    symbols = source['selection_assets']
    if (source['stage_ends']['selection'] != '2020-12-31' or set(symbols) & set(source['holdout_assets'])
            or source['training_assets'] != symbols):
        raise ValueError('Selection-only roster/time guard')
    result = legacy.panel_for(source, 'selection', symbols)
    if ([s for panel in result for s in panel.symbols] != symbols or any(panel.stage != 'selection' for panel in result)
            or any((panel.dates[panel.dates != ''] > '2020-12-31').any() for panel in result)):
        raise ValueError('Selection loader returned wrong roster or future data')
    g = m.grid(result)
    if (g.dates < '2018-01-01').any() or (g.dates > '2020-12-31').any():
        raise ValueError('Selection scoring dates escaped frozen range')
    # Market uses the same validated native observations, with fixed legacy 80
    # roster; no Training/Development market pass is needed for a Selection beta.
    market_grid = g.subset(p['market']['selection_assets'])
    market = {'dates': g.dates, 'values': m.portfolio(market_grid.labels, market_grid),
              'entry': market_grid.entry_dates[0], 'signal': market_grid.signal_dates[0]}
    return result, g, market


def cache_key(p, g):
    return fingerprint({'manifest': p['source']['manifest_sha256'], 'code': p['code'], 'stage': 'selection',
                        'symbols': g.symbols, 'reward': p['source']['config']['reward'],
                        'arrays': {k: hashlib.sha256(getattr(g, k).tobytes()).hexdigest()
                                   for k in ('dates', 'eligible', 'labels', 'previous', 'exit', 'signal_dates', 'entry_dates')}})


def mapped(path, shape, dtype):
    return np.lib.format.open_memmap(path, mode='w+', dtype=dtype, shape=shape)


def save_arrays(path, arrays):
    """Stream ZIP entries to disk, fsync, then atomically publish; no BytesIO copy."""
    temporary = path.with_suffix('.pending')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            if digest(path) != digest(temporary):
                raise ValueError('Array replay differs from prior uncommitted output')
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def evaluate_candidates(formulas, panel_list, g, reward, positions, reference=(), check=None, market=None):
    rows, counters = [], {'physical_vm_misses': 0, 'vm_panel_executions': 0, 'formula_asset_time': 0,
                          'token_asset_time': 0, 'valid_label_cells': 0, 'valid_position_cells':0,
                          'vm_seconds': 0., 'reward_seconds': 0.}
    vm = MaskedStackVM()
    old = {tuple(x['formula']): x for x in reference}
    for f, formula in enumerate(formulas):
        if check is not None:
            check()
            if f % 64 == 0:
                print(f'candidate VM progress: {f}/{len(formulas)}', flush=True)
        offset, asset_rows, series = 0, [], {}
        net = np.full(g.labels.shape,np.nan)
        positions[f] = np.nan
        for panel in panel_list:
            started = time.perf_counter()
            normalized, valid = vm.execute(formula, panel)
            q = torch.tanh(normalized)
            if q.dtype != torch.float32:
                raise ValueError('Cache must preserve native float32 positions exactly')
            counters['vm_seconds'] += time.perf_counter()-started
            started = time.perf_counter()
            asset_rows.extend(score_positions(q, valid, panel, reward,series=series))
            counters['reward_seconds'] += time.perf_counter()-started
            for a in range(len(panel.symbols)):
                idx = torch.where(panel.score_mask[a])[0].numpy()
                cols = np.searchsorted(g.dates, panel.dates[a, idx+2])
                positions[f, offset+a, cols] = q[a, idx].masked_fill(~valid[a, idx], float('nan')).numpy()
                net[offset+a, cols] = series[panel.symbols[a]]['net']
            offset += len(panel.symbols)
            counters['vm_panel_executions'] += 1
            counters['formula_asset_time'] += panel.cells
            counters['token_asset_time'] += len(formula)*panel.cells
            counters['valid_label_cells'] += int(panel.score_mask.sum())
            counters['valid_position_cells'] += int((panel.score_mask & valid & torch.isfinite(q)).sum())
        row = {'formula': formula, 'reward': aggregate(asset_rows, reward['stability_penalty']),
               'asset_count': len(asset_rows), 'scorable_assets': sum(r['status'] == 'ok' for r in asset_rows),
               'status': 'ok' if all(r['status'] == 'ok' for r in asset_rows) else 'partial_or_invalid'}
        proxy = m.portfolio(net,g)
        row['net_portfolio_mean'] = float(np.nanmean(proxy)) if np.isfinite(proxy).any() else None
        row['portfolio_days'] = int(np.isfinite(proxy).sum())
        fit = m.beta_fit(proxy,market,reward['min_observations']) if market is not None else {'beta':None}
        adjusted = proxy-fit['beta']*market if fit['beta'] is not None else np.full_like(proxy,np.nan)
        row['adjusted_mean'] = float(np.nanmean(adjusted)) if np.isfinite(adjusted).any() else None
        if tuple(formula) in old:
            expected = old[tuple(formula)]
            if abs(row['reward']-expected['reward']) > 1e-8 or row['status'] != expected['status']:
                raise ValueError('Historical Selection Reward drift')
            for a, b in zip(asset_rows, expected['assets'], strict=True):
                if any(a[k] != b[k] for k in ('symbol', 'status', 'observations')) or abs(a['score']-b['score']) > 1e-8:
                    raise ValueError('Historical Selection asset accounting drift')
        rows.append(row)
        counters['physical_vm_misses'] += 1
    positions.flush() if hasattr(positions, 'flush') else None
    return rows, counters


def prepare(p, cell, root, panel_list, g):
    name = f"{cell['arm']}-seed{cell['seed']}"
    scratch = root/'scratch'/name
    scratch.mkdir(parents=True, exist_ok=True)
    ready = scratch/'ready.json'
    key = cache_key(p, g)
    if ready.exists():
        result = checked_result(ready, p)
        if result['cache_key'] != key:
            raise ValueError('Cache key isolation failure')
        return result
    start = usage()
    formulas = sorted({tuple(f) for pool in cell['pools'].values() for f in pool})
    formulas = [list(f) for f in formulas]
    lookup = {tuple(f): i for i, f in enumerate(formulas)}
    size = len(formulas)*g.labels.size*4
    if limits(root, p['config'])+size*2 > p['config']['max_scratch_gib']*2**30:
        raise RuntimeError('Candidate scratch would exceed frozen budget')
    positions = mapped(scratch/'broad.npy', (len(formulas), *g.labels.shape), np.float32)
    market_grid = g.subset(p['market']['selection_assets'])
    market_vector = m.portfolio(market_grid.labels,market_grid)
    rows, counters = evaluate_candidates(formulas, panel_list, g, p['source']['config']['reward'], positions, cell['reference'],
                                        check=lambda: limits(root,p['config']), market=market_vector)
    counters.update(logical_candidates_by_pool={k: len(v) for k,v in cell['pools'].items()},
                    logical_union_upper_bound=sum(len(cell['pools'][k]) for k in
                        (f"T_{p['config']['budgets'][-1]}",f"H_{p['config']['budgets'][-1]}",'reference32')),
                    reused_admissions=sum(map(len, cell['pools'].values()))-len(formulas))
    pools = {}
    started = time.perf_counter()
    for branch in ('T', 'H', 'reference'):
        names = [f'{branch}_{b}' for b in p['config']['budgets']] if branch != 'reference' else ['reference32']
        broad_ids = [lookup[tuple(f)] for f in cell['pools'][names[-1]]]
        # Copy one branch into a compact mmap: advanced indexing must not allocate
        # a full B x asset x date in RAM.
        branch_values = mapped(scratch/'branch.npy', (len(broad_ids), *g.labels.shape), np.float32)
        for j, idx in enumerate(broad_ids):
            branch_values[j] = positions[idx]
        matrix, overlap, timing = selection.pearson_tiles(branch_values, p['config']['minimum_overlap'], p['config']['tile_size'])
        del branch_values
        (scratch/'branch.npy').unlink()
        previous = []
        for pool in names:
            ids = broad_ids[:len(cell['pools'][pool])]
            result = selection.select_pool([rows[i] for i in ids], matrix[:len(ids), :len(ids)],
                                           overlap[:len(ids), :len(ids)], p['config']['minimum_overlap'], previous)
            previous = result['witness']['indices'] or []
            for method in result['methods'].values():
                if method['indices'] is not None:
                    method['indices'] = [ids[i] for i in method['indices']]
            result['witness']['indices'] = [ids[i] for i in previous]
            result['correlation_engine'] = timing
            pools[pool] = result
        limits(root, p['config'])
    counters['correlation_seconds'] = time.perf_counter()-started
    selected = sorted({i for pool in pools.values() for method in pool['methods'].values() for i in (method['indices'] or [])[:20]})
    retained = mapped(scratch/'selected.npy', (len(selected), *g.labels.shape), np.float32)
    for j, i in enumerate(selected):
        retained[j] = positions[i]
    retained.flush()
    del retained, positions
    (scratch/'broad.npy').unlink()
    result = {'protocol_id': p['protocol_id'], 'arm': cell['arm'], 'seed': cell['seed'], 'cache_key': key,
              'pools': pools, 'candidates': rows, 'selected_ids': selected, 'matched_prefix': cell['matched_prefix'],
              'cache_count': cell['cache_count'], 'arrays': {'selected.npy': digest(scratch/'selected.npy')},
              'performance': {**elapsed(start), **counters, 'retained_position_bytes': (scratch/'selected.npy').stat().st_size}}
    return publish(ready, result)


def compact_diversity(values, cfg):
    result = m.diversity(values, cfg['minimum_overlap'], .9)
    return {method: {k: v for k,v in result[method].items() if k not in ('matrix', 'clusters')}
            for method in ('pearson', 'spearman')}


def diagnose(p, plan, match, root, panel_list, g, market):
    name = f"{plan['arm']}-seed{plan['seed']}"
    scratch, output = root/'scratch'/name, root/'select'/name
    output.mkdir(parents=True, exist_ok=True)
    start = usage()
    selected = np.load(scratch/'selected.npy', mmap_mode='r', allow_pickle=False)
    lookup = {idx: j for j, idx in enumerate(plan['selected_ids'])}
    reward, cfg = p['source']['config']['reward'], p['config']
    choices = {}
    for pool, view in plan['pools'].items():
        for method, sequence in view['methods'].items():
            for label, k in [(f'fixed{k}', k) for k in cfg['top_k']] + [('matched', match[pool])]:
                selected_choice = selection.choice(sequence,k or 0)
                if k is None:
                    selected_choice.update(status='unavailable_matched_capacity',required=None)
                choices[f'{pool}/{method}/{label}'] = selected_choice
    unique = {tuple(c['indices']) for c in choices.values() if c['status'] == 'ok'}
    needed = sorted({i for indices in unique for i in indices})
    layer_ids = {idx: j for j, idx in enumerate(needed)}
    layers = {key: mapped(scratch/f'{key}.npy', (len(needed), *g.labels.shape), np.float64 if key == 'net' else np.float32)
              for key in ('raw', 'normalized', 'net')}
    limits(root, cfg)
    for j, idx in enumerate(needed):
        limits(root,cfg)
        # Small selected union only. Broad Reward + position shared their first
        # VM execution; this second execution observes raw/normalized layers.
        _, values = m.collect([plan['candidates'][idx]['formula']], panel_list, reward)
        if not np.array_equal(values['position'][0], selected[lookup[idx]], equal_nan=True):
            raise ValueError('Selected signal replay differs from lossless cache')
        for key in layers:
            layers[key][j] = values[key][0]
    outcomes, artifacts, serialization_seconds = {}, {}, 0.
    for indices in sorted(unique):
        indices = list(indices)
        q = m.combine(selected, [lookup[i] for i in indices])
        accounting = m.account(q, g, reward)
        proxy = m.portfolio(accounting['net'], g)
        mp = m.portfolio(m.align_market(market, g), g)
        fit = m.beta_fit(proxy, mp, reward['min_observations'])
        adjusted = proxy-fit['beta']*mp if fit['beta'] is not None else np.full_like(proxy, np.nan)
        asset_keys = ('mean_exposure','mean_abs_exposure','mean_turnover','mean_gross','mean_net','mean_cost',
                      'long_fraction','short_fraction','flat_fraction','pearson_ic','spearman_ic')
        valid_rows = [r for r in accounting['rows'] if r['status'] == 'ok']
        ic = m.cross_section_ic(q, g, cfg['minimum_cross_section'])
        ic.pop('daily')
        ident = fingerprint(indices)
        position = selected[[lookup[i] for i in indices]]
        diversity = {'position': compact_diversity(position, cfg)}
        for layer, array in layers.items():
            diversity[layer] = compact_diversity(array[[layer_ids[i] for i in indices]], cfg)
        summary = {'reward': accounting['reward'], 'scorable_assets': len(valid_rows), 'assets': len(g.symbols),
                   'equal_asset_means': {k: float(np.mean([r[k] for r in valid_rows])) if len(valid_rows) == len(g.symbols)
                                        and all(r.get(k) is not None for r in valid_rows) else None for k in asset_keys},
                   'net_portfolio': m.return_summary(proxy), 'market_adjusted': m.return_summary(adjusted),
                   'selection_beta': fit, 'cross_section_ic': ic, 'diversity': diversity,
                   'effective_rank_over_k': diversity['position']['pearson']['spectrum']['effective_rank']/len(indices)
                         if diversity['position']['pearson']['spectrum']['effective_rank'] is not None else None}
        centered = position.astype(np.float64)
        for factor in centered:
            finite = np.isfinite(factor)
            if finite.any():
                factor -= factor[finite].mean()
        moments = m.rank_moments(centered)
        arrays = {'dates': g.dates, 'net': proxy, 'adjusted': adjusted, **moments}
        filename = f'ensemble-{ident}.npz'
        serialization_start = time.perf_counter()
        save_arrays(output/filename, arrays)
        serialization_seconds += time.perf_counter()-serialization_start
        artifacts[filename] = digest(output/filename)
        outcomes[ident] = summary
    for c in choices.values():
        if c['status'] == 'ok':
            c['ensemble_id'] = fingerprint(c['indices'])
    # Broad candidate identity/order stays private. The report uses a whitelist.
    result = {'protocol_id': p['protocol_id'], 'arm': plan['arm'], 'seed': plan['seed'],
              'plan': {k:v for k,v in plan.items() if k not in ('arrays','result_id')},
              'matched_k': match, 'choices': choices, 'ensembles': outcomes, 'arrays': artifacts,
              'performance': {'candidate_pass': plan['performance'], 'diagnostics': {**elapsed(start),
                  'physical_vm_misses': len(needed), 'vm_panel_executions': len(needed)*len(panel_list),
                  'formula_asset_time': len(needed)*sum(x.cells for x in panel_list),
                  'valid_label_cells':len(needed)*sum(int(x.score_mask.sum()) for x in panel_list),
                  'token_asset_time': sum(len(plan['candidates'][i]['formula']) for i in needed)*sum(x.cells for x in panel_list),
                  'serialization_seconds':serialization_seconds,
                  'unique_ensembles': len(unique), 'reused_ensembles': sum(c['status']=='ok' for c in choices.values())-len(unique),
                  'output_bytes': sum((output/f).stat().st_size for f in artifacts), 'scratch_bytes': limits(root,cfg)}}}
    for value in layers.values():
        value.flush()
    layers.clear()
    del selected
    return publish(output/'result.json', result)


def selection_gate(p, root):
    gate = read_json(root/'selection-freeze.json')
    expected = {f'select/{name}/result.json' for name in p['cells']}
    if gate['protocol_id'] != p['protocol_id'] or set(gate['files']) != expected:
        raise ValueError('All 30 Selection cells must be accounted for')
    for file, sha in gate['files'].items():
        if digest(root/file) != sha:
            raise ValueError('Committed Selection cell changed')
        checked_result(root/file, p)
    return gate


def run(protocol):
    path = Path(protocol).expanduser().resolve()
    p, root = evidence.checked(path), evidence.output_dir(path.parent)
    with exclusive(root), settings(p):
        if (root/'selection-freeze.json').exists():
            return selection_gate(p, root)
        start = usage()
        panel_list, g, market = panels(p)
        load_profile = elapsed(start)
        for seed in p['config']['seeds']:
            plans = {}
            for arm in p['config']['arms']:
                name = f'{arm}-seed{seed}'
                target = root/'select'/name/'result.json'
                plans[arm] = checked_result(target,p)['plan'] if target.exists() else prepare(p,p['cells'][name],root,panel_list,g)
            match = {pool: selection.matched_k(plans,pool) for pool in plans['A']['pools']}
            for arm in p['config']['arms']:
                name = f'{arm}-seed{seed}'
                target = root/'select'/name/'result.json'
                if not target.exists():
                    diagnose(p,plans[arm],match,root,panel_list,g,market)
                    print(f'{name}: committed Selection cell', flush=True)
                else:
                    result = checked_result(target,p)
                    if result['matched_k'] != match:
                        raise ValueError('Matched-K changed on resume')
                shutil.rmtree(root/'scratch'/name, ignore_errors=True)
        files = {f'select/{name}/result.json': digest(root/'select'/name/'result.json') for name in p['cells']}
        gate = {'protocol_id':p['protocol_id'], 'files':files, 'panel_load':load_profile, 'performance':elapsed(start)}
        save_json(root/'selection-freeze.json',gate)
        return selection_gate(p,root)


def inspect(protocol):
    path = Path(protocol).expanduser().resolve()
    p = evidence.checked(path)
    done = [name for name in p['cells'] if (path.parent/'select'/name/'result.json').exists()]
    for name in done:
        checked_result(path.parent/'select'/name/'result.json',p)
    if (path.parent/'selection-freeze.json').exists():
        selection_gate(p,path.parent)
    if (path.parent/'shareable'/'report-commit.json').exists():
        from .report import checked_report
        checked_report(path.parent,p)
    return {'protocol_id':p['protocol_id'], 'expected_cells':len(p['cells']), 'completed_cells':len(done),
            'missing_cells':[name for name in p['cells'] if name not in done],
            'selection_only':True, 'report_complete':(path.parent/'shareable'/'report-commit.json').exists()}
