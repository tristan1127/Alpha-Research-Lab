"""Resumable diagnostic stages; Selection must finish globally before Development."""
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch

from data_pipeline.sources.common import digest, fingerprint, read_json, save_bytes, save_json
from joint_research import runner as legacy
from . import evidence, metrics as m
from .formulas import decode, frequencies


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_npz(path, arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    save_bytes(path, stream.getvalue())


@contextmanager
def exclusive(root):
    """One writer; dead local process locks are recoverable without deleting results."""
    path = root / '.writer.json'
    if path.exists():
        lock = read_json(path)
        if lock['host'] != socket.gethostname():
            raise RuntimeError("Writer lock belongs to another host")
        try:
            os.kill(lock['pid'], 0)
        except ProcessLookupError:
            path.unlink()
        else:
            raise RuntimeError("Another diagnostic writer is active")
    with path.open('x') as stream:
        json.dump({'host': socket.gethostname(), 'pid': os.getpid()}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def cells(p):
    for source in p['sources']:
        path = Path(source['path'])
        original = read_json(path)
        for arm in original['config']['arms']:
            for seed in original['config']['seeds']:
                yield source['name'], path, original, arm, seed


def cohorts(p, view):
    protocol = view['protocol']
    if 'robustness' in p:
        return {k: v for k, v in p['robustness']['cohorts'].items() if set(v) <= set(protocol['roster'])}
    return {'common': protocol['selection_assets'], 'asset_holdout': protocol['holdout_assets']}


def checked_result(path, p, *, binding=None):
    result = read_json(path)
    if result['protocol_id'] != p['protocol_id'] or (binding is not None and result['selection_sha256'] != binding):
        raise ValueError("Diagnostic stage binding changed")
    stored = result.pop('result_id')
    if fingerprint(result) != stored:
        raise ValueError("Diagnostic result changed")
    result['result_id'] = stored
    for name, expected in result.get('arrays', {}).items():
        if digest(path.parent / name) != expected:
            raise ValueError("Diagnostic array changed")
    return result


def publish(path, result):
    result = clean(result)
    result['result_id'] = fingerprint(result)
    save_json(path, result)
    return result


def selection_gate(p, root):
    path = root / 'selection-freeze.json'
    gate = read_json(path)
    if gate['protocol_id'] != p['protocol_id']:
        raise ValueError("Wrong Selection gate")
    expected_paths = {str(Path('select') / name / f'{arm}-seed{seed}' / 'result.json') for name, _, _, arm, seed in cells(p)}
    if set(gate['files']) != expected_paths:
        raise ValueError("Every source/arm/seed must finish Selection first")
    for relative, expected in gate['files'].items():
        path = root / relative
        if digest(path) != expected:
            raise ValueError("Selection changed after global freeze")
        checked_result(path, p)
    return gate


class Panels:
    """Small stage-local cache of existing compact bridges, never prices or VM outputs."""
    def __init__(self):
        self.cache, self.timings = {}, []

    def get(self, p, stage, symbols):
        key = (p['manifest'], stage, tuple(symbols), p['config']['formula_length'])
        if key not in self.cache:
            wall, cpu = time.perf_counter(), time.process_time()
            self.cache[key] = legacy.panel_for(p, stage, list(symbols))
            self.timings.append({'stage': stage, 'assets': len(symbols), 'wall_seconds': time.perf_counter()-wall,
                                 'cpu_seconds': time.process_time()-cpu})
        return self.cache[key]

    def market(self, p, stage):
        original, symbols = p['market']['protocol'], p['market']['symbols']
        stages = ['training', 'selection', 'development'][:['training', 'selection', 'development'].index(stage)+1]
        parts = [m.market_proxy(self.get(original, s, symbols)) for s in stages]
        return {**parts[-1], **{key: np.concatenate([x[key] for x in parts]) for key in ('dates','values','entry','signal')}}


def diversity_row(values, spec):
    return m.diversity(values, spec['minimum_overlap'], spec['correlation_threshold'])


def fit_rules(g, arrays, original, view, spec, market):
    full = {name: diversity_row(values, spec) for name, values in arrays.items()}
    matrix = full['position']['pearson']['matrix']
    choices, fits, rank_arrays, pool_diversity, factor_fits = {}, {}, {}, {}, {}
    allowed = {'selection': g.symbols, **{k: v for k, v in cohorts(original, view).items() if set(v) <= set(g.symbols)}}
    threshold, _ = m.regime_state(market, g)
    for method in spec['methods']:
        for k in spec['top_k']:
            key = f'{method}_top{k}'
            chosen = m.choose(matrix, k, method)
            choices[key] = chosen
            if chosen['status'] != 'ok':
                continue
            q = m.combine(arrays['position'], chosen['indices'])
            pool_diversity[key] = {name: m.subset_diversity(full[name], values, chosen['indices'],
                spec['minimum_overlap'], spec['correlation_threshold']) for name, values in arrays.items()}
            fits[key] = {}
            for cohort, symbols in allowed.items():
                sub = g.subset(symbols)
                idx = [g.symbols.index(s) for s in symbols]
                values = m.account(q[idx], sub, view['protocol']['config']['reward'])['net']
                proxy = m.portfolio(values, sub)
                fit = m.beta_fit(proxy, m.portfolio(m.align_market(market, sub), sub),
                                 view['protocol']['config']['reward']['min_observations'])
                fits[key][cohort] = {**fit, 'fit_period': 'Selection 2018-2020', 'fit_assets': symbols}
            if method == 'equal' and k == 20:
                rank_arrays = m.rank_moments(arrays['position'][chosen['indices']])
    baseline_fits = {}
    for cohort, symbols in allowed.items():
        sub = g.subset(symbols)
        idx = [g.symbols.index(s) for s in symbols]
        mp = m.portfolio(m.align_market(market, sub), sub)
        factor_fits[cohort] = [m.beta_fit(m.portfolio(net[idx], sub), mp, view['protocol']['config']['reward']['min_observations'])
                               for net in arrays['net']]
        result = m.account(np.ones_like(sub.labels, dtype=np.float32), sub, view['protocol']['config']['reward'])
        baseline_fits[cohort] = {**m.beta_fit(m.portfolio(result['net'], sub), m.portfolio(m.align_market(market, sub), sub),
                                           view['protocol']['config']['reward']['min_observations']),
                                'fit_period': 'Selection 2018-2020', 'fit_assets': symbols}
    return {'formulas': [x['formula'] for x in view['ranking']], 'selection_rewards': [x['reward'] for x in view['ranking']],
            'selection_assets': g.symbols, 'origin': view['origin'], 'choices': choices, 'fits': fits,
            'fixed_long_fits': baseline_fits, 'factor_fits': factor_fits, 'regime_threshold': threshold,
            'pool_diversity': pool_diversity, 'shortlist_diversity': full}, rank_arrays


def diagnose_view(g, arrays, plan, reward, market, cohorts_to_use, spec, *, development):
    outcomes, factors, diversity, series = {}, [], {}, {'dates': g.dates}
    def store_daily_ic(summary, key):
        daily = summary['cross_section_ic'].pop('daily')
        series[f'{key}/rank_ic'] = np.array([r['rank_ic'] if r['rank_ic'] is not None else np.nan for r in daily])
        series[f'{key}/rank_ic_assets'] = np.array([r['assets'] for r in daily],dtype=np.int32)
        summary['cross_section_ic']['series_key'] = f'{key}/rank_ic'
    for cohort, symbols in cohorts_to_use.items():
        idx = [g.symbols.index(s) for s in symbols]
        sub = g.subset(symbols)
        factors_in_cohort = arrays['position'][:, idx]
        full_diversity = {name: diversity_row(values[:,idx], spec) for name, values in arrays.items()}
        diversity[f'{cohort}/shortlist'] = full_diversity
        for i, q in enumerate(factors_in_cohort):
            fit_cohort = cohort if cohort in plan['factor_fits'] else 'selection'
            summary, _, _ = m.attribution(q, sub, reward, market,
                fit=plan['factor_fits'][fit_cohort][i] if development else None,
                regime_threshold=plan['regime_threshold'] if development else None, freeze_regime=development,
                minimum_cross_section=spec['minimum_cross_section'])
            store_daily_ic(summary,f'{cohort}/factor{i}')
            factors.append({'cohort': cohort, 'formula_index': i, **summary})
        for key, choice in plan['choices'].items():
            outcome_key = f'{cohort}/{key}'
            if choice['status'] != 'ok':
                outcomes[outcome_key] = {'cohort': cohort, 'method': key, **choice}
                continue
            indices = choice['indices']
            q = m.combine(factors_in_cohort, indices)
            fits = plan['fits'][key]
            fitted_cohort = cohort if cohort in fits else 'selection'
            summary, paths, accounting = m.attribution(q, sub, reward, market,
                fit=fits[fitted_cohort] if development else None,
                regime_threshold=plan['regime_threshold'] if development else None, freeze_regime=development,
                minimum_cross_section=spec['minimum_cross_section'])
            store_daily_ic(summary,outcome_key)
            outcomes[outcome_key] = {'cohort': cohort, 'method': key, 'status': 'ok', 'indices': indices,
                'beta_transport': fitted_cohort != cohort, 'fit_cohort': fitted_cohort, **summary,
                'contributions': m.contributions(factors_in_cohort, indices, sub, accounting)}
            for name, path in paths.items():
                series[f'{outcome_key}/{name}'] = path
            diversity[outcome_key] = {name: m.subset_diversity(full_diversity[name], values[:,idx], indices,
                spec['minimum_overlap'], spec['correlation_threshold']) for name, values in arrays.items()}
        fits = plan['fixed_long_fits']
        fit_cohort = cohort if cohort in fits else 'selection'
        summary, paths, _ = m.attribution(np.ones_like(sub.labels, dtype=np.float32), sub, reward, market,
            fit=fits[fit_cohort] if development else None,
            regime_threshold=plan['regime_threshold'] if development else None, freeze_regime=development,
            minimum_cross_section=spec['minimum_cross_section'])
        store_daily_ic(summary,f'{cohort}/fixed_long')
        outcomes[f'{cohort}/fixed_long'] = {'cohort': cohort, 'method': 'fixed_long', 'status': 'ok',
                                         'fit_cohort': fit_cohort, 'beta_transport': fit_cohort != cohort, **summary}
        for name, path in paths.items():
            series[f'{cohort}/fixed_long/{name}'] = path
    return {'outcomes': outcomes, 'factors': factors, 'diversity': diversity}, series


def verify_original(result, prior, name):
    """Golden reproduction gate, before publishing any new Development evidence."""
    if 'variants' in prior:
        source = prior['reference_variants' if name.startswith('reference_') else 'variants']
        view = source[name.removeprefix('reference_')]
        expected = {(cohort, int(top[3:])): values for top, entry in view.items() if entry['status'] == 'ok'
                    for cohort, values in entry['cohorts'].items()}
    else:
        expected = {(cohort, 1): prior[cohort]['score'] for cohort in ('common','asset_holdout')}
    for (cohort, k), old in expected.items():
        actual = result['outcomes'][f'{cohort}/equal_top{k}']
        if actual['status'] != 'ok' or not np.isclose(actual['reward'], old['reward'], rtol=1e-8, atol=1e-8):
            raise ValueError(f"Historical equal Top-{k} reward drift: {name}/{cohort}")
        original = {row['symbol']: row for row in old['assets']}
        for row in actual['assets']:
            previous = original[row['symbol']]
            if row['status'] != previous['status'] or not np.isclose(row['score'], previous['score'], rtol=1e-8, atol=1e-8):
                raise ValueError("Historical per-asset reward/status drift")


def anatomy(state, selection, diagnostic):
    records, counts = [], {}
    groups = {'training_unique_cache': list(state['cache'].values()), 'frozen_selection': selection['shortlist']}
    if diagnostic:
        for name, snapshot in diagnostic['snapshots'].items():
            groups[f'probe_{name}_draws'] = snapshot['draws_and_scores']
            groups[f'probe_{name}_unseen_draws'] = [r for r in snapshot['draws_and_scores']
                if ','.join(map(str,r['formula'])) not in state['cache']]
    for group, values in groups.items():
        rows = [decode(row['formula']) for row in values]
        counts[group] = frequencies(rows)
        records.extend({'scope': group, 'record_index': i, 'frozen_reward': value['reward'], **row}
                       for i, (row, value) in enumerate(zip(rows, values)))
    return {'formulas': records, 'frequencies': counts,
            'cache_frequency_limit': 'Training cache records unique formulas only; historical full generation multiplicities unavailable'}


def run_stage(protocol, stage):
    path = Path(protocol).expanduser().resolve()
    p, root = evidence.checked(path), path.parent
    if stage not in {'select','diagnose','evaluate'}:
        raise ValueError("Unknown anatomy stage")
    wall, cpu = time.perf_counter(), time.process_time()
    with exclusive(root):
        if stage != 'select':
            selection_gate(p, root)
            complete = root/f'{stage}-complete.json'
            if complete.exists():
                receipt = read_json(complete)
                expected = {str(Path(stage)/name/f'{arm}-seed{seed}'/'result.json') for name,_,_,arm,seed in cells(p)}
                if receipt['protocol_id'] != p['protocol_id'] or set(receipt['files']) != expected:
                    raise ValueError("Completed stage manifest changed")
                for file,sha in receipt['files'].items():
                    if digest(root/file) != sha:
                        raise ValueError("Completed stage result changed")
                    checked_result(root/file,p)
                return receipt
        elif (root/'selection-freeze.json').exists():
            return selection_gate(p, root)
        loader, spec, completed = Panels(), p['config'], {}
        torch.set_num_threads(spec['threads'])
        data_stage = {'select':'selection', 'diagnose':'training', 'evaluate':'development'}[stage]
        market = loader.market(p, data_stage)
        for study, source_path, original, arm, seed in cells(p):
            relative = Path(stage)/study/f'{arm}-seed{seed}'/'result.json'
            output = root/relative
            selected_path = root/'select'/study/f'{arm}-seed{seed}'/'result.json'
            binding = digest(selected_path) if stage != 'select' else None
            if output.exists():
                checked_result(output, p, binding=binding)
                completed[str(relative)] = digest(output)
                continue
            start, start_cpu = time.perf_counter(), time.process_time()
            output.parent.mkdir(parents=True, exist_ok=True)
            old_folder = source_path.parent/f'{arm}-seed{seed}'
            selected = read_json(old_folder/'selection.json')
            input_views = evidence.views(source_path, original, selected)
            frozen = checked_result(selected_path, p) if stage != 'select' else None
            result = {'protocol_id': p['protocol_id'], 'source': study, 'arm': arm, 'seed': seed, 'stage': stage,
                      'selection_sha256': binding, 'views': {}, 'arrays': {}}
            if stage == 'diagnose':
                state, selection, _, diagnostic = evidence.cell_inputs(source_path, original, arm, seed)
                result['anatomy'] = anatomy(state, selection, diagnostic)
                del state
            for name, view in input_views.items():
                roster = view['selection_assets'] if stage == 'select' else (
                    view['protocol']['roster'] if stage == 'evaluate' else view['protocol']['training_assets'])
                formulas = [row['formula'] for row in view['ranking']]
                panels = loader.get(view['protocol'], data_stage, roster)
                g, arrays = m.collect(formulas, panels, view['protocol']['config']['reward'])
                if stage == 'select':
                    plan, moments = fit_rules(g, arrays, original, view, spec, market)
                    result['views'][name] = plan
                    if moments:
                        file = f'{name}-rank-moments.npz'
                        save_npz(output.parent/file, {'dates': g.dates, **moments})
                        result['arrays'][file] = digest(output.parent/file)
                else:
                    plan = frozen['views'][name]
                    if formulas != plan['formulas']:
                        raise ValueError("Frozen formula list changed")
                    targets = {k: v for k,v in cohorts(original, view).items() if set(v) <= set(roster)}
                    if stage == 'diagnose' and arm == 'S':
                        targets['single_asset_training'] = [view['protocol']['config']['single_asset']]
                    findings, paths = diagnose_view(g, arrays, plan, view['protocol']['config']['reward'], market,
                        targets, spec, development=stage == 'evaluate')
                    result['views'][name] = findings
                    if stage == 'evaluate':
                        verify_original(findings, read_json(old_folder/'development.json'), name)
                    file = f'{name}-series.npz'
                    save_npz(output.parent/file, paths)
                    result['arrays'][file] = digest(output.parent/file)
                del arrays
            result.update(wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-start_cpu,
                          peak_rss_bytes=legacy.peak_bytes())
            publish(output, result)
            completed[str(relative)] = digest(output)
            print(json.dumps({'stage':stage,'source':study,'arm':arm,'seed':seed,'status':'committed',
                              'wall_seconds':result['wall_seconds']}), flush=True)
        summary = {'protocol_id':p['protocol_id'], 'stage':stage, 'files':completed,
                   'wall_seconds':time.perf_counter()-wall, 'cpu_seconds':time.process_time()-cpu,
                   'peak_rss_bytes':legacy.peak_bytes(), 'panel_loads':loader.timings}
        target = root/('selection-freeze.json' if stage == 'select' else f'{stage}-complete.json')
        if target.exists():
            previous = read_json(target)
            if previous['files'] != completed:
                raise ValueError("Completed stage manifest changed")
            return previous
        save_json(target, summary)
        return summary
