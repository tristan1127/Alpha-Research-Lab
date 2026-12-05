"""Synthetic-only anatomy checks, including masks, chronology and immutable resume."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from data_pipeline.sources.common import digest, save_json
from joint_research import runner as r, scaling
from joint_research.scoring import JointScorer, REWARD_DEFAULTS
from factor_anatomy import evidence, formulas, metrics as m, runner, statistics as stats
from factor_anatomy.report import build
from tests.unit.test_joint_research import dataset, ids, tiny_config, limited_threads


def test_rpn_math_equivalence_is_limited_and_epsilon_preserved():
    a = formulas.decode(ids('RET','RET5','ADD'))
    b = formulas.decode(ids('RET5','RET','ADD'))
    assert a['expression'] != b['expression'] and a['canonical'] == b['canonical']
    assert formulas.decode(ids('RET','NEG','NEG'))['canonical'] == 'RET'
    assert formulas.decode(ids('RET','RET','DIV'))['canonical'] != '1'
    assert '1e-6' in formulas.decode(ids('RET','RET','DIV'))['expression']
    assert formulas.decode(ids('RET','RET','SUB'))['canonical'] != '0'
    assert formulas.decode(ids('RET','TS_MEAN_20','TS_STD_10'))['operator_lookback'] == 28
    with pytest.raises(ValueError):
        formulas.decode(ids('RET','ADD'))
    with pytest.raises(ValueError):
        formulas.decode(ids('RET','CS_RANK'))


def test_raw_capture_masks_accounting_and_legacy_top20(dataset):
    panels = r.load_panels(dataset,['AAA.US','BBB.US'],'development')
    base = [ids('RET'),ids('RET5'),ids('RET20'),ids('RVOL')]
    sequence = base+[f+ids(name) for name in ('NEG','ABS','SIGN','TS_MEAN_5','TS_STD_10') for f in base]
    g,values = m.collect(sequence,panels,REWARD_DEFAULTS)
    scorer = JointScorer(panels)
    for i,formula in enumerate(sequence):
        old = scorer.score(formula)
        new = m.account(values['position'][i],g,REWARD_DEFAULTS)
        assert new['reward'] == pytest.approx(old['reward'],abs=1e-8)
        for a,b in zip(new['rows'],old['assets']):
            assert a['observations'] == b['observations'] and a['status'] == b['status']
            assert a['mean_turnover'] == pytest.approx(b['mean_turnover'],abs=1e-10)
    for k in (1,5,20):
        old,series = scorer.ensemble(sequence[:k])
        new = m.account(m.combine(values['position'],list(range(k))),g,REWARD_DEFAULTS)
        for i,row in enumerate(old):
            assert row['score'] == pytest.approx(new['rows'][i]['score'],abs=1e-8)
            cols = np.searchsorted(g.dates,series[row['symbol']]['dates'])
            np.testing.assert_allclose(new['net'][i,cols],series[row['symbol']]['net'],atol=1e-12)
        attribution = m.contributions(values['position'],list(range(k)),g,new)
        assert attribution['additivity_max_error'] < 1e-8
        assert sum(attribution['factor_risk_contributions']) == pytest.approx(1,abs=1e-6)
    p = panels[0]
    captured = m.layers(ids('RET','NEG'),p)
    mask = p.score_mask.numpy()
    np.testing.assert_allclose(captured['raw'][mask],-p.values[:,0].numpy()[mask],atol=0)
    bad = values['position'][0].copy()
    first = np.flatnonzero(g.eligible[0])[0]
    bad[0,first] = np.nan
    result = m.account(bad,g,REWARD_DEFAULTS)
    assert result['rows'][0]['score'] == -5 and np.isnan(result['net'][0]).all()
    # No fill and no dynamic reweighting on a missing constituent date.
    assert np.isnan(m.portfolio(result['net'],g)).all()


def test_pairwise_overlap_joint_psd_constants_and_deduplication():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(3,2,80))
    x[1] = -x[0]
    x[2] = 2
    x[:,0,0] = np.nan
    out = m.diversity(x,20)
    assert out['overlaps'][0][1] == 159
    assert out['pearson']['matrix'][0][1] == pytest.approx(-1)
    assert out['pearson']['spectrum']['effective_rank'] == pytest.approx(1)
    assert out['pearson']['spectrum']['constant_factors'] == 1
    for method in ('deduplicated','cluster'):
        assert m.choose(out['pearson']['matrix'],5,method)['status'] == 'unavailable_insufficient_candidates'
        assert m.choose(np.eye(24),20,method)['status'] == 'ok'
    x[1,0,1:10] = np.nan
    ragged = m.diversity(x,20)
    assert ragged['pearson']['spectrum']['joint_observations'] == 150
    assert not ragged['identical_support']
    subset = m.subset_diversity(out,np.nan_to_num(x),[0,1],20)
    assert subset['pearson']['spectrum']['effective_rank'] == pytest.approx(1)


def test_beta_exact_alignment_ic_and_frozen_regimes(dataset):
    panels = r.load_panels(dataset,['AAA.US','BBB.US','CCC.US'],'selection')
    g = m.grid(panels)
    market = m.market_proxy(panels)
    proxy = m.portfolio(m.align_market(market,g),g)
    fit = m.beta_fit(.0002+1.7*proxy,proxy,128)
    assert fit['beta'] == pytest.approx(1.7)
    assert fit['intercept_daily'] == pytest.approx(.0002)
    changed = copy.deepcopy(g)
    j = np.flatnonzero(np.isfinite(proxy))[0]
    changed.entry_dates[0,j] = '1900-01-01'
    assert np.isnan(m.align_market(market,changed)[0,j])
    ic = m.cross_section_ic(g.labels,g,2)
    assert ic['mean_rank_ic'] == pytest.approx(1)
    _,regimes = m.regime_state(market,g,None,fit=False)
    assert set(regimes) == {'unavailable'}
    threshold,labels = m.regime_state(market,g)
    future = copy.deepcopy(market)
    cutoff = len(market['dates'])//2
    future['values'][cutoff:] *= 1000
    _,labels2 = m.regime_state(future,g,threshold,fit=False)
    valid = g.dates < market['dates'][cutoff]
    assert np.array_equal(labels[valid],labels2[valid])


def test_synchronized_blocks_and_rank_moments_preserve_dependence():
    cfg = {**evidence.DEFAULTS,'bootstrap_replicates':37,'minimum_overlap':10,'block_lengths':[5,200]}
    rng = np.random.default_rng(12)
    returns = rng.normal(size=(3,100))
    returns[:,::11] = np.nan
    out = stats.time_intervals(returns,returns.copy(),cfg)
    assert out['5']['time_only_ci95'] == [0,0]
    assert out['200']['status'] == 'unavailable_block_longer_than_calendar'
    a = stats.time_intervals(returns,-returns,cfg)['5']
    b = stats.time_intervals(-returns,returns,cfg)['5']
    np.testing.assert_allclose(a['seed_and_time_ci95'],-np.array(b['seed_and_time_ci95'])[::-1])
    arrays = [m.rank_moments(rng.normal(size=(4,3,100))) for _ in range(3)]
    moments = {k:np.stack([x[k] for x in arrays]) for k in arrays[0]}
    rank = stats.time_intervals(moments,moments,cfg,rank=True)
    assert rank['5']['seed_and_time_ci95'] == [0,0]
    unavailable = stats.compare([1,None],[1,2],[42,43],cfg)
    assert unavailable['status'].startswith('unavailable')
    contrasts = [{'paired':{'exact_sign_flip_p_two_sided':.01}}]+[unavailable.copy() for _ in range(9)]
    stats.adjust_family(contrasts)
    assert contrasts[0]['paired']['holm_p_two_sided'] == .1


def synthetic_cells(p,root):
    """Build archived synthetic candidates without running an optimizer."""
    for arm in 'ACDS':
        for seed in p['config']['seeds']:
            folder = root/f'{arm}-seed{seed}'
            folder.mkdir()
            with r.settings(p['config']):
                policy = r.JointPolicy(p['config'],seed)
                panels = r.panel_for(p,'training',[p['config']['single_asset']] if arm=='S' else p['training_assets'])
                scorer = JointScorer(panels,retain_assets=False)
                for formula in (ids('RET20'),ids('RET','NEG'),ids('RVOL','TS_MEAN_5')):
                    scorer.score(formula)
            weights = r.weight_hash(policy.model.state_dict())
            state = {'protocol_id':p['protocol_id'],'arm':arm,'seed':seed,'round':p['config']['updates'],
                'cache':scorer.cache,'logs':[],'status':'completed','initial_weights':weights,'final_weights':weights,
                'counters':{**scorer.counters,'fresh_generated':3,'unique_formulas':3,'formula_attempts':3,'optimizer_updates':0},
                'lost_work_upper_bound':{k:0 for k in p['config']['budget']},'wall_seconds':0.,'cpu_seconds':0.,'peak_rss_bytes':0}
            r.save_checkpoint(folder/'checkpoint.pt',state,policy)
            save_json(folder/'summary.json',{k:v for k,v in state.items() if k not in ('cache','logs')})
            (folder/'progress.jsonl').write_text('')
    for arm in 'ACDS':
        r.run_selection(p,root,arm,42)
        if 'robustness' in p:
            scaling.diagnose(p,root,arm,42)
        r.run_evaluation(p,root,arm,42)
    if 'robustness' in p:
        # Owner reports are fully read by preflight; keep the synthetic report small.
        save_json(root/'robustness-report.json',{'synthetic':True})
        (root/'robustness-report.md').write_text('Synthetic archived report\n')


@pytest.fixture(scope='module')
def archived(tmp_path_factory,dataset):
    root = tmp_path_factory.mktemp('anatomy-archive')
    references = []
    for dose in (2,3):
        target = root/f'legacy{dose}'
        p = r.freeze(dataset,tiny_config(universe_size=2,updates=dose,shortlist=3),target)
        synthetic_cells(p,target)
        references.append(target/'protocol.json')
    scaled = []
    for dose in (2,3):
        target = root/f'scaled{dose}'
        p = r.freeze(dataset,tiny_config(updates=dose,shortlist=3),target,
                     references=[references[0],references[0],references[1]],analysis={'probe_samples':2,'bootstrap_replicates':3})
        synthetic_cells(p,target)
        scaled.append(target/'protocol.json')
    return scaled


def test_full_frozen_synthetic_protocol_resume_and_report(archived,tmp_path,monkeypatch):
    root = tmp_path/'diagnostic'
    def cli(*args):
        value = subprocess.run([sys.executable,'-B','-m','factor_anatomy',*map(str,args)],
            capture_output=True,text=True,timeout=120,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
        assert value.returncode == 0,value.stderr[-4000:]
        return value
    config = tmp_path/'settings.json'
    config.write_text(json.dumps({'bootstrap_replicates':7,'threads':1}))
    cli('freeze','--sources',*archived,'--config',config,'--output',root)
    protocol = root/'protocol.json'
    p = json.loads(protocol.read_text())
    assert len(p['sources']) == 4
    originals = p['files'].copy()
    with pytest.raises(FileNotFoundError):
        runner.run_stage(protocol,'evaluate')
    real = m.collect
    calls = 0
    def interrupt(*args,**kwargs):
        nonlocal calls
        calls += 1
        if calls == 7:
            raise KeyboardInterrupt('synthetic interruption')
        return real(*args,**kwargs)
    monkeypatch.setattr(m,'collect',interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run_stage(protocol,'select')
    committed = {str(x):digest(x) for x in (root/'select').rglob('result.json')}
    assert committed and not (root/'selection-freeze.json').exists()
    monkeypatch.setattr(m,'collect',real)
    cli('select','--protocol',protocol)
    assert committed == {x:digest(x) for x in committed}
    for stage in ('diagnose','evaluate'):
        cli(stage,'--protocol',protocol)
    cli('profile','--output',root/'micro-profile.json','--threads',1,'--repeats',1)
    cli('report','--protocol',protocol)
    result = build(protocol)
    assert len(result['primary_hypotheses']) == 10
    assert any(x['status'].startswith('unavailable') for x in result['primary_hypotheses'])
    for name in ('factor-anatomy-report.md','factor-anatomy-report.json','factor-formulas.csv','factor-diversity.csv',
                 'exposure-attribution.csv','ensemble-comparison.csv','performance-profile.json'):
        assert (root/name).stat().st_size > 100
    result_hashes = {str(x):digest(x) for x in root.rglob('*') if x.is_file()}
    for stage in ('select','diagnose','evaluate'):
        runner.run_stage(protocol,stage)
    build(protocol)
    assert result_hashes == {x:digest(x) for x in result_hashes}
    assert originals == {x:digest(x) for x in originals}
    response = cli('inspect','--protocol',protocol)
    assert json.loads(response.stdout)['completed_cells']['evaluate'] == 16
    # Frozen strategy/correlation rules cannot be edited after seeing Development.
    target = next((root/'select').rglob('result.json'))
    original = target.read_bytes()
    target.write_bytes(original+b' ')
    with pytest.raises(ValueError,match='Selection changed'):
        runner.run_stage(protocol,'evaluate')
    target.write_bytes(original)


def test_source_mutation_and_output_guards(archived,tmp_path):
    with pytest.raises(ValueError):
        evidence.freeze(archived,tmp_path/'wrong',{'correlation_threshold':.5})
    with pytest.raises(ValueError):
        r.output_dir(r.ROOT/'results'/'anatomy')
    with pytest.raises(ValueError,match='historical'):
        evidence.output_dir(archived[0].parent/'accidental-child')
    p = evidence.freeze(archived,tmp_path/'frozen',{'bootstrap_replicates':3})
    target = tmp_path/'fake.json'
    target.write_text(json.dumps(p))
    changed = copy.deepcopy(p)
    changed['stage_ends']['development'] = '2024-01-01'
    target.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        evidence.checked(target)
