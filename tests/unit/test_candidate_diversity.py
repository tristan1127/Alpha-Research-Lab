"""Network-disabled, synthetic-only Phase 5A-7 acceptance checks."""
import copy
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from data_pipeline.sources.common import digest, fingerprint, save_json
from factor_anatomy import metrics as m
from factor_anatomy.formulas import decode
from joint_research.scoring import JointScorer, REWARD_DEFAULTS
from candidate_diversity import evidence, selection as s, runner, report, benchmark
from tests.unit.test_joint_research import ids, limited_threads


def formulas(count=1100):
    base = ('RET','RET5','RET20','RVOL','HL_RANGE','PRESSURE','GK_VOL','PARKINSON_VOL')
    ops = ('NEG','ABS','SIGNED_LOG','TANH_SQUASH','CLIP','SIGN','SQRT','SIGNED_POWER_2','TS_MEAN_5','TS_STD_10','DELTA','DELAY1')
    return [ids(f,a,b) for f in base for a,b in itertools.product(ops,repeat=2)][:count]


def candidate_cache(count=1100):
    return {','.join(map(str,f)):{'formula':f,'reward':float((i%17)-8)/2,'scorer_call_index':i+1,
                                'status':'ok','asset_count':233,'scorable_assets':233}
            for i,f in enumerate(formulas(count))}


def rows(count):
    return [{'formula':f,'reward':float(count-i),'scorable_assets':3,'asset_count':3,'status':'ok'}
            for i,f in enumerate([ids(x) for x in ('RET','RET5','RET20','RVOL','HL_RANGE','PRESSURE','GK_VOL','PARKINSON_VOL')][:count])]


def test_matched_chronology_nested_admission_and_canonical_representation():
    cache = candidate_cache()
    a = s.admissions(cache,42,1060)
    assert a == s.admissions(cache,42,1060)
    for branch in ('T','H'):
        assert a[f'{branch}_32'] == a[f'{branch}_1024'][:32]
        assert a[f'{branch}_256'] == a[f'{branch}_1024'][:256]
        assert len({tuple(f) for f in a[f'{branch}_1024']}) == 1024
        assert all(tuple(f) in {tuple(r['formula']) for r in list(cache.values())[:1060]} for f in a[f'{branch}_1024'])
    changed = copy.deepcopy(cache)
    for row in changed.values():
        row['reward'] *= -1
    assert s.admissions(changed,42,1060)['H_1024'] == a['H_1024']
    next(iter(changed.values()))['scorer_call_index'] = 7
    with pytest.raises(ValueError,match='chronology'):
        s.admissions(changed,42,1060)
    with pytest.raises(ValueError,match='budget'):
        s.admissions(cache,42,1000)
    assert decode(ids('RET','RET5','ADD'))['canonical'] == decode(ids('RET5','RET','ADD'))['canonical']
    assert decode(ids('RET','RET','DIV'))['canonical'] != '1'
    candidates = [{'formula':ids('RET','NEG','NEG'),'reward':2,'status':'ok','asset_count':3,'scorable_assets':3},
                  {'formula':ids('RET'),'reward':1,'status':'ok','asset_count':3,'scorable_assets':3}]
    out = s.select_pool(candidates,np.ones((2,2)),np.full((2,2),128))
    assert out['methods']['canonical_equal']['indices'] == [0]  # original representation, never rewritten
    assert s.choice(out['methods']['canonical_equal'],5)['indices'] == []


@pytest.mark.parametrize('tile',[1,3,8,32])
def test_tiled_pearson_boundary_masks_constants_cancellation(tile):
    rng = np.random.default_rng(17)
    x = rng.normal(size=256); x -= x.mean(); x /= np.linalg.norm(x)
    noise = rng.normal(size=256); noise -= noise.mean(); noise -= (noise@x)*x; noise /= np.linalg.norm(noise)
    values = [x]
    for rho in (-.900000000001,-.9,-.899999999999,.899999999999,.9,.900000000001):
        values.append(rho*x+np.sqrt(1-rho*rho)*noise)
    values += [np.ones(256),np.ones(256)+1e-10*x,1e8+1e-6*x,-x,rng.normal(size=256),x.copy()]
    values = np.array(values)
    values[-2,::3] = np.nan
    values[-1,:200] = np.nan
    actual,n,_ = s.pearson_tiles(values,128,tile)
    for i in range(len(values)):
        for j in range(len(values)):
            expected,count = m.corr(values[i],values[j],128)
            assert n[i,j] == count
            if expected is None:
                assert np.isnan(actual[i,j])
            else:
                assert actual[i,j] == pytest.approx(expected,abs=1e-10)
                assert (abs(actual[i,j]) < .9) == (abs(expected) < .9)
    reference = m.diversity(values[:7].reshape(7,1,-1),128)['pearson']['matrix']
    np.testing.assert_allclose(actual[:7,:7],reference,atol=1e-12)


def test_greedy_order_witness_threshold_chaining_and_missingness():
    matrix = np.array([[1,.91,.91],[.91,1,.7],[.91,.7,1]])
    candidate = rows(3)
    overlap = np.full((3,3),128)
    small = s.select_pool(candidate[1:],matrix[1:,1:],overlap[1:,1:])
    full = s.select_pool(candidate,matrix,overlap,witness=[1,2])
    assert small['methods']['correlation_greedy']['capacity'] == 2
    assert full['methods']['correlation_greedy']['capacity'] == 1
    assert full['witness']['feasible_capacity_lower_bound'] == 2
    assert full['graph']['components'] == 1 and full['graph']['chained_components'] == 1
    for rho in (.9,-.9,.900000000001,-.900000000001):
        out = s.select_pool(rows(2),np.array([[1,rho],[rho,1]]),np.full((2,2),128))
        assert out['methods']['correlation_greedy']['capacity'] == 1
    matrix[0,1] = matrix[1,0] = np.nan
    missing = s.select_pool(candidate,matrix,overlap)
    assert missing['methods']['cluster']['capacity'] is None
    assert s.choice(missing['methods']['cluster'],1)['weights'] == []
    candidate[0]['scorable_assets'] = 2
    assert s.select_pool(candidate,matrix,overlap)['counts']['eligible_canonical'] == 2
    with pytest.raises(ValueError,match='witness'):
        s.extend(np.ones((2,2)),[0,1],[0,1])
    plans = {arm:{'pools':{'T_32':copy.deepcopy(full)}} for arm in 'ACD'}
    assert s.matched_k(plans,'T_32') == 1
    plans['D']['pools']['T_32']['methods']['cluster']['capacity'] = None
    assert s.matched_k(plans,'T_32') is None
    tie = rows(3)
    for r in tie: r['reward']=1
    result = s.select_pool(tie,np.eye(3),overlap)
    assert result['methods']['diversity_greedy']['indices'] == sorted(range(3),key=lambda i:tie[i]['formula'])
    many = [{'formula':f,'reward':-i,'asset_count':3,'scorable_assets':3,'status':'ok'}
            for i,f in enumerate(formulas(24))]
    # Raw exact K can succeed independently of canonical collapse.
    enough = s.select_pool(many,np.eye(24),np.full((24,24),128))
    assert len(s.choice(enough['methods']['raw_equal'],20)['indices'])==20


def test_vm_reward_cache_and_net_position_accounting(tmp_path):
    panel = benchmark.synthetic(3,1200)
    panel_list,g = [panel],m.grid([panel])
    fs = [ids('RET'),ids('RET5'),ids('RET20'),ids('RVOL'),ids('RET','NEG')]
    positions = runner.mapped(tmp_path/'signals.npy',(len(fs),*g.labels.shape),np.float32)
    actual,counters = runner.evaluate_candidates(fs,panel_list,g,REWARD_DEFAULTS,positions)
    scorer = JointScorer(panel_list)
    for i,f in enumerate(fs):
        old = scorer.score(f)
        assert actual[i]['reward'] == pytest.approx(old['reward'],abs=1e-8)
        assert m.account(positions[i],g,REWARD_DEFAULTS)['reward'] == pytest.approx(old['reward'],abs=1e-8)
    old,series = scorer.ensemble(fs)
    new = m.account(m.combine(positions,list(range(5))),g,REWARD_DEFAULTS)
    for a,row in enumerate(old):
        assert new['rows'][a]['score'] == pytest.approx(row['score'],abs=1e-8)
        np.testing.assert_allclose(new['net'][a,g.eligible[a]],series[row['symbol']]['net'],atol=1e-12)
    assert counters['physical_vm_misses']==5
    p={'source':{'manifest_sha256':'x','config':{'reward':REWARD_DEFAULTS}},'code':{'x':'1'}}
    key=runner.cache_key(p,g)
    changed=copy.deepcopy(g); changed.eligible[0,0]=False
    assert runner.cache_key(p,changed)!=key
    assert runner.cache_key({**p,'code':{'x':'2'}},g)!=key


def test_four_primary_tests_missing_seeds_and_synchronized_blocks():
    cfg=evidence.DEFAULTS
    results={}
    for seed in cfg['seeds']:
        for arm,n in [('A',10),('C',20),('D',25)]:
            results[f'{arm}-seed{seed}']={'plan':{'pools':{pool:{'methods':{'correlation_greedy':{'capacity':n+delta}}}
                for pool,delta in [('T_1024',0),('T_32',-5),('H_1024',3)]}}}
    contrasts=report.primary(results,cfg)
    assert len(contrasts)==4 and contrasts[0]['differences']==[-10]*10
    assert contrasts[0]['paired']['exact_sign_flip_p_two_sided']==2/1024
    assert contrasts[0]['paired']['holm_family_size_including_unavailable']==4
    del results['C-seed45']
    missing=report.primary(results,cfg)
    assert missing[0]['differences'][3] is None and len(missing[0]['differences'])==10
    assert missing[1]['paired']['holm_family_size_including_unavailable']==4
    rng=np.random.default_rng(9)
    values=rng.normal(size=(2,3,100))
    data={'dates':np.arange(100),'net':rng.normal(size=100),'adjusted':rng.normal(size=100),**m.rank_moments(values)}
    a=report.fixed_draws(data,20,cfg)
    b=report.fixed_draws(data,20,cfg)
    np.testing.assert_array_equal(a,b)
    assert a.shape==(2000,4)
    assert report.fixed_draws(data,101,cfg) is None
    assert np.allclose(a[:,3],a[:,2]/2)


def test_selection_isolation_atomic_arrays_and_benchmark_limits(tmp_path,monkeypatch):
    p={'source':{'selection_assets':['SYN0'],'training_assets':['SYN0'],'holdout_assets':['SYN0'],
                 'stage_ends':{'selection':'2020-12-31'}}}
    monkeypatch.setattr(runner.legacy,'panel_for',lambda *args:pytest.fail('Must reject before data access'))
    with pytest.raises(ValueError,match='Selection-only'):
        runner.panels(p)
    p['source']['holdout_assets']=['NEVER_OPEN']
    future=benchmark.synthetic(1,900); future.dates[0,-1]='2024-01-01'
    monkeypatch.setattr(runner.legacy,'panel_for',lambda *args:[future])
    with pytest.raises(ValueError,match='future'):
        runner.panels(p)
    with pytest.raises(RuntimeError,match='Resource'):
        runner.limits(tmp_path,{'max_scratch_gib':20,'max_rss_gib':0})
    arrays={'a':np.arange(10)}
    path=tmp_path/'arrays.npz'
    runner.save_arrays(path,arrays)
    original=digest(path)
    runner.save_arrays(path,arrays)
    assert digest(path)==original
    with pytest.raises(ValueError,match='replay'):
        runner.save_arrays(path,{'a':np.arange(11)})
    assert digest(path)==original
    with pytest.raises(RuntimeError,match='resource'):
        with benchmark.deadline(.001,8):
            import time
            time.sleep(.02)
    with pytest.raises(ValueError):
        evidence.config_checked({**evidence.DEFAULTS,'workers':2})


def synthetic_cli():
    """Test-process injection only; production CLI has no bypass/synthetic flag."""
    from joint_research.offline import enforce
    enforce()
    from candidate_diversity.__main__ import main
    fixture = Path(os.environ['PHASE5A7_TEST_FIXTURE'])
    data = json.loads(fixture.read_text())
    evidence.DEFAULTS.update(budgets=[2,4,8],bootstrap_replicates=3)
    evidence.historical = lambda _: (data['source'],data['market'],data['caches'],data['selections'],{str(fixture):digest(fixture)})
    def only_selection(source,stage,symbols):
        assert stage=='selection' and symbols==list(benchmark.synthetic(3,900).symbols)
        return [benchmark.synthetic(3,900)]
    runner.legacy.panel_for = only_selection
    if os.environ.get('PHASE5A7_TEST_INTERRUPT'):
        original = runner.diagnose
        calls = 0
        def interrupt(*args,**kwargs):
            nonlocal calls
            calls += 1
            if calls==2:
                raise KeyboardInterrupt('test after first committed cell')
            return original(*args,**kwargs)
        runner.diagnose=interrupt
    main()


def test_offline_cli_freeze_resume_report_and_tamper(tmp_path):
    panel=benchmark.synthetic(3,900)
    source={'selection_assets':list(panel.symbols),'training_assets':list(panel.symbols),
            'holdout_assets':['NEVER_OPEN'],'stage_ends':{'selection':'2020-12-31'},'manifest_sha256':'synthetic-manifest',
            'protocol_id':'synthetic-upstream','config':runner.legacy.config_checked({'threads':1,'device':'cpu'})}
    cache=candidate_cache(40)
    scorer=JointScorer([panel])
    reference=sorted([scorer.score(f) for f in formulas(32)],key=lambda x:(-x['reward'],x['formula']))
    data={'source':source,'market':source,
          'caches':{f'{arm}-seed{seed}':cache for arm in 'ACD' for seed in range(42,52)},
          'selections':{f'{arm}-seed{seed}':{'variants':{'full':{'ranking':reference}}} for arm in 'ACD' for seed in range(42,52)}}
    (tmp_path/'upstream').mkdir()
    fixture=tmp_path/'upstream'/'synthetic-source.json'; fixture.write_text(json.dumps(data))
    settings=tmp_path/'config.json'
    settings.write_text(json.dumps({**evidence.DEFAULTS,'budgets':[2,4,8],'bootstrap_replicates':3}))
    root=tmp_path/'research'; protocol=root/'protocol.json'
    def cli(*args,fail=False,interrupt=False):
        env={**os.environ,'PHASE5A7_TEST_FIXTURE':str(fixture),'PYTHONDONTWRITEBYTECODE':'1',
             'MPLCONFIGDIR':'/tmp/alpha-research-matplotlib'}
        if interrupt: env['PHASE5A7_TEST_INTERRUPT']='1'
        value=subprocess.run([sys.executable,'-B','-c',
            'from joint_research.offline import enforce; enforce(); from tests.unit.test_candidate_diversity import synthetic_cli; synthetic_cli()',*map(str,args)],
            capture_output=True,text=True,timeout=180,env=env)
        assert (value.returncode!=0) if fail else (value.returncode==0),value.stderr[-4000:]
        return value
    cli('freeze','--anatomy','synthetic','--config',settings,'--output',root)
    assert len(json.loads(protocol.read_text())['cells'])==30
    profile=json.loads(cli('benchmark','--output',root/'synthetic-benchmark.json').stdout)
    assert not profile['financial_outputs'] and profile['formula_count']==8 and profile['correlation_tile']['rows']==32
    assert set(profile['blas_thread_limits'].values())=={'1'}
    cli('report','--protocol',protocol,fail=True)
    interrupted=cli('select','--protocol',protocol,fail=True,interrupt=True)
    assert 'test after first committed cell' in interrupted.stderr,interrupted.stderr[-4000:]
    committed={str(f):digest(f) for f in (root/'select').rglob('result.json')}
    assert len(committed)==1 and not (root/'selection-freeze.json').exists()
    cli('select','--protocol',protocol)
    assert committed=={f:digest(f) for f in committed}
    cli('report','--protocol',protocol)
    result=json.loads((root/'shareable'/'phase5a7-report.json').read_text())
    assert result['completed_cells']==30 and len(result['primary_contrasts'])==4
    assert len(result['candidate_capacity'])==30*7*5
    assert len(result['ensembles'])==30*7*5*4
    assert any(x['status']!='ok' for x in result['ensembles'])
    public=(root/'shareable'/'phase5a7-report.json').read_text()
    assert all(word not in public for word in ('SYN0','formula"','indices"','/Users/','daily_holdings'))
    snapshot={str(f):digest(f) for f in root.rglob('*') if f.is_file()}
    cli('select','--protocol',protocol)
    cli('report','--protocol',protocol)
    assert snapshot=={f:digest(f) for f in snapshot}
    inspected=json.loads(cli('inspect','--protocol',protocol).stdout)
    assert inspected['completed_cells']==30 and inspected['report_complete']
    original=fixture.read_bytes(); fixture.write_bytes(original+b' ')
    assert 'upstream evidence changed' in cli('inspect','--protocol',protocol,fail=True).stderr
    fixture.write_bytes(original)
    p=json.loads(protocol.read_text()); p['code']['diversity']='tampered'
    p.pop('protocol_id'); p['protocol_id']=fingerprint(p)
    saved=protocol.read_bytes(); protocol.write_text(json.dumps(p))
    assert 'binding changed' in cli('inspect','--protocol',protocol,fail=True).stderr
    protocol.write_bytes(saved)
    binary=next((root/'select').rglob('*.npz')); old=binary.read_bytes(); binary.write_bytes(old+b'broken')
    assert 'array changed' in cli('inspect','--protocol',protocol,fail=True).stderr
    binary.write_bytes(old)
    public_file=root/'shareable'/'ensemble-summary.csv'
    old_public=public_file.read_bytes(); public_file.write_bytes(old_public+b'tampered')
    assert 'Shareable report changed' in cli('inspect','--protocol',protocol,fail=True).stderr
    public_file.write_bytes(old_public)
    # Offline guard remains active even in the injected synthetic process.
    value=subprocess.run([sys.executable,'-B','-c',
        'from joint_research.offline import enforce; enforce(); import socket; socket.create_connection(("example.com",443))'],
        capture_output=True,text=True,timeout=10)
    assert value.returncode!=0 and 'Offline research forbids' in value.stderr
