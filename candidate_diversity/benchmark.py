"""Bounded performance-only workload; real inputs require an explicit protocol."""
from contextlib import contextmanager
from pathlib import Path
import os
import signal
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from data_pipeline.sources.common import fingerprint, save_json
from factor_anatomy import metrics as m
from factor_anatomy.runner import exclusive
from joint_research.features import JointPanel
from joint_research.scoring import REWARD_DEFAULTS
from model_core.vocab import FORMULA_VOCAB
from . import evidence, selection
from .runner import evaluate_candidates, mapped, panels, save_arrays, usage, elapsed


@contextmanager
def deadline(seconds, max_rss_gib):
    from joint_research.runner import peak_bytes
    start = time.monotonic()
    def check(*_):
        if time.monotonic()-start >= seconds or peak_bytes() > max_rss_gib*2**30:
            raise RuntimeError('Benchmark resource limit reached; no financial results published')
    previous = signal.signal(signal.SIGALRM,check)
    signal.setitimer(signal.ITIMER_REAL,min(seconds,1),min(seconds,1))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def synthetic(assets=8, days=1200):
    rng = np.random.default_rng(5707)
    dates = pd.bdate_range(end='2020-12-31',periods=days).strftime('%Y-%m-%d').to_numpy(dtype='U10')
    values = torch.from_numpy(rng.normal(size=(assets,8,days)).astype(np.float32))
    mask = torch.zeros((assets,days),dtype=torch.bool)
    mask[:,700:-20] = True
    mask &= torch.from_numpy(np.broadcast_to(dates>='2018-01-01',(assets,days)).copy())
    return JointPanel(tuple(f'SYN{i}' for i in range(assets)),np.tile(dates,(assets,1)),values,
                      torch.isfinite(values),mask,torch.from_numpy(rng.normal(0,.01,(assets,days)).astype(np.float32)),
                      torch.zeros((assets,days)),'selection')


def benchmark(output, protocol=None):
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise FileExistsError('Use a new benchmark output file')
    p = evidence.checked(protocol) if protocol else None
    root = evidence.output_dir(Path(protocol).expanduser().resolve().parent if protocol else target.parent)
    if not target.is_relative_to(root):
        raise ValueError('Benchmark output must be inside its private run')
    target.parent.mkdir(parents=True,exist_ok=True)
    cfg, old_threads = evidence.DEFAULTS,torch.get_num_threads()
    torch.set_num_threads(1)
    start = usage()
    try:
        with exclusive(root), deadline(cfg['benchmark_seconds'],cfg['max_rss_gib']), tempfile.TemporaryDirectory(prefix='benchmark-',dir=root) as temporary:
            scratch = Path(temporary)
            loading = usage()
            if p:
                panel_list,g,_ = panels(p)
                cell = p['cells']['A-seed42']
                formulas = cell['pools']['T_1024'][:cfg['benchmark_formulas']]
                reward = p['source']['config']['reward']
            else:
                panel_list = [synthetic()]
                g = m.grid(panel_list)
                names = [('RET',),('RET5',),('RET20',),('RVOL',),('RET','NEG'),('RET','TS_MEAN_20'),
                         ('RET20','TS_ZSCORE_20','WINSORIZE','DELTA_5','RVOL','ADD','TS_RANK_20','NEG'),
                         ('RET5','RET20','TS_CORR_10','TS_STD_20','ABS','TS_MEAN_20','SIGNED_LOG','NEG')]
                formulas = [[FORMULA_VOCAB.token_names.index(n) for n in row] for row in names]
                reward = REWARD_DEFAULTS
            load = elapsed(loading)
            values = mapped(scratch/'position.npy',(len(formulas),*g.labels.shape),np.float32)
            _, counters = evaluate_candidates(formulas,panel_list,g,reward,values)
            tile_values = mapped(scratch/'tile.npy',(cfg['tile_size'],*g.labels.shape),np.float32)
            for i in range(cfg['tile_size']):
                tile_values[i] = values[i%len(values)]
            before = usage()
            selection.pearson_tiles(tile_values,cfg['minimum_overlap'],cfg['tile_size'])
            correlation = {**elapsed(before),'rows':cfg['tile_size'],'replicated_frozen_signals':True,
                           'note':'Repeated inputs measure a full tile; repetition is not candidate admission.'}
            before = usage()
            accounting = m.account(m.combine(values,list(range(min(5,len(formulas))))),g,reward)
            m.diversity(values[:min(5,len(values))],128)
            ensemble = elapsed(before)
            before = usage()
            save_arrays(scratch/'serialization.npz',{'position':values[:2],'net':accounting['net']})
            serialization = {**elapsed(before),'bytes':(scratch/'serialization.npz').stat().st_size}
            result = {'kind':'frozen_real_performance_only' if p else 'synthetic_performance_only',
                      'protocol_id':p['protocol_id'] if p else None,'code':evidence.code_binding(),
                      'frozen_candidate_hash':fingerprint(formulas),'formula_count':len(formulas),
                      'assets':len(g.symbols),'pooled_score_observations':int(g.eligible.sum()),
                      'padded_asset_time':sum(x.cells for x in panel_list),'load':load,'evaluation':counters,
                      'correlation_tile':correlation,'ensemble':ensemble,'serialization':serialization,
                      'total':elapsed(start),'workers':1,'threads':1,'deadline_seconds':cfg['benchmark_seconds'],
                      'blas_thread_limits':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')},
                      'max_rss_gib':cfg['max_rss_gib'],'candidate_generations':0,'optimizer_steps':0,
                      'financial_outputs':False,'no_rule_changes_from_benchmark':True,
                      'extrapolation_warning':'Eight formulas and a small tile measure components, not full-pool throughput or a completion guarantee.'}
            del values,tile_values
            save_json(target,result)
            return result
    finally:
        torch.set_num_threads(old_threads)
