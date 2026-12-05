"""Small CPU-only synthetic profiling; fixed tokens, no sampling or optimizer step."""
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch

from data_pipeline.sources.common import save_json
from joint_research import runner as r
from joint_research.features import JointPanel, normalize, MaskedStackVM, OP_HISTORY
from joint_research.scoring import score_positions, REWARD_DEFAULTS
from model_core.vocab import FORMULA_VOCAB
from . import metrics as m
from .evidence import code_binding


def profile(output, *, threads=4, repeats=3):
    if not 1 <= repeats <= 5 or not 1 <= threads <= 16:
        raise ValueError("Profile is bounded to 1..5 repeats and 1..16 CPU threads")
    torch.set_num_threads(threads)
    rng = np.random.default_rng(5606)
    def synthetic(assets, observations):
        values = torch.from_numpy(rng.normal(size=(assets,8,observations)).astype(np.float32))
        dates = np.tile(pd.bdate_range('2000-01-03',periods=observations).strftime('%Y-%m-%d').to_numpy(dtype='U10'), (assets,1))
        mask = torch.zeros(assets,observations,dtype=torch.bool)
        mask[:,700:-20] = True
        return JointPanel(tuple(f'SYN{i}' for i in range(assets)),dates,values,torch.isfinite(values),mask,
            torch.from_numpy(rng.normal(0,.01,(assets,observations)).astype(np.float32)),torch.zeros(assets,observations),'training')
    a,t = 8,1200
    panel = synthetic(a,t)
    x = panel.values
    names = [['RET20'], ['RET','NEG'], ['RET5','RET20','TS_CORR_10','TS_STD_20','ABS','TS_MEAN_20','SIGNED_LOG','NEG'],
             ['RET20','TS_ZSCORE_20','WINSORIZE','DELTA_5','RVOL','ADD','TS_RANK_20','NEG']]
    formulas = [[FORMULA_VOCAB.token_names.index(n) for n in row] for row in names]
    timings = {}
    def measure(name, action):
        action()  # warmup reported explicitly, excluded from steady measurements
        rows = []
        for _ in range(repeats):
            start,cpu = time.perf_counter(),time.process_time()
            action()
            wall,used = time.perf_counter()-start,time.process_time()-cpu
            rows.append({'wall_seconds':wall,'cpu_seconds':used,'cpu_percent_one_core':100*used/max(wall,1e-9),
                         'peak_rss_bytes':r.peak_bytes()})
        timings[name] = {'samples':rows,'median_wall_seconds':float(np.median([x['wall_seconds'] for x in rows]))}
    vm = MaskedStackVM()
    measure('stackvm_all_four_formulas',lambda:[vm.execute(f,panel) for f in formulas])
    measure('rolling_output_normalization',lambda:normalize(x[:,0],torch.isfinite(x[:,0])))
    factor,valid = vm.execute(formulas[2],panel)
    measure('reward_position_costs',lambda:score_positions(torch.tanh(factor),valid,panel,REWARD_DEFAULTS))
    operations = {}
    for token in set(t for f in formulas for t in f if t in vm.op_map):
        name = FORMULA_VOCAB.token_names[token]
        start,cpu = time.perf_counter(),time.process_time()
        for _ in range(repeats):
            vm.op_map[token](*([x[:,0]]*vm.arity_map[token]))
        operations[name] = {'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
                             'calls':repeats,'rolling':OP_HISTORY[name] > 0}
    config = r.config_checked({'threads':threads,'device':'cpu'})
    with r.settings(config), torch.random.fork_rng():
        policy = r.JointPolicy(config,42)
        before = r.weight_hash(policy.model.state_dict())
        fixed = formulas[2]
        def inference():
            policy.model.eval()
            with torch.no_grad():
                policy._sample_formula_batch(32,replay=[fixed]*32)
        def autograd():
            policy.model.train()
            policy.model.zero_grad(set_to_none=True)
            _,lp,ent = policy._sample_formula_batch(32,replay=[fixed]*32)
            (-torch.stack(lp).mean()-.01*torch.stack(ent).mean()).backward()
        measure('transformer_eval_fixed_tokens_batch32',inference)
        measure('transformer_train_forward_backward_batch32',autograd)
        if r.weight_hash(policy.model.state_dict()) != before:
            raise AssertionError("Profiling changed model weights")
    g,arrays = m.collect(formulas,[panel],REWARD_DEFAULTS)
    market = m.market_proxy([panel])
    measure('Selection_micro',lambda:m.diversity(arrays['position'],128))
    measure('Diagnose_micro',lambda:m.attribution(arrays['position'][0],g,REWARD_DEFAULTS,market))
    measure('Evaluate_micro',lambda:m.account(m.combine(arrays['position'],list(range(4))),g,REWARD_DEFAULTS))
    measure('Report_serialization_micro',lambda:json.dumps(timings,sort_keys=True))
    scale_workloads = []
    for assets in (20,233):
        scaled = synthetic(assets,4500)
        measure(f'stackvm_four_formulas_{assets}assets_4500observations',lambda:[vm.execute(f,scaled) for f in formulas])
        normalized,valid = vm.execute(formulas[2],scaled)
        measure(f'reward_{assets}assets_4500observations',lambda:score_positions(torch.tanh(normalized),valid,scaled,REWARD_DEFAULTS))
        scale_workloads.append({'assets':assets,'observations':4500,'formulas':4,'formula_asset_time_per_vm_call':4*assets*4500})
    result = {'kind':'synthetic_cpu_microprofile','hardware':{'machine':platform.machine(),'system':platform.platform(),
              'logical_cpus':os.cpu_count(),'threads':threads},'assets':a,'observations':t,'formula_count':4,
              'repeats':repeats,'warmups_per_measurement':1,'timings':timings,'operator_timings':operations,
              'scale_workloads':scale_workloads,
              'optimizer_steps':0,'candidate_generations':0,'weights_unchanged':True,'code':code_binding(),
              'memory_scope':'process cumulative high-water RSS, not per-operation allocation; Adam states not initialized',
              'training_scope':'teacher-forced forward/backward only; excludes real sampling, reward feedback and optimizer step',
              'parallelism':'Independent cells can be sharded in a future measured change; current single writer bounds RAM. Avoid process × BLAS thread oversubscription.',
              'no_accelerator_rewrite':True}
    save_json(output,result)
    return result
