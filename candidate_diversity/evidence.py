"""Metadata-only freeze and explicit, source-bound historical compatibility reader."""
from pathlib import Path
import subprocess

from data_pipeline.sources.common import digest, fingerprint, read_json, save_json
from data_pipeline.sources.datasets import checked_manifest, verify_id
from factor_anatomy import evidence as anatomy
from factor_anatomy.formulas import PROOF_RULES
from factor_anatomy.runner import exclusive
from joint_research import runner as legacy
from joint_research.features import ALLOWED_IDS, FEATURE_VERSION, STAGE_END
from joint_research.scaling import FINISHED
from model_core.vocab import FORMULA_VOCAB
from .selection import METHODS, admissions

SCHEMA = 'phase5a7_candidate_diversity_v1'
DEFAULTS = {'budgets': [32, 256, 1024], 'top_k': [1, 5, 20], 'arms': list('ACD'),
            'seeds': list(range(42, 52)), 'methods': list(METHODS), 'correlation_threshold': .90,
            'minimum_overlap': 128, 'minimum_cross_section': 5, 'block_lengths': [20, 60],
            'bootstrap_replicates': 2000, 'bootstrap_seed': 5707, 'joint_seed': 5708,
            'primary_family_size': 4, 'threads': 1, 'workers': 1, 'tile_size': 32,
            'max_scratch_gib': 20, 'max_rss_gib': 8, 'benchmark_formulas': 8,
            'benchmark_seconds': 300}
ANCHOR = '5dd720ff82c5f5da4576189b659d91cf4382d8927bd71a5f3694feec52c33b8f'
APPROVED_AUDIT = '44d71f3f3945ed6cea8f9fea7d32dcbbfefb6a44d30ea87e23e031da6a1273ab'


def code_binding():
    return {**anatomy.code_binding(), 'diversity': fingerprint({p.name: digest(p)
            for p in sorted(Path(__file__).parent.glob('*.py'))})}


def config_checked(config):
    if config != DEFAULTS:
        raise ValueError('Phase 5A-7 v1 rules and resource bounds are frozen; use the supplied configuration')
    return config


def output_dir(path, sources=()):
    target = Path(path).expanduser().resolve()
    for parent in (target, *target.parents):
        if (parent/'protocol.json').exists() and read_json(parent/'protocol.json').get('schema') != SCHEMA:
            raise ValueError('Never write inside a historical experiment')
    for source in sources:
        folder = Path(source).resolve().parent
        if target.is_relative_to(folder) or folder.is_relative_to(target):
            raise ValueError('Output must be disjoint from historical evidence')
    return legacy.output_dir(target)


def historical(path, *, expected_anchor=ANCHOR):
    """No panel/NPZ reads: trust only metadata committed by the reviewed anatomy.

    This is deliberately separate from anatomy.checked(), whose full-artifact
    audit would open Development evidence. No historical check is disabled: the
    exact approved code/environment and all *consumed* file digests are required.
    """
    path = Path(path).expanduser().resolve()
    p = read_json(path)
    verify_id(p, 'protocol_id')
    if p['schema'] != anatomy.SCHEMA or p['protocol_id'] != expected_anchor or p['code'] != anatomy.code_binding():
        raise ValueError('Unapproved historical source/code/environment binding')
    audit_path = path.parent/'source-audit.json'
    audit = read_json(audit_path)
    if fingerprint(audit) != p['source_audit_sha256'] or audit['files'] != p['files']:
        raise ValueError('Historical source audit changed')
    files = {str(path): digest(path), str(audit_path): digest(audit_path)}
    proposal = path.parent.parent.parent/'results/phase5a7-preflight/phase5a7-preflight-audit.md'
    if digest(proposal) != APPROVED_AUDIT:
        raise ValueError('Approved preflight proposal changed')
    files[str(proposal)] = APPROVED_AUDIT
    def bound(file):
        file = Path(file).resolve()
        expected = p['files'].get(str(file))
        if expected is None or digest(file) != expected:
            raise ValueError(f'Historical evidence changed/unbound: {file.name}')
        files[str(file)] = expected
        return read_json(file) if file.suffix == '.json' else file
    candidates = [x for x in p['sources'] if x['updates'] == 128 and x['training_assets'] == 233]
    if len(candidates) != 1:
        raise ValueError('Exactly one frozen 291-asset U128 source required')
    source_path = Path(candidates[0]['path'])
    source = bound(source_path)
    # Native U128 must pass the original reader, not a source-hash bypass.
    if legacy.checked_protocol(source_path) != source:
        raise ValueError('Native source mismatch')
    if (source['stage_ends'] != STAGE_END or source['feature_version'] != FEATURE_VERSION
            or source['allowed_tokens'] != list(ALLOWED_IDS) or source['vocab_version'] != FORMULA_VOCAB.version
            or source['config']['seeds'] != DEFAULTS['seeds'] or source['config']['updates'] != 128
            or source['config']['formula_length'] != 8 or source['config']['shortlist'] != 32
            or len(source['selection_assets']) != 233 or len(source['holdout_assets']) != 58
            or source['training_assets'] != source['selection_assets']
            or set(source['selection_assets']) & set(source['holdout_assets'])):
        raise ValueError('Unexpected candidate, roster or time semantics')
    bound(source['manifest'])
    market = p['market']['protocol']
    verify_id(market, 'protocol_id')
    market_path = next(x['path'] for x in p['sources'] if x['protocol_id'] == market['protocol_id'])
    if bound(market_path) != market or market['libraries'] != legacy.libraries():
        raise ValueError('Market reference binding changed')
    bound(market['manifest'])
    if (len(market['selection_assets']) != 80 or not set(market['selection_assets']) <= set(source['selection_assets'])
            or market['stage_ends'] != STAGE_END or market['feature_version'] != FEATURE_VERSION
            or market['allowed_tokens'] != source['allowed_tokens']
            or market['config']['formula_length'] != source['config']['formula_length']):
        raise ValueError('Market proxy is not the frozen legacy Selection cohort')
    # Compare partition metadata only; the ordinary loader verifies actual
    # permitted partitions when the owner later runs Selection.
    manifests = [checked_manifest(x['manifest'])[1] for x in (source, market)]
    def partitions(m):
        return sorted((v['symbol'], v['layer'], v['start'], v['end'], v['sha256'])
                      for v in m['partitions'] if v['symbol'] in market['selection_assets'])
    if not partitions(manifests[0]) or partitions(manifests[0]) != partitions(manifests[1]):
        raise ValueError('Market and native shared data differ')
    states, selections = {}, {}
    for seed in DEFAULTS['seeds']:
        for arm in DEFAULTS['arms']:
            key = f'{arm}-seed{seed}'
            folder = source_path.parent/key
            summary, selection = bound(folder/'summary.json'), bound(folder/'selection.json')
            verify_id(selection, 'selection_id')
            checkpoint = bound(folder/'checkpoint.pt')
            state = legacy.read_checkpoint(checkpoint, source, arm, seed)
            if (summary['protocol_id'] != source['protocol_id'] or selection['protocol_id'] != source['protocol_id']
                    or summary['arm'] != arm or summary['seed'] != seed or state['status'] not in FINISHED
                    or summary['status'] != state['status'] or state['round'] != 128
                    or selection['training_checkpoint_sha256'] != files[str(checkpoint)]
                    or len(state['cache']) != state['counters']['scorer_calls']
                    or legacy.weight_hash(state['policy']['model']) != summary['final_weights']
                    or state['final_weights'] != summary['final_weights']
                    or (arm in 'CD' and summary['initial_weights'] != summary['final_weights'])):
                raise ValueError('Historical checkpoint/Selection binding changed')
            log = bound(folder/'progress.jsonl')
            import json
            if [json.loads(line) for line in log.read_text().splitlines()] != state['logs']:
                raise ValueError('Historical chronology log changed')
            for item in selection['budget_match']['inputs']:
                bound(item['checkpoint'])
                if files[str(Path(item['checkpoint']).resolve())] != item['sha256']:
                    raise ValueError('Historical eight-trajectory match changed')
            rows = selection['variants']['full']['ranking']
            if any(len(r['formula']) != 8 for r in state['cache'].values()):
                raise ValueError('Frozen U128 formula length changed')
            expected = sorted(state['cache'].values(), key=lambda x: (-x['reward'], x['formula']))[:32]
            if len(rows) != 32 or {tuple(x['formula']) for x in rows} != {tuple(x['formula']) for x in expected}:
                raise ValueError('Original shortlist changed')
            states[key], selections[key] = state['cache'], selection
    return source, market, states, selections, files


def freeze(anatomy_path, output, config):
    config_checked(config)
    source, market, caches, selections, files = historical(anatomy_path)
    root = output_dir(output, files)
    if any(root.iterdir()):
        raise FileExistsError('Freeze requires a new empty private directory')
    with exclusive(root):
        cells = {}
        for seed in config['seeds']:
            prefix = min(len(caches[f'{a}-seed{seed}']) for a in config['arms'])
            for arm in config['arms']:
                key = f'{arm}-seed{seed}'
                pools = admissions(caches[key], seed, prefix, config['budgets'])
                pools['reference32'] = [r['formula'] for r in selections[key]['variants']['full']['ranking']]
                cells[key] = {'arm': arm, 'seed': seed, 'matched_prefix': prefix, 'cache_count': len(caches[key]),
                              'pools': pools, 'ordered_hashes': {k: fingerprint(v) for k,v in pools.items()},
                              'reference': selections[key]['variants']['full']['ranking']}
        protocol = {'schema': SCHEMA, 'config': config, 'code': code_binding(), 'files': files,
                    'source': source, 'market': market, 'cells': cells, 'candidate_lists_hash': fingerprint(cells),
                    'stage': 'selection', 'range': ['2018-01-01', '2020-12-31'], 'exploratory_only': True,
                    'canonical_rules': PROOF_RULES, 'position_storage': 'native VM float32, lossless; Pearson float64',
                    'cache_scope': 'exact tokens within each arm/seed union, evicted after cell; no cross-cell signal archive',
                    'schema_version': 1, 'approved_audit_sha256': APPROVED_AUDIT,
                    'uncertainty': 'fixed ensembles only; no candidate-selection uncertainty',
                    'exploratory_block_contrasts': ['A-C','A-D; every pool/method/fixed-K and matched-K'],
                    'block_endpoints': ['net_mean','adjusted_mean','effective_rank','effective_rank_over_k'],
                    'output_schemas': {'candidate-capacity.csv': 'arm/seed/pool/method aggregates; 1050 rows',
                        'ensemble-summary.csv': 'arm/seed/pool/method/fixed-or-matched aggregates; 4200 rows',
                        'phase5a7-report.json': 'v1 aggregates, primary contrasts, fixed-ensemble block intervals',
                        'phase5a7-report.md': 'compact v1 primary table and limitations',
                        'performance-profile.json': 'v1 committed cell, invocation and report measurements'},
                    'primary_contrasts': ['T1024 A-C', 'T1024 A-D', 'A T1024-T32', 'A H1024-T1024'],
                    'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=legacy.ROOT, text=True).strip()}
        protocol['protocol_id'] = fingerprint(protocol)
        save_json(root/'protocol.json', protocol)
    return protocol


def checked(path):
    path = Path(path).expanduser().resolve()
    p = read_json(path)
    verify_id(p, 'protocol_id')
    config_checked(p['config'])
    if (p['schema'] != SCHEMA or p['code'] != code_binding() or p['stage'] != 'selection'
            or p['range'] != ['2018-01-01', '2020-12-31'] or fingerprint(p['cells']) != p['candidate_lists_hash']):
        raise ValueError('Phase 5A-7 source, environment, candidates or time binding changed')
    expected = {f'{a}-seed{s}' for a in p['config']['arms'] for s in p['config']['seeds']}
    if set(p['cells']) != expected:
        raise ValueError('All 30 expected cells required')
    for cell in p['cells'].values():
        if cell['ordered_hashes'] != {k: fingerprint(v) for k,v in cell['pools'].items()}:
            raise ValueError('Ordered candidate hashes changed')
    for file, expected_hash in p['files'].items():
        if digest(file) != expected_hash:
            raise ValueError(f'Frozen upstream evidence changed: {Path(file).name}')
    return p
