"""Bounded admission and deterministic selectors; no candidate generation."""
import hashlib

import numpy as np

from factor_anatomy.formulas import decode
from factor_anatomy.metrics import clusters, corr

METHODS = ('raw_equal', 'canonical_equal', 'correlation_greedy', 'diversity_greedy', 'cluster')


def admissions(cache, seed, prefix, budgets=(32, 256, 1024)):
    rows = list(cache.values())
    if not max(budgets) <= prefix <= len(rows):
        raise ValueError('Insufficient chronological candidate budget; never top up')
    for i, (key, row) in enumerate(cache.items(), 1):
        decode(row['formula'])
        if (row.get('scorer_call_index') != i or key != ','.join(map(str, row['formula']))
                or not np.isfinite(row['reward'])):
            raise ValueError('Candidate chronology, identity or Training Reward changed')
    rows = rows[:prefix]
    def hashed(row):
        text = f"phase5a7-v1|{seed}|" + ','.join(map(str, row['formula']))
        return hashlib.sha256(text.encode('utf-8')).hexdigest(), row['formula']
    sequences = {'T': sorted(rows, key=lambda x: (-x['reward'], x['formula'])),
                 'H': sorted(rows, key=hashed)}
    return {f'{branch}_{b}': [r['formula'] for r in seq[:b]]
            for branch, seq in sequences.items() for b in budgets}


def pearson_tiles(values, minimum=128, tile=32):
    """Float64 shifted pairwise moments, with the legacy corr as boundary oracle.

    At most two candidate tiles are resident. Pair-specific masks are preserved.
    Recentered reference evaluation handles cancellation and decision boundaries;
    no tolerance is added to the strict |rho| < .90 selection rule.
    """
    if type(tile) is not int or not 1 <= tile <= 128 or minimum < 2:
        raise ValueError('Invalid correlation resource/support limit')
    x = values.reshape(len(values), -1)
    matrix = np.full((len(x), len(x)), np.nan)
    overlaps = np.zeros(matrix.shape, np.int64)
    fallback = 0
    def block(start):
        a = np.asarray(x[start:start+tile], dtype=np.float64)
        valid = np.isfinite(a)
        # Shift before products, avoiding cancellation from a large common level.
        first = np.argmax(valid, axis=1)
        origin = np.where(valid.any(1), a[np.arange(len(a)), first], 0.)
        a = np.where(valid, a-origin[:, None], 0.)
        spread = np.sqrt((a*a).sum(1)/np.maximum(valid.sum(1),1))
        cancellation = np.abs(origin) > 1e6*np.maximum(spread,1e-30)
        return a, valid.astype(np.float64), cancellation
    for i in range(0, len(x), tile):
        a, u, ca = block(i)
        for j in range(i, len(x), tile):
            b, v, cb = (a, u, ca) if i == j else block(j)
            n = u @ v.T
            sx, sy = a @ v.T, u @ b.T
            xx, yy = (a*a) @ v.T, u @ (b*b).T
            cross = a @ b.T
            safe_n = np.maximum(n, 1)
            vx, vy = xx-sx*sx/safe_n, yy-sy*sy/safe_n
            denom = np.sqrt(np.maximum(vx, 0)*np.maximum(vy, 0))
            rho = np.divide(cross-sx*sy/safe_n, denom,
                            out=np.full(n.shape, np.nan), where=(n >= minimum) & (denom > 1e-14)).clip(-1, 1)
            uncertain = ((vx <= 1e-10*np.maximum(xx, 1e-30)) | (vy <= 1e-10*np.maximum(yy, 1e-30))
                         | ca[:,None] | cb[None,:]
                         | (denom < 1e-10) | (np.abs(np.abs(rho)-.90) < 1e-10)) & (n >= minimum)
            uncertain &= (xx > 0) & (yy > 0)  # Exact constants need no expensive reference scan.
            for ai, bj in np.argwhere(uncertain):
                value, count = corr(x[i+ai], x[j+bj], minimum)
                rho[ai, bj] = np.nan if value is None else value
                n[ai, bj] = count
                fallback += 1
            matrix[i:i+len(a), j:j+len(b)] = rho
            matrix[j:j+len(b), i:i+len(a)] = rho.T
            overlaps[i:i+len(a), j:j+len(b)] = n.astype(np.int64)
            overlaps[j:j+len(b), i:i+len(a)] = n.T.astype(np.int64)
    return matrix, overlaps, {'reference_pair_fallbacks': fallback, 'tile_size': tile}


def compatible(matrix, i, chosen):
    return all(np.isfinite(matrix[i, j]) and abs(matrix[i, j]) < .90 for j in chosen)


def extend(matrix, eligible, chosen=(), *, diverse=False):
    chosen = list(chosen)
    if (len(set(chosen)) != len(chosen) or not set(chosen) <= set(eligible)
            or any(not compatible(matrix, i, chosen[:j]) for j, i in enumerate(chosen))):
        raise ValueError('Invalid feasibility witness')
    remaining = [i for i in eligible if i not in chosen]
    if not diverse:
        for i in remaining:
            if compatible(matrix, i, chosen):
                chosen.append(i)
        return chosen
    distance = {i: max((abs(matrix[i, j]) for j in chosen), default=0.) for i in remaining}
    while remaining:
        feasible = [i for i in remaining if np.isfinite(distance[i]) and distance[i] < .90]
        if not feasible:
            break
        # stable max keeps Selection Reward/token order on ties.
        best = max(feasible, key=lambda i: 1-distance[i]) if chosen else feasible[0]
        chosen.append(best)
        remaining.remove(best)
        for i in remaining:
            value = abs(matrix[i, best])
            distance[i] = max(distance[i], value) if np.isfinite(value) else np.nan
    return chosen


def select_pool(rows, matrix, overlaps, minimum=128, witness=()):
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]['reward'], rows[i]['formula']))
    canonical, seen = [], set()
    for i in order:
        key = decode(rows[i]['formula'])['canonical']
        if key not in seen:
            seen.add(key)
            canonical.append(i)
    eligible = [i for i in canonical if rows[i]['scorable_assets'] == rows[i]['asset_count']
                and np.isfinite(matrix[i, i]) and overlaps[i, i] >= minimum]
    # Protect callers that pass a precomputed matrix with unsupported pairs.
    matrix = np.where(overlaps >= minimum, matrix, np.nan)
    chosen = {'raw_equal': order, 'canonical_equal': canonical,
              'correlation_greedy': extend(matrix, eligible),
              'diversity_greedy': extend(matrix, eligible, diverse=True)}
    sub = matrix[np.ix_(eligible, eligible)]
    groups = clusters(sub, .90) if np.isfinite(sub).all() else None
    chosen['cluster'] = (sorted((eligible[min(g)] for g in groups), key=order.index) if groups is not None else None)
    triangle = matrix[np.triu_indices(len(matrix), 1)]
    finite = triangle[np.isfinite(triangle)]
    # A canonical representative can change after reranking a larger pool. The
    # witness retains actual prior tokens, provided their raw signal is eligible.
    raw_eligible = [i for i in order if rows[i]['scorable_assets'] == rows[i]['asset_count']
                    and np.isfinite(matrix[i, i])]
    preserved = all(i in raw_eligible for i in witness)
    witness_result = extend(matrix, raw_eligible, witness or chosen['correlation_greedy']) if preserved else None
    alignment = {}
    for field in ('net_portfolio_mean','adjusted_mean'):
        value, count = corr(np.array([r['reward'] for r in rows]),
                            np.array([r.get(field) if r.get(field) is not None else np.nan for r in rows]),rank=True)
        alignment[field+'_reward_spearman'] = value
        alignment[field+'_ranked_candidates'] = count
    alignment['canonical_representative_mean_reward'] = float(np.mean([rows[i]['reward'] for i in canonical])) if canonical else None
    return {'methods': {name: {'indices': seq, 'capacity': len(seq) if seq is not None else None,
                       'status': 'ok' if seq is not None else 'unavailable_undefined_pair'} for name, seq in chosen.items()},
            'counts': {'admitted': len(rows), 'canonical_classes': len(canonical),
                       'all_asset_scorable': sum(r['scorable_assets'] == r['asset_count'] for r in rows),
                       'eligible_canonical': len(eligible), 'failed_formulas': sum(r['status'] != 'ok' for r in rows),
                       'constant_or_unsupported': sum(not np.isfinite(matrix[i, i]) for i in order),
                       'missing_pairs': int((~np.isfinite(triangle)).sum()),
                       'eligible_missing_pairs': int((~np.isfinite(sub[np.triu_indices(len(sub), 1)])).sum())},
            'position_pairs': {**alignment,'mean_absolute': float(np.abs(finite).mean()) if len(finite) else None,
                               'mean_signed': float(finite.mean()) if len(finite) else None,
                               'fraction_absolute_ge_090': float((np.abs(finite) >= .9).mean()) if len(finite) else None,
                               'overlap_min': int(overlaps.min()), 'overlap_max': int(overlaps.max())},
            'graph': {'components': len(groups) if groups is not None else None,
                      'chained_components': sum(any(abs(sub[a,b]) < .9 for a in g for b in g) for g in groups) if groups is not None else None,
                      'component_count_is_not_maximum_independent_set': True},
            'witness': {'status': 'ok' if preserved else 'unavailable_prior_subset_ineligible',
                        'preserved': len(witness), 'indices': witness_result,
                        'feasible_capacity_lower_bound': len(witness_result) if witness_result is not None else None}}


def choice(method, k):
    capacity = method['capacity']
    ok = k > 0 and capacity is not None and capacity >= k
    return {'status': 'ok' if ok else (method['status'] if capacity is None else 'unavailable_insufficient_candidates'),
            'required': k, 'capacity': capacity, 'indices': method['indices'][:k] if ok else [],
            'weights': [1/k]*k if ok else []}


def matched_k(plans, pool):
    capacities = [plans[arm]['pools'][pool]['methods'][method]['capacity'] for arm in 'ACD' for method in METHODS]
    return None if any(c is None or c == 0 for c in capacities) else min(20, *capacities)
