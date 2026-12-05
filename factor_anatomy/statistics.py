"""Ten fixed primary contrasts; paired seeds and shared calendar block draws."""
import numpy as np

from joint_research.report import paired, interval


def block_weights(days, length, replicates, seed):
    rng = np.random.default_rng(seed)
    for offset in range(0, replicates, 32):
        count = min(32, replicates-offset)
        starts = rng.integers(days, size=(count, (days+length-1)//length))
        indices = ((starts[..., None]+np.arange(length)) % days).reshape(count, -1)[:, :days]
        weights = np.zeros((count, days))
        np.add.at(weights, (np.arange(count)[:, None], indices), 1.)
        yield weights


def time_intervals(left, right, config, *, rank=False):
    """Inputs already share dates; same blocks across all seeds/strategies/assets.

    Mean returns are fixed-roster complete-date portfolios: summing assets before
    resampling is linear. Rank inputs retain per-date cross-asset moments. No
    asset resampling; costs and Selection beta fits stay frozen.
    """
    days = left['n'].shape[-1] if rank else left.shape[-1]
    seeds = left['n'].shape[0] if rank else left.shape[0]
    if rank:
        def statistic(values, weights):
            n = weights @ values['n'].T
            sums = np.einsum('bd,skd->bsk', weights, values['sums'], optimize=True)
            cross = np.einsum('bd,skld->bskl', weights, values['cross'], optimize=True)
            mean = sums / np.maximum(n[..., None], 1)
            covariance = cross / np.maximum(n[..., None, None], 1)-mean[..., :, None]*mean[..., None, :]
            sd = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1).clip(min=0))
            denom = sd[..., :, None]*sd[..., None, :]
            nonconstant = sd*np.sqrt(n[...,None]) > 1e-14
            corr = np.divide(covariance, denom, out=np.zeros_like(covariance),
                             where=nonconstant[..., :, None]&nonconstant[..., None, :]&(denom>0)).clip(-1,1)
            eigen = np.linalg.eigvalsh(corr).clip(min=0)
            probabilities = np.divide(eigen, eigen.sum(-1, keepdims=True), out=np.zeros_like(eigen),
                                      where=eigen.sum(-1, keepdims=True) > 1e-12)
            log = np.zeros_like(probabilities)
            np.log(probabilities, out=log, where=probabilities > 0)
            result = np.exp(-(probabilities*log).sum(-1))
            result[eigen.sum(-1) < 1e-12] = 0
            result[n < config['minimum_overlap']] = np.nan
            return result
    else:
        def statistic(values, weights):
            valid = np.isfinite(values)
            count = weights @ valid.T
            result = (weights @ np.where(valid, values, 0.).T) / np.maximum(count, 1)
            result[count < 2] = np.nan
            return result
    results = {}
    for length in config['block_lengths']:
        if days < length:
            results[str(length)] = {'status':'unavailable_block_longer_than_calendar'}
            continue
        rng = np.random.default_rng(config['bootstrap_seed']+1)
        fixed, joint = [], []
        for weights in block_weights(days, length, config['bootstrap_replicates'], config['bootstrap_seed']):
            delta = statistic(left,weights)-statistic(right,weights)
            fixed.extend(delta.mean(1))
            paired_seeds = rng.integers(seeds, size=delta.shape)
            joint.extend(np.take_along_axis(delta,paired_seeds,axis=1).mean(1))
        invalid = int((~np.isfinite(fixed)).sum()+(~np.isfinite(joint)).sum())
        results[str(length)] = {'status':'ok' if invalid == 0 else 'unavailable_resampled_support',
            'replicates':config['bootstrap_replicates'], 'calendar_dates':days, 'invalid_statistics':invalid,
            'time_only_ci95':interval(fixed) if not invalid else None,
            'seed_and_time_ci95':interval(joint) if not invalid else None}
    return results


def compare(left, right, seeds, config, series=None, *, rank=False):
    if any(v is None or not np.isfinite(v) for v in [*left,*right]):
        return {'status':'unavailable_missing_seed_or_candidates', 'expected_seeds':seeds}
    result = {'status':'ok', 'paired':paired(left,right,seeds,replicates=config['bootstrap_replicates'],seed=config['bootstrap_seed'])}
    if series is not None:
        result['synchronized_blocks'] = time_intervals(*series,config,rank=rank)
    return result


def adjust_family(contrasts, size=10):
    if len(contrasts) != size:
        raise ValueError("Do not shrink the prespecified hypothesis family")
    rows = [(x,x.get('paired',{}).get('exact_sign_flip_p_two_sided')) for x in contrasts]
    available = sorted(((x,p) for x,p in rows if p is not None), key=lambda item:item[1])
    prior = 0.
    for i,(row,p) in enumerate(available):
        prior = max(prior,min(1.,p*(size-i)))
        row['paired']['holm_p_two_sided'] = prior
        row['paired']['holm_family_size_including_unavailable'] = size
