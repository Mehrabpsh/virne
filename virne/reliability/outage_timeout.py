"""Contractual maximum continuous outage; independent of user traffic and policies.

A timeout is one service outage episode strictly longer than its threshold. It
does not model packet/session response deadlines and never terminates the SFC.
"""
import json
import math
from collections.abc import Mapping

import numpy as np

THRESHOLD = 'outage_timeout_threshold'
DEFAULTS = {'enabled': False, 'distribution': 'categorical',
            'thresholds': [5.0, 10.0, 20.0], 'probabilities': [1 / 3] * 3,
            'seed_offset': 2000003}
TIMEOUT_METRICS = ('outage_timeout_count', 'outage_timeout_service_fraction',
                   'outage_timeout_compliance_all_arrivals')


def validate_settings(settings):
    if not isinstance(settings, Mapping):
        raise ValueError('outage_timeout must be a mapping')
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown outage_timeout settings: {sorted(unknown)}')
    cfg = {**DEFAULTS, **settings}
    if not isinstance(cfg['enabled'], bool):
        raise ValueError('outage_timeout.enabled must be boolean')
    if cfg['distribution'] != 'categorical':
        raise ValueError('outage_timeout.distribution must be categorical')
    values, probs = cfg['thresholds'], cfg['probabilities']
    if isinstance(values, (str, bytes)) or isinstance(probs, (str, bytes)):
        raise ValueError('Outage thresholds and probabilities must be numeric sequences')
    if (not len(values) or any(isinstance(v, bool) or not isinstance(v, (int, float))
                             or not math.isfinite(v) or v <= 0 for v in values)
            or len(set(values)) != len(values)):
        raise ValueError('outage_timeout.thresholds require unique finite positive numbers')
    if (len(probs) != len(values) or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                       or not math.isfinite(v) or v < 0 for v in probs)
            or not math.isclose(sum(probs), 1.0, rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError('outage_timeout.probabilities must match thresholds and sum to one')
    if isinstance(cfg['seed_offset'], bool) or not isinstance(cfg['seed_offset'], int) or cfg['seed_offset'] < 0:
        raise ValueError('outage_timeout.seed_offset must be a nonnegative integer')
    return cfg


def assign_thresholds(requests, settings, seed):
    """Stable per-ID draws; consume no workload, SLA, failure, or global RNG draws."""
    cfg = validate_settings(settings)
    if not cfg['enabled']:
        return
    if isinstance(seed, bool) or seed is None or int(seed) != seed or seed < 0:
        raise ValueError('Outage thresholds require a nonnegative integer experiment seed')
    ids = [int(v.id) for v in requests]
    if len(set(ids)) != len(ids) or any(v < 0 for v in ids):
        raise ValueError('Outage thresholds require unique nonnegative request IDs')
    for request in requests:
        rng = np.random.default_rng(np.random.SeedSequence(
            [int(seed), cfg['seed_offset'], int(request.id)]))
        request.set_graph_attribute(THRESHOLD, float(rng.choice(cfg['thresholds'], p=cfg['probabilities'])))


def episode_statistics(intervals, arrival, lifetime, threshold):
    """Validate disjoint, maximal service outages clipped to the original lifetime."""
    if isinstance(intervals, str):
        intervals = json.loads(intervals)
    if not isinstance(intervals, list):
        raise ValueError('Outage intervals must be a list')
    departure = arrival + lifetime
    previous_end = None
    durations = []
    for interval in intervals:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError('Outage intervals require [start, end] pairs')
        start, end = map(float, interval)
        if (not math.isfinite(start) or not math.isfinite(end) or start < arrival or end > departure
                or start >= end or (previous_end is not None and start <= previous_end)):
            raise ValueError('Outage intervals must be ordered, maximal and within the service lifetime')
        durations.append(end - start)
        previous_end = end
    return {'downtime': math.fsum(durations), 'max_continuous_downtime': max(durations, default=0.0),
            'outage_timeout_count': sum(d > threshold for d in durations) if threshold is not None else None}
