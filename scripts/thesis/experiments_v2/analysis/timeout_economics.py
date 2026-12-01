"""Live-only, explicit two-clause payment contract; no changes to training."""
import math

import numpy as np

from virne.reliability.outage_timeout import THRESHOLD, TIMEOUT_METRICS, episode_statistics

COMBINED = 'sla_timeout_adjusted_time_r2c_ratio'
REVENUE = 'sla_timeout_adjusted_time_revenue'
OUTCOMES = ('sla_timeout_both_compliant_count', 'sla_only_violation_count',
            'timeout_only_violation_count', 'sla_timeout_both_violation_count')
METRICS = (COMBINED, REVENUE, *TIMEOUT_METRICS, *OUTCOMES)
DESCRIPTION = (
    'SLA + outage-timeout adjusted Time R/C (live only) = '
    'sum(R_i L_i exp(-beta D_i) max(0, 1 - rho N_i)) / sum(C_i L_i). '
    'N_i counts maximal continuous SFC outage episodes strictly longer than its assigned threshold; '
    'overlapping component outages form a single service episode. Each episode is counted once '
    'and clipped to the original departure. All downtime still contributes to availability. '
    'rho is a fraction of payment after the availability adjustment per violation; cumulative '
    'discount is capped at 100%. The two clauses can penalize the same outage, by explicit contract '
    'assumption. This does not estimate end-user request timeouts or actual traffic revenue. '
    'Thresholds and rho are provisional configurable contract assumptions, not empirically fitted values. '
    'Failure-free, disabled, and historical runs without episode evidence remain unmeasured/null, '
    'never zero violations or inferred full payment. Compare this combined score between methods '
    'within live mode; do not subtract a free-mode availability-only score.'
)


def validate_penalty(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('outage_timeout_penalty_fraction must be between zero and one')
    return float(value)


def calculate(audit, services, observed, settings, penalty, all_arrivals):
    """Independently verify episode evidence and append per-service payment audits."""
    from .sla_economics import _finite
    rho = validate_penalty(penalty)
    required = {'arrival_time', 'outage_intervals', THRESHOLD, 'outage_timeout_count', 'max_continuous_downtime'}
    if required - set(observed) or THRESHOLD not in services:
        raise ValueError('Timeout assessment requires thresholds and complete per-service outage episode evidence')
    thresholds = _finite(observed[THRESHOLD], 'observed outage thresholds')
    expected = _finite(services[THRESHOLD], 'assigned outage thresholds')
    if not thresholds.isin(settings['thresholds']).all() or not np.array_equal(thresholds, expected):
        raise ValueError('Observed outage thresholds disagree with assigned contract')
    counts = []
    for key, row in observed.iterrows():
        start = float(row.arrival_time)
        if not math.isfinite(start) or start < 0:
            raise ValueError('Invalid observed service arrival time')
        if 'v_net_arrival_time' in services and not math.isclose(
                start, float(services.loc[key, 'v_net_arrival_time']), rel_tol=0, abs_tol=1e-10):
            raise ValueError('Observed outage clock disagrees with service arrival time')
        stats = episode_statistics(row.outage_intervals, start, float(row.lifetime), float(row[THRESHOLD]))
        for field in ('downtime', 'max_continuous_downtime', 'outage_timeout_count'):
            actual = float(row[field])
            if not math.isfinite(actual) or not math.isclose(actual, stats[field], rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f'Observed outage episodes disagree with {field}')
        counts.append(stats['outage_timeout_count'])
    audit[THRESHOLD] = thresholds
    audit['outage_timeout_count'] = counts
    audit['outage_intervals'] = observed.outage_intervals
    audit['max_continuous_downtime'] = observed.max_continuous_downtime
    audit['timeout_payment_factor'] = np.maximum(0, 1 - rho * audit.outage_timeout_count)
    audit['sla_timeout_payment_factor'] = audit.observed_payment_factor * audit.timeout_payment_factor
    audit[REVENUE] = audit.observed_adjusted_time_revenue * audit.timeout_payment_factor
    sla_ok = audit.observed_availability >= services.availability_requirement
    timeout_ok = audit.outage_timeout_count == 0
    combinations = ((sla_ok & timeout_ok), (~sla_ok & timeout_ok), (sla_ok & ~timeout_ok), (~sla_ok & ~timeout_ok))
    values = {name: int(mask.sum()) for name, mask in zip(OUTCOMES, combinations)}
    audit['sla_timeout_outcome'] = np.select(combinations, OUTCOMES, default='invalid')
    revenue = math.fsum(audit[REVENUE])
    cost = math.fsum(audit.reserved_time_cost)
    values.update({COMBINED: revenue / cost if cost > 0 else None, REVENUE: revenue,
                   'outage_timeout_count': int(audit.outage_timeout_count.sum()),
                   'outage_timeout_service_fraction': float((~timeout_ok).mean()) if len(audit) else None,
                   'outage_timeout_compliance_all_arrivals': int(timeout_ok.sum()) / all_arrivals if all_arrivals else None})
    return values
