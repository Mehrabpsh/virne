"""Two-clause payments, evidence checks, report preservation and null free mode."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.thesis.experiments_v2.analysis.sla_economics import calculate, PRIMARY
from scripts.thesis.experiments_v2.analysis.timeout_economics import COMBINED, REVENUE, OUTCOMES
from scripts.thesis.experiments_v2.tests.test_sla_economics import fixture_bundle
from virne.reliability.outage_timeout import THRESHOLD, episode_statistics

SETTINGS = {'enabled': True, 'thresholds': [2.], 'probabilities': [1.]}


def evidence():
    intervals = [[], [[100. + 2 * k, 101. + 2 * k] for k in range(12)], [[100., 103.]], [[100., 112.]], []]
    a = pd.DataFrame({'v_net_id': range(5), 'result': [True] * 4 + [False],
                      'v_net_lifetime': [1000.] * 5, 'v_net_revenue': [1.] * 5, 'v_net_cost': [1.] * 5,
                      'availability_requirement': [.99] * 5, 'delivered_availability': [1.] * 5,
                      THRESHOLD: [2.] * 5})
    obs = []
    for i, episode in enumerate(intervals):
        stats = episode_statistics(episode, 0., 1000., 2.)
        obs.append({'v_net_id': i, 'arrival_time': 0., 'lifetime': 1000., 'completed': True,
                    'accepted': i < 4, 'observed_availability': 1 - stats['downtime'] / 1000 if i < 4 else np.nan,
                    THRESHOLD: 2., 'outage_intervals': json.dumps(episode), **stats})
    return a, pd.DataFrame(obs)


def test_four_contract_outcomes_and_common_cost_denominator():
    a, obs = evidence()
    result, audit = calculate(a, .5, mode='live_failures', observed=obs.sample(frac=1, random_state=1),
                              timeout_settings=SETTINGS, timeout_penalty_fraction=.05)
    assert [result[k] for k in OUTCOMES] == [1, 1, 1, 1]
    assert audit.outage_timeout_count.tolist() == [0, 0, 1, 1]
    assert result['outage_timeout_service_fraction'] == .5
    assert result['outage_timeout_compliance_all_arrivals'] == .4
    assert result[PRIMARY] == pytest.approx((2000 + 2000 * math.exp(-.1)) / 4000)
    assert result[COMBINED] == pytest.approx((1950 + 1950 * math.exp(-.1)) / 4000)
    assert result[REVENUE] == pytest.approx(result[COMBINED] * 4000)
    assert result[COMBINED] < result[PRIMARY]
    assert audit.sla_timeout_outcome.tolist() == list(OUTCOMES)


def test_penalty_is_per_episode_and_clamped_to_zero():
    a, obs = evidence()
    for penalty in (0., .05, 1.):
        result, audit = calculate(a, .5, mode='live_failures', observed=obs,
                                  timeout_settings=SETTINGS, timeout_penalty_fraction=penalty)
        assert audit.timeout_payment_factor.tolist() == [1, 1, 1 - penalty, 1 - penalty]
        assert 0 <= result[COMBINED] <= result[PRIMARY]
    obs.loc[2, 'outage_intervals'] = json.dumps([[100., 103.], [200., 203.], [300., 303.]])
    obs.loc[2, 'downtime'] = 9.;obs.loc[2, 'observed_availability'] = .991
    obs.loc[2, 'outage_timeout_count'] = 3
    result, audit = calculate(a, .5, mode='live_failures', observed=obs,
                              timeout_settings=SETTINGS, timeout_penalty_fraction=.5)
    assert audit.loc[2, 'timeout_payment_factor'] == 0.


def test_unmeasured_is_null_in_free_disabled_and_empty_populations():
    a, obs = evidence()
    assert calculate(a, .5, timeout_settings=SETTINGS)[0][COMBINED] is None
    assert calculate(a, .5, mode='live_failures', observed=obs)[0][COMBINED] is None
    a.result = False;obs.accepted = False;obs.downtime = 0.;obs.observed_availability = np.nan
    result, audit = calculate(a, .5, mode='live_failures', observed=obs, timeout_settings=SETTINGS)
    assert result[COMBINED] is None and audit.empty
    assert result['outage_timeout_count'] == 0
    assert result['outage_timeout_service_fraction'] is None
    assert result['outage_timeout_compliance_all_arrivals'] == 0.


@pytest.mark.parametrize('bad', ['missing', 'count', 'overlap', 'outside', 'threshold', 'downtime', 'arrival'])
def test_bad_episode_evidence_is_rejected(bad):
    a, obs = evidence()
    if bad == 'missing':obs = obs.drop(columns='outage_intervals')
    elif bad == 'count':obs.loc[2, 'outage_timeout_count'] = 2
    elif bad == 'overlap':obs.loc[2, 'outage_intervals'] = '[[100,102],[101,103]]'
    elif bad == 'outside':obs.loc[2, 'outage_intervals'] = '[[999,1002]]'
    elif bad == 'threshold':obs.loc[2, THRESHOLD] = 5.
    elif bad == 'downtime':obs.loc[2, 'outage_intervals'] = '[[100,104]]'
    elif bad == 'arrival':obs.loc[2, 'arrival_time'] = float('nan')
    with pytest.raises(ValueError):
        calculate(a, .5, mode='live_failures', observed=obs, timeout_settings=SETTINGS)


@pytest.mark.parametrize('rho', [-.1, 1.1, True, None, float('nan')])
def test_invalid_payment_parameter(rho):
    with pytest.raises(ValueError):calculate(evidence()[0], .5, timeout_penalty_fraction=rho)


def test_report_contains_combined_score_only_where_evidence_exists(tmp_path):
    from scripts.thesis.experiments_v2.analysis.report import regenerate
    from scripts.thesis.experiments_v2.analysis.aggregate import tables
    bundle, resolved, jobs = fixture_bundle(tmp_path)
    a, obs = evidence()
    rows = pd.read_csv(bundle / 'aggregated/results_long.csv')
    resolved['experiment']['reporting']['outage_timeout_penalty_fraction'] = .05
    resolved['experiment']['environment']['outage_timeout'] = SETTINGS
    for i, job in enumerate(jobs):
        directory = bundle / job['relative_directory']
        a.to_csv(directory / 'assessment_arrivals.csv', index=False)
        (directory / 'config.yaml').write_text(yaml.safe_dump({'outage_timeout': SETTINGS}))
        if job['evaluation_mode'] == 'live_failures':obs.to_csv(directory / 'observed_services.csv', index=False)
        rows.loc[i, 'total_time_cost'] = rows.loc[i, 'total_time_revenue'] = 4000.
    rows.to_csv(bundle / 'aggregated/results_long.csv', index=False)
    tables(rows, resolved['experiment']['metrics'])[2].to_csv(bundle / 'aggregated/results_summary.csv', index=False)
    (bundle / 'resolved_config.yaml').write_text(yaml.safe_dump(resolved))
    protected = {p: p.read_bytes() for p in (bundle / 'methods').rglob('*') if p.is_file()}
    html = regenerate(bundle).read_text()
    assert 'SLA + timeout adjusted Time R/C' in html and 'rho' in html
    csv = pd.read_csv(bundle / 'reports/sla_economics_per_run.csv')
    assert pd.isna(csv.loc[0, COMBINED]) and pd.notna(csv.loc[1, COMBINED])
    summary = json.loads((bundle / 'reports/experiment_report.json').read_text())
    assert 'timeout_definition' in summary['sla_economics']
    assert COMBINED in (bundle / 'reports/experiment_report.md').read_text()
    assert all(p.read_bytes() == before for p, before in protected.items())


def test_full_example_plan_and_contract_validation():
    from scripts.thesis.experiments.common import ROOT
    from scripts.thesis.experiments_v2.config.resolver import resolve
    from scripts.thesis.experiments_v2.config.schema import ConfigError
    from scripts.thesis.experiments_v2.execution.planner import jobs
    path = ROOT / 'scripts/thesis/experiments_v2/examples/gpu_server.live_timeouts.full.v2.yaml'
    r = resolve(path, ['runtime.tensorboard.enabled=false'])[0]
    assert set(r['selected_methods']) == {'original_ppo','reliability_ppo','cand_rl','nrm','grc','ra_nrm','ra_grc'}
    matrix = jobs(r)
    assert len(matrix) == 87
    assert sum(j['evaluation_mode'] == 'live_failures' for j in matrix) == 39
    assert all(m['virne_config']['outage_timeout']['enabled'] for m in r['selected_methods'].values())
    for override in ('environment.outage_timeout.thresholds=[0]',
                     'environment.outage_timeout.probabilities=[0.1,0.2,0.3]',
                     'reporting.outage_timeout_penalty_fraction=-0.1'):
        with pytest.raises(ConfigError):resolve(path, ['runtime.tensorboard.enabled=false',override])
