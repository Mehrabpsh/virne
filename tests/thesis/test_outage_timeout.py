"""Independent contract generation and service-episode boundaries."""
import copy
import json

import numpy as np
import pytest

from tests.thesis.test_live_failures import process_for
from tests.core.test_environment import make_environment, make_success_solution
from virne.reliability.outage_timeout import THRESHOLD, assign_thresholds, validate_settings


def timeout_process(tmp_path, threshold=1.):
    env, request = make_environment(tmp_path)
    env.config.outage_timeout = {'enabled': True, 'thresholds': [threshold], 'probabilities': [1.]}
    return env, request, process_for(env)


def test_overlap_is_one_episode_and_departure_clips_it(tmp_path):
    env, request, p = timeout_process(tmp_path)
    p.events = [{'time': 2., 'component': p.node_index[0], 'up': False},
                {'time': 3., 'component': p.link_index[frozenset((1, 2))], 'up': False},
                {'time': 4., 'component': p.node_index[0], 'up': True}]
    p.advance(1.);p.arrival(request, make_success_solution(request))
    p.advance(3.2);p.advance(3.7);p.advance(5.);p.departure(request)
    service = p.services[0]
    assert service['outage_intervals'] == [[2., 5.]]
    assert service['outage_timeout_count'] == 1
    assert service['max_continuous_downtime'] == service['downtime'] == 3.
    assert p.summary()['outage_timeout_count'] == 1
    assert p.summary()['outage_timeout_service_fraction'] == 1.
    p.save(tmp_path / 'saved')
    import pandas as pd
    saved = pd.read_csv(tmp_path / 'saved/observed_services.csv').iloc[0]
    assert json.loads(saved.outage_intervals) == [[2., 5.]]
    assert saved[THRESHOLD] == 1.


def test_two_episodes_exact_threshold_and_failure_at_departure(tmp_path):
    env, request, p = timeout_process(tmp_path)
    host = p.node_index[0]
    p.events = [{'time': t, 'component': host, 'up': up}
                for t, up in [(1.5, False), (2.5, True), (3., False), (4.25, True), (5., False)]]
    p.advance(1.);p.arrival(request, make_success_solution(request))
    p.advance(5.);p.departure(request)
    assert p.services[0]['outage_intervals'] == [[1.5, 2.5], [3., 4.25]]
    assert p.services[0]['interruptions'] == 2
    assert p.services[0]['outage_timeout_count'] == 1  # strict >, not >=
    assert p.services[0]['max_continuous_downtime'] == 1.25


def test_timeout_discount_does_not_terminate_service_or_release_resources(tmp_path):
    env, request, p = timeout_process(tmp_path, threshold=.1)
    p.events = [{'time': 2., 'component': p.node_index[0], 'up': False},
                {'time': 4., 'component': p.node_index[0], 'up': True}]
    p.advance(1.);p.arrival(request, make_success_solution(request))
    p.advance(3.)
    assert 0 in p.active and not p.services[0]['completed']
    p.advance(5.);p.departure(request)
    assert p.services[0]['outage_timeout_count'] == 1
    assert p.services[0]['downtime'] == 2.


def test_rejected_services_and_disabled_contract_are_not_false_successes(tmp_path):
    env, request, p = timeout_process(tmp_path)
    p.events = []
    p.advance(1.);p.arrival(request, {'result': False})
    p.advance(5.);p.departure(request)
    assert p.services[0]['outage_timeout_count'] is None
    assert p.summary()['outage_timeout_service_fraction'] is None
    assert p.summary()['outage_timeout_compliance_all_arrivals'] == 0.
    env.config.outage_timeout.enabled = False
    p = process_for(env);p.events = []
    p.advance(1.);p.arrival(request, make_success_solution(request))
    p.advance(5.);p.departure(request)
    assert p.summary()['outage_timeout_count'] is None


def test_thresholds_are_stable_per_request_and_do_not_consume_global_rng(tmp_path):
    env, request = make_environment(tmp_path)
    requests = [copy.deepcopy(request) for _ in range(60)]
    for i, v in enumerate(requests):v.set_graph_attribute('id', i)
    cfg = {'enabled': True}
    np.random.seed(123);before = np.random.get_state()
    assign_thresholds(requests, cfg, 37)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    values = {v.id: v.graph[THRESHOLD] for v in requests}
    assert set(values.values()) == {5., 10., 20.}
    assign_thresholds(list(reversed(requests)), cfg, 37)
    assert values == {v.id: v.graph[THRESHOLD] for v in requests}
    assign_thresholds(requests, cfg, 43)
    assert values != {v.id: v.graph[THRESHOLD] for v in requests}


@pytest.mark.parametrize('cfg', [
    {'enabled': 'true'}, {'thresholds': [0]}, {'thresholds': [5, 5]},
    {'thresholds': [True]}, {'probabilities': [.1, .2, .3]},
    {'probabilities': [-1, 1, 1]}, {'seed_offset': -1}, {'distribution': 'exponential'}, {'typo': 1}])
def test_invalid_threshold_contract_is_rejected(cfg):
    with pytest.raises(ValueError):validate_settings(cfg)


def test_contract_does_not_change_physics_or_arrival_generation(tmp_path):
    import yaml
    from omegaconf import OmegaConf
    from scripts.thesis.experiments.common import ROOT, generated, input_snapshot
    from scripts.thesis.experiments_v2.config.resolver import resolve
    from scripts.thesis.experiments_v2.execution.planner import final_config, jobs
    path = ROOT / 'scripts/thesis/experiments_v2/examples/local_dev.yaml'
    snapshots, traces = [], []
    for enabled in (False, True):
        resolved = resolve(path, [f'environment.outage_timeout.enabled={str(enabled).lower()}',
                                 'protocol.evaluation.live_failures.enabled=true'], subset='nrm')[0]
        job = next(j for j in jobs(resolved) if j['evaluation_mode'] == 'live_failures')
        cfg = final_config(resolved, job, tmp_path, 'cpu')
        config_path = tmp_path / 'config.yaml';config_path.write_text(yaml.safe_dump(cfg))
        config, pn, sim = generated(config_path)
        snapshot = input_snapshot(pn, sim)
        for request in snapshot['requests']:
            assert (THRESHOLD in request) == enabled
            request.pop(THRESHOLD, None)
        snapshots.append(snapshot)
        from virne.reliability.live_failures import LiveFailureProcess
        p = LiveFailureProcess(pn, sim, config, config.live_failures, job['seed'])
        traces.append(p.trace_hash)
    assert snapshots[0] == snapshots[1]
    assert traces[0] == traces[1]
