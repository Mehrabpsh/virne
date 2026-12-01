# Outage-timeout implementation verification (2026-12-01)

This is engineering verification on local CPU, not a scientific full experiment.
No 50-epoch GPU experiment was launched.

## Automated checks

Initial regression command: 216 passed in 169.25 s:

```bash
python -m pytest -q tests/thesis scripts/thesis/experiments_v2/tests tests/core/test_environment.py
```

After the standalone checkpoint extension and final contract checks, the focused
suite passed 87 tests in 57.32 s:

```bash
python -m pytest -q tests/thesis/test_outage_timeout.py tests/thesis/test_live_failures.py \
  scripts/thesis/experiments_v2/tests/test_timeout_economics.py \
  scripts/thesis/experiments_v2/tests/test_sla_economics.py \
  scripts/thesis/experiments_v2/tests/test_live_evaluation.py
```

Coverage includes strict threshold comparison, overlapping component failures,
multiple episodes, final unclosed episodes, failure exactly at departure, rejected
requests, empty accepted populations, unchanged workload/SLA/global RNG/failure
traces, stable per-ID assignments, capped discounts and four payment outcomes.
Malformed evidence is rejected. Historical/free-mode scores stay null. Report
regeneration preserves raw records. Actual PPO, reliability PPO and Cand-RL
checkpoint tests verify no policy or optimizer updates; the standalone timeout
extension is additionally exercised on original PPO in float32 and float64.

## End-to-end smoke

Output: `/tmp/virne_outage_timeout_smoke_20261201` (temporary local artifact).
Two heuristics, NRM and RA-NRM; 12 requests and one evaluation seed; both modes;
four completed evaluation jobs. Threshold provider enabled. Failure rates were
intentionally increased to exercise outages, not to represent thesis parameters.
`COMPLETE.txt` records 126.920 s. Structural validation passed with no hard errors
and identical exogenous inputs/failure traces between matched methods. Warnings
correctly flag the intentionally extreme synthetic availability scenario.

Combined payment was finite in both live rows and null in both free rows. Live
rows recorded 39 threshold violations each. The combined live plot was generated;
no combined free plot was generated. HTML and Markdown include the definitions,
settings and new payment fields. The final validator and report regeneration were
rerun successfully after the additional protected-contract check.

## Full plan only

The new full example passed dry-run: 7 selected methods, 9 trainings, 39 free and
39 live evaluations, 87 jobs total. FFD, RW and RA-EVNE are disabled. The full plan
was not executed. git diff --check and Python compilation checks passed.
