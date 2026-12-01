# Continuous-outage contracts in frozen-policy evaluation

Each SFC may have a contractual `outage_timeout_threshold` in simulation time
units. It limits one continuous SFC outage, not an end-user packet/session
deadline. No traffic, queueing, retry, migration or early termination model is
introduced. Weights, observations and training rewards are unchanged.

## Configuration

```yaml
environment:
  outage_timeout:
    enabled: true
    distribution: categorical
    thresholds: [5.0, 10.0, 20.0]
    probabilities: [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
    seed_offset: 2000003
reporting:
  outage_timeout_penalty_fraction: 0.05
```

Native Virne uses top-level `outage_timeout`. Defaults disable the extension for
old configurations. The new full example enables it explicitly:
`scripts/thesis/experiments_v2/examples/gpu_server.live_timeouts.full.v2.yaml`.
It selects seven methods (FFD, RW and RA-EVNE disabled), 9 training jobs and
39 evaluations in each mode: **87 total jobs**. Older examples are retained.

Each threshold is sampled once with an isolated RNG derived from experiment seed,
offset and request ID, independently of SLA, lifetime, admission and policy draws.
All methods receive matching thresholds for matching requests. Reordering requests
does not change assignments. Thresholds become graph metadata and are included in
input fingerprints and dataset cache identities. They add no observation channels
and do not change resource/workload/SLA generation or failure trajectories.

Equal probabilities and the threshold values are **provisional synthetic workload
assumptions**. With repair rate mu=0.1, the reference mean component repair duration
is 10 time units; 5, 10 and 20 straddle that reference, which is not necessarily the
mean SFC outage duration. They are not empirical measurements or claimed standard
values. Do not equate simulation time with seconds without defining a conversion.
Sensitivity scenarios may use half and twice the thresholds with fixed policies,
workloads and failure traces; this is not a rank-selection procedure.

## Service accounting

`observed_services.csv` records the threshold and a JSON `outage_intervals` list
of maximal `[start,end]` SFC outages, total and maximum continuous downtime, and
`outage_timeout_count`. Each episode **strictly longer** than threshold counts
once. A 20-unit episode with threshold 2 counts once, not ten times.

Down-to-down transitions do not split an episode. Repair ends it only when every
required component is operational. Simultaneous events are evaluated together.
Failure exactly at departure creates no episode. An unclosed episode is clipped
at original departure without waiting for repair. Timeout violations do not
terminate the SFC, pause its lifetime or release its retained reservations.
All downtime, including subthreshold episodes, remains in availability.

Rejected requests have null timeout counts, not successful delivery. Aggregate
metrics are total violating episodes, accepted-service fraction with any timeout,
and accepted zero-timeout services divided by all arrivals. Independent collection
regenerates trajectories and verifies intervals, thresholds and counts.

## Two-clause payment

Availability-only payment remains available. The separate live-only
`sla_timeout_adjusted_time_r2c_ratio` uses:

```
D_i = max(0, (SLA_i - observed_A_i)/(1 - SLA_i))
N_i = count of service outage episodes longer than threshold_i
payment_i = R_i * L_i * exp(-beta * D_i) * max(0, 1 - rho * N_i)
combined_time_R_C = sum(payment_i) / sum(C_i * L_i)
```

rho is `reporting.outage_timeout_penalty_fraction`, a fraction of payment after
availability adjustment per violation, capped at a full discount. At rho=0.05,
three episodes retain 85% of availability-adjusted payment. This is a provisional
contractual score, not actual traffic billing. A single outage can trigger both
clauses. All over-threshold episodes have the same penalty irrespective of length.
Costs remain reserved through the original lifetime. Zero accepted cost gives a
null ratio, not zero.

Audits distinguish both compliant, availability-only violation, timeout-only
violation and both violated. Per-run and summary CSV/JSON, HTML/Markdown and a
live-only comparison plot expose these data. Thresholds, rho, definitions and input
hashes are preserved in provenance. If threshold >= `(1-SLA)*lifetime`, any timeout
also violates availability; not all four outcomes must occur in every class.

## Evaluation boundaries

Timeout counts and combined payment are **unmeasured/null in free mode**, not zero
and not full payment. Existing analytical and observed availability-only payments
remain separate. Compare combined scores between methods within live mode; do not
interpret a difference from free-mode availability-only payment as a failure effect.
Analytical availability alone does not determine timeout statistics.

Report regeneration does not enable this contract retroactively on old runs. Old
configs produce availability-only payment and null combined scores. Enabled runs
missing threshold/episode evidence are rejected rather than assigned zero outages.
Reprocessing old traces with a new contract must be a separate assessment, not an
edit of raw evidence. The new evaluation criterion does not guarantee improvement
for policies trained only against the existing availability-aware objective.

## Commands

An existing learned checkpoint can also be evaluated without retraining. Pass its
saved native config, not an experiment-v2 YAML. This writes a new output root,
observed episodes, frozen-policy evidence, and `sla_economics.json`/service audit:

```bash
python -m scripts.thesis.evaluate_live_failures \
  --config /path/to/training/config.yaml \
  --checkpoint /path/to/training/models/model.pkl \
  --seed 100 --output /path/to/new/live_timeout_evaluation \
  --outage-timeout --timeout-thresholds 5 10 20 \
  --timeout-probabilities 0.3333333333333333 0.3333333333333333 0.3333333333333333 \
  --sla-economic-beta 0.23142476412881738 --outage-timeout-penalty-fraction 0.05
```

From the repository root in the established server Python environment:

```bash
python -m scripts.thesis.experiments_v2.run_experiment \
  --config scripts/thesis/experiments_v2/examples/gpu_server.live_timeouts.full.v2.yaml \
  --dry-run

# Launch only when ready; implementation verification does not launch this run.
python -m scripts.thesis.experiments_v2.run_experiment \
  --config scripts/thesis/experiments_v2/examples/gpu_server.live_timeouts.full.v2.yaml
```
