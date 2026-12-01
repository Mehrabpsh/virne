# Thesis Experiment Framework v2

For per-SFC continuous-outage thresholds, live-only two-clause payment, and the
new seven-method example, see [outage timeout evaluation](../../../docs/outage_timeout_evaluation.md).

This is experiment engineering around Virne's shared analytic availability, shortfall,
and objective definitions. Optional heterogeneous reliability and scaled observations
are described below. All supplied numeric values
are **preliminary pipeline-validation settings**, not frozen scientific choices.

## Two independent tools

Use the Python environment that contains Virne's existing dependencies plus matplotlib.
On the verified laptop this is `/home/mehrab/venv/virne-venv/bin/python`; on a server use
the appropriate activated environment. Commands below run from the repository root.

```bash
# Execute concrete YAML: no calibration is performed.
python scripts/thesis/experiments_v2/run_experiment.py \
  --config scripts/thesis/experiments_v2/examples/local_dev.yaml

# Resolve, validate registry/capabilities and print the entire plan, with no jobs/output bundle.
python scripts/thesis/experiments_v2/run_experiment.py \
  --config scripts/thesis/experiments_v2/examples/local_dev.yaml --dry-run

# Optional explicit calibration: produces a NEW YAML and separate calibration bundle.
python scripts/thesis/experiments_v2/calibrate.py \
  --config scripts/thesis/experiments_v2/examples/local_dev.yaml \
  --output results/main.calibrated.yaml

# Run that calibrated environment without searching again.
python scripts/thesis/experiments_v2/run_experiment.py --config results/main.calibrated.yaml

# Heterogeneous candidate configuration: review the plan before scientific execution.
python scripts/thesis/experiments_v2/run_experiment.py \
  --config scripts/thesis/experiments_v2/examples/gpu_server.yaml --dry-run
```

`--output NEW_DIRECTORY` selects an execution bundle. Existing directories/files are
refused. Failures preserve FAILED.json, status.tsv, logs and the partial manifest;
COMPLETE.txt is written only after required stages and artifacts succeed. SIGTERM/SIGINT
are recorded when Python can receive the signal; SIGKILL/power loss cannot be journaled.

## Schema, overrides and protection

The sections are `experiment`, `runtime`, `environment`, `calibration`, `protocol`,
`learning_defaults`, `methods`, `metrics`, `reporting`. Calibrated output additionally
contains `calibration_result` and `calibration_suggestions`. `calibration` is a recipe
for the explicit calibration tool, never an automatic execution stage.

```bash
python scripts/thesis/experiments_v2/run_experiment.py \
  --config scripts/thesis/experiments_v2/examples/local_dev.yaml \
  --set protocol.training.seeds='[31,37]' \
  --set environment.workload.num_requests=32 \
  --set methods.reliability_ppo.objective.beta=0.4 \
  --virne-set rl.gamma=0.995 \
  --methods original_ppo,reliability_ppo,nrm --dry-run
```

Values are YAML values (numbers, booleans, lists, mappings or null). Overrides target
existing paths; misspelled/unknown paths fail preflight. YAML anchor sharing is removed
before mutation, so a method-specific override never changes another anchored method.
The original file is immutable. `--summary-output NEW_FILE` optionally saves a dry-run
summary; without that flag dry-run creates no experiment artifacts.

Precedence is Virne defaults → experiment YAML/`--set` → structured method settings and
method `overrides` → global `--virne-set` → runner-owned fields. Native mapping overrides
merge known subkeys; lists replace lists. Raw keys must exist in the current composed
Virne schema; `+` additions and unchecked custom schema extensions are deliberately
unsupported. This is the advanced Virne escape hatch, not an alternate framework schema.

Protected exogenous fields are `p_net_setting.*`, `v_sim_setting.*`, `reliability.*`,
`sla.*`. Method native overrides cannot change them. Global raw overrides can change
common environment values consistently; their effects also precede derived settings
such as EVNE history-array sizing. Final resolved environment contracts must agree.
The broad implementation switches `reliability.enabled` and `sla.enabled` are controlled
through method awareness, not raw global overrides. Runner-owned experiment identity,
seeds, output paths, lifecycle mode, checkpoint paths and deterministic worker controls
are applied last and cannot be overridden.

Changing a calibrated path through `--set` or changing the translated environment with
raw overrides is permitted and prominently recorded as `CALIBRATED PARAMETER OVERRIDDEN`,
with old/new values. This run no longer uses the calibrated environment unchanged.

Environment resources use actual names (`cpu`, `bw`) and the four owner groups:
`physical_node`, `physical_link`, `virtual_node`, `virtual_link`. Scalar rates are native;
`{distribution: fixed, value: ...}` is translated to a scalar, and uniform low/high
rates are translated to Virne's actual provider schema. There is no invented `.scale`
rate path: search/override concrete scalar rates or existing uniform bounds explicitly.
The initial schema exposes uniform resources, existing default topology keys, and the
existing workload settings. Unsupported distribution/extra-key semantics fail preflight.
PPO learning rates map to `rl.learning_rate.actor/critic`, not `training.learning_rate`.
The full paired-evaluation example enables provisional PPO stability overrides:
actor LR 0.0001, target KL 0.02 and transactional KL guarding for both PPO variants.
The guard defaults off elsewhere. See [PPO stability](../../../docs/ppo_stability.md)
for configuration, diagnostics, compatibility and the remaining GPU validation.

## Methods and capabilities

A method ID is a treatment; `solver` is its registry implementation. Arbitrary method
names and multiple treatments of one solver are supported. Enabled registry solvers
are inspected dynamically; the runner contains no fixed thesis method list.
The shipped examples disable both RA-EVNE variants. Active thesis comparisons use
original PPO, reliability-aware PPO, Cand-RL, FFD, NRM, GRC, RW, RA-NRM and RA-GRC.

`kind: auto` infers the current RLSolver lifecycle. `kind: learned` requires a concrete
solve API, RLSolver training/learn_singly and save/load methods. `kind: heuristic` must
not conceal an untrained RLSolver. Static capability checks establish API compatibility,
not a guarantee about every solver constructor or successful scientific experiment.
Unknown/incomplete native configs and known thesis-specific requirements fail preflight;
other solver-specific runtime failures remain fatal with logs. Native `overrides` expose
existing solver settings without adding new launcher branches.

MCTS illustrates why registry labels are insufficient: it is labelled `r_learning` but
inherits Solver. It is evaluation-only search, not a checkpointed learned treatment.
Requesting MCTS as learned fails preflight. Other registry classes are inspected on
selection; none are declared universally executable merely because they are registered.

Original PPO uses `awareness: {reliability: false, sla: false}`, original reward and no
reliability features. Its common-world SLA assessment is derived post hoc from recorded
mappings. This preserves the verified baseline execution switch and checkpoint signature.
Aware methods must explicitly provide the objective and reward required by the frozen
recorder. Heuristics may ignore reliability and still receive the same post-hoc assessment.
`reporting.assessment_beta` is an explicit API parameter for the post-hoc calculator;
only A/D/satisfaction are retained, so this value never changes baseline rewards.

Cand-RL retains thesis_joint, explicit endpoints/candidates/resources/MLP hidden dimensions,
mask padding and redundancy=none. RA combine/normalization/alpha and EVNE initialization
are explicit. `history: {initialization: zero}` creates deterministic arrays matching the
resolved PN size. No Paper-9 exact reward, backup, potential reward or solver redesign is added.

## SLA adjusted payment and Time R/C

`reporting.sla_economic_beta` is one common payment parameter for **all** methods,
including original PPO and heuristics. It does not change training rewards or
checkpoint signatures. Old YAMLs default this field to `reporting.assessment_beta`;
the full paired example explicitly uses `0.23142476412881738`.

For each admitted service, define `s = max(0, (SLA - A)/(1 - SLA))` and payment
factor `exp(-beta*s)`. Meeting SLA receives full nominal payment. The metric is
`sum(R * lifetime * payment_factor) / sum(C * lifetime)`, using Virne's original
nominal revenue and resource cost. Cost includes the full original lifetime:
reservations remain during an outage. No admissions or zero cost gives null.

- `sla_adjusted_time_r2c_ratio` is the primary, mode-specific payment score.
- `predicted_sla_adjusted_time_r2c_ratio` uses analytical availability, in either mode.
- `observed_sla_adjusted_time_r2c_ratio` uses measured uptime/lifetime, in live mode
  only; it stays null in failure-free evaluation.

These are cost/lifetime-weighted aggregate ratios, not averages of per-service
utilities or shaped training rewards. An analytical score under a nonlinear
SLA contract is not expected finite-lifetime payment. A live-minus-free difference
in the primary score compares observed and analytical bases, so it does not isolate
the effect of outages. Retain raw R/C, acceptance and SLA/service-delivery metrics.

Collection adds the payment metrics to new runs automatically. HTML, Markdown and
JSON reports include them even when the old YAML metric list omitted the primary
metric. Configured numeric payment fields can also be listed under `metrics`.
The report's dedicated primary plot uses the same separated model/scenario SDs.

Existing copied bundles can be assessed without training or simulation:

```bash
python -m scripts.thesis.experiments_v2.analysis.report \
  --bundle /absolute/path/to/existing/bundle \
  --sla-economic-beta 0.23142476412881738
```

The optional CLI parameter overrides only the report calculation, with its origin
recorded in `reports/sla_economics_provenance.json`; the frozen YAML is untouched.
For legacy bundles without the new setting, explicitly pass the agreed beta rather
than relying on their former assessment default. Report generation derives values
from portable `relative_directory` paths, independently matches observed services
by request ID and original lifetime, and checks totals against the original ledger.
It never reuses per-method `assessment_utility` or payment factors.

Derived artifacts are `reports/sla_economics_per_run.csv`,
`sla_economics_summary.csv`, `sla_economics_services.csv.gz` and the provenance JSON
(input hashes, calculator hash, beta and coverage). Existing raw records, frozen
configs and `aggregated/` files are not overwritten by report regeneration.
Missing legacy inputs remain explicitly unmeasured with coverage diagnostics;
inconsistent admissions, lifetimes or costs fail assessment.

## Calibration contract

Calibration searches **only** `calibration.search_space` environment paths and uses only
configured evaluation-only methods and calibration seeds. Seeds are disjoint from both
training and evaluation seeds. Every grid point is validated before launch. CPU is forced.

The declared loss reuses v1's transparent score: normalized distance from acceptance and
SLA-satisfaction intervals, plus resource-utilization shortfall, plus increases in SLA
satisfaction between ascending classes (minus the explicit tolerance, when requested).
Qualifying points additionally require all accepted SLA classes when configured. Prefer
qualifying points, then smallest loss, then grid ID. If none qualifies, report PROVISIONAL
and select the least-degenerate point under that same rule. No learned outcomes enter.

`calibration.requests` is a calibration measurement budget, not an implicitly searched
parameter or an overwrite of the experiment request budget. Only searched paths are
changed in the output environment. Reports retain candidate values, metrics, criteria,
seeds, raw runs, input fingerprints and full provenance.

An optional beta suggestion uses `-log(target_compliance)/median_positive_D`. By default
it is stored ONLY in `calibration_suggestions`; methods' beta values are untouched.
No positive D yields an unavailable suggestion with warning. Only a nonempty, explicit
`calibration.adopt_beta_for: [method_name,...]` adopts the suggested scale, recording old
and new values. Adoption remains provisional, not scientific freezing.

## Protocol, fairness and statistics

All learned methods use `protocol.training.seeds`. All methods use the same
`protocol.evaluation.seeds`; no separate validation-seed stage is introduced. Evaluation
uses OnlineSystem, zero training epochs, expected checkpoint reload and no optimizer
telemetry. Failure-free evaluation always runs. When
`protocol.evaluation.live_failures.enabled=true`, an additional live failure/repair
evaluation runs for every method/model/scenario pair, using the same checkpoint
and workload. With M=1 (disabled) or M=2 (enabled), learned job counts are
T training + M×T×E evaluations; heuristics have M×E runs. Training is never repeated
for the second mode. See [live evaluation details](../../../docs/live_failure_evaluation.md).
A second training seed can be enabled without changing any YAML file using `--set`.

The existing seeded generator, Counter, analytic evaluator and full input fingerprint
machinery are reused. Per-seed snapshots include PN topology/capacities/reliability and
VNR topology/demands/times/lifetimes/SLA. Contract equality is checked after overrides;
full generated hashes must match after execution. Arrival records are checked against
regenerated IDs, timing, graph sizes and demand totals. Enabled-method reliability
metrics must match the shared evaluator applied to recorded placements. This verifies
deterministic regeneration, not runtime instrumentation of every input draw. Different
evaluation seeds define different paired substrate/workload scenarios.

Outputs preserve the crossed structure:

- `results_long.csv`: every evaluation, with evaluation_mode, train_seed and eval_seed.
- `results_by_train_seed.csv`: average evaluation metrics for each trained model.
- `results_by_eval_seed.csv`: average models within each shared scenario.
- `results_summary.csv/.json`: hierarchical mean, train_std, eval_std, counts.
- `paired_differences_by_eval_seed.csv`: method differences on shared scenario means.
- `paired_evaluation_modes.csv`: live minus failure-free for the same method/model/scenario.

All summary tables, method comparisons, interpretations and figures retain
`evaluation_mode`; the two evaluation modes are never averaged together. Outage
metrics are measured only in live runs and remain null in failure-free rows.

For learned methods the overall mean averages model means. train_std is sample SD
(ddof=1) across model means; eval_std is sample SD across scenario means after averaging
models. For heuristics only scenario means/SD apply. These observations are dependent:
SDs are descriptive, not confidence intervals. Single-observation SD is null/NaN. Missing
conditional SLA means remain null with counts; available values are averaged without
inventing unavailable services. Figures show separate model/scenario SD bars.

## Layout, provenance and compatibility

The result root contains input/CLI/raw/resolved configs, execution summary, source status,
commit/patch and both framework source snapshots, hardware, commands/status, manifest,
aggregates, figures/reports, and COMPLETE.txt. Every planned final Virne config is also
saved before launching. Actual process config.yaml remains authoritative.

Method grouping preserves the original launcher's normal solver/run-ID tier:

```
methods/<method>/train/<solver>/<unique_run_id>/
methods/<method>/eval/train_<training_seed>/<solver>/<unique_run_id>/
methods/<heuristic>/eval/<solver>/<unique_run_id>/
methods/<method>/eval/live_failures/train_<training_seed>/<solver>/eval_live__.../
methods/<heuristic>/eval/live_failures/<solver>/eval_live__.../
```

Each leaf retains config.yaml, hydra_config.yaml, command, stdout/logs, records, runtime,
source commit and model where applicable. Heuristics have no fake training/model branch.
The extra solver tier is intentional reuse of the verified launcher, rather than moving
artifacts after execution and invalidating recorded paths.

`scripts/thesis/experiments/run_pipeline.sh` remains the v1 compatibility workflow. It
still explicitly performs its original calibration→execution sequence. V2's normal
execution never invokes it. V2 examples map v1 LOCAL_DEV topology/resources/seeds/budgets
and provisional comparator settings; beta is explicit in each aware method instead of
silently recalculated on each execution. The shared collector/checks/telemetry helpers
preserve v1 defaults and are covered by regression tests.

## Tests

```bash
TEST_DEPS=/path/to/pytest-and-tomli-dependencies \
  bash scripts/thesis/test.sh tests scripts/thesis/experiments/test_pipeline.py \
  scripts/thesis/experiments_v2/tests -q

# Or include tests as an execution stage:
python scripts/thesis/experiments_v2/run_experiment.py \
  --config scripts/thesis/experiments_v2/examples/local_dev.yaml --run-tests
```

Use smaller request budgets for a complete CPU check while retaining all enabled methods:
`--set environment.workload.num_requests=4`. Scientific GPU budgets, workload/resource
models, CTMC distributions, beta/objective/reward and comparator settings require explicit
review/freezing before real experiments. CUDA is detected and gracefully falls back to CPU.

## Online training and runtime verification

`protocol.training.online: true` selects Virne `OnlineSystem`; `false` selects
`OfflineSystem`. **If omitted, training defaults to false**, preserving older v2
configs. Both examples now explicitly opt into online training. Evaluation requires
an explicit `protocol.evaluation.online: true`. A false evaluation value fails
preflight: the existing OfflineSystem resets and scales substrate capacity to 75%
between requests while retaining its departure ledger, so it cannot cleanly
satisfy this framework's resource accounting and common-environment contract.

OnlineSystem calls `BaseSystem.ready()` → `solver.learn(env)` →
`InstanceAgent.learn_singly()`. Each SFC uses its own InstanceEnv and buffer;
returns/GAE are computed per SFC before buffers are merged. PPO may batch multiple
SFCs. The outer SolutionStepEnvironment processes sequential arrivals, deployment,
residual resources, lifetimes and departures. No episode, PPO, reward or SLA
formula has changed. The existing OfflineSystem pretraining also receives this
outer environment; its distinct reset/scaling behavior occurs in its simulation
loop after `ready()`. Selecting online mode does not invent a new learning loop.

Dry-run/execution summaries show `Training system` and `Evaluation system`.
Every planned/final config freezes `system.if_offline_system`. Each job writes
`runtime_system.json` with the **actual class**, training completion, optimizer
update count, and policy hashes before/after learning. Validation compares the
requested class, final config and actual runtime evidence. A tiny real PPO test
checks changed parameters, optimizer state, a checkpoint and resource release.

## One TensorBoard dashboard per bundle

```yaml
runtime:
  tensorboard:
    enabled: true       # omitted defaults to false
    flush_secs: 10      # native writer flush interval
    request_interval: 1 # sample every N SFC boundaries, never every action
protocol:
  training: {seeds: [31], epochs: 1, online: true}
  evaluation: {seeds: [101, 103], online: true}
```

The existing Virne Logger owns the only SummaryWriter in each process. V2 routes
it using `logger.tensorboard_dir`:

```text
<bundle>/tensorboard/<method>/<phase>/<solver>/<existing_run_id>/events.out.tfevents.*
```

The existing run ID includes method, phase, train seed (or none) and run/evaluation
seed. All sequential jobs share `<bundle>/tensorboard`; completed runs stay there.
No server starts automatically. From the same Python environment used to run Virne:

```bash
python -m tensorboard.main --logdir /absolute/path/to/bundle/tensorboard --host 127.0.0.1 --port 6006
```

Open `http://127.0.0.1:6006`. Later runs appear automatically. Reuse this command to
reopen the bundle. Disable with `--set runtime.tensorboard.enabled=false`.
Existing optimizer tags are retained, with `ppo/` aliases, per-SFC return/length,
learning rate, economic metrics, active requests/utilization, native reliability
fields and finalized evaluation summaries. Reliability diagnostics are available
when the solver's native reliability/SLA recording is enabled; disabled baselines
continue to receive common-world post-hoc assessment in the authoritative results
pipeline. TensorBoard never replaces CSV/JSON or supplies aggregation inputs.

## Standard final report and regeneration

Normal execution automatically writes **`reports/experiment_report.html`**, plus
`reports/experiment_report.json` and optional `reports/experiment_report.md` (the
existing `generate_markdown_report` flag). HTML has ten standard sections covering
identity/provenance, job status, configs, training, economics, reliability/SLA,
system metrics, hierarchical statistics, validation and linked artifacts. It reads
existing aggregate tables and validation results; it does not redefine metrics.
Failures also leave an HTML status report with whatever artifacts are available.

Regenerate from a frozen v2 bundle, including older completed bundles, without
resolving configs again or executing any jobs (run from the repository root):

```bash
python -m scripts.thesis.experiments_v2.analysis.report --bundle /absolute/path/to/bundle
```

This refreshes report files only. Missing older runtime/TensorBoard artifacts are
shown as unavailable. HTML is the portable primary output; use browser Print to
PDF if needed. No PDF rendering dependency or automatic PDF export is introduced.
Calibration remains a separate command and is never called by experiment runs or
report regeneration.
