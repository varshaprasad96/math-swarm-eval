# Math Swarm Eval

Experiments in Lean 4 theorem proving with self-hosted open-weight models and
[vLLM Agentic API](https://github.com/vllm-project/agentic-api).

We want to measure how often a model produces a verified proof when the same
inference budget goes to one extended attempt, several independent attempts,
or agents that share findings. We report verification outcomes and resource
use separately.

## Plan the baseline

Use Python 3.11 or newer from the repository root. Planning uses only the standard
library and makes no inference requests.

```sh
python -m math_swarm_eval plan
python -m unittest discover -s tests
```

Each problem and trial gets three independent conditions. With the defaults in
[baseline.toml](baseline.toml), the allocation per problem per trial is

| Arm | Conversations | Turns per conversation | Maximum output tokens |
| --- | ---: | ---: | ---: |
| B0 · single attempt | 1 | 1 | 4,096 |
| B1 · revise with verifier feedback | 1 | 4 | 16,384 |
| B2 · independent attempts | 4 | 1 | 16,384 |

Set `attempts = 16` to compare one 16-turn conversation with 16 independent
conversations. `max_parallel` only limits concurrent work. B1 can finish early.
Equal output ceilings leave room for different prompt lengths, cache hits,
verification costs and GPU time. B0 measures single-attempt success. B1 versus
B2 measures the combined effect of feedback and sequential refinement. Testing
collaboration will require a separate arm with shared findings.

### Problem sets

The default smoke suite has two small Lean theorems. For a larger pilot use
the first ten `mathd_algebra` entries from the
[miniF2F-lean4 test split](https://github.com/yangky11/miniF2F-lean4/tree/5746b7d6c47855ce1294bed87329618ff7f1bc31/MiniF2F/Test).

```sh
git clone --no-checkout https://github.com/yangky11/miniF2F-lean4 ../miniF2F-lean4
python -m math_swarm_eval plan --minif2f ../miniF2F-lean4
```

The loader reads the pinned Git objects. The plan records the revision, statement
hashes, sampling settings and per-arm ceilings across all trials. This small public
subset checks the harness and may overlap with training data. Keep it separate
from held-out discovery claims.

## Check the verifier

Use a disposable Linux worker with Git, GNU coreutils, elan and bubblewrap
with user namespaces enabled. Run these commands from the repository root.

```sh
(cd lean/smoke && lake update)
python -m math_swarm_eval check

# Only for the miniF2F pilot
(cd lean/mathlib && lake update && lake exe cache get)
python -m math_swarm_eval check --minif2f ../miniF2F-lean4
```

The check requires Lean to accept `rfl` on a known goal, reject `sorry` and
elaborate each trusted challenge. The pilot uses the same statements with
a newer Lean and Mathlib toolchain than the original miniF2F checkout.
If any challenge fails to elaborate, the check stops.

Candidates supply only tactics after `:= by`. Each check starts with a fresh
copy of the prepared project. [Lake comparator](https://github.com/leanprover/lean4/blob/v4.35.0/src/lake/Lake/CLI/Help.lean)
checks the named theorem against the original statement using the Lean kernel.
The permitted axioms are `propext`, `Quot.sound` and `Classical.choice`.
A failed build or rejected proof counts as a rejection. Comparator startup
failures and timeouts get separate statuses.

Keep the sandbox enabled. Run the worker without sensitive files and with
external disk, memory and CPU limits. Choose a filesystem with copy-on-write
support for the template and `TMPDIR` to avoid copying Mathlib for each attempt.
The standard unit tests mock Lake. The Linux workflow also runs the real smoke
check without a model.

## Run against Agentic API

Start a gateway with persistent conversations and a vLLM backend. Use the
served model name in `baseline.toml`. The model name there is an example.
Record the actual deployed weights revision with `--revision`. The harness
cannot infer it from an alias. Set `AGENTIC_API_KEY` in the environment if
the gateway requires a bearer token. Use HTTPS for a remote gateway.

After preparing Lean, run the two smoke problems first.

```sh
python -m math_swarm_eval run --base-url http://127.0.0.1:9000/v1 \
  --revision "$MODEL_REVISION" --output runs/smoke-01
```

Add `--minif2f ../miniF2F-lean4` and choose a fresh output directory for
the pilot. Each run performs the verifier preflight before contacting the
gateway. These commands consume inference resources and retain conversation
history at the gateway.

Every worker creates a conversation via `POST /v1/conversations`. Each turn
makes one non-streaming `POST /v1/responses` request with `store=true` and
no tools or native subagents. B1 stops on verification or an infrastructure
failure. All B2 workers finish independently. The requested sampling seed pairs
turn *i* in B1 with worker *i* in B2. To change the seed schedule use `--seed`.
Check whether the serving backend honors this extension before interpreting
repeated trials. The default run is a pilot with one trial per problem.

### Read the results

- `manifest.json` records the plan, declared weights revision, toolchain,
  source hashes and sampling seed.
- `attempts.jsonl` records each candidate, worker, request, response ID,
  verifier verdict, diagnostic, token usage and timings. Keep these files
  private if prompts or outputs contain sensitive data.
- `summary.json` counts a problem/trial as solved if any candidate in its
  arm verified. It includes all trials in the denominator, counts failures
  separately, and reports per-arm wall time and gateway token totals.
  Cached input tokens are a subset of input tokens.

Timeouts are never retried automatically. A request may still consume tokens at
the server. Infrastructure errors, missing usage and output overruns produce
a nonzero exit after results are saved. Check these before comparing scores.
The harness requests per-call limits and reports gateway counters. It cannot
enforce GPU-hour budgets or validate backend accounting. A comparison with
frontier systems would need the same statements, verifier and evaluation rules.

## Compare fresh sampling, private refinement and shared refinement

Use `--config paired.toml` with `plan`, `check` and `run` to opt in.
The default `baseline.toml` retains the original B0–B2 protocol.

```sh
python -m math_swarm_eval plan --config paired.toml --minif2f ../miniF2F-lean4
python -m math_swarm_eval run --config paired.toml --minif2f ../miniF2F-lean4 \
  --revision "$MODEL_REVISION" --output runs/paired-01
```

Each problem/trial begins with two independent attempts. Both Lean checks
finish before any follow-up. A verified proof ends the trial for every
condition. A gateway or verifier failure in this round also stops the trial
and flags the run. Otherwise all conditions finish both of their follow-ups,
even if another condition succeeds.

- Paired B2 draws two fresh samples with the original prompt. Baseline B2
  still runs its four independent workers in one batch.
- B3a gives each worker its own initial answer, status and final 2,000
  diagnostic characters. Every follow-up uses a fresh conversation with
  explicit history to isolate the branches.
- B3b adds a `peer` field with the other worker's initial answer, status
  and diagnostic. The common instruction, original theorem and `own`
  evidence stay identical. Workers never see a second-round result.

The primary comparison is B3b versus B3a. B2 tests whether either strategy
beats two fresh draws. The shared prompt can use more input tokens. Check
that the serving context fits both attempts plus the requested output.
An entry in the prompt records exposure, not evidence of mathematical use.

The two continuations use seed slots 3 and 4 in each condition. The run seed
also shuffles condition order per problem/trial. Each arm gets at most
4 × 4,096 generated tokens by default. Change `max_output_tokens` to vary
that ceiling. Set `trials` for repetitions. Paired mode requires `attempts = 4`.

The journal contains each physical attempt once. The first two have arm
`initial`. Within a problem/trial, follow-up `initial_workers` identify
which attempts were shown. Use worker IDs, since completion order varies.
`summary.json` charges the shared round to each logical arm, including
wall time. Use `physical_batches` for actual run totals. The paired plan
also lists the physical ceiling (eight calls per problem/trial).

### Interpret the paired report

In `summary.json`, `paired_analysis` compares B3b against B3a (primary)
and both against B2 (secondary). Each problem/trial contributes one binary
outcome per arm. `first_only` and `second_only` count wins and losses in
the named order. `solve_rate_difference` is the first rate minus the
second. Multiply by 100 for percentage points. `all` includes early solves.
`after_initial_failure` measures recovery given two unsuccessful starts,
including invalid format and incomplete generations.

Infrastructure errors and output overruns exclude the whole problem/trial
from matched comparisons. Check `excluded_problem_trials` and the raw arm
summaries before interpreting differences. Missing usage preserves verdicts
but makes affected token totals unknown. A run with errors still exits
nonzero. The ten public pilot items support checks of the protocol only.

- The 95% percentile interval resamples problems 2,000 times with all their
  trials together, using the run seed. It is omitted for fewer than two
  problems or no between-problem variation. The exact two-sided McNemar
  p-value is available only for one observation per problem. Treat secondary
  comparisons as exploratory. A small sample can give very wide intervals.
- `physical_run` counts all batches once, including failed trials.
  `logical_costs` includes the initial batch in each comparable arm.
  Per-solve cost divides the whole arm's cost, including failures, by solved
  problem/trials. It is undefined with zero solves.
- Set `exclusive_gpus = 2` in a paired TOML only if two GPUs are reserved for
  this run alone. `allocated_gpu_hours` multiplies batch wall time (including
  waiting for Lean) by this count and divides by 3,600. It excludes setup
  and preflight. It measures allocated time, with no utilization or kernel
  timing implied. Leave it unset for a shared server. Judging time sums
  parallel checks and can exceed wall time.
- Diversity counters measure exact tactic-body matches after stripping
  supported fences and surrounding whitespace. Compare identical pairs
  with pairs containing two bodies, and matches to either initial attempt
  with nonempty continuation bodies. Similarity alone cannot establish copying.

### Expand the benchmark and vary peer information

Set `split = "valid"` or `split = "test"` in a copy of either TOML file
and supply `--minif2f`. Each full split loads 244 pinned statements.
Use Valid for development. The default ten-item pilot is a subset of Test.
Disclose that overlap, or exclude previously used items in held-out analyses.
The live preflight must elaborate the entire selected split.

Set `ablations = true` in a paired config for two extra conditions.

| Condition | Peer evidence |
| --- | --- |
| B3c | Status and diagnostic only. Compiler messages can quote code. |
| B3d | Answer only, without the verdict or diagnostic |
| B3e (optional) | A failed attempt from an unrelated validation theorem |

To enable B3e, first run a baseline with `split = "valid"` on the same model
and revision. Set `control_run = "runs/valid-01"` to that run's directory
in the paired test or pilot config. Use only trusted local journals. The
loader checks the pinned Valid manifest, rejects overlap by name or statement
hash, and selects rejected B2 attempts. The nearest control minimizes the
sum of the absolute character-length differences in answer and diagnostic.
This is approximate. Inspect `control.character_distance` and measured input
tokens for residual differences. The manifest records the control journal hash
and the log links each substituted response without treating it as peer work.
Account for the separate validation run when budgeting the study.

Use `plan` before launching. The default paired mode allows eight physical
calls per problem/trial, increasing to twelve with B3c/B3d and fourteen with
B3e. The report adds exploratory comparisons against B3a and B3b.

## Verified lemma pilot

Use `--config lemmas.toml` for a separate paired experiment. Without a
benchmark path this uses `swap_demo`. With `--minif2f` it uses the three
pinned pilot targets `mathd_algebra_141`, `142` and `143`. Each has two
handwritten subgoals using the target's original hypotheses. The runner
checks the target and subgoal declarations and verifies a known composed
smoke proof before requesting inference.

```sh
python -m math_swarm_eval plan --config lemmas.toml
python -m math_swarm_eval check --config lemmas.toml
python -m math_swarm_eval run --config lemmas.toml --revision "$MODEL_REVISION" \
  --output runs/lemmas-01
```

Each worker attempts a different helper theorem. Only individually verified
helpers become local facts. L0 gives each worker access to its own verified
fact. L1 gives each worker access to both verified facts when available.
The final prompt includes the available statements. The harness inserts
their checked proofs as local `have` statements and submits the entire
assembled proof to the comparator against the original target. Failed
helpers contribute no proof or diagnostic to either condition. Both can
still attempt the target with no available facts.

Each arm has four logical calls, with six physical calls across the pair.
`lemma_verified` counts accepted helpers separately from solved targets.
Inspect `supplied_facts`, source response IDs, hashes and `assembled_answer`
in the journal to audit the handoff. `L1-L0` compares overall solve rates
and the subset with at least one verified helper. A supplied fact can go
unused. This pilot tests sharing given a fixed decomposition. It does not
measure autonomous lemma discovery or establish causal proof dependencies.
