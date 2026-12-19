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
