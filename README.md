# Math Swarm Eval

Experiments in Lean 4 theorem proving with self-hosted open-weight models and
[vLLM Agentic API](https://github.com/vllm-project/agentic-api).

We want to measure how often a model produces a verified proof when the same
inference budget goes to one extended attempt, several independent attempts,
or agents that share findings. We report verification outcomes and resource
use separately.
