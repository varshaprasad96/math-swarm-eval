"""Paired comparisons of verified outcomes and measured resource use."""

import math
import random
from collections import Counter, defaultdict

from .plan import Config, arms
from .verify import tactics

INFRASTRUCTURE = {"gateway_error", "verifier_error", "verifier_timeout"}
RESAMPLES = 2000


def diversity(initial: list[dict], extra: list[dict]) -> dict:
    """Measure exact tactic repetition after stripping supported fences."""
    first = [tactics(row.get("answer", "")) for row in initial]
    second = [tactics(row.get("answer", "")) for row in extra]
    complete = len(second) == 2 and all(second)
    return {
        "continuations_with_two_bodies": int(complete),
        "identical_continuations": int(complete and second[0] == second[1]),
        "continuation_bodies": sum(bool(body) for body in second),
        "matching_initial_body": sum(bool(body) and body in first for body in second),
    }


def resources(groups: list[dict], gpus: int | None) -> dict:
    tokens = Counter()
    for group in groups:
        tokens.update(group["reported_tokens"])
    seconds = sum(g["wall_seconds"] for g in groups)
    missing = sum(g["requests_missing_usage"] for g in groups)
    return {
        "input_tokens": None if missing else tokens["input_tokens"],
        "output_tokens": None if missing else tokens["output_tokens"],
        "requests_missing_usage": missing,
        "batch_wall_seconds": seconds,
        "summed_judging_seconds": sum(g["judging_seconds"] for g in groups),
        "allocated_gpu_hours": seconds * gpus / 3600 if gpus else None,
    }


def costs(groups: list[dict], gpus: int | None) -> dict:
    result = resources(groups, gpus)
    solved = sum(g["solved"] for g in groups)
    result["solved"] = solved
    result["per_solve"] = {
        key: result[key] / solved if solved and result[key] is not None else None
        for key in ("input_tokens", "output_tokens", "batch_wall_seconds", "allocated_gpu_hours")
    }
    counts = Counter()
    for group in groups:
        counts.update(group["diversity"])
    result["diversity"] = dict(counts)
    return result


def interval(clusters: dict[str, list[int]], seed: int) -> list[float] | None:
    """Percentile bootstrap of the mean paired difference, resampling whole theorems."""
    blocks = [(sum(diffs), len(diffs)) for diffs in clusters.values()]
    if len(blocks) < 2 or len({s / n for s, n in blocks}) == 1:
        return None
    rng = random.Random(seed)
    estimates = []
    for _ in range(RESAMPLES):
        sample = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    estimates.sort()
    tail = RESAMPLES // 40
    return [estimates[tail], estimates[-tail-1]]


def contrast(pairs: list[tuple[dict, dict]], seed: int) -> dict:
    """Differences are always the first named condition minus the second."""
    clusters = defaultdict(list)
    wins = losses = both = 0
    for a, b in pairs:
        clusters[a["problem"]].append(int(a["solved"]) - int(b["solved"]))
        wins += a["solved"] and not b["solved"]
        losses += b["solved"] and not a["solved"]
        both += a["solved"] and b["solved"]
    n = len(pairs)
    p = None
    if n and len(clusters) == n:
        # Exact two-sided McNemar test, conditional on discordant pairs.
        d = wins + losses
        tail = sum(math.comb(d, i) for i in range(min(wins, losses) + 1))
        p = min(1.0, 2 * tail / 2**d)
    return {
        "pairs": n, "problems": len(clusters), "first_only": wins, "second_only": losses,
        "both": both, "neither": n - wins - losses - both,
        "solve_rate_difference": (wins - losses) / n if n else None,
        "cluster_bootstrap_95": interval(clusters, seed), "exact_mcnemar_p": p,
    }


def analyze(config: Config, groups: list[dict], batches: list[dict], seed: int) -> dict:
    """Use the same complete problem/trials for every condition."""
    trials = defaultdict(dict)
    for group in groups:
        key = group["problem"], group["trial"]
        if group["arm"] in trials[key]:
            raise ValueError(f"Duplicate condition for {key}")
        trials[key][group["arm"]] = group

    names = [arm.name for arm in arms(config)]
    complete = []
    for trial in trials.values():
        if set(trial) != set(names):
            raise ValueError("Missing paired condition")
        if any(INFRASTRUCTURE.intersection(g["outcomes"]) or g["requests_over_limit"]
               for g in trial.values()):
            continue
        complete.append(trial)
    comparisons = {}
    contrasts = [("B3b", "B3a"), ("B3b", "B2"), ("B3a", "B2")]
    if config.lemma_sharing:
        contrasts = [("L1", "L0")]
    for name in names[3:]:
        contrasts.extend([("B3b", name), (name, "B3a")])
    for a, b in contrasts:
        pairs = [(trial[a], trial[b]) for trial in complete]
        if config.lemma_sharing:
            subset = "with_verified_helper"
            eligible = [pair for pair in pairs if pair[0]["verified_helpers"]]
        else:
            subset = "after_initial_failure"
            eligible = [pair for pair in pairs if pair[0]["refinement_eligible"]]
        comparisons[f"{a}-{b}"] = {"all": contrast(pairs, seed), subset: contrast(eligible, seed)}
    return {
        "primary": "L1-L0" if config.lemma_sharing else "B3b-B3a",
        "bootstrap_resamples": RESAMPLES, "bootstrap_seed": seed,
        "excluded_problem_trials": len(trials) - len(complete),
        "complete_problem_trials": len(complete), "comparisons": comparisons,
        "logical_costs": {name: costs([t[name] for t in complete], config.exclusive_gpus)
                          for name in names} if complete else {},
        "physical_run": resources(batches, config.exclusive_gpus),
    }
