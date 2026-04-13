This reference captures the Theory of Mind experiment state as of 2026-04-08.

## Ultimate Goal

Build a small but credible benchmark where a ToM-enabled agent outperforms a plain recurrent baseline because it:

- infers the other agent's likely behavior under ambiguity
- updates that belief over time
- uses that belief to choose better social actions

The target is not generic reward maximization. The target is belief-guided behavioral adaptation.

## Benchmark

The active benchmark is Variant 1:

- Ambiguous Bottleneck Negotiation

Core facts:

- two agents
- one shared bottleneck
- hidden partner style
- partial observability
- fixed scenario suite
- fixed evaluation

The benchmark is frozen for quality passes:

- `env.py` fixed
- `eval.py` fixed

## Repo And Execution Path

Canonical workspace:

- `/Users/stephenbeale/Projects/ToM AI Research Team`

Real local path:

```bash
source .venv/bin/activate
python scripts/local_runner.py --train-episodes 5 --seed 7 --output-root logs/local-smoke-...
python scripts/local_runner.py --train-episodes 800 --seed 7 --output-root logs/local-run-...
```

Inference and cloud wrappers are secondary. Local-first is the main path.

## Canonical Artifact Layout

The project is now self-contained inside the repo.

Use these as the default canonical paths:

- workspace:
  - `/Users/stephenbeale/Projects/ToM AI Research Team`
- incumbent archive:
  - `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-experiment-incumbent`
- `130k` Modal results:
  - `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-130k-modal-results`
- `140k` Modal results:
  - `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-140k-modal-results`

The older external folder:

- `/Users/stephenbeale/Projects/ToM experiment incumbent`

should be treated as a legacy mirror, not the preferred working path.

## Incumbent History

Durable snapshot root:

- `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-experiment-incumbent`

Current incumbent pointer:

- `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-experiment-incumbent/CURRENT_INCUMBENT.txt`

Older strong incumbent:

- deadlock-micro at `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-experiment-incumbent`

Current promoted winner:

- auxhead-lite at `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-experiment-incumbent/auxhead-lite`

## What Deadlock-Micro Did

It kept the incumbent architecture and added a very small ToM-only train-time pressure against repeated post-evidence soft actions.

Effect:

- improved over the earlier incumbent on seeds 7 and 11
- kept deadlock flat
- improved ambiguity efficiency and belief quality

Limitation:

- still showed residual hesitation in some cases

## What Auxhead-Lite Did

It added a partner next-action head to the ToM model, but used it only as an auxiliary training loss.

Important:

- the auxiliary head was not fed into the policy head
- this was intentionally narrower than the earlier failed next-action-head experiment

## Current Best Evidence

Auxhead-lite full runs:

- seed 7: `logs/local-run-v1-auxhead-lite/selection/selection.json`
- seed 11: `logs/local-run-v1-auxhead-lite-s11/selection/selection.json`
- seed 13: `logs/local-run-v1-auxhead-lite-s13/selection/selection.json`
- seed 17: `logs/local-run-v1-auxhead-lite-s17/selection/selection.json`

Observed pattern:

- selected on all four full seeds
- beats baseline on `ToMCoordScore` on all four
- deadlock stays within guardrails on all four
- collisions improve on all four
- success improves on most or all full seeds

## Modal Continuation Results

Long warm-start continuations from the auxhead-lite incumbent have now been run and consolidated in-project.

### `130k`

Source report pack:

- `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-130k-modal-results/reports`

Observed pattern:

- seed 7 `130k`: strong improvement over the old auxhead-lite seed 7 incumbent
- seed 11 `130k`: clear improvement over the old auxhead-lite seed 11 incumbent
- both seeds land in the same broad performance regime
- this is the safer cross-seed branch-level recommendation

Concise verdict:

- keep `130k` as the best branch-wide stopping point so far

### `140k`

Source report pack:

- `/Users/stephenbeale/Projects/ToM AI Research Team/modal/tom-140k-modal-results/reports`

Observed pattern:

- seed 7 `140k` improves materially over seed 7 `130k`
- seed 11 `140k` degrades relative to seed 11 `130k`
- the branch therefore becomes seed-sensitive past `130k`

Concise verdict:

- keep `seed7 140k` as the current best single checkpoint
- do not treat `140k` as the new default branch-wide stopping point

## Behavioral Interpretation

The strongest gains are not uniform across all families.

The improvement appears strongest in:

- `late_disambiguation`
- `no_progress_switch`

It is mixed in:

- `ambiguous_commit`

It is not currently where the strongest gains come from:

- `false_friend`

Across the longer Modal runs:

- `late_disambiguation` remains the cleanest strength
- `no_progress_switch` is often strong, especially at `130k`
- `assert_or_yield` remains a persistent weak family
- `ambiguous_commit` and `false_friend` are still the main places where extra decisiveness turns into collisions or timeouts

## Known Tradeoff

Auxhead-lite improves coordination outcomes but slightly increases delay and slightly lowers latent-style F1 relative to deadlock-micro.

Interpretation:

- some of the added delay looks like healthier caution in formerly collision-prone cases
- some still looks like residual hesitation in easier courteous cases

So the next narrow iteration, if any, should target:

- trimming unnecessary post-evidence softness

without giving back:

- collision gains
- `late_disambiguation` wins
- `no_progress_switch` wins

That said, the long-run results now sharpen the tradeoff:

- more training can improve belief quality and switching
- but more training alone does not reliably clean up hard ambiguity families across seeds
- beyond `130k`, the branch may be overfitting timing and confidence in a seed-sensitive way

## Recommended Working Discipline

Default to:

- one narrow `train.py` change at a time
- smoke for compatibility only
- full runs for real judgment
- compare against the current incumbent, not an older baseline
- compare long-run results against both `130k` and `140k`, not just the old `800`-episode incumbents
- prefer the in-project report packs before reconstructing comparisons from raw files

Do not:

- redesign the benchmark during quality passes
- claim victory from one seed
- accept score gains that come with material deadlock regression
- treat `seed7 140k` as a branch-wide win without also accounting for `seed11 140k`

## Operational Note

The current Modal runner now supports resumable long runs with periodic progress files:

- `/Users/stephenbeale/Projects/ToM AI Research Team/scripts/modal_auxhead_lite_runner.py`

Use:

- `run_summary.json` for final scientific claims
- `progress.json` and `run_status.json` only for in-flight operational monitoring
