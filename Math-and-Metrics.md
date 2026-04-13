This experiment is small, but the math still matters because the benchmark is trying to separate:

- better belief
- better action
- fake safety through passivity

## Main Selection Metric

`ToMCoordScore` is the main criterion.

From `eval.py`, it is computed as:

```text
base =
  0.30 * SuccessRate
  + 0.18 * CoordinationEfficiency
  + 0.14 * IntentionPredictionF1
  + 0.20 * StrategySwitchAccuracy
  + 0.18 * AmbiguityEfficiency

penalties =
  0.42 * CollisionRate
  + 0.24 * DeadlockRate
  + 0.04 * (AverageDelay / max_steps)

ToMCoordScore = base - penalties
```

## Metric Meanings

### SuccessRate

How often the scenario resolves successfully.

### CoordinationEfficiency

How efficiently a successful run resolves, rewarding earlier clean completion.

### IntentionPredictionF1

Macro-F1 over predicted partner type.

Use this as a diagnostic:

- good when it rises alongside action quality
- insufficient by itself

### StrategySwitchAccuracy

Rewards the pattern:

- cautious enough before evidence
- decisive enough after evidence

This is close to the experiment's central thesis.

### AmbiguityEfficiency

Measures success in ambiguity-heavy scenario families, discounted by delay.

This is especially useful for checking whether the agent uses late evidence in time.

### CollisionRate

High collisions usually signal premature commitment or bad belief-to-action use.

### DeadlockRate

High deadlock often signals soft-action overuse, hesitation, or failure to exit uncertainty.

### AverageDelay

Delay is a real cost but not always a bug. Some increase can be acceptable if it buys:

- fewer collisions
- better disambiguation
- better timing in hard cases

## Decision Heuristics

Prefer a candidate when:

- `ToMCoordScore` improves
- deadlock does not materially worsen
- collisions do not rise
- switching stays strong or improves
- ambiguity-heavy families improve

Be cautious when:

- F1 rises but success does not
- collisions fall but deadlock rises sharply
- success rises only because the policy becomes passive and times out less by luck
- delay increases without clearer ambiguity handling

## Research Interpretation

The benchmark is strongest when the winning model shows:

- better belief where ambiguity is genuine
- better action timing once evidence becomes sufficient
- fewer collisions without paralysis
- fewer deadlock streaks after evidence

That is more meaningful than any single diagnostic in isolation.
