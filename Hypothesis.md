# Theory of Mind Bottleneck Negotiation Project Report

## Hypothesis

A policy with an explicit Theory of Mind component should outperform a plain recurrent baseline on a frozen ambiguity-heavy coordination benchmark. The expected mechanism is not generic reward gain. It is belief-guided behavioural adaptation. In simple terms, the agent should infer what the other agent is likely to do, wait when evidence is weak, and commit when evidence becomes strong enough. This should improve action timing and coordination under uncertainty.

## Method

The project used a fixed Variant 1 benchmark: Ambiguous Bottleneck Negotiation. Two agents interact in a shared bottleneck under partial observability and hidden partner style. The environment, evaluation logic, scenario families, context tags, and action semantics were held fixed during quality passes.

The main development line used an auxhead-lite architecture. This added a partner next-action prediction head as an auxiliary training signal but did not feed that head directly into the policy output. The benchmark selection metric was `ToMCoordScore`, which combines success, coordination efficiency, intention prediction, switch accuracy, ambiguity efficiency, collision rate, deadlock rate, and delay.

Three model regimes were compared. First, the older `800`-episode auxhead-lite incumbents. Second, long warm-start continuations to about `130k` total episodes on seeds 7 and 11. Third, a further extension to about `140k` total episodes on the same seeds. Long runs were executed through a Modal continuation pipeline with resumable checkpoints and progress tracking.

## Ethics

This was a low-risk simulation study. No human subjects, personal data, or clinical claims were involved. The main ethical concern is overclaiming social intelligence from narrow benchmark success. Results should therefore be framed as evidence of improved coordination under one controlled task, not as broad human-like mindreading.

## Results

The older auxhead-lite incumbents improved on baseline and became the prior promoted line. They were especially strong in `late_disambiguation` and `no_progress_switch`, but remained mixed in `ambiguous_commit` and weak in `false_friend`.

The `130k` continuation runs improved further on both seed 7 and seed 11. This made `130k` the safest branch-level result. Seed 7 reached `ToMCoordScore 0.2356`. Seed 11 reached `0.2258`. Both were materially above their earlier `800`-episode incumbents. Both also showed stronger intention prediction and stronger strategy switch accuracy.

The `140k` continuation split by seed. Seed 7 improved again and became the best single run, with `ToMCoordScore 0.2793`, lower collision rate, and stronger intention prediction. Seed 11 degraded relative to its `130k` result, with `ToMCoordScore 0.2014`, lower success rate, higher collision rate, and weaker coordination efficiency. This means longer training did not generalise cleanly across seeds.

Across long runs, the strongest family-level gains remained concentrated in `late_disambiguation` and often `no_progress_switch`. `assert_or_yield` remained a persistent failure pocket. `ambiguous_commit` and `false_friend` continued to show collisions and timeouts, especially at the longer training horizon.

## Analysis and Discussion

The central hypothesis is supported, but only with limits. The ToM-enabled line did not just increase a diagnostic belief metric. It improved behavioural variables that matter for social coordination, especially switch timing and deadlock avoidance. That is important because the benchmark was designed to punish fake safety through passivity.

However, the project also found a real tradeoff. Better belief quality and higher switch accuracy did not automatically produce clean success in every ambiguity-heavy family. In some settings, especially `false_friend` and `ambiguous_commit`, the policy appears to become more decisive without becoming fully calibrated. That can convert deadlock into collision or timeout rather than into clean resolution.

This is why the project should not treat “more training” as a universal solution. The cross-seed picture suggests that about `130k` is the safer branch-level stopping point. It improves both seeds. By contrast, `140k` improves seed 7 but harms seed 11. That looks like seed-sensitive overtraining rather than a stable branch-wide gain.

The best current scientific position is therefore dual. `130k` is the best cross-seed branch result. `seed7 140k` is the best individual checkpoint.

## Appendix

### Technology Used

Python, PyTorch, NumPy, FastAPI, Uvicorn, Modal, CSV/JSON artifact logging, resumable checkpointing, and notebook-based result inspection. The project used a fixed benchmark environment and fixed evaluation code. Long-run reporting was consolidated into in-project report packs with SVG charts and Markdown summaries.

### Layman’s Summary

We trained an AI agent to handle a narrow social problem: when to wait and when to go through a tight shared space when it cannot fully see what the other agent is going to do. The best versions did learn useful social timing. They got better at reading ambiguous situations and avoiding stand-offs. But the gains were uneven. More training helped one model a lot, but pushed another one too far and made it less reliable. So the project found real progress, but also found that confidence can outpace judgment if training is pushed too far.