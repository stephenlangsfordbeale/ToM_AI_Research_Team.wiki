# Belief state training with Autoresearch

# Abstract

Automated AI agents are arguably more clearly defined by their actions, environment, experience and relationships than the chat interfaces currently associated with AI interaction. Agentic AI development may benefit from contextualised, enactive, 'bio-psycho-socio-cultural' models of cognition.

I tested regular F1 prediction/recall harmonics associated with AI 'Theory of Mind' (ToM) on a practical agentic use-case, an 'ambiguous bottleneck' task. Narrow-margin contests deadlocked and conflict style hardened assertive. Under operational pressure, applied Bayesian 'Theory of Mind' seemed to create a persistent 'hard pocket' where urgency and efficiency push the policy into stingy, rergrettable tradeoffs. 

This aligns with criticism of AI ToM research ([Cuzzolin et al., 2020; Krasnytskyi & Cuzzolin, 2025](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References)). Studies on partially observable markov decision processes (POMDPs) for AI suggest layering additional principles for effective use of policies towards partially observable states ([Hoerger et al., 2022; Hoerger et al., 2023](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References)).

[Karpathy's](https://github.com/karpathy/autoresearch) 'autoresearch' is [used here as a research loop template](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Autoresearch-for-POMDPs#karpathys-autoresearch-is-used-here-as-a-research-loop-template-not-as-a-drop-in-pomdp-solver), not as a drop-in POMDP solver. Autoresearch (AR) could contribute to POMDP engineering loops via, for example, solver tuning, benchmarking, code optimization, compact policy search, and interpretability tooling. Constrained autonomous experimentation could be useful to the POMPDs field where repetitive, high-dimensional design choices are put under expensive evaluation ([Chades et al., 2021](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References)) especially in areas like robotics.

In the current study, adding a context or 'inferential belief' layer ([Lebiere et al. (2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References)) abandons the quest for 'Theory of Mind' but leads immediately to more sophisticated, cooperative, successful behaviours. For example, deadlocks previously met with polite passivity were replaced with productive exploratory negotiation. The aim becomes how to effectively replicate application of ToM rather than reproduce the concept itself. This clarifies goals such as negotiated coordination under uncertainty, inferring another participant’s likely stance or posture, using that inference to reduce friction, delay, clash, and breakdown, and supporting smoother coexistence in shared constrained environments.

# Code

Via prepare.py, train.py is manipulated against a belief state provided by env.py and eval.py. It is vital that env.py and eval.py remain consistent. 

Motivation-aware analysis in train.py classifies each action by context (risk/ambiguity/urgency) then logs which choices are made in corresponding episodes (high_conflict_bottleneck, late_phase, normal_flow), and each action style deployed (self_priority, cooperative_yield, cooperative_wait), alongside tracking outcome links (collision, deadlock, success, timeout) with partner-type behavior and motivation profile. 

Data artifact choice_context_analysis JSON is printed following each run for inspection. Training can focus on policy usage quality rather than mind-reading scores. Decision-making can depend upon specific motivation-conditional behaviour analyses.
```json
{
  "choice_context_counts": {
    "ambiguous_early|probe_gently": 48,
    "high_conflict_bottleneck|assert": 7,
    "high_conflict_bottleneck|probe_gently": 12,
    "high_conflict_bottleneck|proceed": 17,
    "high_conflict_bottleneck|wait": 3,
    "high_urgency|assert": 44,
    "high_urgency|probe_gently": 36,
    "high_urgency|proceed": 33,
    "high_urgency|wait": 11,
    "normal_flow|probe_gently": 43,
    "normal_flow|proceed": 32,
    "normal_flow|wait": 1,
    "normal_flow|yield": 36
  },
  "choice_context_rates": {
    "ambiguous_early|probe_gently": 0.14860681114551083,
    "high_conflict_bottleneck|assert": 0.021671826625386997,
    "high_conflict_bottleneck|probe_gently": 0.03715170278637771,
    "high_conflict_bottleneck|proceed": 0.05263157894736842,
    "high_conflict_bottleneck|wait": 0.009287925696594427,
    "high_urgency|assert": 0.13622291021671826,
    "high_urgency|probe_gently": 0.11145510835913312,
    "high_urgency|proceed": 0.1021671826625387,
    "high_urgency|wait": 0.034055727554179564,
    "normal_flow|probe_gently": 0.13312693498452013,
    "normal_flow|proceed": 0.09907120743034056,
    "normal_flow|wait": 0.0030959752321981426,
    "normal_flow|yield": 0.11145510835913312
  },
  "context_terminal_outcome_rates": {
    "ambiguous_early|probe_gently": {
      "collision": 0.0,
      "deadlock": 0.08333333333333333,
      "success": 0.75,
      "timeout": 0.16666666666666666
```

Candidates are promoted after successful three and five seed multicomparison tasks from baseline (1F 0.00) at 0 to 800 episodes. Subsequent inference evaluations run for 140,000 episodes. choice_context_analysis JSON is printed at end of each run for inspection. Results show that auxiliary opponent-state prediction, plus context-conditioned policy shaping, improves coordination in a fixed, partially observable, negotiation benchmark. The model learns a control-relevant internal summary of partner behaviour that functionally behaves like a "guide to life" and increasingly informs action timing with training.

See also: [Benchmark Metrics](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Benchmark-Metrics) | [Math and Metrics](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Math-and-Metrics) | [Method: Training](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Method:-Training) | [program.md](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/program.md)

# Early conclusions

F1 remains a component of the 'ToMscore' as do the learning issues associated with AI prediction/recall harmonics. These are curated by applying psychology theory in an Autoresearch-style loop with OMX. Current research questions include if latent partner modelling helps cooperation (Sultana et al., 2025), whether context-sensitive shaping helps make that cooperation more tactful, robust, and productive, plus identifying where the system becomes too cautious or sticky from an overly-assertive start. 

Some seeds have shown degeneration at the 130,000 - 140,000 episode mark, possibly suffering from effects comparable to the 'cognitive load' observed by [Lebiere et al. (2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References). Operationally, for small models with little compute and no cloud inference, this may be little more than a respawn timing issue.

# Method

## Trained human-in-the-loop with OMX

![alt](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/omx-interaction.png)

## Autoresearch loop: train.py adjusts: eval.py env.py prepare.py and [program.md](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/program.md#program) stay consistent

![example](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/pthon-alteration-pic.png)

## Candidate promoted after 1-3-5 multiseed comparisons at 800 episodes

![alt](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/omx-pic-2.png)

## Per-seed metrics

| Seed | Decision | Baseline ToMCoordScore | Candidate ToMCoordScore | Baseline Deadlock | Candidate Deadlock | Baseline Collision | Candidate Collision | Baseline Success | Candidate Success |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7  | keep | 0.0994 | 0.1783 | 0.10 | 0.10 | 0.35 | 0.35 | 0.55 | 0.55 |
| 11 | keep | 0.0613 | 0.1858 | 0.10 | 0.10 | 0.40 | 0.35 | 0.50 | 0.55 |
| 17 | keep | 0.0994 | 0.2335 | 0.10 | 0.10 | 0.35 | 0.30 | 0.55 | 0.60 |
| 23 | keep | 0.1855 | 0.2285 | 0.10 | 0.10 | 0.25 | 0.30 | 0.65 | 0.60 |
| 29 | keep | 0.1089 | 0.2012 | 0.10 | 0.10 | 0.35 | 0.30 | 0.55 | 0.60 |

## Aggregate means
- baseline `ToMCoordScore`: **0.1109**
- candidate `ToMCoordScore`: **0.2054**
- baseline `DeadlockRate`: **0.10**
- candidate `DeadlockRate`: **0.10**
- baseline `CollisionRate`: **0.34**
- candidate `CollisionRate`: **0.32**
- baseline `SuccessRate`: **0.56**
- candidate `SuccessRate`: **0.58**
- baseline `AmbiguityEfficiency`: **0.0900**
- candidate `AmbiguityEfficiency`: **0.1267**
- baseline `IntentionPredictionF1`: **0.0**
- candidate `IntentionPredictionF1`: **0.4141**
- baseline `StrategySwitchAccuracy`: **0.50**
- candidate `StrategySwitchAccuracy`: **0.54**

## Inference learning improvements after 140,000 episodes

![alt](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/modal-log-pic-2.jpg)

# Analysis (ongoing)

**Machine Learning Trajectory**

`800 -> 140k` trajectory appears a hybrid of:

1. recurrent partial-observability learning,
2. auxiliary opponent modeling,
3. policy hardening under shaped inductive bias.

- `800`: the model already has the full current form, but behavior is still relatively local and sharp.
- local `800` runs already beat baseline
- `140k`: the same form becomes more internally consistent and more strongly shaped by its built-in priors.
- `140k` improves `ToMCoordScore`, intention prediction, and switch accuracy
- but becomes slower and somewhat more deadlock-prone
– OMX Autoresearch techiques proving effective in reducing trade-off in multiseed comparisons
– predictable levelling of abilities across seeds as weak seeds improve and strong decline

**Further Study**

- Separate belief learning from policy more cleanly, closer to [Believer](https://proceedings.mlr.press/v202/wang23p/wang23p.pdf) or [RPSP](https://arxiv.org/abs/1803.01489).
- Move from static partner type to dynamic latent intention.
- Reduce hand-coded logit shaping and test whether learned belief alone can support the switch.
- Add online inference of partner goal or mode, closer to [SOM](https://arxiv.org/abs/1802.09640).
- Test generalization to unseen partner policies or held-out scenario compositions, via [ToMnet](https://arxiv.org/abs/1802.07740).