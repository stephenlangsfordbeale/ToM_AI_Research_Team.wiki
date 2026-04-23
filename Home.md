# Belief state training for AI agents

## [Click here for interactive Gradio demo on Hugging Face](https://huggingface.co/spaces/chaosste/belief-state-demo)

## [Click here for Modal notebook](https://modal.com/notebooks/chaosste/main/nb-be0wDn4bhHjlOvwm9QGEcV)

# Abstract

**Automated AI agents**
are more clearly defined by their actions, environment, experience and relationships than 'artifical intelligence' taken as a whole [(Lebiere et al., 2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References). Agentic AI development may therefore benefit from acknowledging contextualised, enactive, 'bio-psycho-socio-cultural' models of cognition. I tested regular F1 prediction/recall harmonics associated with AI 'Theory of Mind' (ToM) on a practical agentic use-case, an 'ambiguous bottleneck' task. Narrow-margin contests deadlocked and conflict style hardened assertive. Under operational pressure, applied Bayesian 'Theory of Mind' seemed to create a persistent 'hard pocket' where urgency and efficiency push the policy into stingy, rergrettable tradeoffs. This aligns with criticism of AI ToM research [(Cuzzolin et al., 2020; Krasnytskyi & Cuzzolin, 2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References). 

**POMDPs** 
studies on partially observable markov decision processes (POMDPs) for AI [(Chades et al., 2021; Spann, 2012)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References) suggest layering additional principles for effective use of policies towards partially observable states [(Hoerger et al., 2022; Hoerger et al., 2023)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References).

**Karpathy's**
['autoresearch'](https://github.com/karpathy/autoresearch) is [used here as a research loop template](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Autoresearch-for-POMDPs#karpathys-autoresearch-is-used-here-as-a-research-loop-template-not-as-a-drop-in-pomdp-solver), not as a drop-in POMDP solver. Autoresearch (AR) can contribute to POMDP engineering loops via, for example, solver tuning, benchmarking, code optimization, compact policy search, and interpretability tooling. 

**Constrained autonomous experimentation**
could be useful to the POMPDs field where repetitive, high-dimensional design choices are put under expensive evaluation [(Chades et al., 2021)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References) especially in areas like robotics [(Kurniawati, 2022)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References).

**Adding context**
or an 'inferential belief' layer [(Lebiere et al., 2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References) abandons the quest for 'Theory of Mind' but leads immediately to more sophisticated, cooperative, successful behaviours. For example, deadlocks previously met with polite passivity were replaced with productive exploratory negotiation. Evidence of these learning patterns might help adddress criticisms of agentic ai automation [(Shapira et al., 2026)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References).

**The aim**
becomes how to effectively replicate application of ToM rather than reproduce the concept itself. This clarifies goals such as negotiated coordination under uncertainty, inferring another participant’s likely stance or posture, using that inference to reduce friction, delay, clash, and breakdown, and supporting smoother coexistence in shared constrained environments.

**Distinctly** 
the latent is a static partner type defined by a context which is mostly **explicitly observed**, not inferred: urgency, norm, margin, and evidence-release are in the observation vector. However, the **opponent's belief state remains unobserved** and all opponents are designed to be not only challenging but also inconsistent, honining the agent's ability to "read-the-room" rather than fall back on schema.

**The agent solution**
is best described as a recurrent state estimator or context-sensitive logit-shaping controller than a dynamic belief set for long-term short-horizon intention.

**Nonetheless results so far echo existing research into AI ToM** 
including rising levels of co-operative strategies [(Sultana et al., 2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References). Models have been observed using innovative solutions [(Rabinowitz et al., 2018)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References) by using a combination of existing characteristics to imitate behaviours seemingly beyond their scope – yet they also sometimes appear ignorant of exisiting resources.

**Likewise the training data:**
methods allowed the model to clear a five-multiseed comparison at 800 episodes. When inference learning was tested at 140,000 episodes the same seeds made strong gains with F1: 0.4148 -> 0.6989 (+0.2841). However, mean "Deadlock" rose to 0.13 from 0.10 – and promotion criteria insists this does not fall relative to baseline. Mean "Success" also fell a little, by –0.05. Other checks passed. The result arguably shows the pitfalls of agents exercising strong beliefs without updating policy accordingly.

**See also:**
[Applications and Motivation](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Applications-and-motivation) | [Autoresearch for POMDPs](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Autoresearch-for-POMDPs) | [References](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References) 

# Method

**The file train.py**
is manipulated against a belief state provided by env.py and eval.py. It is vital that env.py and eval.py remain consistent. Motivation-aware analysis in train.py classifies each action by context (risk/ambiguity/urgency) then logs which choices are made in corresponding episodes (high_conflict_bottleneck, late_phase, normal_flow), and each action style deployed (self_priority, cooperative_yield, cooperative_wait), alongside tracking outcome links (collision, deadlock, success, timeout) with partner-type behavior and motivation profile. 

See [Appendix](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki#behaviour-tuning-to-clear-5-seed-comparison-gate) for a breakdown of alterations required for a baseline model to pass a 5-seed comparison.

**Data artefact** 
choice_context_analysis JSON is printed following each run for inspection. Training can focus on policy usage quality rather than mind-reading scores. Decision-making can depend upon specific motivation-conditional behaviour analyses.

**F1**
remains a component of a **`ToMCoordScore`** as do the learning issues associated with AI prediction/recall harmonics. These are curated by pragmatic application of psychology theory to data artifacts in an Autoresearch-style loop with [Yeachan Heo's Oh-My-Codex](https://github.com/Yeachan-Heo/oh-my-codex). Hypothetical competence increases undergo compliance according to strict, consistent benchmarks before adjustments are selected for promotion.

**`ToMCoordScore`** 
can be understood as a relatable metric for an applied, contextualised 'theory of mind' combines success, coordination efficiency, intention prediction, switch accuracy, ambiguity efficiency, collision rate, deadlock rate, and delay. It aims to judge the effectiveness of an agent's belief state inference within context under pressure.

**Candidates**
are promoted after successful three and five seed multicomparison tasks from baseline (1F 0.00) at 0 to 800 episodes. Subsequent inference evaluations run for 140,000 episodes. choice_context_analysis JSON is printed at end of each run for inspection. Results show that auxiliary opponent-state prediction, plus context-conditioned policy shaping, improves coordination in a fixed, partially observable, negotiation benchmark. The model learns a control-relevant internal summary of partner behaviour that functions as a culture and increasingly informs action timing with training.

**See also:**
[Benchmark Metrics](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Benchmark-Metrics) | [Figures](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Math-and-Metrics) | [Method: Training](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Method:-Training) | [program.md](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/program.md)

# Results so far

## 1a. Multicomparison over 5 seeds and 800 episodes:

### Per-seed metrics
| Seed | Decision | Baseline ToMCoordScore | Candidate ToMCoordScore | Baseline Deadlock | Candidate Deadlock | Baseline Collision | Candidate Collision | Baseline Success | Candidate Success |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7  | keep | 0.0994 | 0.1783 | 0.10 | 0.10 | 0.35 | 0.35 | 0.55 | 0.55 |
| 11 | keep | 0.0613 | 0.1858 | 0.10 | 0.10 | 0.40 | 0.35 | 0.50 | 0.55 |
| 17 | keep | 0.0994 | 0.2335 | 0.10 | 0.10 | 0.35 | 0.30 | 0.55 | 0.60 |
| 23 | keep | 0.1855 | 0.2285 | 0.10 | 0.10 | 0.25 | 0.30 | 0.65 | 0.60 |
| 29 | keep | 0.1089 | 0.2012 | 0.10 | 0.10 | 0.35 | 0.30 | 0.55 | 0.60 |

'Keep' conditions: mean DeadlockRate not worse, mean ToMCoordScore higher, mean CollisionRate lower or equal, mean SuccessRate higher or equal, and no catastrophic single-seed regression.

### Aggregate means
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

## 1b. Multicomparison over 5 seeds and 140,000 episodes
### Per-seed metrics
| Seed | Rank | ToMCoordScore | SuccessRate | CollisionRate | DeadlockRate | AverageDelay | IntentionPredictionF1 | StrategySwitchAccuracy | AmbiguityEfficiency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 29 | 1 | 0.415177 | 0.60 | 0.05 | 0.15 | 15.70 | 0.692334 | 0.90 | 0.141667 |
| 7  | 2 | 0.392132 | 0.60 | 0.10 | 0.10 | 15.35 | 0.686298 | 0.85 | 0.125000 |
| 23 | 3 | 0.389490 | 0.55 | 0.10 | 0.15 | 15.30 | 0.714216 | 0.90 | 0.175000 |
| 17 | 4 | 0.373641 | 0.55 | 0.15 | 0.10 | 15.25 | 0.688511 | 0.95 | 0.133333 |
| 11 | 5 | 0.343408 | 0.50 | 0.15 | 0.15 | 14.85 | 0.712918 | 0.90 | 0.137500 |

'Keep' conditions: mean DeadlockRate not worse, mean ToMCoordScore higher, mean CollisionRate lower or equal, mean SuccessRate higher or equal, and no catastrophic single-seed regression.

### Aggregate (800 candidate -> 140k)
- ToMCoordScore: 0.2265 -> 0.3828 (+0.1563)
- DeadlockRate: 0.1000 -> 0.1300 (+0.0300)
- CollisionRate: 0.2900 -> 0.1100 (-0.1800)
- SuccessRate: 0.6100 -> 0.5600 (-0.0500)
- IntentionPredictionF1: 0.4148 -> 0.6989 (+0.2841)
- AverageDelay: 11.95 -> 15.29 (+3.34)

### Per-seed deltas (140k vs 800 candidate)
- seed7: ToM +0.2248, Deadlock +0.00, Success +0.05, Collision -0.25
- seed11: ToM +0.0746, Deadlock +0.05, Success -0.15, Collision -0.10
- seed17: ToM +0.1402, Deadlock +0.00, Success -0.05, Collision -0.15
- seed23: ToM +0.1277, Deadlock +0.05, Success -0.10, Collision -0.15
- seed29: ToM +0.2143, Deadlock +0.05, Success +0.00, Collision -0.25

## Metric correlations
![Metric correlation heatmap](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/notebooks/140k/metric-correlation-heatmap.png)

## Behavioural outcomes
![Behaviour](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/notebooks/140k/behaviour-heatmap.png)

## Choice context rates
![Choice context rates](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/notebooks/140k/context%20x%20action%20heatmap.png)

## Success Vs Collision
![Success Vs Collision](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/notebooks/140k/success-rate-tomscore.png)

## Early analysis

**`800 -> 140k`**
trajectory shows appears a hybrid of: recurrent partial-observability learning, auxiliary opponent modeling, and policy hardening under shaped inductive bias.

**`800`** 
the model already has the full current form, but behaviour is still relatively local and sharp. local `800` runs already beat baseline.

**`140k`** 
the same form becomes more internally consistent and more strongly shaped by its built-in priors.

**`140k`improves `ToMCoordScore`, intention prediction, and switch accuracy.** 

**However, seeds become slower and somewhat more deadlock-prone.**

**The ToM-enabled line**
did not just increase a diagnostic belief metric. It improved behavioural variables that matter for social coordination, especially switch timing and deadlock avoidance. The benchmark was designed to punish fake safety through passivity, so this could be considered successful.

**However,** 
better belief quality and higher switch accuracy did not automatically produce clean success in every ambiguity-heavy family. In some settings, especially false_friend and ambiguous_commit, the policy appears to become more decisive without becoming fully calibrated. This appeared to sometimes convert deadlock into collision or timeout, rather than into clean resolution.

**"More training”** 
does not appear to be a universal solution. The cross-seed picture suggests that about 130k is the safer branch-level stopping point. It improves both seeds. By contrast, 140k improves seed 7 but harms seed 11. That looks like seed-sensitive overtraining rather than a stable branch-wide gain.

**See also:**
[Method: Conceptual Right of Way](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/Method:-Conceptual-Right%E2%80%90of%E2%80%90Way)

## **Further Study**

**Further study** 
is required for fully qualified incumbents at `140k`.

**Current**
research questions include: if latent partner modelling helps cooperation (Sultana et al., 2025), whether context-sensitive shaping helps make that cooperation more tactful, robust, and productive, plus identifying where the system becomes too cautious or sticky from an overly-assertive start. 

**Degeneration**
has been seen at the 130,000 - 140,000 episode mark, with some seeds possibly suffering from effects comparable to the 'cognitive load' observed by [Lebiere et al. (2025)](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/References). Operationally, for small models with little compute and no cloud inference, this may be little more than a respawn timing issue.

## Areas for additional research

**Separating**
belief learning from policy more cleanly, closer to [Believer](https://proceedings.mlr.press/v202/wang23p/wang23p.pdf) or [RPSP](https://arxiv.org/abs/1803.01489).
**Moving**
Moving from static partner type to dynamic latent intention.
**Reduce**
Reduce hand-coded logit shaping and test whether learned belief alone can support the switch.
**Adding**
Adding online inference of partner goal or mode, closer to [SOM](https://arxiv.org/abs/1802.09640).
**Generalisation**
to unseen partner policies or held-out scenario compositions, via [ToMnet](https://arxiv.org/abs/1802.07740).

# Appendix

## Technology Used

Python, PyTorch, NumPy, FastAPI, Uvicorn, Modal, CSV/JSON artifact logging, resumable checkpointing, and notebook-based result inspection. The project used a fixed benchmark environment and fixed evaluation code. Long-run reporting was consolidated into in-project report packs with SVG charts and Markdown summaries.

## Autoresearch loop

train.py adjusts: eval.py env.py prepare.py and [program.md](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/wiki/program.md#program) stay consistent

![example](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/pthon-alteration-pic.png)

### Candidate promoted after 1-3-5 multiseed comparisons at 800 episodes

![alt](https://github.com/stephenlangsfordbeale/ToM_AI_Research_Team/blob/main/modal-log-pic-2.jpg)

## Candidate vs Reference (140k vs 800 training episodes)

![Candidate 140k vs. Reference 800](https://github.com/New-Psychonaut/ToM_AI_Research_Team/blob/main/notebooks/Graph%20images/candidate-v-reference.png)

## Behaviour tuning to clear 5-seed comparison gate:

Scope
Version 2 is substantially larger: `+478 / -62` lines of Python code.

Behaviour
1. Inference-time ToM decision policy got stricter with smarter context gating**
Core prior logic changed in `ToMPolicy._apply_decision_prior`. New concepts:
`Partner_pressing` / `partner_soft` gating.
New `soft_reengage` mask boosts `PROCEED/PROBE` and suppresses `WAIT/YIELD` when the partner is soft and margin is not narrow.
Aim: fewer unnecessary passive loops after evidence release, more timely re-engagement.

2. Teacher policy became context/history sensitive
`Heuristic_teacher_action` now uses previous soft streak and inferred partner action pressure:
Aim: behavior imitation target is less static and pushes earlier switch from over-caution under pressure.

3. ToM reward shaping stronger and more nuanced
`Rollout_episode` adds new penalties/rewards tied to pressure, partner style, contested/narrow contexts:
Likely effect: clearer gradient pressure against prolonged soft actions when urgency/throughput pressure is high, while still rewarding caution in narrow/high-risk contexts.
Note: this shaping is only for ToM variant (`isinstance(model, ToMPolicy)`), so baseline variant is less affected.

Training lifecycle (indirect impact on behaviour)

1. Warm-start / resume training support added
`Train()` now supports checkpoint init and episode offsetting:
New args: `--init-checkpoint`, `--episode-offset`, `--base-train-episodes`, `--reported-train-episodes`, `--resume-curve-from`, `--save-every`, `--progress-json`, etc.
Likely effect: enables long-horizon continuation and different curriculum positioning without restarting from scratch.

Non-behavioural changes
1. Import robustness
Adds dynamic module loading fallback (`_load_repo_module`) for `env`/`eval` import path resilience for operational robustness.

2. Expanded analysis instrumentation
More mask tracking, turning-point aliases, switch delay, and new `context_sensitive_action_regret` metric.
This mostly changes observability/reporting, not action selection directly.

3. Contextual experiment mode is much richer
`ToMPolicy._apply_experiment_bolt_on` expanded heavily.
Added masks: `safety_first`, `urgency_override`, `opportunism_assert`, `opportunism_yield`, `recovery_yield`, `recovery_assert`.
Aim: the 'masks' fire to indicate new policy usage under experimental conditions.

Summary
- With `env.py` and `eval.py` fixed, the **primary behavior delta** growth comes from:
  1. Stronger ToM prior action gating
  2. Richer pressure-aware teacher targets
  3. More structured ToM reward shaping
  4. Resumed-training machinery that can materially alter learned policy trajectory

The net expected shift is less passive deadlock under pressure, better context-sensitive switching, and safer caution when margins are narrow.
