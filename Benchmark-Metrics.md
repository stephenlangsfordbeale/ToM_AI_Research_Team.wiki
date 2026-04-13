The benchmark is designed to separate better social inference from better coordination. Some metrics describe how well the model infers the other agent, while others describe whether the interaction actually resolves well. The main headline score is ToMCoordScore, but the supporting metrics are useful because they show how a model is succeeding or failing.

| Metric | What it measures | Interpretation |
|---|---|---|
| **IntentionPredictionF1** | Accuracy of the model’s classification of the other agent’s likely type or intent | Useful diagnostic of social inference under ambiguity, but not sufficient on its own |
| **SuccessRate** | Frequency of clean task resolution | Indicates whether coordination actually succeeds |
| **CollisionRate** | Frequency of harmful or mistimed commitment | Indicates over-assertion or poor belief-to-action calibration |
| **DeadlockRate** | Frequency of unresolved stand-offs | Indicates excessive hesitation or failure to act once evidence becomes sufficient |
| **ToMCoordScore** | Composite coordination score under uncertainty | Main benchmark metric combining success, efficiency, ambiguity handling, switching quality, and penalties for collisions, deadlocks, and delay |