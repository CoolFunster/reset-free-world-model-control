# Training and evaluation recipe

## Training loop

1. **Collect the first experience.** Begin with random commands and save the public observations and the commands that produced them. A model input is a rolling window of 16 moves with their actions. In an imagined rollout, append each prediction and its action and slide the window forward.
2. **Fit the world model.** Use a transformer with three blocks, width 80, four attention heads and a four-component Gaussian mixture for its predictions. The first fit learns one-move predictions. Later fits feed predictions back into the model for four moves during training. Use Adam with a learning rate of 0.0001, batches of 64, and a gradient norm limit of 5. Curious Replay gives more training draws to informative transitions. Reserve about a fifth of new experience in contiguous validation windows. Pick weights using the normalized observation forecast error after a 40-move rollout. [Curious Replay](https://arxiv.org/abs/2306.15934)
3. **Fit the distance model and goal policy.** Use an interval quasimetric embedding, or IQE, to estimate directed travel distance with the recent history as context and a single target observation. Learn from short paths in recorded experience and paths rolled out from recorded histories in the world model. The quasimetric loss uses short paths as distance constraints and pairs drawn from the data to keep distinct states separated. Use held-out replay to select the distance checkpoint. Train a Gaussian goal policy by differentiating through world-model rollouts toward goals drawn from replay. Include goals beyond one rollout so the policy also learns to make progress toward farther goals. [Interval quasimetric embeddings](https://arxiv.org/abs/2211.15120) · [Quasimetric reinforcement learning](https://arxiv.org/abs/2304.01203)
4. **Fit an explorer and estimate where exploration pays off.** An exploration reward combines replay novelty and predicted world-model error with weights 0.1 and 0.9. Train the explorer in the world model over 40 moves. Fit an exploration value to the return from those same rollouts, with zero value beyond the 40-move window.
5. **Collect and refit.** Rank eligible replay goals using exploration value and a penalty for the learned distance from the current state. Exclude goals the distance model already considers reached. Sample from the best 32 candidates and plan toward the chosen state. Then run the explorer for 40 moves. Use the recent arrival rate to adjust the distance penalty. Every 64 attempts, increase it by a factor of 1.25 below a 45% arrival rate or decrease it by that factor above 55%. Add the observed transitions to replay and use the previous weights to start each refit. [Go and Explore inspiration](https://arxiv.org/abs/2408.09807v3)

## Planner

Use a horizon of up to 40 moves. During evaluation, start with five policy proposals, one from its mean and four sampled proposals. During collection, shortlist five from twenty proposals when starting a new plan. Refine the retained proposals in up to four rounds using gradients through the world model, with an initial step size of 0.045 and backtracking scales of 1, 0.5, and 0.25. The score combines move cost with IQE distance at the final prediction. Execute planned actions in the simulator and compare each new observation with the prediction. During collection, replan when the difference reaches the two-step IQE threshold. An IQE distance below two marks arrival for collection.

## Settings for the reported runs

| Setting | Point U-Maze | Sawyer Door |
| --- | --- | --- |
| Training seed | 0 | 0 |
| Public observation size | 6 | 7 |
| Action size | 2 | 4 |
| Random starting moves | 5,000 | 15,000 |
| Training moves through the evaluated checkpoint | 60,000 | 446,000 |
| Refit interval after startup | About 3,000 moves | About 32,000 moves |
| Scheduled simulator resets after startup | None | At 200,000 and 400,000 moves |
| Evaluation starts | 20 | 10, with two planner repeats per start |
| Moves per scored evaluation | 100 | 300 |
| Evaluation replanning | Forecast differs, no plan remains, or goal IQE is below 10 | Every move |

Evaluation freezes the learned weights and scores observed simulator positions. Point uses the fixed position (0, 8) with a 0.2-unit goal radius. Sawyer uses the closed-door handle position with a 20 mm radius and a separate ten-move hold check. The evaluation experience is excluded from training. [Saved evaluation settings and checkpoint identifiers](data/evaluation-settings.json)
