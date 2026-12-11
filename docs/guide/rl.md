# Reinforcement learning

_Part of the [SimFire v3 docs](../../README.md#documentation)._

`simfire.rl` has a Gymnasium environment (one resource) and a PettingZoo parallel
environment (several resources, shared reward). They replace SimHarness. Each step, a crew
or dozer moves or builds line at its production rate while the fire advances. The reward is
the hectares saved compared with the same fire and no action, and a burnover ends the
episode with a penalty. A resource is burned over if it walks into flames, or if the fire
reaches any cell on its path during the step (a fast front can cross and burn out within
one step). The fixed horizon ends an episode with `terminated=True`. Observations are fire,
line, spread rate, terrain and resource channels, plus the wind and the fraction of the
episode elapsed.

```python
from simfire.rl import FireEnv
env = FireEnv(size=64, resource="dozer")     # ~7,000 steps/s at 64²
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

The reward is credited when line is built: it is the drop in the forecast final burned area
(the task runs the fire to the horizon after each build). An episode's return is the
hectares saved at the horizon, compared with no action.

`simfire rl-baselines` scores the classical baselines that a learned policy has to beat,
and `simfire rl-train` trains PPO (on Apple GPUs via MPS; needs the `train` extra). Over 30
episodes on 64² cells (burnovers: episodes out of 30, 1 dozer / 3 crews):

| Policy | 1 dozer: saved (ha) | 3 crews: saved (ha) | Burnovers |
|---|---|---|---|
| none (stand still) | 0.0 | 0.0 | 22 / 28 |
| random | 1.6 | 1.0 | 25 / 30 |
| direct attack (line 2 cells outside the edge) | 89.6 | 27.9 | 0 / 0 |
| forecast contour | 29.5 | 12.9 | 0 / 5 |
| min cut + replanning (MPC) | 89.5 | 32.2 | 0 / 0 |

The min-cut planner plans lines about two cells thick, so that no move of the engine's
spread stencil can jump them. It rarely finds one it can finish in time and otherwise falls
back to direct attack, so the two score about the same.

`simfire rl-train` follows a standard recipe:

1. Behavior-clone the direct-attack planner.
2. Run DAgger rounds.
3. Fine-tune with PPO, using GAE, KL early stopping, and a safety shield that masks moves into flames.

The network is a small IMPALA-style residual CNN with GroupNorm, SiLU and coordinate channels. It looks at two egocentric views of the map: one at full resolution and one coarse view that shows the whole fire.

During training, the greedy policy is scored on held-out validation seeds. The best checkpoint is saved as `<out>.best.pt`, and all statistics go to TensorBoard (`tensorboard --logdir logs/tb`).

`simfire rl-bench` grades checkpoints on fixed tracks and test seeds. It reports the interquartile mean (IQM) of hectares saved with a 95% bootstrap CI, the burnover rate, a score normalized so that random play is 0 and the best planner is 1 (Agarwal et al. 2021) with its CI, and the difference from direct attack with a CI paired by episode. A policy can be several training runs, pooled with `--checkpoint NAME='runs/*.best.pt'`: the bootstrap then resamples runs as well as episodes, so the CIs cover run-to-run variance. GPU/MPS training is not bitwise reproducible, so train several seeds and pool them. Checkpoints record the device they were trained on.

Baselines on the 40 held-out test seeds (2026-12-10):

| Track | Random | Direct attack | Min cut (MPC) |
|---|---|---|---|
| 1 dozer, 64² | 1.2, 90% burnovers | 71.6 [50.0, 94.8], 0% | 71.5, 0% |
| 3 crews, 64² | 0.8, 98% | 15.6 [13.1, 18.9], 2% | 15.6, 2% |
| 1 dozer, 96² | 1.1, 80% | 73.0 [46.5, 107.3], 0% | 73.0, 0% |

These checkpoints were trained before the spread fixes of PLAN §10 N8 (spread after changing conditions; long stencil moves through barriers) and the N7 burnover check, and re-scored on the current engine without retraining. Each policy is **one training run**, so its CIs cover only episode noise (N11: pool several seeds before quoting a policy). The residual policy was trained on the 1-dozer, 64² track only. Each cell is the IQM of ha saved [95% CI], normalized score in parentheses, and the burnover rate:

| Track | Direct attack | Old CNN, DAgger + PPO | ResNet, DAgger only | ResNet, DAgger + PPO |
|---|---|---|---|---|
| 1 dozer, 64² (trained) | 71.6 [50.0, 94.8] (1.00), 0% | 55.1 (0.76), 2% | 23.7 (0.32), 2% | **71.1** [48.5, 91.6] (0.99), 8% |
| 3 crews, 64² | 15.6 [13.1, 18.9] (1.00), 2% | 11.3 (0.71), 30% | 7.9 (0.48), 25% | **15.9** [13.8, 18.4] (1.02), 5% |
| 1 dozer, 96² (larger map) | 73.0 [46.5, 107.3] (1.00), 0% | 51.8 (0.71), 5% | 27.9 (0.37), 2% | **73.2** [56.0, 92.6] (1.00), 0% |

The ResNet policy matches direct attack within its CIs on all three tracks, but burns over more often than the planner it was cloned from; a retrain on the current engine is pending (N5, N11).

Both PPO runs were 1M steps from their DAgger start (lr 1e-4, entropy 0.003). The ResNet run
trains at about 700 steps/s on an M4 Pro, versus 370 for the old network.
