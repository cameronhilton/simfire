"""PPO trainer smoke test: a few updates on CPU, a checkpoint round trip, valid actions."""

import numpy as np
from simfire.rl import FireTask, TaskConfig, evaluate
from simfire.rl.ppo import WINDOW, PPOConfig, PPOPolicy, egocentric, save, train


def test_egocentric_view_is_centered_and_marks_the_outside():
    task = FireTask(TaskConfig(size=32))
    task.reset(seed=0)
    task.positions[0] = (0, 0)
    view = egocentric(task, 0)
    r = WINDOW // 2
    assert view.shape == (FireTask.N_CHANNELS + 1, WINDOW, WINDOW)
    assert view[5, r, r] == 1.0  # the resource is at the center
    assert view[-1, r - 1, r] == 1.0 and view[-1, r, r] == 0.0  # north of row 0 is outside


def test_train_save_load_and_act(tmp_path):
    cfg = TaskConfig(size=32)
    net, history = train(
        cfg, PPOConfig(total_steps=512, n_envs=4, rollout=64, device="cpu"), log=None
    )
    assert len(history) == 2 and np.isfinite(history[-1]["value_loss"])
    path = tmp_path / "p.pt"
    save(net, path, cfg, history)
    policy = PPOPolicy.load(path)
    results = evaluate(policy, cfg, seeds=range(2), max_steps=20)
    assert len(results) == 2
    task = FireTask(cfg)
    task.reset(seed=3)
    a = policy.act(task)
    assert a.shape == (1, 2) and 0 <= a[0, 0] < 9 and a[0, 1] in (0, 1)


def test_behavior_cloning_and_dagger_learn_the_expert():
    from simfire.rl import PerimeterPolicy
    from simfire.rl.ppo import behavior_clone, collect_demos, dagger

    cfg = TaskConfig(size=32, horizon_minutes=120)
    demos = collect_demos(PerimeterPolicy(), cfg, 3, seed=1)
    assert demos.views.dtype == np.uint8 and len(demos) > 20
    assert demos.ret.shape == demos.move.shape
    net = behavior_clone(demos, epochs=30, batch=32, device="cpu", log=None)
    policy = PPOPolicy(net)
    # It reproduces most of the expert's own actions on the training states.
    task = FireTask(cfg)
    task.reset(seed=1)
    import torch

    with torch.no_grad():
        move, dig, _ = net(
            torch.from_numpy(demos.views).float() / 255, torch.from_numpy(demos.wind)
        )
    agree = ((move.argmax(1).numpy() == demos.move) & (dig.argmax(1).numpy() == demos.dig)).mean()
    assert agree > 0.8, agree
    assert policy.act(task).shape == (1, 2)
    # One DAgger round runs end to end and grows the dataset.
    net = dagger(
        PerimeterPolicy(),
        cfg,
        demo_episodes=2,
        rounds=1,
        episodes_per_round=1,
        epochs=2,
        device="cpu",
        log=None,
    )
    assert isinstance(net, torch.nn.Module)
