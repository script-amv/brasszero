# SPDX-License-Identifier: Apache-2.0
"""Bit-identity and failure-injection tests for parallel stability.update_candidate."""
from copy import deepcopy
from dataclasses import replace
import math
import os
from pathlib import Path
import random

import pytest
import torch

from brass_rl.artifacts import capture_rng_states
from brass_rl.config import LeagueConfig, ModelConfig, TrainConfig
from brass_rl.features import encode_observation
from brass_rl.league import League, Snapshot
from brass_rl.model import BrassPolicy
from brass_rl.parallel import WorkerPool
from brass_rl.rollout import collect_batch
from brass_rl.schema import ComponentData
from brass_rl.seeding import SeedStreams
from brass_rl.stability import update_candidate
from test_ppo import tiny, toy_episodes  # noqa: F401
from test_stability import BC, eight
from test_train import assert_nested_equal


def _prime_models(model):
    critic = deepcopy(model)
    with torch.no_grad():
        critic.event_gru.bias_ih.add_(0.25)
    actor_adam = torch.optim.Adam(model.parameters(), lr=3e-4)
    critic_adam = torch.optim.Adam(critic.parameters(), lr=3e-4)
    return critic, actor_adam, critic_adam


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_update_candidate_bit_identical_on_eight_games(tiny, workers):
    actor_seq, components = tiny
    episodes = eight(actor_seq, components)
    critic_seq, opt_seq, copt_seq = _prime_models(actor_seq)

    actor_par = deepcopy(actor_seq)
    critic_par = deepcopy(critic_seq)
    opt_par = torch.optim.Adam(actor_par.parameters(), lr=3e-4)
    copt_par = torch.optim.Adam(critic_par.parameters(), lr=3e-4)

    rng_seq = random.Random(42)
    rng_par = random.Random(42)

    res_seq = update_candidate(actor_seq, opt_seq, critic_seq, copt_seq, episodes, BC, rng_seq)
    timings_par = {}
    with WorkerPool(workers, actor_par) as pool:
        res_par = update_candidate(
            actor_par, opt_par, critic_par, copt_par, episodes, BC, rng_par, pool=pool, timings=timings_par
        )

    assert res_par == res_seq
    assert_nested_equal(actor_par.state_dict(), actor_seq.state_dict())
    assert_nested_equal(critic_par.state_dict(), critic_seq.state_dict())
    assert_nested_equal(opt_par.state_dict(), opt_seq.state_dict())
    assert_nested_equal(copt_par.state_dict(), copt_seq.state_dict())
    assert rng_par.getstate() == rng_seq.getstate()
    assert all(math.isfinite(v) and v >= 0.0 for v in timings_par.values())
    assert timings_par["ppo_ipc_sync"] > 0.0


def test_parallel_update_candidate_bit_identical_on_real_brass_games(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(202)
    components = ComponentData.load()
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    actor_seq = BrassPolicy(model_cfg, components.schema, components)
    snap_path = tmp_path / "initial.pt"
    torch.save(actor_seq.state_dict(), snap_path)
    streams = SeedStreams(777)
    league = League(streams, Snapshot("initial", snap_path, 0, "initial"), LeagueConfig((1.0, 0.0, 0.0)))
    train_cfg = TrainConfig(model=model_cfg, games_per_update=2, concurrent_games=1)
    episodes = collect_batch(actor_seq, league, streams, 0, 2, 1, train_cfg)

    critic_seq, opt_seq, copt_seq = _prime_models(actor_seq)
    actor_par = deepcopy(actor_seq)
    critic_par = deepcopy(critic_seq)
    opt_par = torch.optim.Adam(actor_par.parameters(), lr=3e-4)
    copt_par = torch.optim.Adam(critic_par.parameters(), lr=3e-4)

    cfg = replace(BC, epochs=2, sequence_events=32, burn_in_events=8)
    rng_seq = random.Random(19)
    rng_par = random.Random(19)

    res_seq = update_candidate(actor_seq, opt_seq, critic_seq, copt_seq, episodes, cfg, rng_seq)
    with WorkerPool(2, actor_par) as pool:
        res_par = update_candidate(actor_par, opt_par, critic_par, copt_par, episodes, cfg, rng_par, pool=pool)
        assert not pool.arena_dir.exists()

    assert res_par == res_seq
    assert_nested_equal(actor_par.state_dict(), actor_seq.state_dict())
    assert_nested_equal(critic_par.state_dict(), critic_seq.state_dict())
    assert_nested_equal(opt_par.state_dict(), opt_seq.state_dict())
    assert_nested_equal(copt_par.state_dict(), copt_seq.state_dict())
    assert rng_par.getstate() == rng_seq.getstate()


@pytest.mark.parametrize("phase,action,pattern", [
    ("actor_frag", "value_error", "rolled back.*injected actor_frag error"),
    ("actor_frag", "nan_grad", "rolled back.*non-finite"),
    ("critic_frag", "value_error", "rolled back.*injected critic_frag error"),
    ("critic_frag", "nan_grad", "rolled back.*non-finite"),
])
def test_f1_worker_exception_and_nan_grad_rollback(tiny, phase, action, pattern):
    actor, components = tiny
    episodes = eight(actor, components)
    critic, opt, copt = _prime_models(actor)
    rng = random.Random(5)
    # Run one clean step first so Adam moments are populated before rollback test.
    update_candidate(actor, opt, critic, copt, episodes, replace(BC, epochs=1), rng)
    episodes = eight(actor, components)

    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()
    before_global = capture_rng_states()

    with WorkerPool(2, actor) as pool:
        for wid in range(2):
            pool.set_fault(wid, phase, 2, action)
        with pytest.raises(ValueError, match=pattern):
            update_candidate(actor, opt, critic, copt, episodes, BC, rng, pool=pool)
        assert not pool.closed
        assert not pool.arena_dir.exists()
        # Clear faults and verify pool is still healthy.
        for wid in range(2):
            pool.set_fault(wid, phase, 2, None)
        assert len(pool.worker_info()) == 2

    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng
    assert_nested_equal(before_global, capture_rng_states())
    assert all(p.grad is None for m in (actor, critic) for p in m.parameters())


def test_f2_worker_crash_in_critic_group_rolls_back_and_cleans_pool(tiny):
    actor, components = tiny
    episodes = eight(actor, components)
    critic, opt, copt = _prime_models(actor)
    rng = random.Random(7)
    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()
    before_global = capture_rng_states()

    pool = WorkerPool(2, actor)
    tmp_dir = pool.tmp_dir
    pids = pool.worker_pids
    for wid in range(2):
        pool.set_fault(wid, "critic_frag", 2, "exit_137")

    with pytest.raises(ValueError, match="stability update rolled back"):
        update_candidate(actor, opt, critic, copt, episodes, BC, rng, pool=pool)

    assert pool.closed
    assert not tmp_dir.exists()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng
    assert_nested_equal(before_global, capture_rng_states())


def test_f3_kl_early_stops_bit_identical(tiny):
    actor_seq, components = tiny
    episodes = eight(actor_seq, components)
    critic_seq, opt_seq, copt_seq = _prime_models(actor_seq)
    actor_par = deepcopy(actor_seq)
    critic_par = deepcopy(critic_seq)
    opt_par = torch.optim.Adam(actor_par.parameters(), lr=3e-4)
    copt_par = torch.optim.Adam(critic_par.parameters(), lr=3e-4)

    # Very tight target_kl forces representative_kl stop on step 1.
    cfg = replace(BC, target_kl=1e-9)
    rng_seq = random.Random(11)
    rng_par = random.Random(11)
    res_seq = update_candidate(actor_seq, opt_seq, critic_seq, copt_seq, episodes, cfg, rng_seq)
    with WorkerPool(2, actor_par) as pool:
        res_par = update_candidate(actor_par, opt_par, critic_par, copt_par, episodes, cfg, rng_par, pool=pool)

    assert res_seq["actor_stop_reason"] == "representative_kl"
    assert res_seq["actor_steps"] == 1
    assert res_par == res_seq
    assert_nested_equal(actor_par.state_dict(), actor_seq.state_dict())
    assert_nested_equal(critic_par.state_dict(), critic_seq.state_dict())
    assert rng_par.getstate() == rng_seq.getstate()


def test_f3_full_epoch_kl_stop_bit_identical(tiny):
    actor_seq, components = tiny
    weight = actor_seq.candidate_score[-1].weight
    original = weight.detach().clone()
    with torch.no_grad():
        weight.zero_()
        for p in actor_seq.event_gru.parameters():
            p.zero_()
    template = toy_episodes(actor_seq, components)[0]
    episodes = []
    for game in range(8):
        d = template.decisions[0]
        decisions = tuple(
            replace(d, game_id=game, ply=ply, index=int(ply != int(game >= 4))) for ply in (0, 1)
        )
        episodes.append(replace(template, game_id=game, decisions=decisions))
    obs = encode_observation(template.decisions[0].observation, components)
    with torch.no_grad():
        weight.copy_(original)
        logits = actor_seq([obs], actor_seq.initial_memory(1, actor_seq.device)).logits
        shifted = original * (math.log(5 / 3) / (logits[0] - logits[1]).item())
        weight.zero_()

    critic_seq = deepcopy(actor_seq)
    actor_par = deepcopy(actor_seq)
    critic_par = deepcopy(critic_seq)

    class ShiftActor(torch.optim.Adam):
        def __init__(self, target_actor):
            super().__init__(target_actor.parameters())
            self._w = target_actor.candidate_score[-1].weight

        def step(self):
            with torch.no_grad():
                self._w.copy_(shifted)

    cfg = replace(BC, sequence_events=1, burn_in_events=0)
    rng_seq = random.Random(13)
    rng_par = random.Random(13)
    res_seq = update_candidate(
        actor_seq, ShiftActor(actor_seq), critic_seq, torch.optim.Adam(critic_seq.parameters()),
        episodes, cfg, rng_seq,
    )
    with WorkerPool(2, actor_par) as pool:
        res_par = update_candidate(
            actor_par, ShiftActor(actor_par), critic_par, torch.optim.Adam(critic_par.parameters()),
            episodes, cfg, rng_par, pool=pool,
        )
    assert res_seq["actor_stop_reason"] == "full_epoch_kl"
    assert res_par == res_seq
    assert_nested_equal(actor_par.state_dict(), actor_seq.state_dict())
    assert_nested_equal(critic_par.state_dict(), critic_seq.state_dict())
    assert rng_par.getstate() == rng_seq.getstate()


def test_f4_reconstruct_error_exceeds_threshold_rolls_back(tiny):
    actor, components = tiny
    episodes = eight(actor, components)
    d0 = episodes[0].decisions[0]
    episodes[0] = replace(episodes[0], decisions=(replace(d0, old_log_prob=d0.old_log_prob + 2e-5),))
    critic, opt, copt = _prime_models(actor)
    rng = random.Random(13)
    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()

    with WorkerPool(2, actor) as pool:
        with pytest.raises(ValueError, match="rolled back.*reconstruction error"):
            update_candidate(actor, opt, critic, copt, episodes, BC, rng, pool=pool)
        assert not pool.closed

    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng
    assert not opt.state and not copt.state


def test_f7_workers_one_creates_no_worker_pool_or_processes(tmp_path, monkeypatch):
    import multiprocessing
    import brass_rl.parallel as parallel_mod
    import brass_rl.train as train_mod
    from test_train import tiny_collection, tiny_config

    monkeypatch.delenv("BRASS_WORKERS", raising=False)
    monkeypatch.setattr(train_mod, "collect_batch", tiny_collection)
    monkeypatch.setattr(train_mod, "retain_training_replays", lambda *a: ())

    def forbid(*a, **kw):
        raise AssertionError("workers=1 must never create WorkerPool or subprocesses")

    monkeypatch.setattr(parallel_mod, "WorkerPool", forbid)
    monkeypatch.setattr(multiprocessing, "Process", forbid)
    monkeypatch.setattr(multiprocessing, "get_context", forbid)

    report = train_mod.train(tiny_config(), tmp_path / "run", max_updates=2, workers=1)
    assert report.completed_updates == 2


@pytest.mark.slow
def test_a4_multi_update_bc_trajectory_bit_identical_and_verifies(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from pathlib import Path
    from brass_rl.artifacts import load_update
    from brass_rl.bc_current import fork_bc
    from brass_rl.config import EvalConfig, PPOConfig
    from brass_rl.train import train

    # Build a small base checkpoint with BC PPO settings and fork into brass-bc/1.
    base_cfg = TrainConfig(
        model=ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1),
        ppo=PPOConfig(reward="score", critic_target="terminal", target_kl=0.05),
        eval=EvalConfig(interval_updates=0),
        games_per_update=2,
        concurrent_games=1,
        updates=1,
        master_seed=0xABCDEF1234567890,
    )
    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(tmp_path / "base-replays"))
    base = train(base_cfg, tmp_path / "base", max_updates=1, workers=1)

    # Fork two identical brass-bc/1 runs from the same base checkpoint, then compare W=1 vs W=2 across 3 updates.
    # Use a shared tiny 8-game config fork (BCConfig uses games_per_update=8).
    def run_bc(label, workers):
        root = tmp_path / label
        run_dir = root / "run"
        replays = root / "replays"
        monkeypatch.setenv("BRASS_REPLAY_ROOT", str(replays))
        fork_bc(base.latest_checkpoint, run_dir, experimental=True, learner='brass-bc/1')
        cfg = TrainConfig.from_json(run_dir / "config.json")
        # Override to 1 epoch for fast CI while still running full 8-game collection + full update_candidate.
        report = train(cfg, run_dir, resume=run_dir / "latest", max_updates=4, workers=workers)
        return root, run_dir, report

    # Note: fork_bc writes config.json with 4 epochs and 8 games/update; with tiny model (e=4),
    # 3 updates * 8 games runs in ~20-30s on 2 cores.
    root1, run1, rep1 = run_bc("bc-w1", 1)
    root2, run2, rep2 = run_bc("bc-w2", 2)

    assert rep1.completed_updates == rep2.completed_updates == 4
    assert rep1.next_game_id == rep2.next_game_id
    assert rep1.choice_trace == rep2.choice_trace
    assert (run1 / "config.json").read_bytes() == (run2 / "config.json").read_bytes()

    # Exact bit-identity on final actor, critic, both Adams, shuffle RNG, and policy SHA-256.
    l1 = load_update(rep1.latest_checkpoint, for_training=True)
    l2 = load_update(rep2.latest_checkpoint, for_training=True)
    assert json.loads((rep1.latest_checkpoint / "metadata.json").read_text())["id"] == (
        json.loads((rep2.latest_checkpoint / "metadata.json").read_text())["id"]
    )
    assert hashlib.sha256((rep1.latest_checkpoint / "policy.pt").read_bytes()).hexdigest() == (
        hashlib.sha256((rep2.latest_checkpoint / "policy.pt").read_bytes()).hexdigest()
    )
    assert_nested_equal(l1.model.state_dict(), l2.model.state_dict())
    assert_nested_equal(l1.critic_state, l2.critic_state)
    assert_nested_equal(l1.optimizer_state, l2.optimizer_state)
    assert_nested_equal(l1.critic_optimizer_state, l2.critic_optimizer_state)
    assert_nested_equal(l1.state.controller_rng_states, l2.state.controller_rng_states)
    assert l1.state.loss_priority == l2.state.loss_priority

    # Verify metrics (excluding timings_seconds and runtime_workers).
    rows1 = [json.loads(line) for line in (run1 / "metrics.jsonl").read_text().splitlines()]
    rows2 = [json.loads(line) for line in (run2 / "metrics.jsonl").read_text().splitlines()]
    assert [r["runtime_workers"] for r in rows1] == [1, 1, 1]
    assert [r["runtime_workers"] for r in rows2] == [2, 2, 2]
    assert [{k: v for k, v in r.items() if k not in ("timings_seconds", "runtime_workers")} for r in rows1] == (
        [{k: v for k, v in r.items() if k not in ("timings_seconds", "runtime_workers")} for r in rows2]
    )

    # Run train_run.verify on the parallel run output!
    kc_dir = str(Path(__file__).resolve().parents[1] / "scripts" / "kaggle_control")
    if kc_dir not in sys.path:
        sys.path.insert(0, kc_dir)
    import train_run
    verified = train_run.verify(root2, native=True)
    assert verified["update"] == 4
    assert verified["replay_count"] == 24


def test_a4_fast_multi_update_candidate_bit_identical(tmp_path, monkeypatch):
    import hashlib
    import json
    from brass_rl.artifacts import load_update
    from brass_rl.config import EvalConfig, PPOConfig
    from brass_rl.stability_run import fork_stability
    import brass_rl.train as train_mod
    from test_train import tiny_collection

    monkeypatch.setattr(train_mod, "collect_batch", lambda *a, **kw: tiny_collection(*a[:7]))
    monkeypatch.setattr(train_mod, "retain_training_replays", lambda *a: ())
    base_cfg = TrainConfig(
        model=ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1),
        ppo=PPOConfig(gamma=1.0, gae_lambda=0.95, epochs=4, target_kl=0.03, reward="score", critic_target="terminal"),
        league=LeagueConfig((1.0, 0.0, 0.0), snapshot_interval_updates=1, holdout_update=1),
        eval=EvalConfig(interval_updates=0),
        games_per_update=2,
        concurrent_games=1,
        updates=1,
        master_seed=0x13579BDF2468ACE0,
    )
    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(tmp_path / "base-replays"))
    base = train_mod.train(base_cfg, tmp_path / "base", max_updates=1, workers=1)

    def run_arm(label, workers):
        run_dir = tmp_path / label / "run"
        monkeypatch.setenv("BRASS_REPLAY_ROOT", str(tmp_path / label / "replays"))
        fork_stability(base.latest_checkpoint, run_dir, candidate=True)
        cfg = TrainConfig.from_json(run_dir / "config.json")
        rep = train_mod._train(cfg, run_dir, run_dir / "latest", max_updates=4,
                               stability_arm="candidate", workers=workers)
        return run_dir, rep

    run1, rep1 = run_arm("w1", 1)
    run2, rep2 = run_arm("w2", 2)

    assert rep1.completed_updates == rep2.completed_updates == 4
    assert rep1.choice_trace == rep2.choice_trace
    assert (run1 / "config.json").read_bytes() == (run2 / "config.json").read_bytes()
    assert hashlib.sha256((rep1.latest_checkpoint / "policy.pt").read_bytes()).hexdigest() == (
        hashlib.sha256((rep2.latest_checkpoint / "policy.pt").read_bytes()).hexdigest()
    )
    l1 = load_update(rep1.latest_checkpoint, for_training=True)
    l2 = load_update(rep2.latest_checkpoint, for_training=True)
    assert_nested_equal(l1.model.state_dict(), l2.model.state_dict())
    assert_nested_equal(l1.critic_state, l2.critic_state)
    assert_nested_equal(l1.optimizer_state, l2.optimizer_state)
    assert_nested_equal(l1.critic_optimizer_state, l2.critic_optimizer_state)
    assert_nested_equal(l1.state.controller_rng_states, l2.state.controller_rng_states)
    rows1 = [json.loads(line) for line in (run1 / "metrics.jsonl").read_text().splitlines()]
    rows2 = [json.loads(line) for line in (run2 / "metrics.jsonl").read_text().splitlines()]
    assert [r["runtime_workers"] for r in rows1] == [1, 1, 1]
    assert [r["runtime_workers"] for r in rows2] == [2, 2, 2]
    assert [{k: v for k, v in r.items() if k not in ("timings_seconds", "runtime_workers")} for r in rows1] == (
        [{k: v for k, v in r.items() if k not in ("timings_seconds", "runtime_workers")} for r in rows2]
    )


def test_f5_graceful_sigterm_commits_parallel_update_and_exits_cleanly(tmp_path):
    import json
    import signal
    import subprocess
    import sys
    import time

    marker = tmp_path / "in_update.json"
    summary_file = tmp_path / "summary.json"
    script = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "from brass_rl.__main__ import _graceful_signals\n"
        "from brass_rl.config import EvalConfig, LeagueConfig, ModelConfig, PPOConfig, TrainConfig\n"
        "from brass_rl.parallel import WorkerPool\n"
        "from brass_rl.stability_run import fork_stability\n"
        "import brass_rl.train as train_mod\n"
        "from test_train import tiny_collection\n"
        f"root = Path({str(tmp_path)!r})\n"
        "train_mod.retain_training_replays = lambda *a: ()\n"
        "os.environ['BRASS_REPLAY_ROOT'] = str(root / 'base-replays')\n"
        "train_mod.collect_batch = lambda *a, **kw: tiny_collection(*a[:7])\n"
        "cfg = TrainConfig(model=ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1), "
        "ppo=PPOConfig(gamma=1.0, gae_lambda=0.95, epochs=4, target_kl=0.03, reward='score', critic_target='terminal'), "
        "league=LeagueConfig((1.0, 0.0, 0.0), snapshot_interval_updates=1, holdout_update=1), "
        "eval=EvalConfig(interval_updates=0), games_per_update=2, concurrent_games=1, updates=1, master_seed=12345)\n"
        "base = train_mod.train(cfg, root / 'base', max_updates=1, workers=1)\n"
        "os.environ['BRASS_REPLAY_ROOT'] = str(root / 'replays')\n"
        "fork_stability(base.latest_checkpoint, root / 'run', candidate=True)\n"
        "cand_cfg = TrainConfig.from_json(root / 'run' / 'config.json')\n"
        "pool_info = {}\n"
        "def slow_collect(*a, **kw):\n"
        "    pool = kw.get('pool')\n"
        "    if pool is not None and not pool_info:\n"
        "        pool_info['pids'] = list(pool.worker_pids)\n"
        "        pool_info['tmp'] = str(pool.tmp_dir)\n"
        f"        Path({str(marker)!r}).write_text(json.dumps(pool_info))\n"
        "        time.sleep(0.8)\n"
        "    return tiny_collection(*a[:7])\n"
        "train_mod.collect_batch = slow_collect\n"
        "stop = train_mod.StopFlag()\n"
        "with _graceful_signals(stop):\n"
        "    rep = train_mod._train(cand_cfg, root / 'run', root / 'run' / 'latest', max_updates=10, "
        "stop_requested=stop, stability_arm='candidate', workers=2)\n"
        f"Path({str(summary_file)!r}).write_text(json.dumps({{'stop_reason': rep.stop_reason, 'completed_updates': rep.completed_updates}}))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not marker.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"process exited early: {proc.stderr.read()}"
            time.sleep(0.05)
        assert marker.exists(), "process never entered parallel update"
        info = json.loads(marker.read_text())
        # Send SIGTERM to the entire process group (coordinator + all workers).
        os.killpg(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=60.0)
        assert proc.returncode == 0, err
        summary = json.loads(summary_file.read_text())
        assert summary["stop_reason"] == "stop_requested"
        assert summary["completed_updates"] == 2
        assert not Path(info["tmp"]).exists()
        for pid in info["pids"]:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5.0)

