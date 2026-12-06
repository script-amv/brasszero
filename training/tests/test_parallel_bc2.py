# SPDX-License-Identifier: Apache-2.0
"""Stage B (Step 9) tests: brass-bc/2 cross-worker bit-identity (B2) and concurrent F1-F5."""
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

import pytest
import torch

from brass_rl.artifacts import capture_rng_states, load_update
from brass_rl.bc_current import fork_bc
from brass_rl.config import BC2Config, LeagueConfig, ModelConfig, PPOConfig, TrainConfig
from brass_rl.features import encode_observation
from brass_rl.league import League, Snapshot
from brass_rl.model import BrassPolicy
from brass_rl.parallel import WorkerPool
from brass_rl.rollout import collect_batch
from brass_rl.schema import ComponentData
from brass_rl.seeding import SeedStreams
from brass_rl.stability import update_candidate
from brass_rl.train import train
from test_ppo import tiny, toy_episodes  # noqa: F401
from test_stability import BC, eight
from test_train import assert_nested_equal

ROOT = Path(__file__).resolve().parents[2]


def _prime_models(model):
    critic = deepcopy(model)
    with torch.no_grad():
        critic.event_gru.bias_ih.add_(0.25)
    actor_adam = torch.optim.Adam(model.parameters(), lr=3e-4)
    critic_adam = torch.optim.Adam(critic.parameters(), lr=3e-4)
    return critic, actor_adam, critic_adam


def test_b2_bc2_update_candidate_bit_identical_across_w1_w2_w4_w8(tmp_path):
    """Test B2 (candidate): W=1 == W=2 == W=4 == W=8 bit-identical over 2 updates on real games."""
    torch.set_num_threads(1)
    torch.manual_seed(303)
    components = ComponentData.load()
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    base_actor = BrassPolicy(model_cfg, components.schema, components)
    snap_path = tmp_path / "initial.pt"
    torch.save(base_actor.state_dict(), snap_path)
    streams = SeedStreams(888)
    league = League(streams, Snapshot("initial", snap_path, 0, "initial"), LeagueConfig((0.5, 0.5, 0.0)))
    train_cfg = TrainConfig(model=model_cfg, games_per_update=4, concurrent_games=1)
    batch1 = collect_batch(base_actor, league, streams, 0, 4, 1, train_cfg)

    base_critic = deepcopy(base_actor)
    with torch.no_grad():
        base_critic.event_gru.bias_ih.add_(0.25)
    cfg = replace(BC, epochs=2, sequence_events=32, burn_in_events=8)

    # Run update 1 sequentially to obtain valid post-update-1 weights for collecting batch2.
    probe_actor = deepcopy(base_actor)
    probe_critic = deepcopy(base_critic)
    update_candidate(
        probe_actor, torch.optim.Adam(probe_actor.parameters(), lr=3e-4),
        probe_critic, torch.optim.Adam(probe_critic.parameters(), lr=3e-4),
        batch1, cfg, random.Random(42), batched=True, concurrent_critic=True,
    )
    batch2 = collect_batch(probe_actor, league, streams, 4, 4, 1, train_cfg)

    def run_for(workers: int):
        actor = deepcopy(base_actor)
        critic = deepcopy(base_critic)
        opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        copt = torch.optim.Adam(critic.parameters(), lr=3e-4)
        rng = random.Random(42)
        if workers == 1:
            r1 = update_candidate(
                actor, opt, critic, copt, batch1, cfg, rng,
                batched=True, concurrent_critic=True,
            )
            r2 = update_candidate(
                actor, opt, critic, copt, batch2, cfg, rng,
                batched=True, concurrent_critic=True,
            )
        else:
            with WorkerPool(workers, actor) as pool:
                t1, t2 = {}, {}
                r1 = update_candidate(
                    actor, opt, critic, copt, batch1, cfg, rng,
                    pool=pool, timings=t1, batched=True, concurrent_critic=True,
                )
                r2 = update_candidate(
                    actor, opt, critic, copt, batch2, cfg, rng,
                    pool=pool, timings=t2, batched=True, concurrent_critic=True,
                )
                assert not pool.arena_dir.exists()
                assert all(math.isfinite(v) and v >= 0.0 for v in t1.values())
                assert all(math.isfinite(v) and v >= 0.0 for v in t2.values())
        return r1, r2, actor.state_dict(), critic.state_dict(), opt.state_dict(), copt.state_dict(), rng.getstate()

    ref = run_for(1)
    for w in (2, 4, 8):
        got = run_for(w)
        assert got[0] == ref[0], f"update 1 metrics differ at W={w}"
        assert got[1] == ref[1], f"update 2 metrics differ at W={w}"
        assert_nested_equal(got[2], ref[2])
        assert_nested_equal(got[3], ref[3])
        assert_nested_equal(got[4], ref[4])
        assert_nested_equal(got[5], ref[5])
        assert got[6] == ref[6]


@pytest.mark.slow
def test_b2_end_to_end_train_bc2_w1_w2_w4_w8_and_verify(tmp_path, monkeypatch):
    """Test B2 + B3 end-to-end: 2 real brass-bc/2 updates at W=1,2,4,8 are bit-identical and verify."""
    monkeypatch.syspath_prepend(str(ROOT / "training/scripts/kaggle_control"))
    import owner
    from train_run import verify as verify_cloud

    torch.set_num_threads(1)
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    base_cfg = TrainConfig(
        model=model_cfg,
        ppo=PPOConfig(reward="score", critic_target="terminal", target_kl=0.05, epochs=4),
        league=LeagueConfig(),
        games_per_update=2,
        concurrent_games=1,
        updates=1,
        master_seed=9191,
    )
    src_replays = tmp_path / "src-replays"
    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(src_replays))
    src_run = tmp_path / "src-run"
    base_ckpt = train(base_cfg, src_run, max_updates=0).latest_checkpoint

    seed_state = tmp_path / "seed-state"
    fork_bc(base_ckpt, seed_state / "run", learner="brass-bc/2")
    (seed_state / "replays").mkdir(parents=True, exist_ok=True)
    bc2_cfg = TrainConfig.from_json(seed_state / "run/config.json")
    assert isinstance(bc2_cfg, BC2Config)

    outputs = {}
    for w in (1, 2, 4, 8):
        st = tmp_path / f"state-w{w}"
        shutil.copytree(seed_state, st)
        monkeypatch.setenv("BRASS_REPLAY_ROOT", str(st / "replays"))
        rep = train(bc2_cfg, st / "run", st / "run/latest", max_updates=2, workers=w)
        assert rep.completed_updates == 2
        loaded = load_update(rep.latest_checkpoint)
        meta = json.loads((rep.latest_checkpoint / "metadata.json").read_bytes())
        assert loaded.state.metrics[0]["runtime_workers"] == w
        outputs[w] = (st, loaded, meta, rep.choice_trace)

    ref_st, ref_loaded, ref_meta, ref_trace = outputs[1]
    for w in (2, 4, 8):
        st, loaded, meta, trace = outputs[w]
        assert meta["id"] == ref_meta["id"], f"policy_id differs at W={w}"
        assert trace == ref_trace, f"choice_trace differs at W={w}"
        assert_nested_equal(loaded.model.state_dict(), ref_loaded.model.state_dict())
        assert_nested_equal(loaded.critic_state, ref_loaded.critic_state)
        assert_nested_equal(loaded.optimizer_state, ref_loaded.optimizer_state)
        assert_nested_equal(loaded.critic_optimizer_state, ref_loaded.critic_optimizer_state)
        assert_nested_equal(loaded.state.controller_rng_states, ref_loaded.state.controller_rng_states)
        assert loaded.state.loss_priority == ref_loaded.state.loss_priority
        assert loaded.state.metrics[0]["ppo"] == ref_loaded.state.metrics[0]["ppo"]

    # Native verification & prefix check on the concurrent W=8 output.
    owner.validate_prefix(seed_state, outputs[8][0])
    summary = verify_cloud(outputs[8][0], native=True)
    assert summary["learner"] == "brass-bc/2"
    assert summary["update"] == 2
    assert summary["replay_count"] == 16


@pytest.mark.parametrize("phase,action,pattern", [
    ("actor_frag", "value_error", "rolled back.*injected actor_frag error"),
    ("actor_frag", "nan_grad", "rolled back.*non-finite"),
    ("critic_frag", "value_error", "rolled back.*injected critic_frag error"),
    ("critic_frag", "nan_grad", "rolled back.*non-finite"),
])
def test_f1_concurrent_bc2_exception_and_nan_grad_rollback(tiny, phase, action, pattern):
    """Test F1 under W=8 concurrent actor/critic mode: full rollback, pool stays alive & synced."""
    actor, components = tiny
    episodes = eight(actor, components)
    critic, opt, copt = _prime_models(actor)
    rng = random.Random(5)
    # Prime Adam moments before rollback test.
    update_candidate(
        actor, opt, critic, copt, episodes, replace(BC, epochs=1), rng,
        batched=True, concurrent_critic=True,
    )
    episodes = eight(actor, components)

    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()
    before_global = capture_rng_states()

    with WorkerPool(8, actor) as pool:
        target_wids = range(4, 8) if phase == "actor_frag" else range(4)
        for wid in target_wids:
            pool.set_fault(wid, phase, 2, action)
        with pytest.raises(ValueError, match=pattern):
            update_candidate(
                actor, opt, critic, copt, episodes, BC, rng,
                pool=pool, batched=True, concurrent_critic=True,
            )
        assert not pool.closed
        assert not pool.arena_dir.exists()
        for wid in target_wids:
            pool.set_fault(wid, phase, 2, None)
        # All 8 workers must still be synchronized and responsive after concurrent abort.
        assert len(pool.worker_info()) == 8

    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng
    assert_nested_equal(before_global, capture_rng_states())
    assert all(p.grad is None for m in (actor, critic) for p in m.parameters())


@pytest.mark.parametrize("phase", ["critic_frag", "actor_frag"])
def test_f2_concurrent_bc2_worker_crash_rolls_back_and_cleans_pool(tiny, phase):
    """Test F2 under W=8 concurrent mode: worker SIGKILL detected quickly, zero zombies, full rollback."""
    actor, components = tiny
    episodes = eight(actor, components)
    critic, opt, copt = _prime_models(actor)
    rng = random.Random(7)
    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()
    before_global = capture_rng_states()

    pool = WorkerPool(8, actor)
    tmp_dir = pool.tmp_dir
    pids = pool.worker_pids
    target_wids = range(4, 8) if phase == "actor_frag" else range(4)
    for wid in target_wids:
        pool.set_fault(wid, phase, 2, "exit_137")

    t0 = time.monotonic()
    with pytest.raises(ValueError, match="stability update rolled back"):
        update_candidate(
            actor, opt, critic, copt, episodes, BC, rng,
            pool=pool, batched=True, concurrent_critic=True,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 15.0

    assert pool.closed
    assert not tmp_dir.exists()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng
    assert_nested_equal(before_global, capture_rng_states())


def test_f3_concurrent_bc2_kl_early_stops_bit_identical(tiny):
    """Test F3 under W=8 concurrent mode: representative_kl and full_epoch_kl match W=1 bit-for-bit."""
    # 1. representative_kl
    actor_seq, components = tiny
    episodes = eight(actor_seq, components)
    critic_seq, opt_seq, copt_seq = _prime_models(actor_seq)
    actor_par = deepcopy(actor_seq)
    critic_par = deepcopy(critic_seq)
    opt_par = torch.optim.Adam(actor_par.parameters(), lr=3e-4)
    copt_par = torch.optim.Adam(critic_par.parameters(), lr=3e-4)

    cfg = replace(BC, target_kl=1e-9)
    rng_seq = random.Random(11)
    rng_par = random.Random(11)
    res_seq = update_candidate(
        actor_seq, opt_seq, critic_seq, copt_seq, episodes, cfg, rng_seq,
        batched=True, concurrent_critic=True,
    )
    with WorkerPool(8, actor_par) as pool:
        res_par = update_candidate(
            actor_par, opt_par, critic_par, copt_par, episodes, cfg, rng_par,
            pool=pool, batched=True, concurrent_critic=True,
        )

    assert res_seq["actor_stop_reason"] == "representative_kl"
    assert res_seq["actor_steps"] == 1
    assert res_seq["critic_steps"] > 0
    assert res_par == res_seq
    assert_nested_equal(actor_par.state_dict(), actor_seq.state_dict())
    assert_nested_equal(critic_par.state_dict(), critic_seq.state_dict())
    assert_nested_equal(opt_par.state_dict(), opt_seq.state_dict())
    assert_nested_equal(copt_par.state_dict(), copt_seq.state_dict())
    assert rng_par.getstate() == rng_seq.getstate()

    # 2. full_epoch_kl
    actor2_seq = deepcopy(actor_seq)
    weight = actor2_seq.candidate_score[-1].weight
    original = weight.detach().clone()
    with torch.no_grad():
        weight.zero_()
        for p in actor2_seq.event_gru.parameters():
            p.zero_()
    template = toy_episodes(actor2_seq, components)[0]
    episodes2 = []
    for game in range(8):
        d = template.decisions[0]
        decisions = tuple(
            replace(d, game_id=game, ply=ply, index=int(ply != int(game >= 4))) for ply in (0, 1)
        )
        episodes2.append(replace(template, game_id=game, decisions=decisions))
    obs = encode_observation(template.decisions[0].observation, components)
    with torch.no_grad():
        weight.copy_(original)
        logits = actor2_seq([obs], actor2_seq.initial_memory(1, actor2_seq.device)).logits
        shifted = original * (math.log(5 / 3) / (logits[0] - logits[1]).item())
        weight.zero_()

    critic2_seq = deepcopy(actor2_seq)
    actor2_par = deepcopy(actor2_seq)
    critic2_par = deepcopy(critic2_seq)

    class ShiftActor(torch.optim.Adam):
        def __init__(self, target_actor):
            super().__init__(target_actor.parameters())
            self._w = target_actor.candidate_score[-1].weight

        def step(self):
            with torch.no_grad():
                self._w.copy_(shifted)

    cfg2 = replace(BC, sequence_events=1, burn_in_events=0)
    rng2_seq = random.Random(13)
    rng2_par = random.Random(13)
    res2_seq = update_candidate(
        actor2_seq, ShiftActor(actor2_seq), critic2_seq, torch.optim.Adam(critic2_seq.parameters()),
        episodes2, cfg2, rng2_seq, batched=True, concurrent_critic=True,
    )
    with WorkerPool(8, actor2_par) as pool:
        res2_par = update_candidate(
            actor2_par, ShiftActor(actor2_par), critic2_par, torch.optim.Adam(critic2_par.parameters()),
            episodes2, cfg2, rng2_par, pool=pool, batched=True, concurrent_critic=True,
        )
    assert res2_seq["actor_stop_reason"] == "full_epoch_kl"
    assert res2_par == res2_seq
    assert_nested_equal(actor2_par.state_dict(), actor2_seq.state_dict())
    assert_nested_equal(critic2_par.state_dict(), critic2_seq.state_dict())
    assert rng2_par.getstate() == rng2_seq.getstate()


def test_f4_concurrent_bc2_reconstruct_error_rolls_back(tiny):
    """Test F4 under W=8 brass-bc/2: reconstruct error > 1e-5 aborts before any optimizer step."""
    actor, components = tiny
    episodes = eight(actor, components)
    bad_d = replace(episodes[0].decisions[0], old_log_prob=episodes[0].decisions[0].old_log_prob + 2e-5)
    episodes[0] = replace(episodes[0], decisions=(bad_d,) + episodes[0].decisions[1:])

    critic, opt, copt = _prime_models(actor)
    rng = random.Random(17)
    before_states = deepcopy([obj.state_dict() for obj in (actor, opt, critic, copt)])
    before_rng = rng.getstate()

    with WorkerPool(8, actor) as pool:
        with pytest.raises(ValueError, match="rolled back.*reconstruction error"):
            update_candidate(
                actor, opt, critic, copt, episodes, BC, rng,
                pool=pool, batched=True, concurrent_critic=True,
            )
        assert not pool.closed
        assert not pool.arena_dir.exists()

    assert_nested_equal(before_states, [obj.state_dict() for obj in (actor, opt, critic, copt)])
    assert rng.getstate() == before_rng


def test_f5_concurrent_bc2_graceful_sigterm_commits_and_exits_cleanly(tmp_path):
    """Test F5 under W=8 brass-bc/2: SIGTERM to process group commits in-flight update with 0 orphans."""
    replays = tmp_path / "replays"
    run_dir = tmp_path / "run"
    marker = tmp_path / "pool_info.json"
    script = f"""
import json, os
from pathlib import Path
import brass_rl.parallel as par
from brass_rl.bc_current import fork_bc
from brass_rl.config import LeagueConfig, ModelConfig, PPOConfig, TrainConfig
from brass_rl.train import StopFlag, train
from brass_rl.__main__ import _graceful_signals

orig_init = par.WorkerPool.__init__
def tracked_init(self, *args, **kwargs):
    orig_init(self, *args, **kwargs)
    Path({str(marker)!r}).write_text(json.dumps({{"tmp_dir": str(self.tmp_dir), "pids": list(self.worker_pids)}}))
par.WorkerPool.__init__ = tracked_init

src_cfg = TrainConfig(
    model=ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1),
    ppo=PPOConfig(reward="score", critic_target="terminal", target_kl=0.05, epochs=4),
    league=LeagueConfig(),
    games_per_update=2, concurrent_games=1, updates=1, master_seed=6060,
)
src_ckpt = train(src_cfg, Path({str(tmp_path / "src")!r}), max_updates=0).latest_checkpoint
fork_bc(src_ckpt, Path({str(run_dir)!r}), learner="brass-bc/2")
bc2_cfg = TrainConfig.from_json(Path({str(run_dir / "config.json")!r}))

stop = StopFlag()
with _graceful_signals(stop):
    rep = train(bc2_cfg, Path({str(run_dir)!r}), Path({str(run_dir / "latest")!r}),
                max_updates=20, stop_requested=stop, workers=8)
Path({str(tmp_path / "report.json")!r}).write_text(
    json.dumps({{"completed_updates": rep.completed_updates, "stop_reason": rep.stop_reason}})
)
"""
    env = dict(
        os.environ,
        BRASS_REPLAY_ROOT=str(replays),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("engine/tools", "training", "players/search")),
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 60.0
    while not marker.exists() and time.monotonic() < deadline:
        assert proc.poll() is None, f"child exited early: {proc.stderr.read()}"
        time.sleep(0.1)
    assert marker.exists(), "WorkerPool(8) never started"
    info = json.loads(marker.read_text())
    assert len(info["pids"]) == 8
    # Give update 1 a moment to enter collection/PPO, then SIGTERM the entire process group.
    time.sleep(0.5)
    os.killpg(proc.pid, signal.SIGTERM)
    stdout, stderr = proc.communicate(timeout=120.0)
    assert proc.returncode == 0, f"stderr:\n{stderr}\nstdout:\n{stdout}"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["completed_updates"] >= 1
    assert report["stop_reason"] == "stop_requested"
    assert not Path(info["tmp_dir"]).exists()
    for pid in info["pids"]:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
