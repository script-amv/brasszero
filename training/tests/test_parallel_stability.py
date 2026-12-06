# SPDX-License-Identifier: Apache-2.0
"""Bit-identity and failure-injection tests for parallel stability.update_candidate."""
from copy import deepcopy
from dataclasses import replace
import math
import os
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
