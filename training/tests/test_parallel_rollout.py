# SPDX-License-Identifier: Apache-2.0
"""Bit-identity and failure-injection tests for parallel rollout.collect_batch."""
import os
import pytest
import torch

from brass_ai.replay_archive import Archive
from brass_rl.config import LeagueConfig, ModelConfig, TrainConfig
from brass_rl.league import League, Snapshot
from brass_rl.model import BrassPolicy
from brass_rl.parallel import WorkerPool
from brass_rl.rollout import collect_batch
from brass_rl.schema import ComponentData
from brass_rl.seeding import SeedStreams


def _canonical_record(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in ("created_at", "writer_pid")}


def _assert_episodes_bit_identical(a, b):
    assert len(a) == len(b)
    for ep_a, ep_b in zip(a, b):
        assert ep_a.game_id == ep_b.game_id
        assert ep_a.initial_public_json == ep_b.initial_public_json
        assert ep_a.events == ep_b.events
        assert ep_a.lineup == ep_b.lineup
        assert ep_a.result == ep_b.result
        assert ep_a.replay_id == ep_b.replay_id
        assert set(ep_a.boundary_states) == set(ep_b.boundary_states)
        for seat in ep_a.boundary_states:
            sa, sb = ep_a.boundary_states[seat], ep_b.boundary_states[seat]
            assert len(sa) == len(sb)
            for ta, tb in zip(sa, sb):
                assert torch.equal(ta, tb)
        assert len(ep_a.decisions) == len(ep_b.decisions)
        for da, db in zip(ep_a.decisions, ep_b.decisions):
            assert da.game_id == db.game_id
            assert da.ply == db.ply
            assert da.seat == db.seat
            assert da.index == db.index
            assert da.old_log_prob == db.old_log_prob
            assert da.old_values == db.old_values
            assert da.observation.to_json() == db.observation.to_json()


@pytest.mark.parametrize("workers", [2, 4])
def test_a2_parallel_collect_batch_bit_identical_and_replays_match(tmp_path, monkeypatch, workers):
    torch.set_num_threads(1)
    torch.manual_seed(303)
    components = ComponentData.load()
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    model = BrassPolicy(model_cfg, components.schema, components)
    snap_path = tmp_path / "initial.pt"
    torch.save(model.state_dict(), snap_path)
    # Shift current weights slightly so frozen != current is exercised too.
    with torch.no_grad():
        next(model.parameters()).add_(0.05)

    streams = SeedStreams(123456789)
    league = League(streams, Snapshot("initial", snap_path, 0, "initial"), LeagueConfig((0.5, 0.25, 0.25)))
    config = TrainConfig(model=model_cfg, games_per_update=4, concurrent_games=2)

    seq_root = tmp_path / "replays-seq"
    par_root = tmp_path / f"replays-par-{workers}"

    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(seq_root))
    eps_seq = collect_batch(model, league, streams, 10, 4, 2, config)

    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(par_root))
    with WorkerPool(workers, model) as pool:
        eps_par = collect_batch(model, league, streams, 10, 4, 2, config, pool=pool)

    _assert_episodes_bit_identical(eps_seq, eps_par)

    seq_records = {r["provenance"]["game"]: _canonical_record(r) for r in Archive(seq_root).records()}
    par_records = {r["provenance"]["game"]: _canonical_record(r) for r in Archive(par_root).records()}
    assert set(seq_records) == {10, 11, 12, 13}
    assert seq_records == par_records


def test_parallel_collect_interrupts_recorder_on_worker_error(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(304)
    components = ComponentData.load()
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    model = BrassPolicy(model_cfg, components.schema, components)
    snap_path = tmp_path / "initial.pt"
    torch.save(model.state_dict(), snap_path)
    streams = SeedStreams(555)
    league = League(streams, Snapshot("initial", snap_path, 0, "initial"), LeagueConfig((1.0, 0.0, 0.0)))
    config = TrainConfig(model=model_cfg, games_per_update=2, concurrent_games=2)
    root = tmp_path / "replays-err"

    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(root))
    with WorkerPool(2, model) as pool:
        for wid in range(2):
            pool.set_fault(wid, "collect", 0, "error_midgame")
        with pytest.raises(RuntimeError, match="injected midgame collect error"):
            collect_batch(model, league, streams, 0, 2, 2, config, pool=pool)
        assert not pool.closed
    # The interrupted game must have status='interrupted' in its .jsonl and never be completed.
    archive = Archive(root)
    records = archive.records(include_duplicates=True)
    by_game = {r["provenance"]["game"]: r for r in records}
    assert by_game[0]["status"] == "interrupted"
    assert not archive.path(by_game[0]["game_id"]).exists()


def test_f2_parallel_collect_worker_crash_cleans_up_pool(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(305)
    components = ComponentData.load()
    model_cfg = ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1)
    model = BrassPolicy(model_cfg, components.schema, components)
    snap_path = tmp_path / "initial.pt"
    torch.save(model.state_dict(), snap_path)
    streams = SeedStreams(556)
    league = League(streams, Snapshot("initial", snap_path, 0, "initial"), LeagueConfig((1.0, 0.0, 0.0)))
    config = TrainConfig(model=model_cfg, games_per_update=2, concurrent_games=2)
    root = tmp_path / "replays-crash"

    monkeypatch.setenv("BRASS_REPLAY_ROOT", str(root))
    pool = WorkerPool(2, model)
    tmp_dir = pool.tmp_dir
    pids = pool.worker_pids
    for wid in range(2):
        pool.set_fault(wid, "collect", 0, "exit_midgame")
    with pytest.raises(RuntimeError, match="crashed|died"):
        collect_batch(model, league, streams, 0, 2, 2, config, pool=pool)
    assert pool.closed
    assert not tmp_dir.exists()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
