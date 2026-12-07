# SPDX-License-Identifier: Apache-2.0
"""Full-source migration, resumed learner dispatch, and loss-priority accounting."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from brass_rl.artifacts import load_update, restore_league
from brass_rl.config import LeagueConfig, TrainConfig
from brass_rl.league import Lineup, LineupEntry
from test_artifacts import training  # noqa: F401
from test_train import assert_nested_equal, coordinator, tiny_config, tiny_collection  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def seat_zero_collection(coordinator, monkeypatch):
    # The short native observation fixture has exactly one deciding seat (zero).
    def collect(*args):
        result = []
        for episode in tiny_collection(*args):
            entries = episode.lineup.entries
            first = next(i for i, entry in enumerate(entries) if entry.trainable)
            result.append(replace(episode, lineup=Lineup(entries[first:]+entries[:first])))
        return result
    monkeypatch.setattr(coordinator, 'collect_batch', collect)


def source_checkpoint(coordinator, root, max_updates=1):
    cfg = tiny_config()
    cfg = replace(cfg, league=LeagueConfig(),
                  ppo=replace(cfg.ppo, reward='score', critic_target='terminal', epochs=4))
    return coordinator.train(cfg, root/'source', max_updates=max_updates).latest_checkpoint


def test_profile_is_explicit_and_cannot_start_without_a_source(coordinator, tmp_path):
    path = ROOT/'training/configs/bc-current.json'
    assert path.is_file()
    cfg = TrainConfig.from_json(path)
    assert cfg.learner == 'brass-bc/2'
    assert (cfg.games_per_update, cfg.ppo.target_kl, cfg.ppo.epochs) == (8, .05, 4)
    with pytest.raises(ValueError, match='source'):
        coordinator.train(cfg, tmp_path/'new', max_updates=0)
    with pytest.raises(ValueError):
        replace(cfg, games_per_update=2)


@pytest.mark.parametrize('trained_critic', [False, True])
def test_fork_preserves_full_source_and_declares_critic(coordinator, tmp_path, trained_critic):
    from brass_rl import bc_current
    from brass_rl.stability_run import fork_stability, train_stability
    source = source_checkpoint(coordinator, tmp_path)
    if trained_critic:
        fork_stability(source, tmp_path/'study', True)
        source = train_stability(tmp_path/'study', 8).latest_checkpoint
    parent = load_update(source)
    if trained_critic:
        assert parent.critic_optimizer_state['state']
    dest = tmp_path/'bc'
    child = load_update(bc_current.fork_bc(source, dest, learner='brass-bc/1'))
    for filename in ('metadata.json', 'policy.pt'):
        assert (child.path/filename).read_bytes() == (source/filename).read_bytes()
    assert_nested_equal(child.optimizer_state, parent.optimizer_state)
    assert_nested_equal(child.state.rng_states, parent.state.rng_states)
    assert_nested_equal(child.state.controller_rng_states, parent.state.controller_rng_states)
    assert (child.state.master_seed, child.state.next_game_id, child.state.completed_updates) == (
        parent.state.master_seed, parent.state.next_game_id, parent.state.completed_updates)
    assert child.state.league_history == parent.state.league_history
    assert child.state.league_snapshot_ids == parent.state.league_snapshot_ids
    assert 'stability_arm' not in child.state.manifests
    assert child.state.config.learner == child.state.manifests['learner'] == 'brass-bc/1'
    assert child.state.loss_priority['counts'] == {}
    assert child.state.loss_priority['next_game_id'] == parent.state.next_game_id
    exp = json.loads((dest/'experiment.json').read_bytes())
    assert exp['learner'] == 'brass-bc/1'
    if trained_critic:
        assert_nested_equal(child.critic_state, parent.critic_state)
        assert_nested_equal(child.critic_optimizer_state, parent.critic_optimizer_state)
        assert exp['critic_initialization'] == 'restored'
    else:
        assert_nested_equal(child.critic_state, parent.model.state_dict())
        assert child.critic_optimizer_state['state'] == {}
        assert exp['critic_initialization'] == 'cloned'


def test_native_loss_priority_and_duplicate_encounters(coordinator, tmp_path):
    from brass_rl.bc_current import fork_bc
    from test_league import snapshot
    source = source_checkpoint(coordinator, tmp_path)
    base = load_update(fork_bc(source, tmp_path/'bc', learner='brass-bc/1'))
    league = restore_league(base.state)
    initial = league.snapshots[0].id
    league.add(snapshot(tmp_path, 1))
    current = LineupEntry('current', trainable=True)
    frozen = LineupEntry('frozen', initial)
    other = LineupEntry('frozen', 's1')
    mixed = Lineup((current, frozen, frozen, other))
    g = base.state.next_game_id
    league.record_training(g, mixed, (1, 1, 0, 3))
    league.record_training(g+1, Lineup((current,)*4), (0, 1, 2, 3))
    assert league.state['counts'] == {initial: [1, 2], 's1': [2, 1]}
    assert league.state['next_game_id'] == g+2
    with pytest.raises(ValueError, match='cursor'):
        league.record_training(g+1, mixed, (1, 1, 0, 3))
    class Draw:
        def choices(self, entries, *, weights, k):
            assert k == 3
            w1, w2 = 1+4*(1-2.5/6)**2, 1+4*(1-3/5)**2
            assert weights == pytest.approx([2*w1/(w1+w2), 2*w2/(w1+w2), 1, 1])
            return [entries[0]]*3
    assert league._opponents(Draw(), (frozen, other, LineupEntry('random'), LineupEntry('greedy'))) == [frozen]*3


def test_normal_resume_after_failed_commit_matches_direct(coordinator, tmp_path, monkeypatch):
    from brass_rl.bc_current import fork_bc
    source = source_checkpoint(coordinator, tmp_path)
    run, split = tmp_path/'direct', tmp_path/'split'
    base = load_update(fork_bc(source, run, learner='brass-bc/1'))
    cfg = base.state.config
    shutil.copytree(run, split)
    direct = coordinator.train(cfg, run, run/'latest', 3)
    partial = coordinator.train(cfg, split, split/'latest', 3, stop_requested=iter([False, True]).__next__)
    assert partial.completed_updates == 2 and partial.next_game_id == 10
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise OSError('uncommitted')
        patch.setattr(coordinator, 'save_update', fail)
        with pytest.raises(OSError, match='uncommitted'):
            coordinator.train(cfg, split, split/'latest', 3)
    assert load_update(split/'latest').state.loss_priority == partial.state.loss_priority
    resumed = coordinator.train(cfg, split, split/'latest', 3)
    a, b = load_update(resumed.latest_checkpoint), load_update(direct.latest_checkpoint)
    assert a.state.loss_priority == b.state.loss_priority
    assert a.state.loss_priority['next_game_id'] == 18 and a.state.loss_priority['counts']
    assert a.state.metrics[0]['ppo']['critic_steps'] > 0
    assert a.state.metrics[0]['ppo']['full_epoch_kl_checks'] > 0
    assert_nested_equal(a.model.state_dict(), b.model.state_dict())
    for key in ('optimizer_state', 'critic_state', 'critic_optimizer_state'):
        assert_nested_equal(getattr(a, key), getattr(b, key))
    assert_nested_equal(a.state.rng_states, b.state.rng_states)
    assert_nested_equal(a.state.controller_rng_states, b.state.controller_rng_states)
    assert not (partial.latest_checkpoint/'optimizer.pt').exists()
    assert {p.name for p in resumed.latest_policy.iterdir()} == {'metadata.json', 'manifest.json', 'policy.pt'}
    child = load_update(fork_bc(a.path, tmp_path/'refork', learner='brass-bc/1'))
    assert child.state.loss_priority == a.state.loss_priority


@pytest.mark.parametrize('trained_critic', [False, True])
def test_cloud_seed_and_restore_preserve_profile_and_critic(coordinator, tmp_path, monkeypatch, trained_critic):
    monkeypatch.syspath_prepend(str(ROOT/'training/scripts/kaggle_control'))
    from common import extract
    import prepare
    from train_run import verify
    assert hasattr(prepare, 'seed_bc')
    source = source_checkpoint(coordinator, tmp_path)
    if trained_critic:
        from brass_rl.stability_run import fork_stability, train_stability
        fork_stability(source, tmp_path/'study', True)
        source = train_stability(tmp_path/'study', 8).latest_checkpoint
    original = load_update(source)
    with pytest.raises(ValueError, match='archive'):
        prepare.seed_bc(source, tmp_path/'collision.json', learner='brass-bc/1')
    archive = tmp_path/'seed.tar.gz'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ('training', 'engine/tools', 'players/search')))
    subprocess.run([sys.executable, prepare.__file__, 'seed-bc', str(source), str(archive),
                    '--max-wall-time-seconds', '10800', '--learner', 'brass-bc/1'], check=True, env=env)
    extract(archive, tmp_path/'return')
    state = tmp_path/'return/state'
    summary = verify(state)
    assert summary['learner'] == 'brass-bc/1' and summary['update'] == original.state.completed_updates
    assert summary['next_game_id'] == summary['loss_priority_next_game_id'] == original.state.next_game_id
    assert summary['replay_count'] == 0
    loaded = load_update(state/'run/latest')
    assert loaded.state.loss_priority['counts'] == {}
    assert loaded.state.config.runtime.max_wall_time_seconds == 10800
    exp = json.loads((state/'run/experiment.json').read_bytes())
    assert exp['config_overrides']['runtime.max_wall_time_seconds'] == {
        'from': original.state.config.runtime.max_wall_time_seconds, 'to': 10800}
    if trained_critic:
        assert summary['critic_adam_slots'] > 0
        assert_nested_equal(original.critic_state, loaded.critic_state)
        assert_nested_equal(original.critic_optimizer_state, loaded.critic_optimizer_state)
    else:
        assert summary['critic_adam_slots'] == 0


def test_cli_and_generic_package_restore_current_boundary(coordinator, tmp_path):
    from brass_rl.__main__ import main
    from brass_rl.experiments import branch_experiment
    from brass_rl.transfer import pack, verify, import_package

    runs = tmp_path/'project/training/runs'
    cfg = tiny_config()
    cfg = replace(cfg, ppo=replace(cfg.ppo, epochs=4, reward='score', critic_target='terminal'), league=LeagueConfig())
    source = coordinator.train(cfg, runs/'parent', max_updates=0).latest_checkpoint
    run = runs/'current'
    main(['train-bc', '--out', str(run), '--source', str(source), '--max-updates', '0',
          '--max-wall-time-seconds', '10800', '--learner', 'brass-bc/1'])
    assert TrainConfig.from_json(run/'config.json').runtime.max_wall_time_seconds == 10800
    with pytest.raises(SystemExit):
        main(['train-bc', '--out', str(run), '--resume', 'latest', '--max-updates', '0',
              '--max-wall-time-seconds', '60'])
    main(['train-bc', '--out', str(run), '--resume', 'latest', '--max-updates', '0'])
    with pytest.raises(SystemExit):
        main(['train-bc', '--out', str(run), '--max-updates', '0'])
    with pytest.raises(SystemExit):
        main(['train-bc', '--out', str(source.parent.parent), '--resume', 'latest', '--max-updates', '0'])
    archive = tmp_path/'state.tar.gz'
    pack(run, archive)
    assert verify(archive)['experiments'] == 2
    moved = Path(import_package(archive, tmp_path/'relocated')['experiment_path'])
    base = load_update(moved/'latest')
    assert base.critic_state is not None
    assert_nested_equal(base.optimizer_state, load_update(run/'latest').optimizer_state)
    main(['train', '--config', str(moved/'config.json'), '--out', str(moved), '--resume', 'latest', '--max-updates', '0'])
    branch = tmp_path/'branch'
    branch_experiment(base.path, branch)
    result = coordinator.train(base.state.config, branch, branch/'latest', 0)
    assert result.preflight['learner'] == 'brass-bc/1'


@pytest.mark.parametrize('damage', ['raw_adam', 'missing_learner', 'missing_counts', 'invalid_cursor'])
def test_corrupt_supported_state_cannot_resume_as_shared(coordinator, tmp_path, damage):
    import hashlib
    import torch
    from brass_rl.bc_current import fork_bc
    from brass_rl.policy_io import ArtifactError
    path = fork_bc(source_checkpoint(coordinator, tmp_path), tmp_path/'bc', learner='brass-bc/1')
    if damage == 'missing_learner':
        name = 'manifests.json'
        value = json.loads((path/name).read_bytes())
        del value['learner']
        (path/name).write_text(json.dumps(value))
    else:
        name = 'optimizer.pt' if damage == 'raw_adam' else 'controller.pt'
        value = torch.load(path/name, weights_only=False)
        if damage == 'raw_adam':
            value = value['actor_adam']
        elif damage == 'missing_counts':
            del value['loss_priority']
        else:
            value['loss_priority']['next_game_id'] += 1
        torch.save(value, path/name)
    manifest = json.loads((path/'manifest.json').read_bytes())
    manifest['content_hashes'][name] = hashlib.sha256((path/name).read_bytes()).hexdigest()
    (path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError):
        load_update(path)


def edit_journal(checkpoint, change):
    import hashlib
    path = checkpoint/'manifests.json'
    value = json.loads(path.read_bytes())
    change(value)
    path.write_text(json.dumps(value))
    envelope = json.loads((checkpoint/'manifest.json').read_bytes())
    envelope['content_hashes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (checkpoint/'manifest.json').write_text(json.dumps(envelope))


@pytest.mark.parametrize('location', ['experiment', 'journal'])
def test_research_marker_rejects_training_and_forks_but_allows_transport(coordinator, tmp_path, location):
    from brass_rl.bc_current import fork_bc
    from brass_rl.experiments import branch_experiment
    from brass_rl.learning_study import fork_arm
    from brass_rl.stability_run import fork_stability
    from brass_rl.transfer import pack, verify
    from test_stability_run import tree_digest

    base = source_checkpoint(coordinator, tmp_path, max_updates=0)
    run = base.parent.parent
    mark = {'format': 'brass-research-league/1', 'mode': 'loss-priority', 'replicate': 1,
            'first_game_id': 0, 'next_game_id': 0, 'counts': {}}
    if location == 'experiment':
        path = run/'experiment.json'
        data = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(data, league_research=mark)))
    else:
        edit_journal(base, lambda data: data.update(league_research=mark))
    before = tree_digest(run)
    config = load_update(base).state.config
    archive = tmp_path/'research.tar.gz'
    pack(run, archive)
    assert verify(archive)['updates'] == 1
    child = tmp_path/'child'
    attempts = (
        lambda: coordinator.train(config, run, run/'latest', 1),
        lambda: fork_bc(base, child, learner='brass-bc/1'),
        lambda: fork_stability(base, child, True),
        lambda: branch_experiment(base, child),
        lambda: fork_arm(base, child, .95),
    )
    for attempt in attempts:
        with pytest.raises(ValueError, match='pinned research runtime'):
            attempt()
        assert tree_digest(run) == before
        assert not child.exists()


@pytest.mark.parametrize('damage', ['no_config_learner', 'no_journal_learner', 'stability_arm', 'unsupported_settings'])
def test_pack_checks_public_bc_declarations(coordinator, tmp_path, damage):
    from brass_rl.bc_current import fork_bc
    from brass_rl.transfer import pack

    base = fork_bc(source_checkpoint(coordinator, tmp_path, max_updates=0), tmp_path/'bc', learner='brass-bc/1')
    run = base.parent.parent
    if damage == 'no_journal_learner':
        edit_journal(base, lambda data: data.pop('learner'))
    elif damage == 'stability_arm':
        path = run/'experiment.json'
        data = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(data, stability_arm='candidate')))
    else:
        path = run/'config.json'
        data = json.loads(path.read_bytes())
        if damage == 'no_config_learner':
            del data['learner']
        else:
            data['ppo']['target_kl'] = .03
        path.write_text(json.dumps(data))
    archive = tmp_path/'bad.tar.gz'
    with pytest.raises(ValueError, match='learner|brass-bc/1'):
        pack(run, archive)
    assert not archive.exists()


def test_rehashed_package_with_conflicting_bc_config_rejected_before_import(coordinator, tmp_path):
    import io
    import tarfile
    from brass_rl.bc_current import fork_bc
    from brass_rl.transfer import pack, verify, import_package, digest, encoded

    base = fork_bc(source_checkpoint(coordinator, tmp_path, max_updates=0), tmp_path/'bc', learner='brass-bc/1')
    run = base.parent.parent
    good, bad = tmp_path/'good.tar.gz', tmp_path/'bad.tar.gz'
    pack(run, good)
    # Model and checkpoint blobs remain authentic. Replace only this run's top-level config
    # and rehash its complete transport envelope to exercise semantic verification.
    config = json.loads((run/'config.json').read_bytes())
    config['learner'] = 'different-learner'
    replacement = encoded(config)
    with tarfile.open(good) as src, tarfile.open(bad, 'w:gz') as out:
        manifest = json.load(src.extractfile('manifest.json'))
        relative = manifest['experiments'][manifest['experiment_id']]+'/config.json'
        old = manifest['files'][relative]['sha256']
        assert sum(row['sha256'] == old for row in manifest['files'].values()) == 1
        manifest['files'][relative] = dict(sha256=digest(replacement), size=len(replacement))
        del manifest['package_id']
        manifest['package_id'] = digest(encoded(manifest))
        for item in src.getmembers():
            if item.name == 'manifest.json':
                content = encoded(manifest)
            elif item.name == 'blobs/'+old:
                item.name = 'blobs/'+digest(replacement)
                content = replacement
            else:
                out.addfile(item, src.extractfile(item))
                continue
            item.size = len(content)
            out.addfile(item, io.BytesIO(content))
    with pytest.raises(ValueError, match='learner'):
        verify(bad)
    destination = tmp_path/'destination'
    with pytest.raises(ValueError, match='learner'):
        import_package(bad, destination)
    assert not (destination/'training/runs').exists()

def test_activation_budget_defaults_to_source_and_invalid_value_cannot_create_child(coordinator, tmp_path):
    from brass_rl.bc_current import fork_bc
    from test_stability_run import tree_digest

    cfg = tiny_config()
    cfg = replace(cfg, ppo=replace(cfg.ppo, epochs=4, reward='score', critic_target='terminal'), league=LeagueConfig(),
                  runtime=replace(cfg.runtime, max_wall_time_seconds=17700))
    run = tmp_path/'source'
    source = coordinator.train(cfg, run, max_updates=0).latest_checkpoint
    before = tree_digest(run)
    base = fork_bc(source, tmp_path/'inherited', learner='brass-bc/1')
    assert load_update(base).state.config.runtime == cfg.runtime
    exp = json.loads((base.parent.parent/'experiment.json').read_bytes())
    assert 'runtime.max_wall_time_seconds' not in exp['config_overrides']
    with pytest.raises(ValueError, match='runtime.max_wall_time_seconds'):
        fork_bc(source, tmp_path/'invalid', max_wall_time_seconds=-1, learner='brass-bc/1')
    assert not (tmp_path/'invalid').exists() and tree_digest(run) == before


@pytest.mark.parametrize('prior_notice', [None, 'control_unavailable'])
def test_cloud_training_wall_budget_records_existing_deadline_reason(coordinator, tmp_path, prior_notice):
    import time
    from brass_rl.bc_current import fork_bc

    state = tmp_path/'state'
    base = fork_bc(source_checkpoint(coordinator, tmp_path, max_updates=0), state/'run',
                   max_wall_time_seconds=0, learner='brass-bc/1')
    signals = tmp_path/'signals'
    signals.mkdir()
    notice = signals/'child-stop.json'
    if prior_notice:
        notice.write_text(json.dumps({'reason': prior_notice}))
    env = dict(os.environ, BRASS_TRAIN_CUTOFF=str(time.monotonic()+3600),
               PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ('training', 'engine/tools', 'players/search')))
    worker = ROOT/'training/scripts/kaggle_control/train_run.py'
    subprocess.run([sys.executable, worker, 'train', state, signals], check=True, env=env)
    assert json.loads(notice.read_bytes())['reason'] == (prior_notice or 'deadline')
    assert load_update(state/'run/latest').path == base


def test_bc2_config_strict_separation_from_bc1(coordinator, tmp_path):
    from dataclasses import asdict
    from brass_rl.bc_current import fork_bc
    from brass_rl.config import BC2Config, BCConfig, BC_LEARNER, BC_LEARNER_V2, BC_LEARNERS
    from brass_rl.policy_io import ArtifactError

    assert BC_LEARNERS == (BC_LEARNER, BC_LEARNER_V2)
    bc1 = BCConfig()
    bc2 = BC2Config()
    assert bc1.learner == 'brass-bc/1' and bc2.learner == 'brass-bc/2'
    assert bc1 != bc2
    assert isinstance(TrainConfig.from_mapping(asdict(bc1)), BCConfig)
    assert isinstance(TrainConfig.from_mapping(asdict(bc2)), BC2Config)
    with pytest.raises(ValueError, match='brass-bc/1'):
        BCConfig(learner='brass-bc/2')
    with pytest.raises(ValueError, match='brass-bc/2'):
        BC2Config(learner='brass-bc/1')
    with pytest.raises(ValueError, match='brass-bc/1'):
        BCConfig.from_mapping(asdict(bc2))
    with pytest.raises(ValueError, match='brass-bc/2'):
        BC2Config.from_mapping(asdict(bc1))
    with pytest.raises(ValueError, match='learner'):
        TrainConfig.from_mapping(dict(asdict(bc2), learner='brass-bc/99'))
    with pytest.raises(ValueError, match='brass-bc/2'):
        replace(bc2, games_per_update=2)

    source = source_checkpoint(coordinator, tmp_path)
    run1 = tmp_path/'bc1'
    run2 = tmp_path/'bc2'
    fork_bc(source, run1, learner='brass-bc/1')
    fork_bc(source, run2, learner='brass-bc/2')
    cfg1 = TrainConfig.from_json(run1/'config.json')
    cfg2 = TrainConfig.from_json(run2/'config.json')
    assert isinstance(cfg1, BCConfig) and isinstance(cfg2, BC2Config)
    with pytest.raises(ArtifactError, match='config mismatch'):
        coordinator.train(cfg2, run1, run1/'latest', 2)
    with pytest.raises(ArtifactError, match='config mismatch'):
        coordinator.train(cfg1, run2, run2/'latest', 2)
    with pytest.raises(ValueError, match='unsupported BC learner'):
        fork_bc(source, tmp_path/'bad-learner', learner='brass-bc/99')
    assert not (tmp_path/'bad-learner').exists()


def test_b3_bc2_fork_verify_prefix_and_library_adoption(coordinator, tmp_path, monkeypatch):
    """Test B3: fork bc/1 -> bc/2, run 2 updates, verify, validate_prefix, reconcile + adopt_mainline."""
    monkeypatch.syspath_prepend(str(ROOT/'training/scripts/kaggle_control'))
    from brass_rl.__main__ import main
    from brass_rl.bc_current import fork_bc
    from brass_rl.config import BC2Config
    from brass_rl.experiments import library_intent
    from brass_rl.library import adopt_mainline, reconcile_library
    from brass_rl.transfer import pack, verify as verify_pkg
    from common import extract
    import owner
    import prepare
    from train_run import verify as verify_cloud

    project = tmp_path/'project'
    runs = project/'training/runs'
    source = source_checkpoint(coordinator, runs, max_updates=0)
    # Activate brass-bc/1 parent at update 0 and test pack/verify on bc/1 -> bc/2 fork.
    bc1_run = runs/'bc1'
    fork_bc(source, bc1_run, learner='brass-bc/1')
    bc1_cfg = TrainConfig.from_json(bc1_run/'config.json')
    bc1_base = bc1_run/'updates/000000'
    pkg_bc2_run = runs/'bc2-pack'
    fork_bc(bc1_base, pkg_bc2_run, learner='brass-bc/2')
    pkg = tmp_path/'bc2.tar.gz'
    pack(pkg_bc2_run, pkg)
    assert verify_pkg(pkg)['experiments'] == 3

    # Advance brass-bc/1 by 1 update, reconcile and adopt as mainline tip.
    bc1_tip = coordinator.train(bc1_cfg, bc1_run, bc1_run/'latest', 1).latest_checkpoint
    reconcile_library(project)
    source_meta = json.loads((source/'metadata.json').read_bytes())
    bc1_tip_meta = json.loads((bc1_tip/'metadata.json').read_bytes())
    adopt_mainline(project, source, expected_tip=None)
    adopt_mainline(project, bc1_tip, expected_tip=source_meta['id'])

    # Fork from brass-bc/1 tip into brass-bc/2 via CLI train-bc --learner brass-bc/2.
    bc2_run = runs/'bc2'
    main(['train-bc', '--source', str(bc1_tip), '--out', str(bc2_run), '--learner', 'brass-bc/2', '--max-updates', '1'])
    with pytest.raises(SystemExit):
        main(['train-bc', '--resume', 'latest', '--out', str(bc2_run), '--learner', 'brass-bc/2', '--max-updates', '1'])
    bc2_cfg = TrainConfig.from_json(bc2_run/'config.json')
    assert isinstance(bc2_cfg, BC2Config) and bc2_cfg.learner == 'brass-bc/2'
    bc2_exp = json.loads((bc2_run/'experiment.json').read_bytes())
    assert bc2_exp['learner'] == 'brass-bc/2'
    assert bc2_exp['library_intent'] == 'mainline'
    assert bc2_exp['config_overrides']['learner'] == {'from': 'brass-bc/1', 'to': 'brass-bc/2'}
    assert library_intent(bc2_run, bc2_exp) == 'mainline'
    with pytest.raises(ValueError, match='mainline'):
        library_intent(bc2_run, dict(bc2_exp, learner='brass-bc/1'))

    # Preserve exact weights/Adam/loss_priority across bc/1 -> bc/2 fork.
    parent_loaded = load_update(bc1_tip)
    child_loaded = load_update(bc2_run/'latest')
    assert_nested_equal(child_loaded.model.state_dict(), parent_loaded.model.state_dict())
    assert_nested_equal(child_loaded.optimizer_state, parent_loaded.optimizer_state)
    assert_nested_equal(child_loaded.critic_state, parent_loaded.critic_state)
    assert_nested_equal(child_loaded.critic_optimizer_state, parent_loaded.critic_optimizer_state)
    assert child_loaded.state.loss_priority == parent_loaded.state.loss_priority

    # Run 2 updates on brass-bc/2, then reconcile and adopt mainline.
    bc2_after = coordinator.train(bc2_cfg, bc2_run, bc2_run/'latest', 3).latest_checkpoint
    assert load_update(bc2_after).state.completed_updates == 3
    rec = reconcile_library(project)
    assert rec['ambiguous_continuations'] == []
    bc2_after_meta = json.loads((bc2_after/'metadata.json').read_bytes())
    adopted = adopt_mainline(project, bc2_after, expected_tip=bc2_after_meta['id'])
    assert adopted['mainline_tip']['policy_id'] == bc2_after_meta['id']

    # Cloud seed-bc --learner brass-bc/2 + train_run.verify + owner.validate_prefix.
    archive = tmp_path/'seed-bc2.tar.gz'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT/p) for p in ('training', 'engine/tools', 'players/search')))
    subprocess.run([sys.executable, prepare.__file__, 'seed-bc', str(bc1_tip), str(archive),
                    '--learner', 'brass-bc/2'], check=True, env=env)
    extract(archive, tmp_path/'cloud-seed')
    seed_state = tmp_path/'cloud-seed/state'
    summary0 = verify_cloud(seed_state, native=True)
    assert summary0['learner'] == 'brass-bc/2' and summary0['update'] == 1
    after_state = tmp_path/'cloud-after/state'
    shutil.copytree(seed_state, after_state)
    monkeypatch.setenv('BRASS_REPLAY_ROOT', str(after_state/'replays'))
    cloud_cfg = TrainConfig.from_json(after_state/'run/config.json')
    coordinator.train(cloud_cfg, after_state/'run', after_state/'run/latest', 3)
    owner.validate_prefix(seed_state, after_state)
    # Tampering experiment.json learner from brass-bc/2 to brass-bc/1 must fail verify_cloud.
    bad_state = tmp_path/'cloud-bad/state'
    shutil.copytree(seed_state, bad_state)
    bad_exp = json.loads((bad_state/'run/experiment.json').read_bytes())
    bad_exp['learner'] = 'brass-bc/1'
    (bad_state/'run/experiment.json').write_text(json.dumps(bad_exp))
    with pytest.raises(ValueError, match='source or fork declaration'):
        verify_cloud(bad_state, native=True)
    assert bc1_tip_meta['id'] != bc2_after_meta['id']


@pytest.mark.parametrize('entry', ['fork_bc', 'train-bc', 'seed_bc', 'seed-bc'])
def test_new_activation_without_a_learner_uses_bc2(coordinator, tmp_path, monkeypatch, entry):
    monkeypatch.syspath_prepend(str(ROOT/'training/scripts/kaggle_control'))
    source = source_checkpoint(coordinator, tmp_path, max_updates=0)
    run = tmp_path/'child'
    if entry == 'fork_bc':
        from brass_rl.bc_current import fork_bc
        fork_bc(source, run)
    elif entry == 'train-bc':
        from brass_rl.__main__ import main
        monkeypatch.setenv('BRASS_REPLAY_ROOT', str(tmp_path/'replays'))
        main(['train-bc', '--source', str(source), '--out', str(run), '--max-updates', '0'])
    else:
        from common import extract
        import prepare
        archive = tmp_path/'seed.tar.gz'
        if entry == 'seed_bc':
            prepare.seed_bc(source, archive)
        else:
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                str(ROOT/p) for p in ('training', 'engine/tools', 'players/search')))
            subprocess.run([sys.executable, prepare.__file__, 'seed-bc', str(source), str(archive)],
                           check=True, env=env)
        extract(archive, tmp_path/'unpacked')
        run = tmp_path/'unpacked/state/run'
    assert TrainConfig.from_json(run/'config.json').learner == 'brass-bc/2'
    assert json.loads((run/'experiment.json').read_bytes())['learner'] == 'brass-bc/2'


def test_cloud_verify_accepts_retired_tenth_and_requires_hundredth(tmp_path, monkeypatch, training):
    import torch
    from brass_ai.replay_archive import Archive
    from brass_rl import artifacts, retention
    from brass_rl.bc_current import fork_bc
    from brass_rl.experiments import ensure_experiment
    from brass_rl.stability_checkpoint import independent_critic
    monkeypatch.syspath_prepend(str(ROOT/'training/scripts/kaggle_control'))
    from train_run import verify

    model, optimizer, state = training
    cfg = replace(state.config, league=LeagueConfig(),
                  ppo=replace(state.config.ppo, reward='score', critic_target='terminal', epochs=4))
    league = restore_league(replace(state, config=cfg))
    parent = tmp_path/'parent'
    parent_state = replace(state, config=cfg, completed_updates=99, next_game_id=198,
                           league_history=league.history, metrics=(), manifests={})
    source = artifacts.save_update(parent, model, optimizer, parent_state)
    ensure_experiment(parent, cfg, state=parent_state)

    root = tmp_path/'state'
    run = root/'run'
    base_path = fork_bc(source, run, learner='brass-bc/1')
    exp = json.loads((run/'experiment.json').read_bytes())
    loaded = load_update(base_path)
    adam = torch.optim.Adam(loaded.model.parameters(), lr=loaded.state.config.ppo.learning_rate)
    adam.load_state_dict(loaded.optimizer_state)
    critic, critic_adam = independent_critic(loaded)
    archive = Archive(root/'replays')
    for n in range(100, 112):
        start = 198 + 8*(n - 100)
        rids, games = [], []
        for gid in range(start, start + 8):
            rid = '%032x' % gid
            rids.append(rid)
            archive.publish({'format': 'brass-replay/1', 'game_id': rid, 'status': 'completed',
                             'category': 'training', 'initial': {'seed': gid},
                             'provenance': {'experiment': exp['id'], 'update': n, 'game': gid},
                             'result': {'vp': [10, 5, 2, 1], 'ranking': [0, 1, 2, 3]},
                             'seats': [], 'moves': []})
            games.append({'game_id': gid, 'deal_seed': gid,
                          'outcome': {'vp': [10, 5, 2, 1], 'ranking': [0, 1, 2, 3]}})
        next_state = replace(
            loaded.state, completed_updates=n, next_game_id=start + 8, metrics=(),
            loss_priority={'first_game_id': 198, 'next_game_id': start + 8, 'counts': {}},
            manifests={'experiment_id': exp['id'], 'learner': 'brass-bc/1',
                       'train': games, 'replay_ids': rids, 'checkpoint_retention': retention.ROLLING_POLICY})
        saved = artifacts.save_update(run, loaded.model, adam, next_state, critic=critic, critic_optimizer=critic_adam)
        artifacts.export_policy(saved, run/'policies'/saved.name)

    retention.apply_plan(retention.plan_runs([parent, run]))  # the declared parent must be resolvable
    assert not (run/'updates/000110/optimizer.pt').exists()
    assert (run/'updates/000100/optimizer.pt').is_file()
    summary = verify(root, native=False)
    assert summary['update'] == 111 and summary['replay_count'] == 96

    hundredth = run/'updates/000100'
    manifest = json.loads((hundredth/'manifest.json').read_bytes())
    (hundredth/'optimizer.pt').unlink()
    with pytest.raises(ValueError):
        verify(root, native=False)
    (hundredth/retention.RECEIPT).write_text(json.dumps(retention.receipt(hundredth, manifest)))
    with pytest.raises(ValueError):
        verify(root, native=False)
