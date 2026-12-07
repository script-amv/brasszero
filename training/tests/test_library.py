# SPDX-License-Identifier: Apache-2.0
"""Check the contents a JSON-only library consumer actually sees."""
import json

import pytest

from test_bc_current import seat_zero_collection  # noqa: F401
from test_train import coordinator, tiny_config  # noqa: F401


def read(path):
    return json.loads(path.read_bytes())


def test_local_and_imported_occurrences_survive_repair(coordinator, tmp_path, monkeypatch):
    from brass_rl.experiments import branch_experiment
    from brass_rl.transfer import pack, import_package
    source = tmp_path/'source'
    run = source/'training/runs/first'
    boundary = coordinator.train(tiny_config(), run, max_updates=0).latest_checkpoint
    policy = read(boundary/'metadata.json')['id']
    parent = read(run/'experiment.json')['id']
    child = run.parent/'bc-current'
    branch_experiment(boundary, child)
    coordinator.train(tiny_config(), child, child/'latest', max_updates=0)
    branch = read(child/'experiment.json')['id']
    models = source/'players/models'
    assert (models/'lineage.json').exists(), 'local publication must register every experiment'
    expected = {parent, branch}
    def check(models):
        lineage = read(models/'lineage.json')
        assert lineage['format'] == 'brass-library-lineage/1'
        assert {r['experiment_id'] for r in lineage['occurrences'][policy]} == expected
        assert {r['lineage'] for r in lineage['occurrences'][policy]} == {'experimental'}
        assert lineage['branches'][branch]['parent']['policy_id'] == policy
        assert lineage['mainline_tip'] is None
        assert read(models/'catalog.json')['other_preserved_snapshots'][0]['policy_id'] == policy
    check(models)
    out = tmp_path/'out.tar.gz'
    pack(child, out)
    dest = tmp_path/'dest'
    import_package(out, dest)
    models = dest/'players/models'
    check(models)
    before = (models/'lineage.json').read_bytes()
    (models/'lineage.json').unlink()
    (models/'catalog.json').unlink()
    assert import_package(out, dest)['added_files'] == 0
    check(models)
    assert (models/'lineage.json').read_bytes() == before
    assert (dest/'replays/index.jsonl').exists()


def test_explicit_adoption_and_competing_bc_children(coordinator, tmp_path, seat_zero_collection):  # noqa: F811
    from brass_rl.experiments import branch_experiment
    from test_bc_current import source_checkpoint
    from brass_rl.bc_current import fork_bc
    runs = tmp_path/'training/runs'
    base = source_checkpoint(coordinator, runs, max_updates=0)
    from brass_rl.library import adopt_mainline
    root_id = read(base/'metadata.json')['id']
    tip = adopt_mainline(tmp_path, base, expected_tip=None)['mainline_tip']
    assert tip['policy_id'] == root_id
    for name, experimental in [('supported', False), ('competing', False), ('opt-out', True)]:
        dest = runs/name
        fork_bc(base, dest, experimental=experimental, learner='brass-bc/1')
        declaration = read(dest/'experiment.json')
        assert declaration['library_intent'] == ('experimental' if experimental else 'mainline')
    generic = runs/'ordinary'
    branch_experiment(base, generic)
    assert read(generic/'experiment.json')['library_intent'] == 'experimental'
    first = coordinator.train(tiny_config_for(runs/'supported'), runs/'supported', runs/'supported/latest', 1)
    second = coordinator.train(tiny_config_for(runs/'competing'), runs/'competing', runs/'competing/latest', 1)
    registry = read(tmp_path/'players/models/lineage.json')
    assert registry['mainline_tip']['experiment_id'] == read(runs/'supported/experiment.json')['id']
    second_id = read(second.latest_policy/'metadata.json')['id']
    assert any(r['experiment_id'] == read(runs/'competing/experiment.json')['id']
               and r['lineage'] == 'experimental' for r in registry['occurrences'][second_id])
    assert read(first.latest_policy/'metadata.json')['id'] == registry['mainline_tip']['policy_id']
    with pytest.raises(ValueError, match='predecessor'):
        adopt_mainline(tmp_path, second.latest_checkpoint, expected_tip=root_id)


def tiny_config_for(run):
    from brass_rl.config import TrainConfig
    return TrainConfig.from_json(run/'config.json')


def test_historical_gaps_and_sparse_boundaries(coordinator, tmp_path):
    from brass_rl.library import reconcile_library
    run = tmp_path/'training/runs/sparse'
    coordinator.train(tiny_config(), run, max_updates=3)
    import shutil
    shutil.rmtree(run/'updates/000001')
    before = (run/'updates/000003/manifest.json').read_bytes()
    report = reconcile_library(tmp_path)
    assert report['missing_training_games'] >= 2
    assert report['models'] == 4
    assert (run/'updates/000003/manifest.json').read_bytes() == before
    assert read(tmp_path/'players/models/lineage.json')['mainline_tip'] is None


def test_loose_kaggle_receipt_does_not_publish(tmp_path):
    from brass_rl.library import ingest_kaggle_return
    verified = tmp_path/'job/verified'
    verified.mkdir(parents=True)
    (verified/'verified.json').write_text('{}')
    with pytest.raises((ValueError, OSError)):
        ingest_kaggle_return(verified, tmp_path/'target')
    assert not (tmp_path/'target').exists()


def test_sealed_kaggle_return_uses_fresh_extraction_and_verified_parent(coordinator, tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/kaggle_control'))
    import prepare
    import shutil
    from brass_rl.library import ingest_kaggle_return
    from test_bc_current import source_checkpoint
    source = source_checkpoint(coordinator, tmp_path/'training/runs', max_updates=0)
    job = tmp_path/'job'
    verified = job/'verified'
    verified.mkdir(parents=True)
    dataset = job/'dataset'
    dataset.mkdir()
    initial = dataset/'state.bin'
    prepare.seed_bc(source, initial, learner='brass-bc/1')
    seed = read(initial.with_suffix('.json'))
    declaration = dict(initial=seed, run='job-id', deadline=1000, revision='source', kernel='owner/job/1')
    (job/'job.json').write_text(json.dumps(declaration))
    shutil.copyfile(initial, verified/'continuation.tar.gz')
    receipt = dict(experiment=seed['experiment'], deadline=1000, revision='source', run='job-id',
                   manifest=seed['manifest'], initial_manifest=seed['manifest'], update=seed['update'],
                   sha256=seed['sha256'], initial_archive=seed['sha256'], reason='manual', outcome='normal')
    (verified/'return.json').write_text(json.dumps(receipt))
    recorded = dict(seed, control_id='job-id', kernel='owner/job/1', revision='source', deadline=1000,
                    reason='manual', outcome='normal', ack_at=None, requested_at=None)
    (verified/'verified.json').write_text(json.dumps(recorded))
    # A loose tree can change after download. It is never a source for ingestion.
    (verified/'unpacked').mkdir()
    (verified/'unpacked/extra').write_text('untrusted')
    registry = tmp_path/'players/models/lineage.json'
    import errno
    import os
    import owner
    real_link = os.link
    def external_volume(src, dst, *args, **kwargs):
        if Path(src).parent == verified:
            raise OSError(errno.EXDEV, 'different volumes')
        return real_link(src, dst, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(os, 'link', external_volume)
        assert owner.download(job, declaration, local_only=True)['policy'] == seed['policy']
    before = registry.read_bytes()
    with pytest.raises(ValueError):
        ingest_kaggle_return(verified, tmp_path/'missing-parent-project')
    assert before == registry.read_bytes()
    result = ingest_kaggle_return(verified, tmp_path)
    assert result['added_files'] > 0 and result['experiment'] == seed['experiment']
    assert not (Path(result['experiment_path'])/'extra').exists()
    assert ingest_kaggle_return(verified, tmp_path)['added_files'] == 0
    assert read(registry)['branches'][seed['experiment']]['parent']['policy_id'] == read(source/'metadata.json')['id']
    before = registry.read_bytes()
    (verified/'continuation.tar.gz').write_bytes(b'damaged')
    with pytest.raises(ValueError):
        ingest_kaggle_return(verified, tmp_path)
    assert before == registry.read_bytes()

def test_action_exemplars_deduplicate_and_journal_gaps_require_matching_seed(coordinator, tmp_path):
    from helpers import native_game
    from brass_rl.library import reconcile_library
    run = tmp_path/'training/runs/trial'
    coordinator.train(tiny_config(), run, max_updates=1)
    examples = run/'replays'
    examples.mkdir(exist_ok=True)
    # Same game number, unrelated complete game. Its archive entry is retained,
    # but it cannot cover a journal decision made on another recorded deal.
    state = native_game('GameOver').to_json()
    payload = dict(format='brass-gui-game/1', start_state=state, moves=[], seats=[dict(name='Old', kind='human')]*4)
    for name in ('0.json', 'copy.json'):
        (examples/name).write_text(json.dumps(payload))
    incomplete = dict(payload, start_state=native_game().to_json())
    (examples/'prefix.json').write_text(json.dumps(incomplete))
    before = (examples/'0.json').read_bytes()
    first = reconcile_library(tmp_path)
    assert (first['legacy_files'], first['added_replays'], first['indexed_replays']) == (3, 1, 1)
    assert first['incomplete_legacy_files'] == ['training/runs/trial/replays/prefix.json']
    assert first['missing_training_games'] == 2
    second = reconcile_library(tmp_path)
    assert (second['added_replays'], second['indexed_replays'], second['missing_training_games']) == (0, 1, 2)
    assert (examples/'0.json').read_bytes() == before


def test_failure_after_registry_write_is_repaired_on_repeat_import(coordinator, tmp_path, monkeypatch):
    from brass_rl import model_inventory
    from brass_rl.transfer import import_package, pack
    source = tmp_path/'a/training/runs/trial'
    coordinator.train(tiny_config(), source, max_updates=0)
    package = tmp_path/'return.tgz'
    pack(source, package)
    project = tmp_path/'b'
    original = model_inventory.atomic
    def fail_catalog(path, data):
        if path.name == 'catalog.json':
            raise OSError('injected catalog interruption')
        original(path, data)
    with monkeypatch.context() as isolated:
        isolated.setattr(model_inventory, 'atomic', fail_catalog)
        with pytest.raises(OSError, match='catalog interruption'):
            import_package(package, project)
    assert (project/'players/models/lineage.json').exists()
    assert not list((project/'training/runs').glob('.import-*.json'))
    report = import_package(package, project)
    assert (report['added_models'], report['reused_models'], report['added_files']) == (0, 1, 0)
    assert read(project/'players/models/catalog.json')['other_preserved_snapshots']

def test_generic_import_registers_legacy_exemplars_in_the_same_operation(coordinator, tmp_path):
    from helpers import native_game
    from brass_rl.transfer import import_package, pack
    run = tmp_path/'a/training/runs/trial'
    coordinator.train(tiny_config(), run, max_updates=0)
    (run/'replays').mkdir(exist_ok=True)
    payload = dict(format='brass-gui-game/1', start_state=native_game('GameOver').to_json(),
                   moves=[], seats=[dict(name='Old', kind='human')]*4)
    (run/'replays/000010.json').write_text(json.dumps(payload))
    package = tmp_path/'packet.tgz'
    pack(run, package)
    destination = tmp_path/'b'
    report = import_package(package, destination)
    assert report['indexed_replays'] == 1
    assert import_package(package, destination)['indexed_replays'] == 1
    assert len(list((destination/'replays/games').glob('*.json.gz'))) == 1

def test_adopted_untagged_bc_resume_keeps_future_occurrences_mainline(coordinator, tmp_path, seat_zero_collection):  # noqa: F811
    from brass_rl.bc_current import fork_bc
    from brass_rl.library import adopt_mainline, reconcile_library
    from test_bc_current import source_checkpoint
    runs = tmp_path/'training/runs'
    parent = source_checkpoint(coordinator, runs, max_updates=0)
    adopt_mainline(tmp_path, parent, expected_tip=None)
    legacy = tmp_path/'historical'
    fork_bc(parent, legacy, learner='brass-bc/1')
    meta = read(legacy/'experiment.json')
    del meta['library_intent']
    original = json.dumps(meta).encode()
    (legacy/'experiment.json').write_bytes(original)
    run = runs/'returned'
    legacy.rename(run)
    # Recreate an old return at a committed update with no portable intent.
    first = coordinator.train(tiny_config_for(run), run, run/'latest', 1)
    reconcile_library(tmp_path, runs=[run])
    origin = read(parent/'metadata.json')['id']
    assert read(tmp_path/'players/models/lineage.json')['mainline_tip']['policy_id'] == origin
    adopt_mainline(tmp_path, first.latest_checkpoint, expected_tip=origin)
    next_update = coordinator.train(tiny_config_for(run), run, run/'latest', 2)
    registry = read(tmp_path/'players/models/lineage.json')
    assert registry['mainline_tip']['policy_id'] == read(next_update.latest_policy/'metadata.json')['id']
    assert registry['mainline_tip']['experiment_id'] == meta['id']
    assert (run/'experiment.json').read_bytes() == original


@pytest.mark.parametrize('fault', ['mainline', 'typo', 'occurrence'])
def test_review_static_preflight_precedes_publication(coordinator, tmp_path, fault):
    from brass_rl.transfer import import_package, pack
    from brass_ai.replay_archive import Archive, Recorder, labeled_seats
    run = tmp_path/'source/training/runs/original'
    base = coordinator.train(tiny_config(), run, max_updates=0).latest_checkpoint
    exp = read(run/'experiment.json')
    archive = Archive(tmp_path/'source/replays')
    recorder = Recorder(archive, seed=9, seats=labeled_seats(['random']*4),
                        provenance=dict(category='training', experiment=exp['id'], game=0, update=1))
    recorder.interrupt()
    dest = tmp_path/'dest'
    if fault == 'occurrence':
        import shutil
        registry = read(tmp_path/'source/players/models/lineage.json')
        pid = read(base/'metadata.json')['id']
        registry['occurrences'][pid][0]['checkpoint_sha256'] = '0'*64
        (dest/'players/models').mkdir(parents=True)
        (dest/'players/models/lineage.json').write_text(json.dumps(registry))
        shutil.copyfile(tmp_path/'source/players/models/catalog.json', dest/'players/models/catalog.json')
    packet = tmp_path/'packet.tgz'
    pack(run, packet, replay_root=archive.root)
    if fault != 'occurrence':
        # A sealed historical v1 packet can contain fields its producer did not understand.
        import io
        import tarfile
        from brass_rl.transfer import digest, encoded, verify
        bad = tmp_path/'bad.tgz'
        with tarfile.open(packet) as src, tarfile.open(bad, 'w:gz') as out:
            manifest = json.load(src.extractfile('manifest.json'))
            reference = manifest['files']['training/runs/'+exp['id']+'/experiment.json']
            old_blob = 'blobs/'+reference['sha256']
            declaration = encoded(dict(exp, library_intent=fault))
            reference.update(sha256=digest(declaration), size=len(declaration))
            manifest.pop('package_id')
            manifest['package_id'] = digest(encoded(manifest))
            for member in src.getmembers():
                raw = src.extractfile(member).read()
                if member.name == old_blob:
                    member.name = 'blobs/'+reference['sha256']
                    raw = declaration
                elif member.name == 'manifest.json':
                    raw = encoded(manifest)
                member.size = len(raw)
                out.addfile(member, io.BytesIO(raw))
        packet = bad
        with pytest.raises(ValueError, match='intent'):
            verify(packet)
    with pytest.raises(ValueError):
        import_package(packet, dest)
    assert not list((dest/'training/runs').glob('*/experiment.json'))
    assert not list((dest/'players/models').glob('*/policy.pt'))
    assert not list((dest/'replays/games').glob('*'))
    if fault != 'occurrence':
        exp['library_intent'] = 'experimental'
        (run/'experiment.json').write_text(json.dumps(exp))
        repaired = tmp_path/'repaired.tgz'
        pack(run, repaired, replay_root=archive.root)
        imported = import_package(repaired, dest)
        assert (imported['added_models'], imported['added_replays']) == (1, 1)


@pytest.mark.parametrize('operation', ['reconcile', 'adopt'])
def test_review_checkpoint_bytes_verified_after_retirement(coordinator, tmp_path, operation):
    from brass_rl.library import adopt_mainline, reconcile_library
    from brass_rl.retention import retire, file_sha
    run = tmp_path/'training/runs/trial'
    coordinator.train(tiny_config(), run, max_updates=2)
    middle = run/'updates/000001'
    if (middle/'optimizer.pt').is_file():
        retire(middle, file_sha(middle/'manifest.json'))
    assert not (middle/'optimizer.pt').exists()
    reconcile_library(tmp_path)
    root_id = read(run/'updates/000000/metadata.json')['id']
    adopt_mainline(tmp_path, run/'updates/000000', expected_tip=None)
    registry = tmp_path/'players/models/lineage.json'
    before = registry.read_bytes()
    # Break the checkpoint copy only; the immutable portable export remains healthy.
    (middle/'policy.pt').unlink()
    (middle/'policy.pt').write_bytes(b'corrupt available payload')
    with pytest.raises(ValueError):
        if operation == 'reconcile':
            reconcile_library(tmp_path)
        else:
            adopt_mainline(tmp_path, run/'updates/000002', expected_tip=root_id)
    assert registry.read_bytes() == before


@pytest.mark.parametrize('kind', ['different-actor', 'unknown-parent'])
def test_review_adoption_requires_verified_actor_preserving_crossing(coordinator, tmp_path, kind):
    from dataclasses import replace
    from brass_rl.experiments import parent_identity
    from brass_rl.library import adopt_mainline, reconcile_library
    real = coordinator.train(tiny_config(), tmp_path/'training/runs/parent', max_updates=0).latest_checkpoint
    other = tmp_path/'outside'
    base = coordinator.train(replace(tiny_config(), master_seed=8), other, max_updates=0).latest_checkpoint
    exp = read(other/'experiment.json')
    exp['parent'] = parent_identity(real)
    if kind == 'unknown-parent':
        exp['parent']['experiment_id'] = 'exp-'+'a'*32
    (other/'experiment.json').write_text(json.dumps(exp))
    run = tmp_path/'training/runs/child'
    other.rename(run)
    reconcile_library(tmp_path)
    predecessor = None
    if kind == 'different-actor':
        predecessor = adopt_mainline(tmp_path, real, expected_tip=None)['mainline_tip']['policy_id']
    registry = tmp_path/'players/models/lineage.json'
    before = registry.read_bytes()
    with pytest.raises(ValueError):
        adopt_mainline(tmp_path, run/'updates'/base.name, expected_tip=predecessor)
    assert registry.read_bytes() == before


@pytest.mark.parametrize('siblings,reverse_names', [(False, True), (True, False), (True, True)])
def test_review_reconciliation_follows_only_unique_continuations(coordinator, tmp_path, siblings, reverse_names, seat_zero_collection):  # noqa: F811
    from brass_rl.bc_current import fork_bc
    from brass_rl.library import adopt_mainline, reconcile_library
    from test_bc_current import source_checkpoint
    project = tmp_path/'project'
    runs = project/'training/runs'
    root = source_checkpoint(coordinator, runs, max_updates=0)
    start = adopt_mainline(project, root, expected_tip=None)['mainline_tip']
    models = project/'players/models'
    old = {p.name: p.read_bytes() for p in (models/'lineage.json', models/'catalog.json')}
    a, b = (runs/'z', runs/'a') if reverse_names else (runs/'a', runs/'z')
    fork_bc(root, a, learner='brass-bc/1')
    if siblings:
        fork_bc(root, b, learner='brass-bc/1')
    tip = coordinator.train(tiny_config_for(a), a, a/'latest', 1)
    if not siblings:
        fork_bc(tip.latest_checkpoint, b, learner='brass-bc/1')
    coordinator.train(tiny_config_for(b), b, b/'latest', 1 if siblings else 2)
    for name, raw in old.items():
        (models/name).write_bytes(raw)
    report = reconcile_library(project)
    first = (models/'lineage.json').read_bytes()
    registry = json.loads(first)
    if siblings:
        assert registry['mainline_tip'] == start
        assert {o['experiment_id'] for o in report['ambiguous_continuations']} == {
            read(a/'experiment.json')['id'], read(b/'experiment.json')['id']}
        # Refreshing just one known competitor cannot elect it over its sibling.
        assert reconcile_library(project, runs=[a])['ambiguous_continuations'] == report['ambiguous_continuations']
        assert read(models/'lineage.json')['mainline_tip'] == start
    else:
        assert registry['mainline_tip']['experiment_id'] == read(b/'experiment.json')['id']
        assert registry['mainline_tip']['update'] == 2
    reconcile_library(project)
    assert (models/'lineage.json').read_bytes() == first


@pytest.mark.parametrize('mismatch', ['deal', 'seats', 'candidate', 'result', None])
def test_review_evaluation_exemplar_requires_matching_evidence(coordinator, tmp_path, mismatch):
    from helpers import native_game
    from brass_ai.replay_archive import Archive, outcome
    from brass_rl.library import reconcile_library
    run = tmp_path/'training/runs/trial'
    actor = read(coordinator.train(tiny_config(), run, max_updates=0).latest_policy/'metadata.json')['id']
    directory = run/'evaluation/trial'
    (directory/'games').mkdir(parents=True)
    (directory/'replays').mkdir()
    game = native_game('GameOver')
    state = game.to_json()
    labels = [actor, 'random', 'random', 'random']
    row = dict(suite_id='suite', game_id=0, candidate_id=actor, candidate_seat=0, labels=labels,
               start_state=state, **outcome(game))
    if mismatch == 'deal':
        row['start_state'] = native_game('GameOver', rotation=1).to_json()
    if mismatch == 'candidate':
        del row['candidate_seat'], row['labels']
        row['candidate_id'] = 'policy-sha256-v1:'+'0'*64
    if mismatch == 'result':
        row['vp'] = [999]*4
    if mismatch == 'seats':
        row['labels'] = ['random', actor, 'random', 'random']
        row['candidate_seat'] = 1
    (directory/'games/00000000.json').write_text(json.dumps(row))
    payload = dict(format='brass-gui-game/1', start_state=state, moves=[],
                   seats=[dict(name=name, kind='human') for name in labels])
    (directory/'replays/00000000.json').write_text(json.dumps(payload))
    for repeat in range(2):
        report = reconcile_library(tmp_path)
        assert report['missing_evaluation_games'] == int(bool(mismatch))
        assert report['indexed_replays'] == 1
        assert report['added_replays'] == int(not repeat)
        if mismatch:
            record = Archive(tmp_path/'replays').records()[0]
            assert record['provenance'].get('candidate_id') is None


@pytest.mark.parametrize('state,operation', [
    ('run-offline', 'empty-reconcile'),
    ('damaged-checkpoint', 'unrelated-publication'),
    ('policy-only', 'selected-reconcile'),
])
def test_automatic_acceptance_requires_current_verified_checkpoint(coordinator, tmp_path, state, operation):
    from brass_rl.library import adopt_mainline, reconcile_library
    run = tmp_path/'training/runs/accepted'
    tip2 = coordinator.train(tiny_config(), run, max_updates=2).latest_checkpoint
    policy2 = read(tip2/'metadata.json')['id']
    selected = adopt_mainline(tmp_path, run/'updates/000001', expected_tip=None)['mainline_tip']
    assert selected['update'] == 1
    lineage = tmp_path/'players/models/lineage.json'
    backup = tmp_path/'offline'
    if state == 'run-offline':
        run.rename(backup)
    elif state == 'policy-only':
        tip2.rename(backup)
    else:
        payload = tip2/'controller.pt'
        payload.rename(backup)
        payload.write_bytes(b'invalid checkpoint payload')
    if operation == 'empty-reconcile':
        reconcile_library(tmp_path, runs=[])
    elif operation == 'unrelated-publication':
        coordinator.train(tiny_config(), run.parent/'other', max_updates=0)
    else:
        reconcile_library(tmp_path, runs=[run])
    registry = read(lineage)
    assert registry['mainline_tip'] == selected
    assert registry['occurrences'][policy2][0]['lineage'] == 'experimental'
    if state == 'run-offline':
        backup.rename(run)
    elif state == 'policy-only':
        backup.rename(tip2)
    else:
        with pytest.raises(ValueError, match='hash'):
            reconcile_library(tmp_path, runs=[run])
        assert read(lineage)['mainline_tip'] == selected
        backup.replace(payload)
    reconcile_library(tmp_path, runs=[run])
    assert read(lineage)['mainline_tip']['policy_id'] == policy2


def test_manual_publication_respects_another_run_writer(coordinator, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from brass_rl.experiments import writer_lock
    from brass_rl.library import adopt_mainline, register_publication
    run = tmp_path/'training/runs/trial'
    coordinator.train(tiny_config(), run, max_updates=2)
    tip = adopt_mainline(tmp_path, run/'updates/000001', expected_tip=None)['mainline_tip']
    with writer_lock(run), ThreadPoolExecutor(max_workers=1) as worker:
        call = worker.submit(register_publication, tmp_path, run, [run/'policies/000002'])
        with pytest.raises(ValueError, match='active'):
            call.result()
    assert read(tmp_path/'players/models/lineage.json')['mainline_tip'] == tip


@pytest.mark.parametrize('category,bad_key,opaque', [
    ('training', 'experiment', {'owner': 'old'}),
    ('evaluation', 'suite_id', ['old suite']),
    ('evaluation', 'candidate_id', {'actor': 'old'}),
])
def test_unrelated_import_preserves_opaque_recording(coordinator, tmp_path, category, bad_key, opaque):
    from brass_ai.replay_archive import Archive, Recorder, labeled_seats
    from brass_rl.transfer import import_package, pack
    from helpers import native_game
    run = tmp_path/'source/training/runs/original'
    coordinator.train(tiny_config(), run, max_updates=0)
    packet = tmp_path/'packet.tgz'
    pack(run, packet)
    destination = tmp_path/'dest'
    archive = Archive(destination/'replays')
    game = native_game('GameOver')
    provenance = dict(category=category, experiment='old', game=0, suite_id='old suite', candidate_id='old actor')
    provenance[bad_key] = opaque
    recorder = Recorder(archive, start_state=game.to_json(), seats=labeled_seats(['random']*4), provenance=provenance)
    recorder.finish(game)
    original = archive.path(recorder.game_id).read_bytes()
    result = import_package(packet, destination)
    assert result['indexed_replays'] == 1 and result['added_models'] == 1
    assert archive.path(recorder.game_id).read_bytes() == original
    assert json.loads((archive.root/'index.jsonl').read_bytes())['game_id'] == recorder.game_id


@pytest.mark.parametrize('missing,siblings', [('source', True), ('base', True), ('base', False)])
def test_cached_fork_remains_visible_but_requires_fresh_crossing(coordinator, tmp_path, missing, siblings, seat_zero_collection):  # noqa: F811
    from brass_rl.bc_current import fork_bc
    from brass_rl.library import adopt_mainline, reconcile_library
    from test_bc_current import source_checkpoint
    runs = tmp_path/'training/runs'
    root = source_checkpoint(coordinator, runs, max_updates=0)
    tip = adopt_mainline(tmp_path, root, expected_tip=None)['mainline_tip']
    models = tmp_path/'players/models'
    a, b = runs/'a', runs/'b'
    fork_bc(root, a, learner='brass-bc/1')
    if siblings:
        fork_bc(root, b, learner='brass-bc/1')
    original = {p: p.read_bytes() for p in [models/'lineage.json', models/'catalog.json']}
    for run in ([a, b] if siblings else [a]):
        coordinator.train(tiny_config_for(run), run, run/'latest', 1)
    for path, raw in original.items():
        path.write_bytes(raw)
    source = root if missing == 'source' else a/'updates'/root.name
    source.rename(tmp_path/'offline')
    result = reconcile_library(tmp_path, runs=[a])
    registry = read(models/'lineage.json')
    assert registry['branches'][read(a/'experiment.json')['id']]['parent'] == tip
    assert registry['mainline_tip'] == tip
    (tmp_path/'offline').rename(source)
    if siblings:
        # Establish both known competitors, then refresh A offline and B alone online.
        competitors = reconcile_library(tmp_path)['ambiguous_continuations']
        assert len(competitors) == 2
        source.rename(tmp_path/'offline')
        assert reconcile_library(tmp_path, runs=[a])['ambiguous_continuations'] == competitors
        (tmp_path/'offline').rename(source)
        assert reconcile_library(tmp_path, runs=[b])['ambiguous_continuations'] == competitors
        assert read(models/'lineage.json')['mainline_tip'] == tip
    else:
        assert result['ambiguous_continuations'] == []
        reconcile_library(tmp_path, runs=[a])
        assert read(models/'lineage.json')['mainline_tip']['experiment_id'] == read(a/'experiment.json')['id']


def test_positive_contradiction_cannot_replace_proven_fork(coordinator, tmp_path):
    from dataclasses import replace
    from brass_rl.experiments import branch_experiment
    from brass_rl.library import reconcile_library
    from brass_rl.model_inventory import inventory_writer
    from brass_rl.experiments import writer_lock
    runs = tmp_path/'training/runs'
    root = coordinator.train(tiny_config(), runs/'parent', max_updates=0).latest_checkpoint
    child = runs/'child'
    branch_experiment(root, child)
    reconcile_library(tmp_path, runs=[child])
    registry = tmp_path/'players/models/lineage.json'
    before = registry.read_bytes()
    assert read(registry)['branches'][read(child/'experiment.json')['id']]['parent']
    different = coordinator.train(replace(tiny_config(), master_seed=4), tmp_path/'other', max_updates=0).latest_checkpoint
    (child/'updates'/root.name).rename(tmp_path/'offline')
    different.rename(child/'updates'/root.name)
    with pytest.raises(ValueError, match='provenance conflict'):
        with writer_lock(child), inventory_writer(tmp_path) as inventory:
            inventory.register(child)
    assert registry.read_bytes() == before


@pytest.mark.parametrize('keep', [False, True])
def test_registered_download_drops_the_archive_and_dataset_unless_kept(coordinator, tmp_path, monkeypatch, keep):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/kaggle_control'))
    import prepare
    import shutil
    import owner
    from test_bc_current import source_checkpoint
    source = source_checkpoint(coordinator, tmp_path/'training/runs', max_updates=0)
    job = tmp_path/'job'
    dataset = job/'dataset'
    dataset.mkdir(parents=True)
    initial = dataset/'state.bin'
    prepare.seed_bc(source, initial, learner='brass-bc/1')
    seed = read(initial.with_suffix('.json'))
    declaration = dict(initial=seed, run='job-id', deadline=1000, revision='source', kernel='owner/job/1',
                       stage='resume')
    (job/'job.json').write_text(json.dumps(declaration))
    receipt = dict(experiment=seed['experiment'], deadline=1000, revision='source', run='job-id',
                   manifest=seed['manifest'], initial_manifest=seed['manifest'], update=seed['update'],
                   sha256=seed['sha256'], initial_archive=seed['sha256'], reason='manual', outcome='normal')
    def fetch(*args, **kwargs):
        stage = Path(args[args.index('-p')+1])
        shutil.copyfile(initial, stage/'continuation.tar.gz')
        (stage/'return.json').write_text(json.dumps(receipt))
    monkeypatch.setattr(owner, 'kaggle', fetch)
    monkeypatch.setattr(owner, 'provider_status', lambda kernel: 'COMPLETE')
    first = owner.download(job, declaration, project=tmp_path, keep_archive=keep)
    assert Path(first['experiment_path']).is_dir()
    verified = job/'verified'
    assert (verified/'continuation.tar.gz').exists() is keep
    assert dataset.exists() is keep
    assert (verified/'verified.json').is_file() and (verified/'unpacked/state/run').is_dir()
    again = owner.download(job, declaration, project=tmp_path, keep_archive=keep)
    assert again['experiment'] == seed['experiment']
    assert again.get('already_registered', False) is (not keep)


def test_unregistered_download_keeps_the_archive_and_dataset(coordinator, tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/kaggle_control'))
    import prepare
    import shutil
    import owner
    from brass_rl import library
    from test_bc_current import source_checkpoint
    source = source_checkpoint(coordinator, tmp_path/'training/runs', max_updates=0)
    job = tmp_path/'job'
    dataset = job/'dataset'
    dataset.mkdir(parents=True)
    initial = dataset/'state.bin'
    prepare.seed_bc(source, initial, learner='brass-bc/1')
    seed = read(initial.with_suffix('.json'))
    declaration = dict(initial=seed, run='job-id', deadline=1000, revision='source', kernel='owner/job/1',
                       stage='resume')
    (job/'job.json').write_text(json.dumps(declaration))
    receipt = dict(experiment=seed['experiment'], deadline=1000, revision='source', run='job-id',
                   manifest=seed['manifest'], initial_manifest=seed['manifest'], update=seed['update'],
                   sha256=seed['sha256'], initial_archive=seed['sha256'], reason='manual', outcome='normal')
    def fetch(*args, **kwargs):
        stage = Path(args[args.index('-p')+1])
        shutil.copyfile(initial, stage/'continuation.tar.gz')
        (stage/'return.json').write_text(json.dumps(receipt))
    def fail(*args, **kwargs):
        raise ValueError('publication failed')
    monkeypatch.setattr(owner, 'kaggle', fetch)
    monkeypatch.setattr(owner, 'provider_status', lambda kernel: 'COMPLETE')
    monkeypatch.setattr(library, '_publish_kaggle_state', fail)
    with pytest.raises(ValueError, match='publication failed'):
        owner.download(job, declaration, project=tmp_path)
    assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()


def _kaggle_return_fixture(coordinator, project, job, monkeypatch, *, stage='resume', library_project=None):
    from pathlib import Path
    import shutil
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/kaggle_control'))
    import owner
    import prepare
    from test_bc_current import source_checkpoint
    source = source_checkpoint(coordinator, project/'training/runs', max_updates=0)
    dataset = job/'dataset'
    dataset.mkdir(parents=True)
    initial = dataset/'state.bin'
    prepare.seed_bc(source, initial, learner='brass-bc/1')
    seed = read(initial.with_suffix('.json'))
    declaration = dict(initial=seed, run='job-id', deadline=1000, revision='source', kernel='owner/job/1',
                       stage=stage)
    if library_project is not None:
        declaration['library_project'] = str(Path(library_project).resolve())
    (job/'job.json').write_text(json.dumps(declaration))
    receipt = dict(experiment=seed['experiment'], deadline=1000, revision='source', run='job-id',
                   manifest=seed['manifest'], initial_manifest=seed['manifest'], update=seed['update'],
                   sha256=seed['sha256'], initial_archive=seed['sha256'], reason='manual', outcome='normal')
    def fetch(*args, **kwargs):
        stage_dir = Path(args[args.index('-p')+1])
        shutil.copyfile(initial, stage_dir/'continuation.tar.gz')
        (stage_dir/'return.json').write_text(json.dumps(receipt))
    monkeypatch.setattr(owner, 'kaggle', fetch)
    monkeypatch.setattr(owner, 'provider_status', lambda kernel: 'COMPLETE')
    return owner, declaration, seed, initial


@pytest.mark.parametrize('stage', ['proof', 'long'])
def test_proof_and_long_returns_are_not_pruned_after_registration(coordinator, tmp_path, monkeypatch, stage):
    from pathlib import Path
    project, job = tmp_path/'project', tmp_path/'job'
    owner, declaration, _, initial = _kaggle_return_fixture(
        coordinator, project, job, monkeypatch, stage=stage, library_project=project)
    result = owner.download(job, declaration, project=project)
    assert Path(result['experiment_path']).is_dir()
    assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()
    assert not (job/'verified/pruned.json').exists()


def test_ingest_never_prunes_and_rejects_pruned_return_without_mutation(coordinator, tmp_path, monkeypatch):
    from brass_rl.library import ingest_kaggle_return
    project, job = tmp_path/'project', tmp_path/'job'
    owner, declaration, seed, initial = _kaggle_return_fixture(
        coordinator, project, job, monkeypatch, stage='resume', library_project=project)
    owner.download(job, declaration, project=None)
    ingested = owner.download(job, declaration, project=project, local_only=True)
    assert ingested['added_files'] > 0 and ingested['experiment'] == seed['experiment']
    assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()
    assert not (job/'verified/pruned.json').exists()

    owner.download(job, declaration, project=project)
    marker = job/'verified/pruned.json'
    assert marker.is_file() and read(marker)['project'] == str(project.resolve())
    assert not (job/'verified/continuation.tar.gz').exists() and not (job/'dataset').exists()

    (job/'.owner.lock').unlink(missing_ok=True)
    leftover = job/'dataset/sentinel'
    leftover.parent.mkdir()
    leftover.write_bytes(b'untouched')
    before = marker.read_bytes()
    with pytest.raises(ValueError, match='library reconcile'):
        owner.download(job, declaration, project=project, local_only=True)
    with pytest.raises(ValueError):
        ingest_kaggle_return(job/'verified', project)
    assert not (job/'.owner.lock').exists()
    assert leftover.read_bytes() == b'untouched' and marker.read_bytes() == before


def test_pruned_repeat_download_supports_named_run_and_rejects_stale_project(coordinator, tmp_path, monkeypatch):
    from pathlib import Path
    import shutil
    project_a, project_b, job = tmp_path/'project-a', tmp_path/'project-b', tmp_path/'job'
    owner, declaration, seed, initial = _kaggle_return_fixture(
        coordinator, project_a, job, monkeypatch, stage='resume', library_project=project_a)
    from common import extract
    extract(initial, tmp_path/'pre')
    named = project_a/'training/runs/bc-current'
    shutil.copytree(tmp_path/'pre/state/run', named)

    first = owner.download(job, declaration, project=project_a)
    assert Path(first['experiment_path']).resolve() == named.resolve()
    assert not (project_a/'training/runs'/seed['experiment']).exists()
    again = owner.download(job, declaration, project=project_a)
    assert again['already_registered'] is True and Path(again['experiment_path']).resolve() == named.resolve()

    stale_run = project_b/'training/runs'/seed['experiment']
    shutil.copytree(named, stale_run)
    with pytest.raises(ValueError, match='does not hold the run'):
        owner.download(job, declaration, project=project_b)

    job_newer = tmp_path/'job-newer'
    shutil.copytree(job, job_newer, symlinks=True)
    newer = read(job_newer/'verified/verified.json')
    newer.update(update=seed['update']+1, manifest='a'*64)
    (job_newer/'verified/verified.json').write_text(json.dumps(newer))
    (project_b/'training/runs'/('.import-'+seed['sha256']+'.json')).write_text(json.dumps(newer))
    with pytest.raises(ValueError, match='does not hold the run'):
        owner.download(job_newer, declaration, project=project_b)

    bad = read(job/'verified/verified.json')
    bad['control_id'] = 'other-job'
    (job/'verified/verified.json').write_text(json.dumps(bad))
    with pytest.raises(ValueError, match='differs from prepared job'):
        owner.download(job, declaration, project=project_a)


def test_download_retry_after_publish_failure_and_partial_prune_recovery(coordinator, tmp_path, monkeypatch):
    from brass_rl import library
    project, job = tmp_path/'project', tmp_path/'job'
    owner, declaration, seed, initial = _kaggle_return_fixture(
        coordinator, project, job, monkeypatch, stage='resume', library_project=project)
    with monkeypatch.context() as patch:
        patch.setattr(library, '_publish_kaggle_state',
                      lambda *a, **kw: (_ for _ in ()).throw(ValueError('transient')))
        with pytest.raises(ValueError, match='transient'):
            owner.download(job, declaration, project=project)
    assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()
    assert not (job/'verified/pruned.json').exists()

    (job/'verified/pruned.tmp').write_bytes(b'stale')
    result = owner.download(job, declaration, project=project)
    assert result['experiment'] == seed['experiment']
    marker = job/'verified/pruned.json'
    assert marker.is_file() and not (job/'verified/continuation.tar.gz').exists() and not (job/'dataset').exists()

    before = marker.read_bytes()
    (job/'dataset').mkdir()
    (job/'dataset/state.bin').write_bytes(b'leftover')
    (job/'verified/continuation.tar.gz').write_bytes(b'leftover')
    kept = owner.download(job, declaration, project=project, keep_archive=True)
    assert kept['already_registered'] is True and (job/'dataset/state.bin').is_file()
    recovered = owner.download(job, declaration, project=project)
    assert recovered['already_registered'] is True
    assert not (job/'dataset').exists() and not (job/'verified/continuation.tar.gz').exists()
    assert marker.read_bytes() == before


def test_owner_cli_keep_archive_and_alternate_project_root(coordinator, tmp_path, monkeypatch):
    from pathlib import Path
    import shutil
    import sys
    main_project, scratch, job = tmp_path/'main', tmp_path/'scratch', tmp_path/'job'
    owner, declaration, seed, initial = _kaggle_return_fixture(
        coordinator, main_project, job, monkeypatch, stage='resume', library_project=main_project)
    shutil.copytree(main_project/'training/runs/source', scratch/'training/runs/source')
    cap = tmp_path/'.local/share/brass-kaggle-control'/declaration['run']/'owner.json'
    cap.parent.mkdir(parents=True)
    cap.write_text(json.dumps(dict(run=declaration['run'], token='fixture')))
    cap.chmod(0o600)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(owner, 'control', lambda c, action, payload=None: dict(
        run=c['run'], requested=True, progress=None))

    monkeypatch.setattr(sys, 'argv', ['owner.py', str(job), 'download', '--project-root', str(scratch)])
    owner.main()
    assert (scratch/'training/runs'/seed['experiment']).is_dir()
    assert not (main_project/'training/runs'/seed['experiment']).exists()
    assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()
    assert not (job/'verified/pruned.json').exists()

    for argv in (
        ['owner.py', str(job), 'download', '--keep-archive'],
        ['owner.py', str(job), 'watch', '--wait-download', '--keep-archive'],
        ['owner.py', str(job), 'stop', '--wait-download', '--keep-archive'],
    ):
        monkeypatch.setattr(sys, 'argv', argv)
        owner.main()
        assert (job/'verified/continuation.tar.gz').is_file() and initial.is_file()
        assert not (job/'verified/pruned.json').exists()

    monkeypatch.setattr(sys, 'argv', ['owner.py', str(job), 'download'])
    owner.main()
    assert (main_project/'training/runs'/seed['experiment']).is_dir()
    assert not (job/'verified/continuation.tar.gz').exists() and not (job/'dataset').exists()
    assert read(job/'verified/pruned.json')['project'] == str(main_project.resolve())

