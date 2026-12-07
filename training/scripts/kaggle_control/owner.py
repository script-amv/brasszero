# SPDX-License-Identifier: Apache-2.0
"""Owner commands. Credentials are loaded only from the private Mac file."""
import argparse
from contextlib import nullcontext
import errno
import re
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time

from common import control, digest, extract, read, write
from campaign import lock as owner_lock, route_stop


def show(value):
    print(json.dumps(value, sort_keys=True),flush=True)


def kaggle(*args, capture=False):
    executable = shutil.which('kaggle') or str(Path.home()/'.local/bin/kaggle')
    return subprocess.run([executable,*map(str,args)],check=True,text=True,capture_output=capture)


def validate_prefix(old, new):
    # Every historical model, journal, replay and session stays byte-identical.
    # A prior sealed latest is pinned for retention before it leaves Kaggle.
    for sub in ('run/updates','run/policies','run/weights','replays/games','sessions'):
        for path in (old/sub).rglob('*'):
            if path.is_file():
                other = new/path.relative_to(old)
                if not other.is_file() or digest(path) != digest(other):
                    raise ValueError('changed prior state file '+str(path.relative_to(old)))
    for name in ('experiment.json','config.json'):
        if digest(old/'run'/name) != digest(new/'run'/name):
            raise ValueError('experiment or configuration changed')


def save_stop(directory, result, sent, confirmed, purpose='operator'):
    path = directory/'stop-receipt.json'
    with owner_lock(directory):
        if not path.exists():
            write(path,dict(run=result['run'],requested=True,requested_at=sent,confirmed_at=confirmed,purpose=purpose))
        return read(path)


def remember(directory, job, remote):
    phases = ['bootstrap','training','ack_stopping','checkpoint_saved','exporting','export_ready']
    def rank(row):
        return (-1,-1) if not row else (phases.index(row['phase']),row['seq'])
    path = directory/'last-status.json'
    with owner_lock(directory):
        prior = read(path) if path.exists() else {}
        progress = max([prior.get('progress'),remote.get('progress')],key=rank)
        result = dict(run=job['run'],requested=bool(remote['requested'] or prior.get('requested')
                      or (directory/'stop-receipt.json').exists()),progress=progress)
        write(path,result)
        return result


def stop_target(directory, job):
    # Linearize an owner stop with publication of the proof's single successor.
    with owner_lock(directory.parent):
        active = route_stop(directory,job)
        if active is not None:
            return active
        if job.get('stage') != 'proof':
            return directory
        with owner_lock(directory):
            halt = directory/'operator-halt.json'
            if not halt.exists():
                write(halt,dict(at=time.time(),run=job['run']))
            successor = directory/'successor.json'
            if not successor.exists():
                return directory
            chosen = read(successor)
            target = directory.parent / Path(chosen['directory']).name
            next_job = read(target/'job.json')
            if next_job['run'] != chosen['run'] or next_job['proof_run'] != job['run']:
                raise ValueError('campaign successor identity mismatch')
            return target


def provider_status(kernel):
    status = kaggle('kernels','status',kernel,capture=True).stdout.strip()
    value = re.fullmatch(re.escape(kernel) + r' has status "(?:KernelWorkerStatus[.])?([A-Za-z_]+)"',status.splitlines()[0],re.I)
    if not value:
        raise ValueError('unrecognized Kaggle status: '+status)
    return value.group(1).upper()


def prune(directory, dest, project=None):
    """Remove the copies that registration made redundant: the return archive and the job's input dataset."""
    from brass_rl.experiments import atomic, encoded, sync_dir
    marker = dest/'pruned.json'
    if not marker.exists():
        record = dict(removed=['verified/continuation.tar.gz', 'dataset'])
        if project is not None:
            record['project'] = str(Path(project).resolve())
        atomic(marker, encoded(record))
    (dest/'continuation.tar.gz').unlink(missing_ok=True)
    sync_dir(dest)
    dataset = directory/'dataset'
    if dataset.exists():
        shutil.rmtree(dataset)
    sync_dir(directory)


def _verified_pruned(dest, job, project):
    from brass_rl.transfer import experiments_under
    summary = read(dest/'verified.json')
    sha = summary.get('sha256') if isinstance(summary, dict) else None
    update = summary.get('update') if isinstance(summary, dict) else None
    if (not isinstance(summary, dict) or summary.get('control_id') != job['run']
            or summary.get('experiment') != job['initial']['experiment']
            or summary.get('kernel') != job['kernel'] or summary.get('deadline') != job['deadline']
            or summary.get('revision') != job['revision']
            or not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
            or type(update) is not int or update < 0):
        raise ValueError('pruned verification receipt differs from prepared job')
    runs = Path(project)/'training/runs' if project is not None else None
    registered = experiments_under(runs).get(summary['experiment']) if runs is not None and runs.is_dir() else None
    boundary = registered/'updates'/('%06d' % update) if registered is not None else None
    receipt_path = runs/('.import-'+sha+'.json') if runs is not None else None
    if (registered is None or not (boundary/'manifest.json').is_file()
            or digest(boundary/'manifest.json') != summary.get('manifest')
            or not receipt_path.is_file()):
        raise ValueError('the return archive was removed after registration; this project does not hold the run')
    imported = read(receipt_path)
    if (not isinstance(imported, dict) or
            any(imported.get(k) != summary.get(k) for k in ('sha256', 'experiment', 'update', 'manifest', 'control_id'))):
        raise ValueError('registered import receipt differs from pruned return')
    return summary, registered


def download(directory, job, *, project=None, local_only=False, keep_archive=False):
    import os
    from train_run import verify
    dest = directory/'verified'
    with nullcontext() if local_only else owner_lock(directory):
        if (dest/'pruned.json').is_file():
            if local_only:
                raise ValueError('the sealed return archive was removed after registration; '
                                 'use library reconcile to repair derived metadata')
            summary, registered = _verified_pruned(dest, job, project)
            if not keep_archive:
                prune(directory, dest, project)
            return dict(summary, already_registered=True, experiment_path=str(registered.resolve()))
        if local_only and not dest.is_dir():
            raise ValueError('sealed local return is missing')
        with tempfile.TemporaryDirectory(prefix='download-',dir=None if local_only else directory) as tmp:
            stage = Path(tmp)/'package'
            stage.mkdir()
            if dest.exists():
                for name in ('return.json','continuation.tar.gz'):
                    try:
                        os.link(dest/name,stage/name)
                    except OSError as exc:
                        if exc.errno != errno.EXDEV:
                            raise
                        shutil.copyfile(dest/name,stage/name)
            else:
                if provider_status(job['kernel']) != 'COMPLETE':
                    raise ValueError('pinned Kaggle version has not completed publication')
                kaggle('kernels','output',job['kernel'],'-p',stage,'--file-pattern','^(continuation[.]tar[.]gz|return[.]json)$')
            receipt = read(stage/'return.json')
            archive = stage/'continuation.tar.gz'
            if (receipt['deadline'] != job['deadline'] or digest(archive) != receipt['sha256'] or receipt['run'] != job['run'] or
                    receipt['revision'] != job['revision'] or receipt['experiment'] != job['initial']['experiment'] or
                    receipt['initial_archive'] != job['initial']['sha256']):
                raise ValueError('wrong return archive, source, or run')
            if dest.is_dir() and read(dest/'verified.json').get('sha256') != receipt['sha256']:
                raise ValueError('sealed archive differs from local verification')
            if receipt.get('initial_manifest') != job['initial']['manifest']:
                raise ValueError('return seed manifest differs from prepared job')
            extract(archive,stage/'.unpacked')
            (stage/'unpacked').symlink_to('.unpacked', target_is_directory=True)
            state = stage/'unpacked/state'
            initial_archive = directory/'dataset/state.bin'
            if digest(initial_archive) != receipt['initial_archive']:
                raise ValueError('stored starting archive changed')
            extract(initial_archive,Path(tmp)/'initial')
            validate_prefix(Path(tmp)/'initial/state',state)
            summary = verify(state)
            if summary['manifest'] != receipt['manifest'] or summary['update'] != receipt['update']:
                raise ValueError('returned tip differs from provider receipt')
            summary['sha256'] = receipt['sha256']
            summary.update(control_id=job['run'],kernel=job['kernel'],revision=job['revision'],
                           deadline=job['deadline'],reason=receipt['reason'],ack_at=receipt.get('ack_at'),
                           outcome=receipt['outcome'],requested_at=receipt.get('requested_at'))
            if dest.exists():
                if read(dest/'verified.json') != summary:
                    raise ValueError('stale local verification receipt differs from pinned return')
                if not local_only:
                    validate_prefix(state,dest/'unpacked/state')
            else:
                write(stage/'verified.json',summary)
                os.rename(stage,dest)
                state = dest/'unpacked/state'
            if project is not None:
                from brass_rl.library import _publish_kaggle_state
                result = _publish_kaggle_state(state, project, summary)
                # Only a successful registration of an ordinary continuation makes the copies redundant.
                # Proof and long campaign segments still read them.
                target_project = job.get('library_project')
                same_project = not target_project or Path(project).resolve() == Path(target_project).resolve()
                if not (local_only or keep_archive) and job.get('stage') == 'resume' and same_project:
                    prune(directory, dest, project)
                return result
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('command', choices=['status','stop','proof-stop','download','watch','ingest'])
    parser.add_argument('--wait-download', action='store_true')
    parser.add_argument('--project-root', type=Path, help='destination data project for local library ingestion')
    parser.add_argument('--keep-archive', action='store_true',
                        help='keep the return archive and input dataset after registration')
    args = parser.parse_args()
    directory = args.directory.resolve()
    job = read(directory/'job.json')
    if args.command == 'stop':
        directory = stop_target(directory,job)
        job = read(directory/'job.json')
    project = args.project_root or job.get('library_project')
    if (args.command in ('download', 'ingest') or args.wait_download) and not project:
        parser.error('set --project-root to the destination data project')
    if args.command in ('download', 'ingest'):
        show(download(directory, job, project=Path(project), local_only=args.command == 'ingest',
                      keep_archive=args.keep_archive))
        return
    key = Path.home()/'.local/share/brass-kaggle-control'/job['run']/'owner.json'
    if key.is_symlink() or stat.S_IMODE(key.stat().st_mode) != 0o600:
        raise ValueError('owner capability must be a mode-0600 file')
    cap = read(key)
    if cap['run'] != job['run']:
        raise ValueError('wrong owner capability')
    if args.command in ('stop','proof-stop'):
        testing = args.command == 'proof-stop'
        if testing and job.get('stage') != 'proof':
            raise ValueError('proof-stop is restricted to the proof session')
        intent = directory/'stop-intent.json'
        with owner_lock(directory):
            halt = directory/'operator-halt.json'
            if testing and halt.exists():
                raise ValueError('operator already ended this campaign')
            if not testing and not halt.exists():
                write(halt,dict(at=time.time(),run=job['run']))
            if not intent.exists():
                write(intent,dict(requested_at=int(time.time()*1000)))
            payload = read(intent)
        result = control(cap,'stop',payload)
        show(save_stop(directory,result,payload['requested_at']/1000,time.time(),'proof' if testing else 'operator'))
        if not args.wait_download:
            return
    while True:
        try:
            show(remember(directory,job,control(cap,'status')))
        except OSError:
            print('Control status unavailable; checking Kaggle publication.',flush=True)
        status = provider_status(job['kernel'])
        print(status,flush=True)
        if status == 'COMPLETE':
            if args.wait_download:
                show(download(directory, job, project=Path(project), keep_archive=args.keep_archive))
            return
        if status in ('ERROR','CANCELLED','CANCELED','CANCEL_REQUESTED','CANCEL_ACKNOWLEDGED','FAILED'):
            raise RuntimeError('provider ended without a confirmed normal publication')
        if args.command == 'status':
            return
        time.sleep(90)


if __name__ == '__main__':
    main()
