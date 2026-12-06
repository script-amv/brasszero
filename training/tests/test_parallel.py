# SPDX-License-Identifier: Apache-2.0
"""Tests for WorkerPool, SharedWeightBuffer, BatchArena, and failure/resource guards."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from brass_rl.config import ModelConfig
from brass_rl.model import BrassPolicy
from brass_rl.parallel import (
    BatchArenaReader,
    BatchArenaWriter,
    SharedWeightBuffer,
    WorkerPool,
    detect_usable_cpus,
    resolve_workers,
)
from brass_rl.schema import ComponentData


def _tiny_model(seed: int = 17) -> BrassPolicy:
    torch.manual_seed(seed)
    components = ComponentData.load()
    return BrassPolicy(
        ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1),
        components.schema,
        components,
    )


def test_resolve_workers_precedence_and_validation(monkeypatch, tmp_path):
    monkeypatch.delenv("BRASS_WORKERS", raising=False)
    assert resolve_workers() == 1
    assert resolve_workers(3) == 3
    assert resolve_workers("4") == 4

    monkeypatch.setenv("BRASS_WORKERS", "6")
    assert resolve_workers() == 6
    assert resolve_workers(2) == 2

    monkeypatch.setenv("BRASS_WORKERS", "auto")
    auto_count = resolve_workers()
    assert 1 <= auto_count <= 16

    for bad in (0, -1, True, False, 1.5, "", "abc", "0", "-2"):
        with pytest.raises(ValueError):
            resolve_workers(bad)

    # cgroup v2 parsing (matches live Vast container 1536000/100000 -> 15)
    v2 = tmp_path / "cpu.max"
    v2.write_text("1536000 100000\n")
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(32)))
    assert detect_usable_cpus(v2_path=v2, v1_quota_path=tmp_path / "none1", v1_period_path=tmp_path / "none2") == 15

    # Cap at 16 when cgroup is unlimited ("max") on a 32-core host
    v2.write_text("max 100000\n")
    assert detect_usable_cpus(v2_path=v2, v1_quota_path=tmp_path / "none1", v1_period_path=tmp_path / "none2") == 16

    # cgroup v1 fallback
    v1_q = tmp_path / "quota"
    v1_p = tmp_path / "period"
    v1_q.write_text("400000\n")
    v1_p.write_text("100000\n")
    assert detect_usable_cpus(v2_path=tmp_path / "missing", v1_quota_path=v1_q, v1_period_path=v1_p) == 4


def test_shared_weight_buffer_bit_identity_and_ordered_grad_accumulation(tmp_path):
    m1 = _tiny_model(1)
    m2 = _tiny_model(2)
    path = tmp_path / "weights.bin"
    buf = SharedWeightBuffer.create_for_model(path, m1)
    try:
        assert path.stat().st_size < 64 * 1024 * 1024
        buf.pack_weights("actor", m1)
        buf.unpack_weights("actor", m2)
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)

        # Simulate 4 slots with distinct non-commutative float32 gradients.
        expected = [None for _ in m1.parameters()]
        for slot in range(4):
            torch.manual_seed(100 + slot)
            for idx, p in enumerate(m1.parameters()):
                if idx == 0 and slot == 1:
                    p.grad = None  # exercise None grad slot
                else:
                    g = torch.randn_like(p) * (10.0 ** (slot - 2))
                    p.grad = g
                    if expected[idx] is None:
                        expected[idx] = g.clone()
                    else:
                        expected[idx].add_(g)
            buf.write_grads("actor", slot, m1)

        m2.zero_grad(set_to_none=True)
        buf.accumulate_grads("actor", [0, 1, 2, 3], m2)
        for p, want in zip(m2.parameters(), expected):
            assert p.grad is not None
            assert torch.equal(p.grad, want)
    finally:
        buf.close()


def test_batch_arena_sharding_and_zero_copy_views(tmp_path):
    writer = BatchArenaWriter(tmp_path / "arena", "test", max_shard_bytes=1024)
    arrays = [np.arange(i * 10, i * 10 + 128, dtype=np.float32) for i in range(6)]
    descs = [writer.write_array(a) for a in arrays]
    paths = writer.close()
    assert len(paths) >= 3
    assert all(Path(p).stat().st_size <= 1024 for p in paths)

    reader = BatchArenaReader(paths)
    try:
        for arr, desc in zip(arrays, descs):
            got = reader.read_array(desc)
            np.testing.assert_array_equal(got, arr)
            assert got.flags.writeable
            t = torch.as_tensor(got)
            assert torch.equal(t, torch.from_numpy(arr))
            del t, got
    finally:
        reader.close()


def test_f1_worker_exception_keeps_pool_synchronized():
    model = _tiny_model(3)
    with WorkerPool(2, model) as pool:
        info = pool.worker_info()
        assert len(info) == 2
        assert all(row["torch_threads"] == 1 for row in info)
        # Send one invalid command and one valid command in the same batch:
        # pool must drain all pipes and remain healthy for subsequent work.
        with pytest.raises(ValueError, match="unknown worker command"):
            pool.map_tasks([("info",), ("bogus_cmd",)])
        after = pool.worker_info()
        assert len(after) == 2


def test_f2_worker_sigkill_detected_quickly_and_cleans_up():
    import threading
    model = _tiny_model(4)
    pool = WorkerPool(2, model)
    tmp_dir = pool.tmp_dir
    pids = pool.worker_pids
    assert tmp_dir.is_dir()

    def killer():
        time.sleep(0.15)
        try:
            os.kill(pids[0], signal.SIGKILL)
        except ProcessLookupError:
            pass

    t = threading.Thread(target=killer)
    t.start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="crashed|died"):
        pool.map_tasks([("sleep", 30.0), ("sleep", 30.0)])
    elapsed = time.monotonic() - started
    t.join(timeout=2.0)
    assert elapsed < 5.0
    assert pool.closed
    assert not tmp_dir.exists()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_f5_workers_ignore_sigterm_and_close_cleanly():
    model = _tiny_model(5)
    pool = WorkerPool(2, model)
    tmp_dir = pool.tmp_dir
    pids = pool.worker_pids
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    time.sleep(0.1)
    # Workers ignored SIGTERM and still answer requests cleanly.
    assert len(pool.worker_info()) == 2
    pool.close()
    assert not tmp_dir.exists()
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_f6_parent_sigkill_triggers_worker_self_exit(tmp_path):
    ready_file = tmp_path / "ready.json"
    script = (
        "import json, time\n"
        "from pathlib import Path\n"
        "from brass_rl.config import ModelConfig\n"
        "from brass_rl.model import BrassPolicy\n"
        "from brass_rl.parallel import WorkerPool\n"
        "from brass_rl.schema import ComponentData\n"
        "c = ComponentData.load()\n"
        "m = BrassPolicy(ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1), c.schema, c)\n"
        "pool = WorkerPool(2, m)\n"
        f"Path({str(ready_file)!r}).write_text(json.dumps({{'pids': list(pool.worker_pids), 'tmp': str(pool.tmp_dir)}}))\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], env=dict(os.environ))
    try:
        deadline = time.monotonic() + 30.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, "coordinator exited prematurely"
            time.sleep(0.05)
        assert ready_file.exists(), "coordinator failed to start WorkerPool"
        data = json.loads(ready_file.read_text())
        worker_pids = data["pids"]
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)
        # All workers must detect parent liveness EOF and exit within <= 2 s.
        exit_deadline = time.monotonic() + 2.0
        while time.monotonic() < exit_deadline:
            alive = []
            for pid in worker_pids:
                try:
                    os.kill(pid, 0)
                    alive.append(pid)
                except ProcessLookupError:
                    pass
            if not alive:
                break
            time.sleep(0.05)
        assert not alive, f"orphaned workers remained after parent SIGKILL: {alive}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        if ready_file.exists():
            tmp_dir = Path(json.loads(ready_file.read_text())["tmp"])
            if tmp_dir.exists():
                import shutil
                shutil.rmtree(tmp_dir, ignore_errors=True)


def test_f8_rlimit_fsize_and_no_share_memory(tmp_path):
    script = (
        "import resource, torch\n"
        "from pathlib import Path\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))\n"
        "def forbid(*a, **kw):\n"
        "    raise AssertionError('share_memory_() must never be called')\n"
        "torch.Tensor.share_memory_ = forbid\n"
        "from brass_rl.config import ModelConfig\n"
        "from brass_rl.model import BrassPolicy\n"
        "from brass_rl.parallel import WorkerPool\n"
        "from brass_rl.schema import ComponentData\n"
        "c = ComponentData.load()\n"
        "m = BrassPolicy(ModelConfig(), c.schema, c)\n"
        "with WorkerPool(2, m) as pool:\n"
        "    pool.sync_weights('actor', m)\n"
        "    pool.sync_weights('critic', m)\n"
        "    info = pool.worker_info()\n"
        "    assert len(info) == 2\n"
        "    for p in pool.tmp_dir.rglob('*'):\n"
        "        if p.is_file():\n"
        "            assert p.stat().st_size < 64 * 1024 * 1024\n"
    )
    res = subprocess.run([sys.executable, "-c", script], env=dict(os.environ), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_f9_dirty_omp_env_forces_spawn_and_pins_worker_threads():
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    env.pop("MKL_NUM_THREADS", None)
    script = (
        "import json\n"
        "from brass_rl.config import ModelConfig\n"
        "from brass_rl.model import BrassPolicy\n"
        "from brass_rl.parallel import WorkerPool\n"
        "from brass_rl.schema import ComponentData\n"
        "c = ComponentData.load()\n"
        "m = BrassPolicy(ModelConfig(entity_dim=4, context_dim=8, recurrent_dim=4, message_passing_rounds=1), c.schema, c)\n"
        "with WorkerPool(2, m) as pool:\n"
        "    print(json.dumps({'method': pool.start_method, 'clean': pool.env_was_clean, 'info': pool.worker_info()}))\n"
    )
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert data["method"] == "spawn"
    assert data["clean"] is False
    assert len(data["info"]) == 2
    for w in data["info"]:
        assert w["torch_threads"] == 1
        assert w["env"]["OMP_NUM_THREADS"] == "1"
        assert w["env"]["MKL_NUM_THREADS"] == "1"


def test_cli_workers_help_and_validation():
    for subcmd in ("train", "train-bc"):
        res = subprocess.run(
            [sys.executable, "-m", "brass_rl", subcmd, "--help"],
            env=dict(os.environ),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        assert "--workers" in res.stdout
