# SPDX-License-Identifier: Apache-2.0
"""Persistent CPU worker pool with file-backed shared memory for BrassZero training.

Stage A (bit-identical brass-bc/1) infrastructure:
- File-backed mmap SharedWeightBuffer (no /dev/shm or torch.Tensor.share_memory_())
- Sharded BatchArena (every shard <= 32 MiB, well under bounded.py's 64 MiB RLIMIT_FSIZE)
- Exact sequential-order gradient accumulation and monitor reduction
- Pre-fork OpenMP/MKL thread hygiene with automatic spawn fallback
- Parent liveness pipe + worker SIGINT/SIGTERM ignore for clean teardown
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import gc
import hashlib
import json
import mmap
import multiprocessing as mp
from multiprocessing import connection
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .board_cache import fixed_boards
from .config import ModelConfig
from .distributions import policy_stats
from .features import (EncodedCandidates, EncodedEvent, EncodedObservation, EncodedPublic,
                       _counts, _encode_transition, _public, encode_candidates)
from .model import BrassPolicy
from .ppo import (_PreparedSequence, _finite, _replay_seat_batched,
                  _sequence_stats_batched_prepared, ppo_loss)
from .schema import ComponentData

MAX_AUTO_WORKERS = 16
MAX_ARENA_SHARD_BYTES = 32 * 1024 * 1024
MAX_GRAD_SLOTS = 4

_PUBLIC_FIELDS = tuple(f.name for f in fields(EncodedPublic))
_CANDIDATE_FIELDS = tuple(f.name for f in fields(EncodedCandidates))

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
) + (("VECLIB_MAXIMUM_THREADS",) if sys.platform == "darwin" else ())

_INITIAL_THREAD_ENV_CLEAN = all(os.environ.get(name) == "1" for name in _THREAD_ENV_VARS)


def _align(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _parse_cgroup_cpus(
    v2_path: Path = Path("/sys/fs/cgroup/cpu.max"),
    v1_quota_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    v1_period_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
) -> Optional[int]:
    try:
        if v2_path.is_file():
            parts = v2_path.read_text().strip().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        if v1_quota_path.is_file() and v1_period_path.is_file():
            quota = int(v1_quota_path.read_text().strip())
            period = int(v1_period_path.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def detect_usable_cpus(
    *,
    v2_path: Path = Path("/sys/fs/cgroup/cpu.max"),
    v1_quota_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    v1_period_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    cap: int = MAX_AUTO_WORKERS,
) -> int:
    """Return usable CPU count respecting cgroup v2/v1 quotas and CPU affinity."""
    if hasattr(os, "sched_getaffinity"):
        try:
            host = len(os.sched_getaffinity(0))
        except OSError:
            host = os.cpu_count() or 1
    else:
        host = os.cpu_count() or 1
    cgroup = _parse_cgroup_cpus(v2_path=v2_path, v1_quota_path=v1_quota_path, v1_period_path=v1_period_path)
    usable = min(host, cgroup) if cgroup is not None else host
    return max(1, min(int(usable), cap))


def resolve_workers(requested: Any = None) -> int:
    """Resolve effective worker count from explicit argument, BRASS_WORKERS env, or default 1."""
    from_env = False
    value = requested
    if value is None:
        env_val = os.environ.get("BRASS_WORKERS")
        if env_val is None or not env_val.strip():
            return 1
        value = env_val
        from_env = True
    if isinstance(value, bool):
        raise ValueError("workers must be a positive integer or 'auto', not bool")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("workers must be >= 1")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            if from_env:
                return 1
            raise ValueError("workers must be a positive integer or 'auto'")
        if text.lower() == "auto":
            return detect_usable_cpus()
        try:
            parsed = int(text, 10)
        except ValueError as exc:
            raise ValueError("workers must be a positive integer or 'auto', got %r" % (value,)) from exc
        if parsed < 1:
            raise ValueError("workers must be >= 1")
        return parsed
    raise ValueError("workers must be a positive integer or 'auto', got %r" % (value,))


def choose_start_method() -> Tuple[str, bool]:
    """Ensure thread env vars are 1 and pick 'fork' (clean Linux) or 'spawn'."""
    env_clean = _INITIAL_THREAD_ENV_CLEAN and all(os.environ.get(name) == "1" for name in _THREAD_ENV_VARS)
    for name in _THREAD_ENV_VARS:
        if os.environ.get(name) != "1":
            os.environ[name] = "1"
    forced = os.environ.get("BRASS_MP_START", "").strip().lower()
    if forced == "spawn":
        return "spawn", env_clean
    if forced and forced != "fork":
        raise ValueError("BRASS_MP_START must be 'fork' or 'spawn', got %r" % (forced,))
    if sys.platform == "linux" and env_clean and torch.get_num_interop_threads() == 1:
        return "fork", env_clean
    return "spawn", env_clean


@dataclass(frozen=True)
class SharedWeightSpec:
    path: str
    param_shapes: Tuple[Tuple[int, ...], ...]
    total_elems: int
    tensor_bytes: int
    flags_bytes: int
    total_size: int


class SharedWeightBuffer:
    """File-backed mmap holding actor/critic weights and up to 4 per-fragment grad slots."""

    def __init__(self, spec: SharedWeightSpec, *, create: bool = False):
        self.spec = spec
        self.param_slices: Tuple[Tuple[int, int], ...] = self._build_slices(spec.param_shapes)
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC if create else os.O_RDWR
        self._fd = os.open(spec.path, flags, 0o600)
        if create:
            os.ftruncate(self._fd, spec.total_size)
        self._mm: Optional[mmap.mmap] = mmap.mmap(self._fd, spec.total_size, access=mmap.ACCESS_WRITE)
        self._closed = False
        self._views: Dict[str, Any] = {}
        self._init_views()

    @staticmethod
    def _build_slices(shapes: Sequence[Tuple[int, ...]]) -> Tuple[Tuple[int, int], ...]:
        slices = []
        offset = 0
        for shape in shapes:
            numel = 1
            for dim in shape:
                numel *= dim
            slices.append((offset, offset + numel))
            offset += numel
        return tuple(slices)

    @classmethod
    def create_for_model(cls, path: Path, model: torch.nn.Module) -> "SharedWeightBuffer":
        params = list(model.parameters())
        if not params:
            raise ValueError("model has no parameters")
        shapes = []
        total_elems = 0
        for p in params:
            if p.dtype != torch.float32:
                raise ValueError("SharedWeightBuffer requires float32 parameters, got %s" % (p.dtype,))
            shapes.append(tuple(p.shape))
            total_elems += p.numel()
        tensor_bytes = _align(total_elems * 4, 64)
        flags_bytes = _align(MAX_GRAD_SLOTS * len(params), 64)
        total_size = 10 * tensor_bytes + 2 * flags_bytes
        spec = SharedWeightSpec(
            path=str(path),
            param_shapes=tuple(shapes),
            total_elems=total_elems,
            tensor_bytes=tensor_bytes,
            flags_bytes=flags_bytes,
            total_size=total_size,
        )
        return cls(spec, create=True)

    def _init_views(self) -> None:
        mm = self._mm
        assert mm is not None
        n = self.spec.total_elems
        tb = self.spec.tensor_bytes
        fb = self.spec.flags_bytes
        num_p = len(self.spec.param_shapes)
        self._views["actor_weights"] = torch.frombuffer(mm, dtype=torch.float32, count=n, offset=0)
        self._views["critic_weights"] = torch.frombuffer(mm, dtype=torch.float32, count=n, offset=tb)
        self._views["actor_grads"] = tuple(
            torch.frombuffer(mm, dtype=torch.float32, count=n, offset=(2 + s) * tb)
            for s in range(MAX_GRAD_SLOTS)
        )
        self._views["critic_grads"] = tuple(
            torch.frombuffer(mm, dtype=torch.float32, count=n, offset=(6 + s) * tb)
            for s in range(MAX_GRAD_SLOTS)
        )
        self._views["actor_has_grad"] = np.frombuffer(
            mm, dtype=np.uint8, count=MAX_GRAD_SLOTS * num_p, offset=10 * tb
        ).reshape(MAX_GRAD_SLOTS, num_p)
        self._views["critic_has_grad"] = np.frombuffer(
            mm, dtype=np.uint8, count=MAX_GRAD_SLOTS * num_p, offset=10 * tb + fb
        ).reshape(MAX_GRAD_SLOTS, num_p)

    def _weight_view(self, role: str) -> torch.Tensor:
        if role not in ("actor", "critic"):
            raise ValueError("unknown weight role: %r" % (role,))
        return self._views[role + "_weights"]

    def pack_weights(self, role: str, model: torch.nn.Module) -> None:
        buf = self._weight_view(role)
        with torch.no_grad():
            for p, (start, end) in zip(model.parameters(), self.param_slices):
                buf[start:end].copy_(p.detach().reshape(-1))

    def unpack_weights(self, role: str, model: torch.nn.Module) -> None:
        buf = self._weight_view(role)
        with torch.no_grad():
            for p, (start, end) in zip(model.parameters(), self.param_slices):
                p.detach().copy_(buf[start:end].view_as(p))

    def write_grads(self, role: str, slot: int, model: torch.nn.Module) -> None:
        if not 0 <= slot < MAX_GRAD_SLOTS:
            raise ValueError("invalid grad slot %d" % slot)
        grad_buf = self._views[role + "_grads"][slot]
        has_grad = self._views[role + "_has_grad"]
        with torch.no_grad():
            for idx, (p, (start, end)) in enumerate(zip(model.parameters(), self.param_slices)):
                if p.grad is None:
                    has_grad[slot, idx] = 0
                else:
                    has_grad[slot, idx] = 1
                    grad_buf[start:end].copy_(p.grad.detach().reshape(-1))

    def accumulate_grads(self, role: str, slots: Sequence[int], model: torch.nn.Module) -> None:
        """Accumulate slot gradients into model.parameters() in exact slot order."""
        grad_slots = self._views[role + "_grads"]
        has_grad = self._views[role + "_has_grad"]
        params = list(model.parameters())
        with torch.no_grad():
            for slot in slots:
                grad_buf = grad_slots[slot]
                for idx, (p, (start, end)) in enumerate(zip(params, self.param_slices)):
                    if has_grad[slot, idx]:
                        g = grad_buf[start:end].view_as(p)
                        if p.grad is None:
                            p.grad = g.clone()
                        else:
                            p.grad.add_(g)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._views.clear()
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                gc.collect()
                self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


ArrayDesc = Tuple[int, int, Tuple[int, ...], str]


class BatchArenaWriter:
    """Write NumPy arrays into size-bounded shard files (<= max_shard_bytes each)."""

    def __init__(self, shard_dir: Path, prefix: str, max_shard_bytes: int = MAX_ARENA_SHARD_BYTES):
        self.shard_dir = Path(shard_dir)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = max_shard_bytes
        self._paths: List[str] = []
        self._file = None
        self._shard_idx = -1
        self._offset = 0

    def _open_next_shard(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
        self._shard_idx += 1
        path = self.shard_dir / ("%s-s%03d.bin" % (self.prefix, self._shard_idx))
        self._paths.append(str(path))
        self._file = open(path, "wb")
        self._offset = 0

    def write_array(self, array: np.ndarray) -> ArrayDesc:
        arr = np.ascontiguousarray(array)
        raw = arr.tobytes()
        nbytes = len(raw)
        if self._file is None:
            self._open_next_shard()
        aligned = _align(self._offset, 8)
        if aligned + nbytes > self.max_shard_bytes and self._offset > 0:
            self._open_next_shard()
            aligned = 0
        if aligned > self._offset:
            self._file.write(b"\x00" * (aligned - self._offset))
            self._offset = aligned
        start = self._offset
        if nbytes:
            self._file.write(raw)
            self._offset += nbytes
        return (self._shard_idx, start, tuple(arr.shape), arr.dtype.str)

    def write_public(self, pub: EncodedPublic) -> Tuple[ArrayDesc, ...]:
        return tuple(self.write_array(getattr(pub, name)) for name in _PUBLIC_FIELDS)

    def write_candidates(self, cand: EncodedCandidates) -> Tuple[ArrayDesc, ...]:
        return tuple(self.write_array(getattr(cand, name)) for name in _CANDIDATE_FIELDS)

    def write_event(self, ev: EncodedEvent) -> Tuple[int, int, Tuple[ArrayDesc, ...],
                                                     Tuple[ArrayDesc, ...], Tuple[ArrayDesc, ...]]:
        return (
            int(ev.ply),
            int(ev.actor),
            self.write_candidates(ev.move),
            self.write_public(ev.state),
            self.write_public(ev.delta),
        )

    def write_observation(self, obs: EncodedObservation) -> Tuple[Tuple[ArrayDesc, ...], ArrayDesc,
                                                                  Tuple[ArrayDesc, ...]]:
        return (
            self.write_public(obs),
            self.write_array(obs.hand),
            self.write_candidates(obs.candidates),
        )

    def close(self) -> Tuple[str, ...]:
        if self._file is not None:
            # Ensure every shard file is non-empty so mmap(fd, 0) succeeds.
            if self._offset == 0:
                self._file.write(b"\x00" * 8)
                self._offset = 8
            self._file.flush()
            self._file.close()
            self._file = None
        return tuple(self._paths)


class BatchArenaReader:
    """Zero-copy read-only (ACCESS_COPY) mmap reader over sharded BatchArena files."""

    def __init__(self, shard_paths: Sequence[str]):
        self._paths = tuple(shard_paths)
        self._fds: Dict[int, int] = {}
        self._mmaps: Dict[int, mmap.mmap] = {}

    def _get_mmap(self, shard_idx: int) -> mmap.mmap:
        mm = self._mmaps.get(shard_idx)
        if mm is None:
            fd = os.open(self._paths[shard_idx], os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
            except BaseException:
                os.close(fd)
                raise
            self._fds[shard_idx] = fd
            self._mmaps[shard_idx] = mm
        return mm

    def read_array(self, desc: ArrayDesc) -> np.ndarray:
        shard_idx, offset, shape, dtype_str = desc
        dtype = np.dtype(dtype_str)
        count = 1
        for dim in shape:
            count *= dim
        if count == 0:
            return np.empty(shape, dtype=dtype)
        mm = self._get_mmap(shard_idx)
        return np.frombuffer(mm, dtype=dtype, count=count, offset=offset).reshape(shape)

    def read_public(self, descs: Sequence[ArrayDesc]) -> EncodedPublic:
        return EncodedPublic(*(self.read_array(d) for d in descs))

    def read_candidates(self, descs: Sequence[ArrayDesc]) -> EncodedCandidates:
        return EncodedCandidates(*(self.read_array(d) for d in descs))

    def read_event(self, desc) -> EncodedEvent:
        ply, actor, move_d, state_d, delta_d = desc
        return EncodedEvent(
            ply=ply,
            actor=actor,
            move=self.read_candidates(move_d),
            state=self.read_public(state_d),
            delta=self.read_public(delta_d),
            record=None,  # Not needed by model.update_memory or PPO
        )

    def read_observation(self, desc) -> EncodedObservation:
        pub_d, hand_d, cand_d = desc
        pub = self.read_public(pub_d)
        return EncodedObservation(
            *(getattr(pub, name) for name in _PUBLIC_FIELDS),
            hand=self.read_array(hand_d),
            candidates=self.read_candidates(cand_d),
        )

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except BufferError:
                gc.collect()
                mm.close()
        self._mmaps.clear()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def _remap_desc(desc: ArrayDesc, shard_offset: int) -> ArrayDesc:
    return (desc[0] + shard_offset, desc[1], desc[2], desc[3])


def _remap_event_desc(ev_desc, shard_offset: int):
    ply, actor, move_d, state_d, delta_d = ev_desc
    return (
        ply,
        actor,
        tuple(_remap_desc(d, shard_offset) for d in move_d),
        tuple(_remap_desc(d, shard_offset) for d in state_d),
        tuple(_remap_desc(d, shard_offset) for d in delta_d),
    )


def _remap_obs_desc(obs_desc, shard_offset: int):
    pub_d, hand_d, cand_d = obs_desc
    return (
        tuple(_remap_desc(d, shard_offset) for d in pub_d),
        _remap_desc(hand_d, shard_offset),
        tuple(_remap_desc(d, shard_offset) for d in cand_d),
    )


@dataclass(frozen=True)
class FragmentSpec:
    game_id: int
    viewer: int
    burn_start_ply: int
    start_ply: int
    end_ply: int
    decision_plies: Tuple[int, ...]
    decision_indices: Tuple[int, ...]
    old_log_probs: Tuple[float, ...]
    self_advantages: Tuple[float, ...]
    value_targets: np.ndarray
    policy_masks: Tuple[bool, ...]
    actor_start: np.ndarray
    critic_start: np.ndarray
    eligible: int


@dataclass(frozen=True)
class ArenaSpec:
    shard_paths: Tuple[str, ...]
    # (game_id, seat) -> (event_descs_tuple, {ply: obs_desc})
    timelines: Dict[Tuple[int, int], Tuple[tuple, Dict[int, tuple]]]
    # (game_id, seat) -> {ply: decision_index}
    decision_indices: Dict[Tuple[int, int], Dict[int, int]]
    fragments: Tuple[FragmentSpec, ...]


@fixed_boards()
def _sequence_stats_prepared(
    model: BrassPolicy,
    recorded_start_state: torch.Tensor,
    prepared: _PreparedSequence,
    start_ply: int,
    decision_plies: Sequence[int],
    decision_indices: Sequence[int],
    *,
    values_only: bool = False,
):
    memory = recorded_start_state.to(device=model.device).detach()
    with torch.no_grad():
        for encoded in prepared.burn_in_events:
            memory = model.update_memory([encoded], memory)
    memory = memory.detach()
    memories, observations, choices = [], [], []
    decisions = dict(zip(decision_plies, decision_indices))
    last_decision_ply = max(decisions) if decisions else -1
    for offset, encoded in enumerate(prepared.main_events):
        k = start_ply + offset
        if k in decisions:
            memories.append(memory)
            observations.append(prepared.observations[len(observations)])
            choices.append(decisions[k])
        if k >= last_decision_ply:
            break
        memory = model.update_memory([encoded], memory)
    if values_only:
        return model.values_only(observations, torch.cat(memories, dim=0))
    output = model(observations, torch.cat(memories, dim=0))
    return policy_stats(output, torch.tensor(choices, dtype=torch.int64, device=model.device))


@torch.no_grad()
@fixed_boards()
def _replay_seat(
    model: BrassPolicy,
    events: Sequence[EncodedEvent],
    observations: Dict[int, EncodedObservation],
    decision_indices: Dict[int, int],
    *,
    score_actions: bool,
    need_boundaries: bool,
):
    memory = model.initial_memory(1, model.device)
    states = [memory.detach().cpu().numpy()] if need_boundaries else None
    values_by_ply: Dict[int, Tuple[float, float, float, float]] = {}
    logp_by_ply: Dict[int, float] = {}
    for ply, event in enumerate(events):
        if ply in observations:
            obs = [observations[ply]]
            if score_actions:
                output = model(obs, memory)
                stats = policy_stats(output, torch.tensor([decision_indices[ply]], device=model.device))
                values, logp = stats.values, stats.log_prob.item()
                logp_by_ply[ply] = logp
            else:
                values = model.values_only(obs, memory)
            _finite(values, "frozen rollout values")
            values_by_ply[ply] = tuple(values[0].tolist())
        memory = model.update_memory([event], memory)
        if states is not None:
            states.append(memory.detach().cpu().numpy())
    boundaries = np.concatenate(states, axis=0) if states is not None else None
    return values_by_ply, logp_by_ply, boundaries


def _distance_arrays(new_logp: torch.Tensor, old_logp: torch.Tensor, mask: torch.Tensor, clip_epsilon: float):
    _finite(new_logp, "new log probabilities")
    _finite(old_logp, "old log probabilities")
    diff = (new_logp - old_logp)[mask]
    kl = (diff.expm1() - diff).sum()
    _finite(kl, "KL")
    clip = ((diff.exp() - 1).abs() > clip_epsilon).sum()
    return float(kl.item()), int(clip.item()), len(diff)


def _watch_parent_alive(alive_r) -> None:
    fd = alive_r.fileno()
    while True:
        try:
            data = os.read(fd, 1)
        except InterruptedError:
            continue
        except OSError:
            os._exit(1)
        if not data:
            os._exit(1)


def _load_frozen_cached(
    cache: Dict[Tuple[str, str], BrassPolicy],
    template: BrassPolicy,
    weights_path: str,
    expected_sha256: str,
) -> BrassPolicy:
    key = (weights_path, expected_sha256)
    cached = cache.get(key)
    if cached is not None:
        return cached
    raw_bytes = Path(weights_path).read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError("frozen snapshot digest mismatch for %s" % weights_path)
    frozen = BrassPolicy(template.config, template.schema, ComponentData.load()).to(
        device=template.device, dtype=torch.float32
    )
    weights = torch.load(weights_path, map_location=template.device, weights_only=True)
    if not isinstance(weights, dict) or not all(isinstance(t, torch.Tensor) for t in weights.values()):
        raise ValueError("snapshot must contain a raw tensor state_dict")
    frozen.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(t).all().item() for t in frozen.state_dict().values()):
        raise ValueError("snapshot has nonfinite weights")
    frozen.eval().requires_grad_(False)
    if len(cache) >= 16:
        cache.pop(next(iter(cache)))
    cache[key] = frozen
    return frozen


def _collect_single_game_worker(
    current: BrassPolicy,
    components: ComponentData,
    frozen_cache: Dict[Tuple[str, str], BrassPolicy],
    payload: dict,
    faults: Dict[Tuple[str, Any], str],
) -> dict:
    import brass
    from brass_ai.arena import RefereeGame
    from brass_ai.replay_archive import Archive, Recorder, labeled_seats
    from .agent import TorchAgent
    from .rollout import (_Game, _MemoryBudget, _Pending, _board_workspace,
                          _encoded_bytes, _forward_plan, _model_bytes, _native_bytes, _schema_bytes)

    game_id = payload["game_id"]
    fault = faults.get(("collect", game_id))
    if fault == "exit_137":
        os._exit(137)

    deal_seed = payload["deal_seed"]
    lineup = payload["lineup"]
    policy_seeds = payload["policy_seeds"]
    frozen_specs = payload["frozen_specs"]
    identities = payload["identities"]
    metadata = payload["metadata"]
    archive_root = payload["archive_root"]
    memory_budget_mib = payload["memory_budget_mib"]

    with torch.no_grad(), fixed_boards():
        budget = _MemoryBudget(memory_budget_mib * 1024**2)
        weights_bytes = _model_bytes(current)
        budget.reserve(2 * weights_bytes + 4 * 1024**2, "current weights and frozen collection copy")
        budget.reserve(1024, "fixed lineups and episode headers")
        frozen_models = {}
        for sid, (wpath, sha) in sorted(frozen_specs.items()):
            budget.check(2 * weights_bytes, "frozen weights and loading tensors")
            frozen_models[sid] = _load_frozen_cached(frozen_cache, current, wpath, sha)
            budget.reserve(weights_bytes, "retained frozen weights")

        state_bytes = current.config.recurrent_dim * 4 + 512
        public_bytes = _schema_bytes(components, "observation.")
        event_workspace = (
            2 * 1024**2
            + 16 * public_bytes
            + _schema_bytes(components, "candidate.")
            + 2 * _board_workspace(current)
        )
        neural_seats = sum(e.kind in ("current", "frozen") for e in lineup.entries)
        overhead = 512 * 1024 + 4 * state_bytes + neural_seats * (public_bytes + 6 * 256)
        budget.reserve(overhead, "active game and independent seat memories")

        agents = []
        for seat, entry in enumerate(lineup.entries):
            seed = policy_seeds[seat]
            if entry.kind in ("current", "frozen"):
                policy = current if entry.kind == "current" else frozen_models[entry.snapshot_id]
                agent = TorchAgent(policy, components, seed)
            else:
                agent = brass.RandomBot(seed) if entry.kind == "random" else brass.GreedyBot(seed)
            agents.append(agent)

        budget.check(event_workspace, "initial public memory reset")
        labels = ["current" if e.kind == "current" else (e.snapshot_id or e.kind) for e in lineup.entries]
        archive = Archive(Path(archive_root)) if archive_root is not None else Archive()
        recorder = Recorder(
            archive=archive,
            seed=deal_seed,
            seats=labeled_seats(identities),
            provenance=dict(metadata, game=game_id),
        )
        referee = RefereeGame(deal_seed, agents, labels, recorder=recorder)
        initial = next(a.latest_public_json for a in agents if isinstance(a, TorchAgent))
        game = _Game(game_id, lineup, tuple(agents), referee, initial, budget, state_bytes, overhead, recorder.game_id)
        move_indices: List[int] = []
        compact_decisions: List[Tuple[int, int, int, float, Tuple[float, float, float, float]]] = []

        try:
            if fault == "value_error_midgame":
                raise ValueError("injected collect error")
            while not game.referee.is_over():
                if fault == "exit_midgame" and len(move_indices) >= 2:
                    os._exit(137)
                if fault == "error_midgame" and len(move_indices) >= 2:
                    raise RuntimeError("injected midgame collect error")
                seat, obs = game.referee.pending()
                agent = game.agents[seat]
                native_bytes = _native_bytes(obs)
                budget.reserve(native_bytes, "native observation/candidate list")
                if isinstance(agent, TorchAgent):
                    encoded_estimate = public_bytes + _schema_bytes(components, "candidate.", obs.num_legal()) + 32768
                    needed = 3 * encoded_estimate
                    budget.check(needed + event_workspace, "native/encoded complete legal candidates")
                    prepared = agent.prepare(obs)
                    encoded_bytes = _encoded_bytes(prepared)
                    budget.reserve(encoded_bytes, "prepared encoded candidates")
                    pending = [_Pending(game, seat, obs, agent, prepared, native_bytes, encoded_bytes)]
                    del prepared
                    _, chunk = _forward_plan(pending, budget, current)
                    item = pending[0]
                    output = item.agent.model([item.prepared.encoded], item.prepared.memory, candidate_chunk=chunk)
                    choice = item.agent.choose(output, 0)
                    del output
                    ply = item.prepared.ply
                    item.prepared = None
                    budget.release(item.encoded_bytes)
                    if game.lineup.entries[seat].trainable:
                        budget.reserve(256, "decision statistics")
                        compact_decisions.append((ply, seat, choice.index, choice.log_prob, choice.values))
                    move_indices.append(choice.index)
                    game.apply(choice.index, budget, event_workspace)
                    if not game.lineup.entries[seat].trainable:
                        item.observation = None
                        budget.release(item.native_bytes)
                else:
                    idx = agent.act(obs)
                    move_indices.append(idx)
                    game.apply(idx, budget, event_workspace)
                    budget.release(native_bytes)
                del obs
        except BaseException:
            game.referee._recorder.interrupt()
            raise

        boundary_np = {
            seat: np.concatenate([t.detach().cpu().numpy() for t in states], axis=0)
            for seat, states in game.boundaries.items()
        }
        return {
            "game_id": game_id,
            "deal_seed": deal_seed,
            "initial_public_json": game.initial,
            "events": tuple(game.events),
            "move_indices": tuple(move_indices),
            "boundary_states": boundary_np,
            "decisions": tuple(compact_decisions),
            "result": game.referee.result(),
            "replay_id": game.replay_id,
        }


def _worker_main(
    worker_id: int,
    cmd_conn,
    alive_r,
    model_config: ModelConfig,
    weight_spec: SharedWeightSpec,
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    watcher = threading.Thread(target=_watch_parent_alive, args=(alive_r,), daemon=True)
    watcher.start()

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1:
        raise RuntimeError("worker failed to pin torch_threads=1")

    components = ComponentData.load()
    actor = BrassPolicy(model_config, components.schema, components).to(device="cpu", dtype=torch.float32)
    critic = BrassPolicy(model_config, components.schema, components).to(device="cpu", dtype=torch.float32)
    actor.eval()
    critic.eval()

    weight_buf = SharedWeightBuffer(weight_spec, create=False)
    actor_version = -1
    critic_version = -1
    arena_reader: Optional[BatchArenaReader] = None
    arena_spec: Optional[ArenaSpec] = None
    seat_cache: Dict[Tuple[int, int], Tuple[Tuple[EncodedEvent, ...], Dict[int, EncodedObservation]]] = {}
    frozen_cache: Dict[Tuple[str, str], BrassPolicy] = {}
    faults: Dict[Tuple[str, Any], str] = {}

    def ensure_weights(role: str, version: int) -> BrassPolicy:
        nonlocal actor_version, critic_version
        if role == "actor":
            if actor_version != version:
                weight_buf.unpack_weights("actor", actor)
                actor_version = version
            return actor
        if critic_version != version:
            weight_buf.unpack_weights("critic", critic)
            critic_version = version
        return critic

    def get_seat_data(game_id: int, seat: int):
        key = (game_id, seat)
        cached = seat_cache.get(key)
        if cached is not None:
            return cached
        assert arena_reader is not None and arena_spec is not None
        ev_descs, obs_descs = arena_spec.timelines[key]
        events = tuple(arena_reader.read_event(d) for d in ev_descs)
        observations = {ply: arena_reader.read_observation(d) for ply, d in obs_descs.items()}
        seat_cache[key] = (events, observations)
        return events, observations

    def get_prepared(frag: FragmentSpec) -> _PreparedSequence:
        events, observations = get_seat_data(frag.game_id, frag.viewer)
        return _PreparedSequence(
            events[frag.burn_start_ply : frag.start_ply],
            events[frag.start_ply : frag.end_ply],
            tuple(observations[ply] for ply in frag.decision_plies),
        )

    def release_local_arena() -> None:
        nonlocal arena_reader, arena_spec
        seat_cache.clear()
        arena_spec = None
        if arena_reader is not None:
            arena_reader.close()
            arena_reader = None

    def handle(msg):
        cmd = msg[0]
        if cmd == "info":
            return {
                "worker_id": worker_id,
                "pid": os.getpid(),
                "torch_threads": torch.get_num_threads(),
                "interop_threads": torch.get_num_interop_threads(),
                "env": {name: os.environ.get(name) for name in _THREAD_ENV_VARS},
            }
        if cmd == "set_fault":
            _, phase, key, action = msg
            if action is None:
                faults.pop((phase, key), None)
            else:
                faults[(phase, key)] = action
            return None
        if cmd == "timeline":
            _, game_id, seat, initial_json, events, obs_jsons, arena_dir = msg
            writer = BatchArenaWriter(Path(arena_dir), "g%d-s%d" % (game_id, seat))
            try:
                before = prior = None
                ev_descs = []
                for event in events:
                    encoded, before = _encode_transition(
                        event, seat, initial_json, components, before, prior
                    )
                    prior = encoded.state
                    ev_descs.append(writer.write_event(encoded))
                obs_descs = {}
                for ply, raw_json in obs_jsons:
                    view = json.loads(raw_json)
                    me = view["me"]
                    state = _public(view["public"], me, components)
                    enc_obs = EncodedObservation(
                        *(getattr(state, name) for name in _PUBLIC_FIELDS),
                        hand=_counts(view["my_hand"], components),
                        candidates=encode_candidates(view["legal_moves"], me, view["public"], components),
                    )
                    obs_descs[ply] = writer.write_observation(enc_obs)
                shard_paths = writer.close()
            except BaseException:
                writer.close()
                raise
            return (shard_paths, tuple(ev_descs), obs_descs)
        if cmd == "load_arena":
            nonlocal arena_reader, arena_spec
            _, spec = msg
            release_local_arena()
            arena_spec = spec
            arena_reader = BatchArenaReader(spec.shard_paths)
            return None
        if cmd == "set_fragments":
            _, frag_specs = msg
            assert arena_spec is not None
            arena_spec = ArenaSpec(
                arena_spec.shard_paths,
                arena_spec.timelines,
                arena_spec.decision_indices,
                tuple(frag_specs),
            )
            return None
        if cmd == "release_arena":
            release_local_arena()
            return None
        if cmd == "replay":
            if len(msg) == 8:
                _, role, game_id, seat, weight_version, score_actions, need_boundaries, batched = msg
            else:
                _, role, game_id, seat, weight_version, score_actions, need_boundaries = msg
                batched = False
            fault = faults.get(("replay", (role, game_id, seat)))
            if fault == "exit_137":
                os._exit(137)
            if fault == "value_error":
                raise ValueError("injected replay error")
            model = ensure_weights(role, weight_version)
            events, observations = get_seat_data(game_id, seat)
            assert arena_spec is not None
            indices = arena_spec.decision_indices[(game_id, seat)]
            if batched:
                return _replay_seat_batched(
                    model,
                    events,
                    observations,
                    indices,
                    score_actions=score_actions,
                    need_boundaries=need_boundaries,
                )
            return _replay_seat(
                model,
                events,
                observations,
                indices,
                score_actions=score_actions,
                need_boundaries=need_boundaries,
            )
        if cmd == "monitor_frag":
            if len(msg) == 6:
                _, frag_idx, weight_version, reconstruct, clip_epsilon, batched = msg
            else:
                _, frag_idx, weight_version, reconstruct, clip_epsilon = msg
                batched = False
            fault = faults.get(("monitor_frag", frag_idx))
            if fault == "exit_137":
                os._exit(137)
            if fault == "value_error":
                raise ValueError("injected monitor error")
            model = ensure_weights("actor", weight_version)
            assert arena_spec is not None
            frag = arena_spec.fragments[frag_idx]
            prepared = get_prepared(frag)
            stats_fn = _sequence_stats_batched_prepared if batched else _sequence_stats_prepared
            with torch.no_grad():
                stats = stats_fn(
                    model,
                    torch.as_tensor(frag.actor_start),
                    prepared,
                    frag.start_ply,
                    frag.decision_plies,
                    frag.decision_indices,
                    values_only=False,
                )
                _finite(stats.entropy, "monitor entropy")
                _finite(stats.values, "monitor values")
                old = stats.log_prob.new_tensor(frag.old_log_probs)
                mask = torch.tensor(frag.policy_masks, device=model.device)
                kl, clip, count = _distance_arrays(stats.log_prob, old, mask, clip_epsilon)
                max_err = float((stats.log_prob - old).abs().max().item()) if reconstruct else 0.0
            return (kl, clip, count, max_err)
        if cmd == "actor_frag":
            if len(msg) == 7:
                _, frag_idx, weight, slot, weight_version, ppo_cfg, batched = msg
            else:
                _, frag_idx, weight, slot, weight_version, ppo_cfg = msg
                batched = False
            fault = faults.get(("actor_frag", frag_idx))
            if fault == "exit_137":
                os._exit(137)
            if fault == "value_error":
                raise ValueError("injected actor_frag error")
            model = ensure_weights("actor", weight_version)
            assert arena_spec is not None
            frag = arena_spec.fragments[frag_idx]
            prepared = get_prepared(frag)
            model.zero_grad(set_to_none=True)
            stats_fn = _sequence_stats_batched_prepared if batched else _sequence_stats_prepared
            new = stats_fn(
                model,
                torch.as_tensor(frag.actor_start),
                prepared,
                frag.start_ply,
                frag.decision_plies,
                frag.decision_indices,
                values_only=False,
            )
            terms = ppo_loss(
                new,
                frag.old_log_probs,
                frag.self_advantages,
                frag.value_targets,
                frag.policy_masks,
                ppo_cfg,
            )
            ((terms.policy - ppo_cfg.entropy_coef * terms.entropy) * weight).backward()
            if fault == "nan_grad":
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.fill_(float("nan"))
                            break
            weight_buf.write_grads("actor", slot, model)
            model.zero_grad(set_to_none=True)
            return (terms.policy.detach().item(), terms.entropy.detach().item())
        if cmd == "critic_frag":
            if len(msg) == 7:
                _, frag_idx, weight, slot, weight_version, value_coef, batched = msg
            else:
                _, frag_idx, weight, slot, weight_version, value_coef = msg
                batched = False
            fault = faults.get(("critic_frag", frag_idx))
            if fault == "exit_137":
                os._exit(137)
            if fault == "value_error":
                raise ValueError("injected critic_frag error")
            model = ensure_weights("critic", weight_version)
            assert arena_spec is not None
            frag = arena_spec.fragments[frag_idx]
            prepared = get_prepared(frag)
            model.zero_grad(set_to_none=True)
            stats_fn = _sequence_stats_batched_prepared if batched else _sequence_stats_prepared
            values = stats_fn(
                model,
                torch.as_tensor(frag.critic_start),
                prepared,
                frag.start_ply,
                frag.decision_plies,
                frag.decision_indices,
                values_only=True,
            )
            target = values.new_tensor(frag.value_targets)
            mse = (values - target).square().mean()
            _finite(mse, "critic MSE")
            (value_coef * mse * weight).backward()
            if fault == "nan_grad":
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.fill_(float("nan"))
                            break
            weight_buf.write_grads("critic", slot, model)
            model.zero_grad(set_to_none=True)
            cal = (values.detach().mean(0) - target.mean(0)).square().mean().item()
            return (mse.detach().item(), cal)
        if cmd == "collect":
            _, weight_version, payload = msg
            model = ensure_weights("actor", weight_version)
            return _collect_single_game_worker(model, components, frozen_cache, payload, faults)
        if cmd == "sleep":
            _, seconds = msg
            time.sleep(seconds)
            return None
        raise ValueError("unknown worker command: %r" % (cmd,))

    cmd_conn.send(("ready", os.getpid(), torch.get_num_threads()))

    try:
        while True:
            try:
                msg = cmd_conn.recv()
            except EOFError:
                break
            if msg[0] == "shutdown":
                break
            try:
                out = handle(msg)
                cmd_conn.send(("ok", out))
            except Exception as exc:
                actor.zero_grad(set_to_none=True)
                critic.zero_grad(set_to_none=True)
                cmd_conn.send(("err", type(exc).__name__, str(exc)))
    finally:
        release_local_arena()
        weight_buf.close()
        cmd_conn.close()
        alive_r.close()


class StreamAborted(Exception):
    """Raised when a sibling concurrent stream aborts while draining tasks cleanly."""


def _reconstruct_error(exc_type: str, message: str) -> Exception:
    if exc_type == "ValueError":
        return ValueError(message)
    if exc_type == "CollectionMemoryError":
        from .rollout import CollectionMemoryError
        return CollectionMemoryError(message)
    return RuntimeError("%s: %s" % (exc_type, message))


class WorkerPool:
    """Coordinator-owned persistent worker pool backed by private mmap files."""

    def __init__(self, workers: int, model: BrassPolicy):
        if type(workers) is not int or workers < 2:
            raise ValueError("WorkerPool requires workers >= 2")
        if model.device.type != "cpu":
            raise ValueError("WorkerPool supports CPU models only")
        self.workers = workers
        self.model_config = model.config
        self.start_method, self.env_was_clean = choose_start_method()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="brass-pool-"))
        os.chmod(self.tmp_dir, 0o700)
        self.arena_dir = self.tmp_dir / "arena"
        self.weight_buf = SharedWeightBuffer.create_for_model(self.tmp_dir / "weights.bin", model)
        self._actor_version = 0
        self._critic_version = 0
        self._procs: List[Any] = []
        self._conns: List[Any] = []
        self._alive_writers: List[Any] = []
        self._worker_pids: List[int] = []
        self._closed = False
        self._dead = False
        self._lifecycle_lock = threading.Lock()

        ctx = mp.get_context(self.start_method)
        try:
            for wid in range(workers):
                parent_conn, child_conn = ctx.Pipe(duplex=True)
                alive_r, alive_w = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=_worker_main,
                    args=(wid, child_conn, alive_r, model.config, self.weight_buf.spec),
                    daemon=False,
                )
                proc.start()
                child_conn.close()
                alive_r.close()
                self._procs.append(proc)
                self._conns.append(parent_conn)
                self._alive_writers.append(alive_w)

            for wid, (proc, conn) in enumerate(zip(self._procs, self._conns)):
                ready = self._recv_one(wid, proc, conn, timeout=60.0)
                if not isinstance(ready, tuple) or ready[0] != "ready":
                    raise RuntimeError("worker %d failed handshake: %r" % (wid, ready))
                self._worker_pids.append(int(ready[1]))
        except BaseException:
            self._abort_and_cleanup()
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def worker_pids(self) -> Tuple[int, ...]:
        return tuple(self._worker_pids)

    def _ensure_alive(self) -> None:
        if self._closed or self._dead:
            raise RuntimeError("WorkerPool is closed or dead")

    def _recv_one(self, wid: int, proc, conn, *, timeout: float = 0.25):
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            if conn.poll(min(0.25, remaining)):
                try:
                    return conn.recv()
                except EOFError as exc:
                    raise RuntimeError("worker %d (pid %s) closed pipe unexpectedly" % (wid, proc.pid)) from exc
            if not proc.is_alive():
                raise RuntimeError("worker %d (pid %s) exited unexpectedly (code %s)" % (wid, proc.pid, proc.exitcode))
            if time.monotonic() >= deadline:
                raise RuntimeError("worker %d (pid %s) timed out during handshake" % (wid, proc.pid))

    def sync_weights(self, role: str, model: torch.nn.Module) -> int:
        self._ensure_alive()
        self.weight_buf.pack_weights(role, model)
        if role == "actor":
            self._actor_version += 1
            return self._actor_version
        if role == "critic":
            self._critic_version += 1
            return self._critic_version
        raise ValueError("unknown role: %r" % (role,))

    def broadcast(self, message: tuple) -> List[Any]:
        self._ensure_alive()
        return self.map_tasks([message for _ in range(self.workers)], pin_workers=True)

    def worker_info(self) -> List[dict]:
        return self.broadcast(("info",))

    def set_fault(self, worker_idx: int, phase: str, key: Any, action: Optional[str]) -> None:
        self._ensure_alive()
        conn = self._conns[worker_idx]
        proc = self._procs[worker_idx]
        conn.send(("set_fault", phase, key, action))
        reply = self._recv_one(worker_idx, proc, conn, timeout=10.0)
        if reply[0] != "ok":
            raise _reconstruct_error(reply[1], reply[2])

    def map_tasks(
        self,
        tasks: Sequence[tuple],
        *,
        pin_workers: bool = False,
        worker_ids: Optional[Sequence[int]] = None,
        abort_event: Optional[threading.Event] = None,
    ) -> List[Any]:
        """Execute tasks across the pool (or a disjoint worker subset), returning results in exact input order.

        If a worker raises a Python exception, all remaining in-flight tasks on the active
        worker subset are drained so pipes remain synchronized before the first exception
        is re-raised. If abort_event is set by a sibling stream, no new tasks are submitted
        and in-flight tasks are drained cleanly.
        If a worker process crashes (SIGKILL / segfault / OOM), the pool immediately
        terminates all remaining workers, cleans up tmp_dir, and raises RuntimeError.
        """
        with self._lifecycle_lock:
            self._ensure_alive()
            active_wids = tuple(range(self.workers)) if worker_ids is None else tuple(worker_ids)
            if not active_wids or len(set(active_wids)) != len(active_wids):
                raise ValueError("worker_ids must be non-empty and unique")
            if any(wid < 0 or wid >= self.workers for wid in active_wids):
                raise ValueError("worker_ids out of range")
            procs = {wid: self._procs[wid] for wid in active_wids}
            conns = {wid: self._conns[wid] for wid in active_wids}

        total = len(tasks)
        if total == 0:
            return []
        if pin_workers and total != len(active_wids):
            raise ValueError("pin_workers requires exactly %d tasks, got %d" % (len(active_wids), total))

        results: List[Any] = [None] * total
        in_flight: Dict[int, int] = {}  # worker_idx -> task_idx
        conn_to_wid: Dict[Any, int] = {}
        first_error: Optional[Exception] = None
        next_task = 0

        def aborted() -> bool:
            return abort_event is not None and abort_event.is_set()

        def submit(wid: int, tidx: int) -> None:
            conn = conns[wid]
            conn.send(tasks[tidx])
            in_flight[wid] = tidx
            conn_to_wid[conn] = wid

        try:
            if aborted():
                raise StreamAborted()
            if pin_workers:
                for idx, wid in enumerate(active_wids):
                    submit(wid, idx)
                next_task = len(active_wids)
            else:
                initial = min(len(active_wids), total)
                for wid in active_wids[:initial]:
                    submit(wid, next_task)
                    next_task += 1

            while in_flight:
                try:
                    ready_conns = connection.wait(list(conn_to_wid.keys()), timeout=0.25)
                except (OSError, ValueError) as exc:
                    if self._dead or aborted():
                        raise RuntimeError("worker pool aborted by sibling stream") from exc
                    raise
                for conn in ready_conns:
                    wid = conn_to_wid.pop(conn)
                    tidx = in_flight.pop(wid)
                    try:
                        reply = conn.recv()
                    except (EOFError, OSError, ValueError) as exc:
                        proc = procs[wid]
                        raise RuntimeError(
                            "worker %d (pid %s) crashed mid-task (exitcode=%s)" % (wid, proc.pid, proc.exitcode)
                        ) from exc
                    if not isinstance(reply, tuple) or not reply:
                        raise RuntimeError("malformed worker reply from worker %d: %r" % (wid, reply))
                    if reply[0] == "ok":
                        results[tidx] = reply[1]
                    elif reply[0] == "err":
                        if first_error is None:
                            first_error = _reconstruct_error(reply[1], reply[2])
                    else:
                        raise RuntimeError("unexpected worker reply tag from worker %d: %r" % (wid, reply[0]))
                    # Only dispatch more work if no error or sibling abort has occurred yet.
                    if first_error is None and not aborted() and next_task < total:
                        submit(wid, next_task)
                        next_task += 1

                # Check liveness of all workers still in flight (detects SIGKILL / OOM <= 0.25s).
                for wid in list(in_flight):
                    proc = procs[wid]
                    if not proc.is_alive():
                        conn = conns[wid]
                        try:
                            has_data = conn.poll(0)
                        except (OSError, ValueError):
                            has_data = False
                        if not has_data:
                            raise RuntimeError(
                                "worker %d (pid %s) died unexpectedly (exitcode=%s)" % (wid, proc.pid, proc.exitcode)
                            )
        except StreamAborted:
            raise
        except BaseException:
            if abort_event is not None:
                abort_event.set()
            self._abort_and_cleanup()
            raise

        if first_error is not None:
            raise first_error
        if aborted():
            raise StreamAborted()
        return results

    def load_arena(self, spec: ArenaSpec) -> None:
        self._ensure_alive()
        self.broadcast(("load_arena", spec))

    def set_fragments(self, fragments: Sequence[FragmentSpec]) -> None:
        self._ensure_alive()
        self.broadcast(("set_fragments", tuple(fragments)))

    def release_arena(self) -> None:
        if not self._closed and not self._dead:
            try:
                self.broadcast(("release_arena",))
            except Exception:
                self._abort_and_cleanup()
        if self.arena_dir.exists():
            shutil.rmtree(self.arena_dir, ignore_errors=True)

    def build_timelines_arena(self, episodes: Sequence[Any]):
        """Encode all (game_id, seat) timelines in parallel into sharded arena files."""
        self._ensure_alive()
        if self.arena_dir.exists():
            shutil.rmtree(self.arena_dir, ignore_errors=True)
        self.arena_dir.mkdir(parents=True, exist_ok=True)
        tasks = []
        keys = []
        decision_indices: Dict[Tuple[int, int], Dict[int, int]] = {}
        for ep in episodes:
            seats = sorted({d.seat for d in ep.decisions})
            for seat in seats:
                obs_jsons = tuple((d.ply, d.observation.to_json()) for d in ep.decisions if d.seat == seat)
                decision_indices[(ep.game_id, seat)] = {d.ply: d.index for d in ep.decisions if d.seat == seat}
                keys.append((ep.game_id, seat))
                tasks.append((
                    "timeline",
                    ep.game_id,
                    seat,
                    ep.initial_public_json,
                    ep.events,
                    obs_jsons,
                    str(self.arena_dir),
                ))
        outputs = self.map_tasks(tasks)
        all_shards: List[str] = []
        timelines_descs: Dict[Tuple[int, int], Tuple[tuple, Dict[int, tuple]]] = {}
        for key, (shard_paths, ev_descs, obs_descs) in zip(keys, outputs):
            offset = len(all_shards)
            all_shards.extend(shard_paths)
            remapped_events = tuple(_remap_event_desc(d, offset) for d in ev_descs)
            remapped_obs = {ply: _remap_obs_desc(d, offset) for ply, d in obs_descs.items()}
            timelines_descs[key] = (remapped_events, remapped_obs)
        return tuple(all_shards), timelines_descs, decision_indices

    def _abort_and_cleanup(self) -> None:
        with self._lifecycle_lock:
            if self._dead:
                return
            self._dead = True
            self._closed = True
            for w in self._alive_writers:
                try:
                    w.close()
                except OSError:
                    pass
            self._alive_writers.clear()
            for proc in self._procs:
                if proc.is_alive():
                    try:
                        proc.terminate()
                    except OSError:
                        pass
            deadline = time.monotonic() + 3.0
            for proc in self._procs:
                remaining = max(0.0, deadline - time.monotonic())
                proc.join(timeout=remaining)
                if proc.is_alive():
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.join(timeout=2.0)
            self._procs.clear()
            for conn in self._conns:
                try:
                    conn.close()
                except OSError:
                    pass
            self._conns.clear()
            self.weight_buf.close()
            if self.tmp_dir.exists():
                shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            try:
                for conn, proc in zip(self._conns, self._procs):
                    if proc.is_alive():
                        try:
                            conn.send(("shutdown",))
                        except OSError:
                            pass
                deadline = time.monotonic() + 5.0
                for proc in self._procs:
                    remaining = max(0.0, deadline - time.monotonic())
                    proc.join(timeout=remaining)
                    if proc.is_alive():
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                for proc in self._procs:
                    proc.join(timeout=2.0)
                    if proc.is_alive():
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc.join(timeout=2.0)
            finally:
                for w in self._alive_writers:
                    try:
                        w.close()
                    except OSError:
                        pass
                self._alive_writers.clear()
                for conn in self._conns:
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._conns.clear()
                self._procs.clear()
                self.weight_buf.close()
                if self.tmp_dir.exists():
                    shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
