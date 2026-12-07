# SPDX-License-Identifier: Apache-2.0
"""Stage B (Step 7) tests: batched graph round, sequence encoder, and B1 tolerances."""
import random

import numpy as np
import pytest
import torch

from brass_rl.config import LeagueConfig, ModelConfig, PPOConfig, TrainConfig
from brass_rl.graph_ops import batched_graph_round, eager_graph_round
from brass_rl.league import League, Snapshot
from brass_rl.model import BrassPolicy
from brass_rl.ppo import (_prepare_sequence, _sequence_stats, _sequence_stats_batched,
                          normalize_targets, ppo_loss)
from brass_rl.returns import episode_targets
from brass_rl.rollout import collect_batch
from brass_rl.schema import ComponentData
from brass_rl.seeding import SeedStreams
from brass_rl.sequences import sequence_batches


def _assert_grad_close(model_a: BrassPolicy, model_b: BrassPolicy,
                       *, atol: float = 5e-4, rtol: float = 1e-3):
    for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert name_a == name_b
        if p_a.grad is None and p_b.grad is None:
            continue
        assert p_a.grad is not None and p_b.grad is not None, f"grad presence mismatch on {name_a}"
        assert torch.isfinite(p_a.grad).all().item(), f"nonfinite scalar grad on {name_a}"
        assert torch.isfinite(p_b.grad).all().item(), f"nonfinite batched grad on {name_a}"
        diff = (p_a.grad - p_b.grad).abs()
        max_abs = float(diff.max().item())
        denom = p_a.grad.abs().clamp_min(1e-8)
        max_rel = float((diff / denom).max().item())
        assert max_abs <= atol or max_rel <= rtol, (
            f"grad mismatch on {name_a}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
        )


def _make_model(seed: int = 7, **overrides) -> tuple:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    components = ComponentData.load()
    cfg = ModelConfig(
        entity_dim=overrides.get("entity_dim", 16),
        context_dim=overrides.get("context_dim", 32),
        recurrent_dim=overrides.get("recurrent_dim", 16),
        message_passing_rounds=overrides.get("message_passing_rounds", 2),
        board_encoder=overrides.get("board_encoder", "graph"),
        use_history=overrides.get("use_history", True),
    )
    model = BrassPolicy(cfg, components.schema, components)
    model.eval()
    return model, components


def _collect_fragments(model: BrassPolicy, components: ComponentData, tmp_path, *,
                       sequence_events: int = 32, burn_in_events: int = 8):
    path = tmp_path / "initial.pt"
    torch.save(model.state_dict(), path)
    streams = SeedStreams(7711)
    league = League(streams, Snapshot("initial", path, 0, "initial"), LeagueConfig((0, 0, 1)))
    cfg = TrainConfig(model=model.config, games_per_update=1, concurrent_games=1)
    episodes = collect_batch(model, league, streams, 0, 1, 1, cfg)
    targets = normalize_targets(episode_targets(episodes[0]))
    batches = list(sequence_batches(episodes, targets, sequence_events, burn_in_events, random.Random(3)))
    prepared = [_prepare_sequence(b, components) for b in batches]
    return batches, prepared


@pytest.mark.parametrize("t_count", [1, 8, 32])
def test_batched_graph_round_matches_eager_forward_and_backward(t_count):
    model, _ = _make_model(seed=11)
    dims = model.schema.dimensions
    e = model.config.entity_dim
    gen = torch.Generator().manual_seed(123 + t_count)
    loc0 = torch.randn((t_count, dims["locations"], e), generator=gen)
    slots0 = torch.randn((t_count, dims["slots"], e), generator=gen)
    links0 = torch.randn((t_count, dims["links"], e), generator=gen)
    merch0 = torch.randn((t_count, dims["merchants"], e), generator=gen)
    weights = [
        model.location_rounds[0].weight, model.location_rounds[0].bias,
        model.link_rounds[0].weight, model.link_rounds[0].bias,
        model.slot_rounds[0].weight, model.slot_rounds[0].bias,
        model.merchant_rounds[0].weight, model.merchant_rounds[0].bias,
    ]

    loc_b = loc0.clone().requires_grad_(True)
    slots_b = slots0.clone().requires_grad_(True)
    links_b = links0.clone().requires_grad_(True)
    merch_b = merch0.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    out_b = batched_graph_round(
        loc_b, slots_b, links_b, merch_b,
        model.slot_incidence, model.merchant_incidence, model.link_incidence,
        model.slot_locations, model.merchant_locations, *weights,
    )
    loss_b = sum((x * (i + 1)).mean() for i, x in enumerate(out_b))
    loss_b.backward()
    grads_b = [w.grad.detach().clone() for w in weights]
    in_grads_b = [t.grad.detach().clone() for t in (loc_b, slots_b, links_b, merch_b)]

    loc_s = loc0.clone().requires_grad_(True)
    slots_s = slots0.clone().requires_grad_(True)
    links_s = links0.clone().requires_grad_(True)
    merch_s = merch0.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    outs_s = [
        eager_graph_round(
            loc_s[t], slots_s[t], links_s[t], merch_s[t],
            model.slot_incidence, model.merchant_incidence, model.link_incidence,
            model.slot_locations, model.merchant_locations, *weights,
        )
        for t in range(t_count)
    ]
    stacked_s = [torch.stack([o[i] for o in outs_s], dim=0) for i in range(4)]
    loss_s = sum((x * (i + 1)).mean() for i, x in enumerate(stacked_s))
    loss_s.backward()
    grads_s = [w.grad.detach().clone() for w in weights]
    in_grads_s = [t.grad.detach().clone() for t in (loc_s, slots_s, links_s, merch_s)]

    for tb, ts in zip(out_b, stacked_s):
        assert float((tb - ts).abs().max().item()) <= 1e-5
    for gb, gs in zip(grads_b, grads_s):
        torch.testing.assert_close(gb, gs, atol=5e-4, rtol=1e-5)
    for gb, gs in zip(in_grads_b, in_grads_s):
        torch.testing.assert_close(gb, gs, atol=5e-4, rtol=1e-5)


@pytest.mark.parametrize("board_encoder", ["graph", "flat"])
def test_encode_entities_batch_matches_scalar(board_encoder, tmp_path):
    model, components = _make_model(seed=19, board_encoder=board_encoder)
    batches, prepared = _collect_fragments(model, components, tmp_path, sequence_events=16, burn_in_events=4)
    events = prepared[0].main_events[:10]
    publics = [e.state for e in events] + [e.delta for e in events]

    with torch.no_grad():
        pub_b, ent_b = model._encode_entities_batch(publics)
        scalar_results = [model._encode_entities(p) for p in publics]
        pub_s = torch.stack([r[0] for r in scalar_results], dim=0)
        assert float((pub_b - pub_s).abs().max().item()) <= 1e-5
        for key in ("location", "slot", "link", "merchant", "player"):
            ent_s = torch.stack([r[1][key] for r in scalar_results], dim=0)
            assert float((ent_b[key] - ent_s).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("use_history", [True, False])
def test_update_memory_batch_matches_scalar(use_history, tmp_path):
    model, components = _make_model(seed=23, use_history=use_history)
    _, prepared = _collect_fragments(model, components, tmp_path, sequence_events=24, burn_in_events=4)
    events = prepared[0].main_events[:12]
    h0 = model.initial_memory(1, model.device)

    # Empty event sequence edge case.
    h_empty, mems_empty, states_empty, ent_empty = model.update_memory_batch([], h0, return_entities=True)
    assert torch.equal(h_empty, h0)
    assert mems_empty == [] and states_empty is None and ent_empty is None

    # Compare full sequence forward & backward.
    model_s = BrassPolicy(model.config, components.schema, components)
    model_s.load_state_dict(model.state_dict())
    model_s.eval()

    model.zero_grad(set_to_none=True)
    mem_b, mems_b, _, _ = model.update_memory_batch(events, h0, return_entities=True)
    assert len(mems_b) == len(events)
    assert torch.equal(mem_b, mems_b[-1])

    model_s.zero_grad(set_to_none=True)
    mem_s = h0
    mems_s = []
    for ev in events:
        mem_s = model_s.update_memory([ev], mem_s)
        mems_s.append(mem_s)

    for mb, ms in zip(mems_b, mems_s):
        assert float((mb - ms).abs().max().item()) <= 1e-5

    if use_history:
        sum(m.sum() for m in mems_b).backward()
        sum(m.sum() for m in mems_s).backward()
        _assert_grad_close(model_s, model)


@pytest.mark.parametrize("use_history", [True, False])
def test_b1_sequence_stats_batched_matches_scalar_forward_and_backward(use_history, tmp_path):
    """Test B1: forward <= 1e-5, gradients <= 5e-4 (or rel <= 1e-3), finite, actor & critic."""
    model_s, components = _make_model(seed=31, use_history=use_history)
    model_b = BrassPolicy(model_s.config, components.schema, components)
    model_b.load_state_dict(model_s.state_dict())
    model_b.eval()

    batches, prepared_list = _collect_fragments(model_s, components, tmp_path, sequence_events=32, burn_in_events=8)
    assert len(batches) >= 3
    # Ensure we cover both pos == 0 and pos > 0 starting fragments.
    has_pos_zero = any(b.decision_positions[0] == 0 for b in batches)
    has_pos_nonzero = any(b.decision_positions[0] > 0 for b in batches)
    assert has_pos_zero and has_pos_nonzero

    ppo_cfg = PPOConfig()
    for batch, prep in zip(batches, prepared_list):
        # 1. no_grad forward (values_only=False and values_only=True)
        with torch.no_grad():
            stats_s = _sequence_stats(model_s, batch, components, prep, values_only=False)
            stats_b = _sequence_stats_batched(model_b, batch, components, prep, values_only=False)
            assert torch.isfinite(stats_b.log_prob).all().item()
            assert torch.isfinite(stats_b.entropy).all().item()
            assert torch.isfinite(stats_b.values).all().item()
            assert float((stats_s.log_prob - stats_b.log_prob).abs().max().item()) <= 1e-5
            assert float((stats_s.entropy - stats_b.entropy).abs().max().item()) <= 1e-5
            assert float((stats_s.values - stats_b.values).abs().max().item()) <= 1e-5

            val_s = _sequence_stats(model_s, batch, components, prep, values_only=True)
            val_b = _sequence_stats_batched(model_b, batch, components, prep, values_only=True)
            assert torch.isfinite(val_b).all().item()
            assert float((val_s - val_b).abs().max().item()) <= 1e-5

        # 2. Actor forward + backward (values_only=False)
        model_s.zero_grad(set_to_none=True)
        model_b.zero_grad(set_to_none=True)
        stats_s = _sequence_stats(model_s, batch, components, prep, values_only=False)
        stats_b = _sequence_stats_batched(model_b, batch, components, prep, values_only=False)
        assert float((stats_s.log_prob - stats_b.log_prob).abs().max().item()) <= 1e-5
        assert float((stats_s.entropy - stats_b.entropy).abs().max().item()) <= 1e-5
        assert float((stats_s.values - stats_b.values).abs().max().item()) <= 1e-5

        old_lp = [d.old_log_prob for d in batch.decisions]
        adv = [t.self_advantage for t in batch.targets]
        vt = np.stack([t.value_targets for t in batch.targets])
        mask = [t.policy_mask for t in batch.targets]
        terms_s = ppo_loss(stats_s, old_lp, adv, vt, mask, ppo_cfg)
        terms_b = ppo_loss(stats_b, old_lp, adv, vt, mask, ppo_cfg)
        (terms_s.policy - ppo_cfg.entropy_coef * terms_s.entropy).backward()
        (terms_b.policy - ppo_cfg.entropy_coef * terms_b.entropy).backward()
        _assert_grad_close(model_s, model_b)

        # 3. Critic forward + backward (values_only=True)
        model_s.zero_grad(set_to_none=True)
        model_b.zero_grad(set_to_none=True)
        val_s = _sequence_stats(model_s, batch, components, prep, values_only=True)
        val_b = _sequence_stats_batched(model_b, batch, components, prep, values_only=True)
        assert float((val_s - val_b).abs().max().item()) <= 1e-5
        target_t = val_s.new_tensor(vt)
        (ppo_cfg.value_coef * (val_s - target_t).square().mean()).backward()
        (ppo_cfg.value_coef * (val_b - target_t).square().mean()).backward()
        _assert_grad_close(model_s, model_b)
