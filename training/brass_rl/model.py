"""Compact shared graph/entity encoder, public-event memory and complete-move heads."""
from dataclasses import asdict
import hashlib
import json
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .board_cache import active_cache
from .graph_ops import batched_graph_round, graph_round_for
from .config import ModelConfig
from .distributions import PolicyOutput
from .features import EncodedCandidates, EncodedEvent, EncodedObservation, EncodedPublic, validate_events
from .schema import ComponentData, Schema


class BrassPolicy(nn.Module):
    def __init__(self, config: ModelConfig, schema: Schema, components: ComponentData):
        super().__init__()
        if schema.fingerprint != components.schema.fingerprint:
            raise ValueError("schema and components disagree")
        self.config, self.schema = config, schema
        e, c, h = config.entity_dim, config.context_dim, config.recurrent_dim
        dims = schema.dimensions
        identity = {"architecture": "complete-graph-gru-v1", "config": asdict(config),
                    "schema": schema.fingerprint}
        self.model_id = "brass-policy:" + hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for name, count in (("location", dims["locations"]), ("slot", dims["slots"]),
                            ("link", dims["links"]), ("merchant", dims["merchants"]),
                            ("player", 4), ("industry", 6), ("card", dims["cards"])):
            setattr(self, name + "_ids", nn.Embedding(count, e))
        for name in ("location", "slot", "link", "merchant", "player"):
            setattr(self, name + "_features", nn.Linear(dims[name], e))
        self.global_features = nn.Linear(dims["global"], e)
        self.location_rounds = nn.ModuleList(nn.Linear(3 * e, e) for _ in range(config.message_passing_rounds))
        self.link_rounds = nn.ModuleList(nn.Linear(2 * e, e) for _ in range(config.message_passing_rounds))
        self.slot_rounds = nn.ModuleList(nn.Linear(2 * e, e) for _ in range(config.message_passing_rounds))
        self.merchant_rounds = nn.ModuleList(nn.Linear(2 * e, e) for _ in range(config.message_passing_rounds))
        # Flattened-board ablation remains compact: project shared 64-wide entities first.
        self.flat_scalar = nn.Linear(e, 1)
        flat_size = dims["locations"] + dims["slots"] + dims["links"] + dims["merchants"]
        self.flat_board = nn.Linear(flat_size, 4 * e)
        self.context = nn.Sequential(nn.Linear(10 * e + h, c), nn.Tanh())
        scalar_candidate = dims["candidate"] + dims["cards"] + 2 + 2 + dims["attributes"]
        self.candidate_scalars = nn.Linear(scalar_candidate, e)
        # scalar, industry, slot, location, link, merchant, owner, incidences,
        # three resource-source pools, and merchant beer pool.
        self.candidate_embedding = nn.Sequential(nn.Linear(12 * e, e), nn.Tanh())
        self.candidate_score = nn.Sequential(nn.Linear(c + e, e), nn.Tanh(), nn.Linear(e, 1))
        self.value_head = nn.Linear(c, 4)
        self.event_input = nn.Sequential(nn.Linear(20 * e, h), nn.Tanh())
        self.event_gru = nn.GRUCell(h, h)
        for name, array in (("slot_locations", components.slot_locations),
                             ("link_locations", components.link_locations),
                             ("link_location_mask", components.link_location_mask),
                             ("merchant_locations", components.merchant_locations)):
            self.register_buffer(name, torch.tensor(np.array(array, copy=True)))
        # Incidence matrices contain the engine's third farm endpoint too.
        for name, ids in (("slot_incidence", components.slot_locations[:, None]),
                           ("merchant_incidence", components.merchant_locations[:, None]),
                           ("link_incidence", components.link_locations)):
            matrix = torch.zeros((len(ids), dims["locations"]))
            for row, locations in enumerate(ids):
                for loc in locations:
                    if loc >= 0:
                        matrix[row, int(loc)] = 1.
            self.register_buffer(name, matrix)

    @property
    def device(self):
        return self.location_ids.weight.device

    def _tensor(self, array: np.ndarray) -> Tensor:
        return torch.as_tensor(array, device=self.device)

    def initial_memory(self, batch: int, device) -> Tensor:
        if type(batch) is not int or batch < 1:
            raise ValueError("memory batch must be positive")
        return torch.zeros((batch, self.config.recurrent_dim), device=device)

    def _memory(self, memory: Tensor, batch: int) -> None:
        if (memory.shape != (batch, self.config.recurrent_dim) or memory.device != self.device
                or memory.dtype != torch.float32 or not torch.isfinite(memory).all().item()):
            raise ValueError("memory needs finite float32 [batch,recurrent_dim] on model device")

    def _entities(self, public: EncodedPublic) -> Tuple[Tensor, Dict[str, Tensor]]:
        cache = active_cache() if not torch.is_grad_enabled() else None
        key = cache.key(self, public) if cache is not None else None
        if key is not None:
            found = cache.get(key)
            if found is not None:
                spatial, board = found
                players = torch.tanh(self.player_features(self._tensor(public.players)) + self.player_ids.weight)
                context = torch.cat((torch.tanh(self.global_features(self._tensor(public.global_features))),
                                     players.flatten(), board))
                return context, dict(spatial, player=players)
        context, tables = self._encode_entities(public)
        if key is not None:
            cache.store(key, context, tables, self.config.entity_dim)
        return context, tables

    def _encode_entities(self, public: EncodedPublic) -> Tuple[Tensor, Dict[str, Tensor]]:
        entities = {}
        for name in ("location", "slot", "link", "merchant", "player"):
            layer = getattr(self, name + "_features")
            identities = getattr(self, name + "_ids").weight
            entities[name] = torch.tanh(layer(self._tensor(getattr(public, name + "s"))) + identities)
        loc, slots, links, merchants = (entities[n] for n in ("location", "slot", "link", "merchant"))
        if self.config.board_encoder == "graph":
            graph_round = graph_round_for(loc.device)
            for loc_layer, link_layer, slot_layer, merchant_layer in zip(
                    self.location_rounds, self.link_rounds, self.slot_rounds, self.merchant_rounds):
                loc, slots, links, merchants = graph_round(
                    loc, slots, links, merchants, self.slot_incidence, self.merchant_incidence,
                    self.link_incidence, self.slot_locations, self.merchant_locations,
                    loc_layer.weight, loc_layer.bias, link_layer.weight, link_layer.bias,
                    slot_layer.weight, slot_layer.bias, merchant_layer.weight, merchant_layer.bias)
            board = torch.cat([x.mean(0) for x in (loc, slots, links, merchants)])
        else:
            board = torch.tanh(self.flat_board(torch.cat([
                self.flat_scalar(x).squeeze(-1) for x in (loc, slots, links, merchants)])))
        entities.update(location=loc, slot=slots, link=links, merchant=merchants)
        public_context = torch.cat((torch.tanh(self.global_features(self._tensor(public.global_features))),
                                    entities["player"].flatten(), board))
        return public_context, entities

    def _gather(self, embedding: Tensor, ids: Tensor, mask: Tensor) -> Tensor:
        return embedding[ids.clamp_min(0)] * mask.unsqueeze(-1)

    def _candidate(self, candidates: EncodedCandidates, start: int, end: int,
                   entities: Dict[str, Tensor]) -> Tensor:
        device = self.device
        data = {}
        def take(name):
            if name not in data:
                data[name] = torch.as_tensor(getattr(candidates, name)[start:end], device=device)
            return data[name]
        attributes = take("attribute_mask")
        scalar = self.candidate_scalars(torch.cat((take("features"), take("cards"),
            take("market_quantities"), take("market_mask"), attributes), dim=-1))
        pools = [scalar]
        for index, name in enumerate(("industry", "slot", "location", "link", "merchant")):
            table = self.industry_ids.weight if name == "industry" else entities[name]
            pools.append(self._gather(table, take(name + "_ids"), attributes[:, index]))
        pools.append(self._gather(self.player_ids.weight, take("target_owner_ids"), take("target_owner_mask")))
        incidence = self._gather(entities["location"], take("link_locations"), take("link_location_mask"))
        pools.append(incidence.sum(1) / take("link_location_mask").sum(1).clamp_min(1)[:, None])
        # Source quantities weight shared entity embeddings. Scatter to small owner/location
        # tables avoids materializing [candidates,slots,embedding] activation tensors.
        quantities = take("slot_sources") * take("source_mask").unsqueeze(-1)
        for channel in range(3):
            q = quantities[:, :, channel]
            owner_q = q.new_zeros((len(q), 4)).scatter_add(1, take("source_owners").clamp_min(0),
                                                          q * take("source_owner_mask"))
            loc_q = q.new_zeros((len(q), len(entities["location"]))).scatter_add(
                1, take("source_locations").clamp_min(0), q)
            pools.append(q @ entities["slot"] + owner_q @ self.player_ids.weight + loc_q @ entities["location"])
        pools.append((take("merchant_sources") * take("merchant_source_mask")) @ entities["merchant"])
        return self.candidate_embedding(torch.cat(pools, dim=-1))

    def update_memory(self, events: Sequence[EncodedEvent], memory: Tensor) -> Tensor:
        """Replay a chronological sequence for ONE viewer; never detach its graph.

        Call separately for each seat/sequence. Forward batches independent memories.
        Lifecycle/sequence builders validate absolute ply positions against boundaries.
        """
        self._memory(memory, 1)
        if not self.config.use_history:
            return torch.zeros_like(memory)
        validate_events(events)
        for event in events:
            state, entities = self._entities(event.state)
            delta, _ = self._entities(event.delta)
            move = self._candidate(event.move, 0, 1, entities).squeeze(0)
            actor = self.player_ids.weight[event.actor]
            inputs = self.event_input(torch.cat((state, delta, move, actor))).unsqueeze(0)
            memory = self.event_gru(inputs, memory)
        return memory

    def _observation_context(self, obs, memory):
        public, entities = self._entities(obs)
        hand = self._tensor(obs.hand) @ self.card_ids.weight
        history = memory if self.config.use_history else torch.zeros_like(memory)
        return self.context(torch.cat((public, hand, history))), entities

    def values_only(self, observations: Sequence[EncodedObservation], memory: Tensor) -> Tensor:
        """Use the same four relative value predictions without legal-action scoring."""
        self._memory(memory, len(observations))
        return torch.stack([self.value_head(self._observation_context(obs, memory[i])[0]).sigmoid()
                            for i, obs in enumerate(observations)])

    def forward(self, observations: Sequence[EncodedObservation], memory: Tensor,
                candidate_chunk: int = 1024) -> PolicyOutput:
        if type(candidate_chunk) is not int or candidate_chunk < 1:
            raise ValueError("candidate_chunk must be a positive integer")
        if len(observations) == 0:
            raise ValueError("forward needs at least one observation")
        self._memory(memory, len(observations))
        logits, values, offsets = [], [], [0]
        for row, obs in enumerate(observations):
            if not isinstance(obs, EncodedObservation):
                raise TypeError("forward requires EncodedObservation")
            n = len(obs.candidates.features)
            if n == 0:
                raise ValueError("decision needs at least one candidate")
            context, entities = self._observation_context(obs, memory[row])
            values.append(self.value_head(context).sigmoid())
            for start in range(0, n, candidate_chunk):
                end = min(n, start + candidate_chunk)
                # Bind slice/observation per closure: checkpoint recomputes after this loop.
                def score(ctx, loc, slots, links, merchants, players,
                          candidates=obs.candidates, first=start, last=end):
                    shared = dict(location=loc, slot=slots, link=links, merchant=merchants, player=players)
                    candidate = self._candidate(candidates, first, last, shared)
                    return self.candidate_score(torch.cat((ctx.expand(last - first, -1), candidate), dim=-1)).squeeze(-1)
                args = (context, *(entities[k] for k in ("location", "slot", "link", "merchant", "player")))
                if torch.is_grad_enabled() and n > candidate_chunk:
                    logits.append(checkpoint(score, *args, use_reentrant=False, preserve_rng_state=False))
                else:
                    logits.append(score(*args))
            offsets.append(offsets[-1] + n)
        flat = torch.cat(logits)
        return PolicyOutput(flat, torch.tensor(offsets, device=self.device),
                            torch.ones_like(flat, dtype=torch.bool), torch.stack(values))

    def _encode_entities_batch(self, publics: Sequence[EncodedPublic]) -> Tuple[Tensor, Dict[str, Tensor]]:
        """Encode T boards together as [T, N, E] tensors (brass-bc/2 batched path)."""
        if len(publics) == 0:
            raise ValueError("batched entity encoding requires at least one board")
        entities: Dict[str, Tensor] = {}
        for name in ("location", "slot", "link", "merchant", "player"):
            layer = getattr(self, name + "_features")
            identities = getattr(self, name + "_ids").weight
            stacked = self._tensor(np.stack([getattr(p, name + "s") for p in publics], axis=0))
            entities[name] = torch.tanh(layer(stacked) + identities)
        loc, slots, links, merchants = (entities[n] for n in ("location", "slot", "link", "merchant"))
        if self.config.board_encoder == "graph":
            for loc_layer, link_layer, slot_layer, merchant_layer in zip(
                    self.location_rounds, self.link_rounds, self.slot_rounds, self.merchant_rounds):
                loc, slots, links, merchants = batched_graph_round(
                    loc, slots, links, merchants, self.slot_incidence, self.merchant_incidence,
                    self.link_incidence, self.slot_locations, self.merchant_locations,
                    loc_layer.weight, loc_layer.bias, link_layer.weight, link_layer.bias,
                    slot_layer.weight, slot_layer.bias, merchant_layer.weight, merchant_layer.bias)
            board = torch.cat([x.mean(dim=1) for x in (loc, slots, links, merchants)], dim=-1)
        else:
            board = torch.tanh(self.flat_board(torch.cat([
                self.flat_scalar(x).squeeze(-1) for x in (loc, slots, links, merchants)], dim=-1)))
        entities.update(location=loc, slot=slots, link=links, merchant=merchants)
        global_feat = torch.tanh(self.global_features(
            self._tensor(np.stack([p.global_features for p in publics], axis=0))))
        public_context = torch.cat((global_feat, entities["player"].flatten(1), board), dim=-1)
        return public_context, entities

    def _candidate_batched_per_board(self, moves: Sequence[EncodedCandidates],
                                     entities: Dict[str, Tensor]) -> Tensor:
        """Encode T single-row event moves aligned 1-to-1 with batched [T, N, E] entities."""
        t_count = len(moves)
        if t_count == 0:
            raise ValueError("batched move encoding requires at least one move")
        device = self.device
        data: Dict[str, Tensor] = {}

        def take(name: str) -> Tensor:
            if name not in data:
                data[name] = torch.as_tensor(
                    np.concatenate([getattr(m, name) for m in moves], axis=0), device=device
                )
            return data[name]

        t_idx = torch.arange(t_count, device=device)
        attributes = take("attribute_mask")
        scalar = self.candidate_scalars(torch.cat((
            take("features"), take("cards"), take("market_quantities"), take("market_mask"), attributes
        ), dim=-1))
        pools = [scalar]
        for index, name in enumerate(("industry", "slot", "location", "link", "merchant")):
            if name == "industry":
                pools.append(self._gather(self.industry_ids.weight, take("industry_ids"), attributes[:, index]))
            else:
                ids = take(name + "_ids").clamp_min(0)
                pools.append(entities[name][t_idx, ids] * attributes[:, index].unsqueeze(-1))
        pools.append(self._gather(self.player_ids.weight, take("target_owner_ids"), take("target_owner_mask")))
        link_locs = take("link_locations").clamp_min(0)
        link_mask = take("link_location_mask")
        incidence = entities["location"][t_idx[:, None], link_locs] * link_mask.unsqueeze(-1)
        pools.append(incidence.sum(1) / link_mask.sum(1).clamp_min(1)[:, None])
        quantities = take("slot_sources") * take("source_mask").unsqueeze(-1)
        source_owners = take("source_owners").clamp_min(0)
        source_owner_mask = take("source_owner_mask")
        source_locations = take("source_locations").clamp_min(0)
        num_locs = entities["location"].shape[1]
        for channel in range(3):
            q = quantities[:, :, channel]
            owner_q = q.new_zeros((t_count, 4)).scatter_add(1, source_owners, q * source_owner_mask)
            loc_q = q.new_zeros((t_count, num_locs)).scatter_add(1, source_locations, q)
            slot_pool = torch.bmm(q.unsqueeze(1), entities["slot"]).squeeze(1)
            owner_pool = owner_q @ self.player_ids.weight
            loc_pool = torch.bmm(loc_q.unsqueeze(1), entities["location"]).squeeze(1)
            pools.append(slot_pool + owner_pool + loc_pool)
        mq = take("merchant_sources") * take("merchant_source_mask")
        pools.append(torch.bmm(mq.unsqueeze(1), entities["merchant"]).squeeze(1))
        return self.candidate_embedding(torch.cat(pools, dim=-1))

    def update_memory_batch(self, events: Sequence[EncodedEvent], memory: Tensor,
                            *, return_entities: bool = False):
        """Batched event encoding + sequential 64-dim GRU update (brass-bc/2)."""
        self._memory(memory, 1)
        if len(events) == 0:
            if return_entities:
                return memory, [], None, None
            return memory, []
        if not self.config.use_history:
            zero = torch.zeros_like(memory)
            memories = [zero for _ in events]
            if return_entities:
                return zero, memories, None, None
            return zero, memories
        validate_events(events)
        t_count = len(events)
        boards = [e.state for e in events] + [e.delta for e in events]
        all_public, all_entities = self._encode_entities_batch(boards)
        states = all_public[:t_count]
        deltas = all_public[t_count:]
        state_entities = {k: v[:t_count] for k, v in all_entities.items()}
        moves = self._candidate_batched_per_board([e.move for e in events], state_entities)
        actor_indices = torch.tensor([e.actor for e in events], dtype=torch.int64, device=self.device)
        actors = self.player_ids.weight[actor_indices]
        gru_inputs = self.event_input(torch.cat((states, deltas, moves, actors), dim=-1))
        memories = []
        for t in range(t_count):
            memory = self.event_gru(gru_inputs[t:t + 1], memory)
            memories.append(memory)
        if return_entities:
            return memory, memories, states, state_entities
        return memory, memories

    def _score_from_entities(
        self,
        observations: Sequence[EncodedObservation],
        memory: Tensor,
        public_contexts: Tensor,
        entities_per_obs: Optional[Sequence[Dict[str, Tensor]]] = None,
        *,
        values_only: bool = False,
        candidate_chunk: int = 1024,
    ):
        """Score decisions from pre-encoded public contexts and entity tables (brass-bc/2)."""
        if type(candidate_chunk) is not int or candidate_chunk < 1:
            raise ValueError("candidate_chunk must be a positive integer")
        if len(observations) == 0:
            raise ValueError("forward needs at least one observation")
        self._memory(memory, len(observations))
        hands = self._tensor(np.stack([obs.hand for obs in observations], axis=0)) @ self.card_ids.weight
        history = memory if self.config.use_history else torch.zeros_like(memory)
        contexts = self.context(torch.cat((public_contexts, hands, history), dim=-1))
        values = self.value_head(contexts).sigmoid()
        if values_only:
            return values
        if entities_per_obs is None or len(entities_per_obs) != len(observations):
            raise ValueError("entities_per_obs must align with observations")
        logits, offsets = [], [0]
        for row, obs in enumerate(observations):
            if not isinstance(obs, EncodedObservation):
                raise TypeError("forward requires EncodedObservation")
            n = len(obs.candidates.features)
            if n == 0:
                raise ValueError("decision needs at least one candidate")
            ctx = contexts[row]
            entities = entities_per_obs[row]
            for start in range(0, n, candidate_chunk):
                end = min(n, start + candidate_chunk)

                def score(c, loc, slots, links, merchants, players,
                          candidates=obs.candidates, first=start, last=end):
                    shared = dict(location=loc, slot=slots, link=links, merchant=merchants, player=players)
                    candidate = self._candidate(candidates, first, last, shared)
                    return self.candidate_score(
                        torch.cat((c.expand(last - first, -1), candidate), dim=-1)
                    ).squeeze(-1)

                args = (ctx, *(entities[k] for k in ("location", "slot", "link", "merchant", "player")))
                if torch.is_grad_enabled() and n > candidate_chunk:
                    logits.append(checkpoint(score, *args, use_reentrant=False, preserve_rng_state=False))
                else:
                    logits.append(score(*args))
            offsets.append(offsets[-1] + n)
        flat = torch.cat(logits)
        return PolicyOutput(flat, torch.tensor(offsets, device=self.device),
                            torch.ones_like(flat, dtype=torch.bool), values)
