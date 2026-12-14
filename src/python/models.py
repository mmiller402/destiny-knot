"""
Destiny Knot networks (see MODELS.md).

- `EntityEncoders`: shared encoders for moves, abilities, items, effects, conditions and Pokemon
  team sheets. Each ID is its normalized numeric feature row plus a small learned ID vector.
- `TeamPreviewNet`: attention over the 12 team sheets; pointer heads for leads (slot a, then b)
  and back (unordered pair) for both players; win-probability head.
- `BattleNet`: attention over 12 Pokemon, field and side tokens; per-slot policy over the 47
  options for the POV player and the opponent (slot b sees slot a's choice); win probability;
  belief over which unrevealed opponent Pokemon were brought.

Inputs are the batches built by model_data.py. Sizes come from `ModelConfig`.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from embed_state import ACTION_SPACE_SIZE
from model_data import OPTION_MEGA, OPTION_MOVE_SLOT, OPTION_TARGET
from vocab import Vocab

NEG = -1e9  # logit for masked options (finite so masked sums never produce NaN)


@dataclass
class ModelConfig:
    d_model: int = 128
    id_dim: int = 16
    heads: int = 4
    layers: int = 3
    ff_mult: int = 4
    dropout: float = 0.1


def mlp(in_dim: int, out_dim: int, hidden: int | None = None) -> nn.Sequential:
    """Linear -> GELU -> Linear. The hidden layer defaults to the output size, so a head with a
    1-number output must pass `hidden` explicitly (otherwise it squeezes through one unit)."""
    hidden = hidden or out_dim
    if hidden < 16:
        raise ValueError(f"mlp hidden layer of {hidden} units is a bottleneck; pass hidden= explicitly")
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


class FeatureEmbedding(nn.Module):
    """Numeric feature row (normalized, fixed) + learned ID vector -> d_model. Code 0 -> zeros."""

    def __init__(self, table: np.ndarray, cfg: ModelConfig):
        super().__init__()
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32), persistent=False)
        self.ids = nn.Embedding(table.shape[0], cfg.id_dim, padding_idx=0)
        self.net = mlp(table.shape[1] + cfg.id_dim, cfg.d_model)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([self.table[codes], self.ids(codes)], dim=-1))
        return out * (codes != 0).unsqueeze(-1)


class AttentionPool(nn.Module):
    """Pools [..., N, d] to [..., d] with a learned query; masked entries are ignored
    (an all-masked set pools to zeros)."""

    def __init__(self, d: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.key = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = (self.key(x) @ self.query) / math.sqrt(x.shape[-1])
        scores = scores.masked_fill(~mask, NEG)
        weights = torch.softmax(scores, dim=-1) * mask
        return (weights.unsqueeze(-1) * x).sum(dim=-2)


def _types_vector(emb: nn.Embedding, codes: torch.Tensor) -> torch.Tensor:
    return emb(codes).sum(dim=-2)  # order of types doesn't matter; padding code 0 embeds to zeros


class EntityEncoders(nn.Module):
    """Shared encoders. `tables` are the normalized feature matrices (model_data.feature_tables)."""

    def __init__(self, cfg: ModelConfig, vocabs: dict[str, Vocab], tables: dict[str, np.ndarray]):
        super().__init__()
        d, i = cfg.d_model, cfg.id_dim
        self.cfg = cfg
        for name in ("moves", "abilities", "items", "effects", "statuses", "weathers", "terrains",
                     "field_effects", "side_conditions"):  # fmt: skip
            setattr(self, name, FeatureEmbedding(tables[name], cfg))
        self.species = nn.Embedding(len(vocabs["species"]), i, padding_idx=0)
        self.types = nn.Embedding(len(vocabs["types"]), i, padding_idx=0)
        self.natures = nn.Embedding(len(vocabs["natures"]), i, padding_idx=0)
        self.genders = nn.Embedding(len(vocabs["genders"]), i, padding_idx=0)
        self.brought = nn.Embedding(len(vocabs["brought"]), i)
        self.positions = nn.Embedding(len(vocabs["positions"]), i)

        self.move_pool = AttentionPool(d)
        # species, types, base stats (6), stat ranges (12), weight, ability
        self.mega_form = mlp(i + i + 6 + 12 + 1 + d, d)
        # species, types, base stats, stat ranges, nature mult (5), weight, level, nature, gender,
        # ability, item, pooled moves, Mega form, Mega present
        self.sheet = mlp(i + i + 6 + 12 + 5 + 1 + 1 + i + i + d + d + d + d + 1, d, 2 * d)

        # move state: move vector, PP, PP known, max PP, last used, disabled
        self.move_state = mlp(d + 5, d)
        self.move_state_pool = AttentionPool(d)
        self.effect = mlp(d + 1, d)  # effect vector + count
        self.effect_pool = AttentionPool(d)
        dynamic_in = (
            i + i + 6 + 12 + 1  # form: species, types, base stats, stat ranges, is Mega
            + d + d + 1  # ability, item, item lost
            + 1 + d + 1 + 7  # HP, status, status counter, boosts
            + d  # effects
            + 4  # first turn, protect counter, must recharge, preparing
            + d + d  # last move, move states
        )  # fmt: skip
        self.battle_pokemon = mlp(d + i + i + 2 + dynamic_in, d, 2 * d)

        self.condition = mlp(d + 2, d)  # condition vector + turns + stacks
        self.field_pool = AttentionPool(d)
        self.side_pool = AttentionPool(d)
        self.decision_types = nn.Embedding(len(vocabs["decision_types"]), i)
        self.formats = nn.Embedding(len(vocabs["formats"]), i)  # regulation (Reg M-A / M-B / M-C)
        # weather, terrain, field effects, turn, decision type, ratings, regulation
        self.field = mlp(d + 1 + d + 1 + d + 1 + i + 4 + i, d)
        self.side = mlp(d + 1, d)  # side conditions + Mega used

    # -- team sheets ---------------------------------------------------------------------

    def sheets(self, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (sheet vectors [B,2,6,d], move vectors [B,2,6,4,d], Mega form vectors [B,2,6,d])."""
        moves = self.moves(b["sheet_moves"])
        pooled_moves = self.move_pool(moves, b["sheet_moves"] != 0)
        mega_present = b["sheet_mega_present"].float().unsqueeze(-1)
        mega = self.mega_form(
            torch.cat(
                [
                    self.species(b["sheet_mega_species"]),
                    _types_vector(self.types, b["sheet_mega_types"]),
                    b["sheet_mega_base_stats"],
                    b["sheet_mega_stat_range"].flatten(-2),
                    b["sheet_mega_weight"].unsqueeze(-1),
                    self.abilities(b["sheet_mega_ability"]),
                ],
                dim=-1,
            )
        ) * mega_present
        sheet = self.sheet(
            torch.cat(
                [
                    self.species(b["sheet_species"]),
                    _types_vector(self.types, b["sheet_types"]),
                    b["sheet_base_stats"],
                    b["sheet_stat_range"].flatten(-2),
                    b["sheet_nature_mult"],
                    b["sheet_weight"].unsqueeze(-1),
                    b["sheet_level"].unsqueeze(-1),
                    self.natures(b["sheet_nature"]),
                    self.genders(b["sheet_gender"]),
                    self.abilities(b["sheet_ability"]),
                    self.items(b["sheet_item"]),
                    pooled_moves,
                    mega,
                    mega_present,
                ],
                dim=-1,
            )
        )
        present = b["sheet_present"].float().unsqueeze(-1)
        return sheet * present, moves, mega

    # -- battle state --------------------------------------------------------------------

    def battle_pokemon_tokens(self, b: dict, sheet: torch.Tensor, moves: torch.Tensor):
        """Returns (Pokemon tokens [B,2,6,d], move-state vectors [B,2,6,4,d])."""
        f = lambda name: b[name].float().unsqueeze(-1)
        move_state = self.move_state(
            torch.cat(
                [
                    moves,
                    b["move_pp"].unsqueeze(-1),
                    b["move_pp_known"].float().unsqueeze(-1),
                    b["move_max_pp"].unsqueeze(-1),
                    b["move_last_used"].float().unsqueeze(-1),
                    b["move_disabled"].float().unsqueeze(-1),
                ],
                dim=-1,
            )
        ) * (b["sheet_moves"] != 0).unsqueeze(-1)
        effects = self.effect(torch.cat([self.effects(b["effects"]), b["effect_counts"].unsqueeze(-1)], dim=-1))
        dynamic = torch.cat(
            [
                self.species(b["species"]),
                _types_vector(self.types, b["types"]),
                b["base_stats"],
                b["stat_range"].flatten(-2),
                f("is_mega"),
                self.abilities(b["ability"]),
                self.items(b["item"]),
                f("item_lost"),
                b["hp_percent"].unsqueeze(-1),
                self.statuses(b["status"]),
                b["status_counter"].unsqueeze(-1),
                b["boosts"],
                self.effect_pool(effects, b["effects"] != 0),
                f("first_turn"),
                b["protect_counter"].unsqueeze(-1),
                f("must_recharge"),
                f("preparing"),
                self.moves(b["last_move"]),
                self.move_state_pool(move_state, b["sheet_moves"] != 0),
            ],
            dim=-1,
        ) * f("known")
        tokens = self.battle_pokemon(
            torch.cat(
                [sheet, self.brought(b["brought"]), self.positions(b["position"]), f("revealed"), f("known"), dynamic],
                dim=-1,
            )
        )
        return tokens * b["sheet_present"].float().unsqueeze(-1), move_state

    def _conditions(self, emb: FeatureEmbedding, codes, turns, stacks=None) -> torch.Tensor:
        stacks = torch.zeros_like(turns) if stacks is None else stacks
        vec = self.condition(torch.cat([emb(codes), turns.unsqueeze(-1), stacks.unsqueeze(-1)], dim=-1))
        return vec * (codes != 0).unsqueeze(-1)

    def field_token(self, b: dict) -> torch.Tensor:
        weather = self._conditions(self.weathers, b["weather"], b["weather_turns"])
        terrain = self._conditions(self.terrains, b["terrain"], b["terrain_turns"])
        effects = self._conditions(self.field_effects, b["field_effects"], b["field_effect_turns"])
        return self.field(
            torch.cat(
                [
                    weather,
                    (b["weather"] != 0).float().unsqueeze(-1),
                    terrain,
                    (b["terrain"] != 0).float().unsqueeze(-1),
                    self.field_pool(effects, b["field_effects"] != 0),
                    b["turn"].unsqueeze(-1),
                    self.decision_types(b["type"]),
                    b["rating"],
                    b["rating_known"],
                    self.formats(b["format"]),
                ],
                dim=-1,
            )
        )

    def side_tokens(self, b: dict) -> torch.Tensor:
        conds = self._conditions(
            self.side_conditions, b["side_conditions"], b["side_condition_turns"], b["side_condition_stacks"]
        )
        pooled = self.side_pool(conds, b["side_conditions"] != 0)
        return self.side(torch.cat([pooled, b["mega_used"].float().unsqueeze(-1)], dim=-1))


class Trunk(nn.Module):
    """Transformer encoder over a token sequence, with a padding mask."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.heads, cfg.ff_mult * cfg.d_model, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, tokens: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        return self.norm(self.encoder(tokens, src_key_padding_mask=padding))


class PointerHead(nn.Module):
    """Scores candidate vectors against a query built from context vectors."""

    def __init__(self, d: int, context_vectors: int):
        super().__init__()
        self.query = mlp(context_vectors * d, d)
        self.key = nn.Linear(d, d)

    def forward(self, context: list[torch.Tensor], candidates: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """context: tensors [..., d]; candidates [..., N, d] (or broadcastable); allowed [..., N]."""
        q = self.query(torch.cat(context, dim=-1))
        logits = (self.key(candidates) * q.unsqueeze(-2)).sum(-1) / math.sqrt(q.shape[-1])
        return logits.masked_fill(~allowed, NEG)


def _small_embedding(n: int, d: int) -> nn.Embedding:
    """Position-style embedding started small, so it doesn't drown out the content it is added to."""
    emb = nn.Embedding(n, d)
    nn.init.normal_(emb.weight, std=0.02)
    return emb


def _gather_slot(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """x [B, 6, d], index [B] (clamped to 0..5) -> [B, d]."""
    return x[torch.arange(x.shape[0], device=x.device), index.clamp(min=0)]


# ---------------------------------------------------------------------------
# Team preview
# ---------------------------------------------------------------------------


class TeamPreviewNet(nn.Module):
    def __init__(self, cfg: ModelConfig, encoders: EntityEncoders):
        super().__init__()
        d = cfg.d_model
        self.encoders = encoders
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.context = mlp(4 + cfg.id_dim, d)  # ratings + known flags + regulation
        self.side_emb = _small_embedding(2, d)
        self.token_norm = nn.LayerNorm(d)  # content tokens are normalized before embeddings are added
        self.trunk = Trunk(cfg)
        # per side (0 = POV player, 1 = opponent): lead a, lead b | a, back 1 | leads, back 2 | leads, back 1
        self.heads = nn.ModuleList(
            nn.ModuleDict(
                {
                    "lead_a": PointerHead(d, 1),
                    "lead_b": PointerHead(d, 2),
                    "back_1": PointerHead(d, 3),
                    "back_2": PointerHead(d, 4),
                }
            )
            for _ in range(2)
        )
        self.value = mlp(d, 1, d)  # 128 -> 128 -> 1

    def encode(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (summary [B,d], Pokemon outputs [B,2,6,d])."""
        sheet, _, _ = self.encoders.sheets(b)
        B = sheet.shape[0]
        mons = self.token_norm(sheet) + self.side_emb.weight[None, :, None, :]
        regulation = self.encoders.formats(b["format"])
        context = self.token_norm(self.context(torch.cat([b["rating"], b["rating_known"], regulation], dim=-1)))
        tokens = torch.cat([self.summary.expand(B, 1, -1), context.unsqueeze(1), mons.reshape(B, 12, -1)], dim=1)
        padding = torch.cat(
            [torch.zeros(B, 2, dtype=torch.bool, device=sheet.device), (b["sheet_present"] == 0).reshape(B, 12)], dim=1
        )
        out = self.trunk(tokens, padding)
        return out[:, 0], out[:, 2:].reshape(B, 2, 6, -1)

    def forward(self, b: dict) -> dict[str, torch.Tensor]:
        """Logits for every pick, for both sides. Conditional picks are computed for every
        possible earlier pick so the loss can sum over unordered / partly known labels:
        lead_a [B,6], lead_b [B,6(a),6], back_1 [B,6], back_2 [B,6(first),6] (back conditioned on
        the labelled leads: teacher forcing). Also value [B]."""
        summary, mons = self.encode(b)
        out = {"value": self.value(summary).squeeze(-1)}
        eye = torch.eye(6, dtype=torch.bool, device=summary.device)
        for side, prefix in ((0, ""), (1, "opp_")):
            heads, cand = self.heads[side], mons[:, side]
            present = b["sheet_present"][:, side] == 1
            s = summary.unsqueeze(1).expand(-1, 6, -1)
            lead_a = heads["lead_a"]([summary], cand, present)
            lead_b = heads["lead_b"]([s, cand], cand.unsqueeze(1), present.unsqueeze(1) & ~eye)
            leads = b[f"{prefix}tp_leads"]
            la, lb = _gather_slot(cand, leads[:, 0]), _gather_slot(cand, leads[:, 1])
            chosen = torch.zeros_like(present)
            for k in (0, 1):
                chosen |= torch.nn.functional.one_hot(leads[:, k].clamp(min=0), 6).bool() & (leads[:, k:k+1] >= 0)
            back_1 = heads["back_1"]([summary, la, lb], cand, present & ~chosen)
            la6, lb6 = la.unsqueeze(1).expand(-1, 6, -1), lb.unsqueeze(1).expand(-1, 6, -1)
            back_2 = heads["back_2"]([s, la6, lb6, cand], cand.unsqueeze(1), (present & ~chosen).unsqueeze(1) & ~eye)
            out.update({f"{prefix}lead_a": lead_a, f"{prefix}lead_b": lead_b, f"{prefix}back_1": back_1, f"{prefix}back_2": back_2})
        return out


# ---------------------------------------------------------------------------
# Battle
# ---------------------------------------------------------------------------


class PolicyHead(nn.Module):
    """Builds the 47 option vectors for each active slot of one side and scores them."""

    def __init__(self, d: int):
        super().__init__()
        self.pass_vec = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.no_target = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.target_pos = nn.Embedding(5, d)  # target -2..2
        self.move_option = mlp(5 * d + 1, d, 2 * d)  # actor, move state, target, target position, Mega vector, Mega flag
        self.start_partner = nn.Parameter(torch.randn(d) / math.sqrt(d))  # slot a: no partner choice yet
        self.unknown_partner = nn.Parameter(torch.randn(d) / math.sqrt(d))  # slot a's choice unknown
        self.query = mlp(3 * d, d)
        self.key = nn.Linear(d, d)
        self.register_buffer("opt_slot", torch.as_tensor(OPTION_MOVE_SLOT[7:]), persistent=False)
        self.register_buffer("opt_target", torch.as_tensor(OPTION_TARGET[7:]), persistent=False)
        self.register_buffer("opt_mega", torch.as_tensor(OPTION_MEGA[7:], dtype=torch.float32), persistent=False)

    def options(self, own, actor_vec, moves, mega_vec, targets, has_actor) -> torch.Tensor:
        """Option vectors [B, 47, d] for one slot: pass, switch to each of the side's 6 Pokemon
        (own: trunk outputs [B,6,d]), and the 40 move options built from the acting Pokemon
        (actor_vec [B,d]), its move states (moves [B,4,d]), its Mega form (mega_vec [B,d]) and
        the target vectors (targets [B,5,d] for target -2..2). has_actor [B]."""
        B, d = own.shape[0], own.shape[-1]
        n = len(self.opt_slot)  # 40 move options
        mega_flag = self.opt_mega.view(1, n, 1).expand(B, -1, -1)
        move_inputs = torch.cat(
            [
                actor_vec.unsqueeze(1).expand(-1, n, -1),
                moves[:, self.opt_slot],
                targets[:, self.opt_target + 2],
                self.target_pos(self.opt_target + 2).unsqueeze(0).expand(B, -1, -1),
                mega_vec.unsqueeze(1) * mega_flag,
                mega_flag,
            ],
            dim=-1,
        )
        move_options = self.move_option(move_inputs) * has_actor.view(B, 1, 1)
        return torch.cat([self.pass_vec.expand(B, 1, d), own, move_options], dim=1)

    def score(self, summary, actor_vec, partner_vec, options, legal) -> torch.Tensor:
        q = self.query(torch.cat([summary, actor_vec, partner_vec], dim=-1))
        logits = (self.key(options) * q.unsqueeze(1)).sum(-1) / math.sqrt(q.shape[-1])
        return logits.masked_fill(~legal, NEG)


class BattleNet(nn.Module):
    def __init__(self, cfg: ModelConfig, encoders: EntityEncoders, vocabs: dict[str, Vocab]):
        super().__init__()
        d = cfg.d_model
        self.encoders = encoders
        self.active_codes = (vocabs["positions"].code("active_a"), vocabs["positions"].code("active_b"))
        self.summary = nn.Parameter(torch.randn(d) * 0.02)
        self.token_type = _small_embedding(4, d)  # summary, field, side, Pokemon
        self.side_emb = _small_embedding(2, d)
        self.token_norm = nn.LayerNorm(d)  # content tokens are normalized before embeddings are added
        self.trunk = Trunk(cfg)
        self.policy = nn.ModuleList([PolicyHead(d), PolicyHead(d)])  # POV player, opponent
        self.value = mlp(d, 1, d)  # 128 -> 128 -> 1
        self.belief = mlp(2 * d, 1, d)  # 256 -> 128 -> 1

    def encode(self, b: dict):
        enc = self.encoders
        sheet, moves, mega = enc.sheets(b)
        mon_tokens, move_states = enc.battle_pokemon_tokens(b, sheet, moves)
        B = sheet.shape[0]
        mons = self.token_norm(mon_tokens) + self.side_emb.weight[None, :, None, :] + self.token_type.weight[3]
        sides = self.token_norm(enc.side_tokens(b)) + self.side_emb.weight.unsqueeze(0) + self.token_type.weight[2]
        field = self.token_norm(enc.field_token(b)) + self.token_type.weight[1]
        tokens = torch.cat(
            [(self.summary + self.token_type.weight[0]).expand(B, 1, -1), field.unsqueeze(1), sides, mons.reshape(B, 12, -1)],
            dim=1,
        )
        padding = torch.cat(
            [torch.zeros(B, 4, dtype=torch.bool, device=sheet.device), (b["sheet_present"] == 0).reshape(B, 12)], dim=1
        )
        out = self.trunk(tokens, padding)
        return out[:, 0], out[:, 4:].reshape(B, 2, 6, -1), move_states, mega

    def _actors(self, position: torch.Tensor, side: int):
        """Team-sheet index of the Pokemon in slot a and slot b of a side, and whether there is one."""
        found = [(position[:, side] == code) for code in self.active_codes]
        return [f.float().argmax(-1) for f in found], [f.any(-1) for f in found]

    def forward(self, b: dict, partner_override: dict | None = None, encoded: tuple | None = None) -> dict[str, torch.Tensor]:
        """Policy logits [B,2,47] for the POV player ('policy') and the opponent ('opp_policy'),
        value logit [B], belief logits [B,6]. Slot b is conditioned on slot a's labelled option
        (teacher forcing); pass partner_override={"": idx, "opp_": idx} to condition on chosen
        options instead (e.g. during play). `encoded` (the output of `encode(b)`, possibly with
        rows repeated) skips the trunk, so the search can score many slot-a choices per position."""
        summary, mons, move_states, mega = encoded if encoded is not None else self.encode(b)
        out = {"value": self.value(summary).squeeze(-1)}
        for side, prefix in ((0, ""), (1, "opp_")):
            head = self.policy[side]
            B = summary.shape[0]
            rows = torch.arange(B, device=summary.device)
            own = mons[:, side]
            actors, has_actor = self._actors(b["position"], side)
            other_actors, other_has = self._actors(b["position"], 1 - side)
            active = lambda m, idx, has: m[rows, idx] * has.unsqueeze(-1)  # zeros for an empty slot
            # targets relative to this side: -2 / -1 own slot b / a, 0 none, 1 / 2 other side slot a / b
            targets = torch.stack(
                [
                    active(own, actors[1], has_actor[1]),
                    active(own, actors[0], has_actor[0]),
                    head.no_target.expand(B, -1),
                    active(mons[:, 1 - side], other_actors[0], other_has[0]),
                    active(mons[:, 1 - side], other_actors[1], other_has[1]),
                ],
                dim=1,
            )

            def slot_options(slot: int):
                actor_vec = active(own, actors[slot], has_actor[slot])
                options = head.options(
                    own,
                    actor_vec,
                    move_states[:, side][rows, actors[slot]],
                    mega[:, side][rows, actors[slot]],
                    targets,
                    has_actor[slot],
                )
                return actor_vec, options

            legal = b[f"{prefix}legal"]
            actor_a, options_a = slot_options(0)
            logits_a = head.score(summary, actor_a, head.start_partner.expand(B, -1), options_a, legal[:, 0])
            actor_b, options_b = slot_options(1)
            partner_index = (partner_override or {}).get(prefix, b[f"{prefix}partner_index"])
            known = (partner_index >= 0).unsqueeze(-1)
            chosen = options_a[rows, partner_index.clamp(min=0)]
            partner_b = torch.where(known, chosen, head.unknown_partner.expand_as(chosen))
            logits_b = head.score(summary, actor_b, partner_b, options_b, legal[:, 1])
            out[f"{prefix}policy"] = torch.stack([logits_a, logits_b], dim=1)

        opp = mons[:, 1]
        out["belief"] = self.belief(torch.cat([opp, summary.unsqueeze(1).expand_as(opp)], dim=-1)).squeeze(-1)
        return out


def build_models(cfg: ModelConfig, vocabs: dict[str, Vocab], tables: dict[str, np.ndarray]):
    """Team preview and battle networks sharing one set of entity encoders."""
    encoders = EntityEncoders(cfg, vocabs, tables)
    return TeamPreviewNet(cfg, encoders), BattleNet(cfg, encoders, vocabs)
