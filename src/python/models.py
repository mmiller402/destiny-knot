from torchinfo import summary
import torch

# Global variables

num_move_ids = 300
num_target_ids = 16
num_move_type_ids = 18
move_base_embed_dim = 6
move_target_embed_dim = 3
move_type_embed_dim = 3
static_move_latent_dim = 16

num_ability_ids = 300
num_item_ids = 300
num_type_ids = 18
ability_embed_dim = 4
item_embed_dim = 4
type_embed_dim = 4
static_pokemon_latent_dim = 16

team_preview_pokemon_latent_dim = 32

dynamic_move_latent_dim = 32

num_effect_ids = 20
effect_embed_dim = 6
effect_latent_dim = 8

max_effects = 8
dynamic_pokemon_latent_dim = 32

in_game_pokemon_latent_dim = 64

in_game_side_latent_dim = 16

num_weather_ids = 4
num_terrain_ids = 4
weather_embed_dim = 4
terrain_embed_dim = 4
in_game_global_context_latent_dim = 256

in_game_action_latent_dim = 128

num_action_candidates = 30


class StaticMoveEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Embedders
        self.move_base_embedder = torch.nn.Embedding(
            num_move_ids, move_base_embed_dim, 0
        )
        self.move_target_embedder = torch.nn.Embedding(
            num_target_ids, move_target_embed_dim, 0
        )
        self.move_type_embedder = torch.nn.Embedding(
            num_move_type_ids, move_type_embed_dim, 0
        )

        # Feature concatenation
        concat_dim = (
            move_base_embed_dim
            + move_target_embed_dim
            + move_type_embed_dim
            + 3  # power_scaled_by_120, accuracy_scaled_by_100, crit_ratio
            + 3  # category_physical, category_special, category_status
            + 1  # priority_scaled_by_4
            + 1  # drain_or_recoil (positive if drain, negative if recoil)
            + 2  # force_switch, self_switch
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, static_move_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        move_id: torch.Tensor,  # [Batch]
        move_target_id: torch.Tensor,  # [Batch]
        move_type_id: torch.Tensor,  # [Batch]
        continuous_data: torch.Tensor,  # [Batch, 10]
    ):
        # Calculate latent vectors
        move_base_latent = self.move_base_embedder(move_id)
        move_target_latent = self.move_target_embedder(move_target_id)
        move_type_latent = self.move_type_embedder(move_type_id)

        # Concatenate inputs
        x = torch.cat(
            [move_base_latent, move_target_latent, move_type_latent, continuous_data],
            dim=-1,
        )

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


class StaticPokemonEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Embedders
        self.ability_embedder = torch.nn.Embedding(
            num_ability_ids, ability_embed_dim, 0
        )
        self.item_embedder = torch.nn.Embedding(num_item_ids, item_embed_dim, 0)
        self.type_embedder = torch.nn.Embedding(num_type_ids, type_embed_dim, 0)

        # Feature concatenation:
        concat_dim = (
            ability_embed_dim
            + item_embed_dim
            + type_embed_dim
            + 6  # Base stats scaled by 255
            + 6  # Ability: 5 stat_multiplier (atk-spd, no hp), affects_priority
            + 7  # Item: 5 stat_multiplier (atk-spd, no hp), hp_delta, is_consumable
            + 1  # Weight scaled by 1000
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, static_pokemon_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        ability_id: torch.Tensor,  # [Batch]
        item_id: torch.Tensor,  # [Batch]
        type_1_id: torch.Tensor,  # [Batch]
        type_2_id: torch.Tensor,  # [Batch]
        continuous_data: torch.Tensor,  # [Batch, 20]
    ):
        # Calculate latent vectors
        ability_latent = self.ability_embedder(ability_id)
        item_latent = self.item_embedder(item_id)
        type_1_latent = self.type_embedder(type_1_id)
        type_2_latent = self.type_embedder(type_2_id)
        type_latent = type_1_latent + type_2_latent

        # Concatenate inputs
        x = torch.cat(
            [ability_latent, item_latent, type_latent, continuous_data], dim=-1
        )

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


class TeamPreviewPokemonEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Feature concatenation
        concat_dim = static_pokemon_latent_dim + static_move_latent_dim

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, team_preview_pokemon_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        pokemon_latent: torch.Tensor,  # [Batch, static_pokemon_latent_dim]
        move_latents: torch.Tensor,  # [Batch, 4, static_move_latent_dim]
    ):
        # Pool together move latents
        pooled_move_latents = move_latents.mean(dim=1)

        # Concatenate latents
        x = torch.cat([pokemon_latent, pooled_move_latents], dim=-1)

        # Run latents through MLP
        return self.encoder_mlp(x)


class TeamPreviewModel(torch.nn.Module):
    def __init__(
        self,
        static_pokemon_encoder: StaticPokemonEncoder,
        static_move_encoder: StaticMoveEncoder,
    ):
        super().__init__()

        self.static_pokemon_encoder = static_pokemon_encoder
        self.static_move_encoder = static_move_encoder
        self.tpp_encoder = TeamPreviewPokemonEncoder()

        # Query generator
        self.query_generator = torch.nn.Sequential(
            torch.nn.Linear(team_preview_pokemon_latent_dim * 5, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, team_preview_pokemon_latent_dim),
            torch.nn.ReLU(),
        )

    def encode_team_keys(
        self,
        pokemon_inputs: dict[str, torch.Tensor],
        move_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        batch_size = pokemon_inputs["ability_id"].shape[0]

        # Reshape inputs so encoders can work in parallel
        # [Batch, 6] -> [Batch * 6]
        flat_ability_ids = pokemon_inputs["ability_id"].reshape(-1)
        flat_item_ids = pokemon_inputs["item_id"].reshape(-1)
        flat_type_1_ids = pokemon_inputs["type_1_id"].reshape(-1)
        flat_type_2_ids = pokemon_inputs["type_2_id"].reshape(-1)
        flat_pokemon_continuous_data = pokemon_inputs["continuous_data"].reshape(
            -1, 20  # [Batch * 6, 20]
        )

        # [Batch, 6, 4] -> [Batch * 24]
        flat_move_ids = move_inputs["move_id"].reshape(-1)
        flat_move_target_ids = move_inputs["target_id"].reshape(-1)
        flat_move_type_ids = move_inputs["type_id"].reshape(-1)
        flat_move_continuous_data = move_inputs["continuous_data"].reshape(
            -1, 10  # [Batch * 24, 10]
        )

        # Calculate latent vectors for pokemon
        static_pokemon_latents_flat = self.static_pokemon_encoder(
            flat_ability_ids,
            flat_item_ids,
            flat_type_1_ids,
            flat_type_2_ids,
            flat_pokemon_continuous_data,
        )
        static_move_latents_flat = self.static_move_encoder(
            flat_move_ids,
            flat_move_target_ids,
            flat_move_type_ids,
            flat_move_continuous_data,
        )

        # Resize latent vectors and run through tpp encoder
        static_move_latents = static_move_latents_flat.reshape(batch_size * 6, 4, 16)
        pokemon_keys = self.tpp_encoder(
            static_pokemon_latents_flat, static_move_latents
        )
        return pokemon_keys.reshape(batch_size, 6, 32)

    def generate_query(
        self,
        global_context: torch.Tensor,
        team_keys: torch.Tensor,
        selected_indices: list[int],
    ) -> torch.Tensor:
        batch_size = team_keys.shape[0]
        embed_dim = team_keys.shape[-1]

        # Get the list of selected keys
        selected_embeddings = []
        for idx in selected_indices:
            # Keep all batches and embeddings, but only from the pokemon at slot idx
            selected_embeddings.append(team_keys[:, idx, :])

        # Pad the rest of key_embeddings with 0 arrays (no selected pokemon)
        while len(selected_embeddings) < 3:
            selected_embeddings.append(
                torch.zeros(batch_size, embed_dim, device=team_keys.device)
            )

        # Concatenate all inputs into query
        query_tensor = torch.cat(
            [global_context, torch.cat(selected_embeddings, dim=-1)], dim=-1
        )
        return self.query_generator(query_tensor)

    def forward(
        self,
        p1_pokemon: dict[str, torch.Tensor],
        p1_moves: dict[str, torch.Tensor],
        p2_pokemon: dict[str, torch.Tensor],
        p2_moves: dict[str, torch.Tensor],
        p1_selected_indices: list[int],
    ) -> torch.Tensor:

        # Calculate keys
        p1_keys = self.encode_team_keys(p1_pokemon, p1_moves)
        p2_keys = self.encode_team_keys(p2_pokemon, p2_moves)

        # Create global context [Batch, 64]
        global_context = torch.cat([p1_keys.mean(dim=1), p2_keys.mean(dim=1)], dim=-1)

        # Get query
        query = self.generate_query(global_context, p1_keys, p1_selected_indices)

        # Calculate query-key alignment
        # [Batch, 1, 32] * [Batch, 32, 6] -> [Batch, 6]
        alignment = torch.bmm(query.unsqueeze(1), p1_keys.transpose(1, 2)).squeeze(1)

        # Add a mask to previously selected indices
        if p1_selected_indices:
            mask = torch.zeros_like(alignment, dtype=bool)
            for idx in p1_selected_indices:
                mask[:, idx] = True
            alignment = alignment.masked_fill(mask, -1e9)

        # Finally, put alignment through a softmax layer
        return torch.softmax(alignment, dim=-1)


class DynamicMoveEncoder(torch.nn.Module):
    def __init__(self, static_move_encoder: StaticMoveEncoder):
        super().__init__()

        self.static_move_encoder = static_move_encoder

        # Feature concatenation
        concat_dim = (
            static_move_latent_dim + 3  # pp_fraction, is_last_used, is_disabled
        )

        # Encoder multi-layer-perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, dynamic_move_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        static_move_inputs: dict[str, torch.Tensor],
        continuous_data: torch.Tensor,  # [Batch, 3]
    ):
        # Get static latent vector
        static_latent = self.static_move_encoder(**static_move_inputs)

        # Concatenate static and dynamic data
        x = torch.cat([static_latent, continuous_data], dim=-1)

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


class EffectEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.effect_embedder = torch.nn.Embedding(num_effect_ids, effect_embed_dim, 0)

        # Feature concatenation
        concat_dim = (
            effect_embed_dim
            + 1  # turns_remaining_scaled_by_5 (stays 1.0 for indefinite)
            + 1  # prevents_switching
            + 1  # hp_delta_per_turn (negative for damage, positive for healing)
        )

        # Encoder multi-layer-perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, effect_latent_dim), torch.nn.ReLU()
        )

    def forward(
        self,
        effect_id: torch.Tensor,  # [Batch]
        continuous_data: torch.Tensor,  # [Batch, 3]
    ):
        # Calculate latent vector
        effect_latent = self.effect_embedder(effect_id)

        # Concatenate inputs
        x = torch.cat([effect_latent, continuous_data], dim=-1)

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


class DynamicPokemonEncoder(torch.nn.Module):
    def __init__(
        self,
        static_pokemon_encoder: StaticPokemonEncoder,
    ):
        super().__init__()

        self.static_pokemon_encoder = static_pokemon_encoder
        self.effect_encoder = EffectEncoder()

        # Feature concatenation
        concat_dim = (
            static_pokemon_latent_dim
            + effect_latent_dim
            + 1  # hp_fraction
            + 1  # status_hp_delta
            + 1  # status_atk_multiplier (0.5 for burn, 1 otherwise)
            + 1  # status_frz_turns_scaled_by_3 (starting at 1, counting down)
            + 1  # status_slp_turns_scaled_by_3 (starting at 1, counting down)
            + 1  # status_badly_poisoned_turns_scaled_by_4
            + 1  # status_chance_to_not_act (paralysis)
            + 1  # status_spe_multiplier (0.5 for paralysis, 1 otherwise)
            + 7  # accuracy_boosts_scaled_by_6 through speed_boosts_scaled_by_6
            + 1  # first_turn
            + 1  # protect_counter_scaled_by_4
            + 1  # must_recharge
            + 1  # preparing
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, dynamic_pokemon_latent_dim),
            torch.nn.ReLU(),
        )

    def effects_sum_pool(
        self,
        effect_ids: torch.Tensor,  # [Batch, max_effects] (0 = empty)
        effect_latents: torch.Tensor,  # [Batch, max_effects, effect_latent_dim]
    ):
        # Create boolean 0 masks for empty effects, sum the rest
        effect_mask = (effect_ids != 0).unsqueeze(-1)
        masked_latents = effect_latents * effect_mask
        return masked_latents.sum(dim=1)  # [Batch, effect_latent_dim]

    def forward(
        self,
        static_pokemon_inputs: dict[str, torch.Tensor],
        effect_inputs: dict[
            str, torch.Tensor
        ],  # {effect_id: [Batch, max_effects], continuous_data: [Batch, max_effects, 3]}
        continuous_data: torch.Tensor,  # [Batch, 19]
    ):
        batch_size = continuous_data.shape[0]

        # Get static pokemon latent vectors
        static_pokemon_latent = self.static_pokemon_encoder(**static_pokemon_inputs)

        # Get effect latent vector by flattening then summing effects
        effect_ids = effect_inputs["effect_id"]
        effect_cont = effect_inputs["continuous_data"]
        effect_ids_flat = effect_ids.reshape(-1)
        effect_cont_flat = effect_cont.reshape(-1, 3)
        effect_latents_flat = self.effect_encoder(effect_ids_flat, effect_cont_flat)

        effect_latents = effect_latents_flat.reshape(
            batch_size, max_effects, effect_latent_dim
        )
        pooled_effect_latents = self.effects_sum_pool(effect_ids, effect_latents)

        # Concatenate inputs
        x = torch.cat(
            [static_pokemon_latent, pooled_effect_latents, continuous_data], dim=-1
        )

        # Calculate whether pokemon is alive
        is_alive = (continuous_data[:, 0] > 0).float().reshape(-1, 1)

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x) * is_alive


class InGamePokemonEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Feature concatenation
        concat_dim = dynamic_move_latent_dim + dynamic_move_latent_dim

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, in_game_pokemon_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        pokemon_latent: torch.Tensor,  # [Batch, dynamic_pokemon_latent_dim]
        move_latents: torch.Tensor,  # [Batch, 4, dynamic_move_latent_dim]
        is_alive: torch.Tensor,  # [Batch, 1] (1 if alive, else 0)
    ):
        # Pool together move latents
        pooled_move_latents = move_latents.mean(dim=1)

        # Concatenate latents
        x = torch.cat([pokemon_latent, pooled_move_latents], dim=-1)

        # Run latents through MLP
        return self.encoder_mlp(x) * is_alive


class InGameSideEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Input dimension
        input_dim = (
            1  # gimmick_mega_used
            + 6  # conditions: unknown, spikes, stealth_rock, sticky_web, toxic_spikes_1_stack/2_stack
            + 10  # condition_turns_active_scaled_by_8:
            # aurora_veil, light_screen, reflect
            # fire_pledge, grass_pledge, water_pledge
            # lucky_chant, mist, safeguard, tailwind
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, in_game_side_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(self, continuous_data: torch.Tensor):  # [Batch, 17]
        return self.encoder_mlp(continuous_data)


class InGameGlobalContextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.weather_embedder = torch.nn.Embedding(
            num_weather_ids, weather_embed_dim, 0
        )
        self.terrain_embedder = torch.nn.Embedding(
            num_terrain_ids, terrain_embed_dim, 0
        )

        # Feature concatenation
        concat_dim = (
            in_game_pokemon_latent_dim  # p1_active_pokemon_pooled
            + in_game_pokemon_latent_dim  # p1_bench_pokemon_pooled
            + in_game_side_latent_dim  # p1_side
            + in_game_pokemon_latent_dim  # p2_active_pokemon_pooled
            + in_game_pokemon_latent_dim  # p2_bench_pokemon_pooled
            + in_game_side_latent_dim  # p2_side
            + weather_embed_dim
            + terrain_embed_dim
            + 1  # weather_turns_active_scaled_by_5
            + 1  # terrains_turns_active_scaled_by_5
            + 3  # rooms_turns_active_scaled_by_5: wonder, trick, magic
            + 1  # gravity_turns_active_scaled_by_5
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, in_game_global_context_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        p1_active_pokemon_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p1_bench_pokemon_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p1_side_latent: torch.Tensor,  # [Batch, in_game_side_latent_dim]
        p2_active_pokemon_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p2_bench_pokemon_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p2_side_latent: torch.Tensor,  # [Batch, in_game_side_latent_dim]
        weather_id: torch.Tensor,  # [Batch]
        terrain_id: torch.Tensor,  # [Batch]
        continuous_data: torch.Tensor,  # [Batch, 6]
    ):
        # Pool pokemon latents
        p1_active_pooled = p1_active_pokemon_latents.sum(
            dim=1
        )  # [Batch, in_game_pokemon_latent_dim]
        p1_bench_pooled = p1_bench_pokemon_latents.sum(
            dim=1
        )  # [Batch, in_game_pokemon_latent_dim]

        p2_active_pooled = p2_active_pokemon_latents.sum(
            dim=1
        )  # [Batch, in_game_pokemon_latent_dim]
        p2_bench_pooled = p2_bench_pokemon_latents.sum(
            dim=1
        )  # [Batch, in_game_pokemon_latent_dim]

        # Calculate latent vectors
        weather_latent = self.weather_embedder(weather_id)
        terrain_latent = self.terrain_embedder(terrain_id)

        # Concatenate inputs
        x = torch.cat(
            [
                p1_active_pooled,
                p1_bench_pooled,
                p1_side_latent,
                p2_active_pooled,
                p2_bench_pooled,
                p2_side_latent,
                weather_latent,
                terrain_latent,
                continuous_data,
            ],
            dim=-1,
        )

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


class InGameActionEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Feature concatenation
        move_concat_dim = (
            dynamic_move_latent_dim  # if using move, selected_move_latent
            + in_game_pokemon_latent_dim  # if targeting p1 pokemon, p1_targets_pooled
            + in_game_pokemon_latent_dim  # if targeting p2 pokemon, p2_targets_pooled
            + static_pokemon_latent_dim  # if mega, mega_evolution_latent
        )

        # Encoder multi-layer perceptrons
        self.move_mlp = torch.nn.Sequential(
            torch.nn.Linear(move_concat_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, in_game_action_latent_dim),
            torch.nn.ReLU(),
        )
        self.switch_mlp = torch.nn.Sequential(
            torch.nn.Linear(in_game_pokemon_latent_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, in_game_action_latent_dim),
            torch.nn.ReLU(),
        )

    def encode_move(
        self,
        move_latent: torch.Tensor,  # [Batch, dynamic_move_latent_dim]
        p1_active_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p1_targets: torch.Tensor,  # [Batch, 2] (1 if targeting slot, else 0)
        p2_active_latents: torch.Tensor,  # [Batch, 2, in_game_pokemon_latent_dim]
        p2_targets: torch.Tensor,  # [Batch, 2] (1 if targeting slot, else 0)
        mega_evolution_latent: torch.Tensor,  # [Batch, static_pokemon_latent_dim]
    ):
        # Pool targets
        p1_targets_pooled = (p1_active_latents * p1_targets.unsqueeze(-1)).sum(dim=1)
        p2_targets_pooled = (p2_active_latents * p2_targets.unsqueeze(-1)).sum(dim=1)

        # Concatenate inputs
        x = torch.cat(
            [move_latent, p1_targets_pooled, p2_targets_pooled, mega_evolution_latent],
            dim=-1,
        )

        # Run concatenated inputs through MLP
        return self.move_mlp(x)

    def encode_switch(
        self,
        switch_latent: torch.Tensor,  # [Batch, in_game_pokemon_latent_dim]
    ):
        # Run inputs through MLP
        return self.switch_mlp(switch_latent)


class InGameActionQueryGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # Feature concatenation
        concat_dim = (
            in_game_global_context_latent_dim
            + in_game_pokemon_latent_dim  # current_pokemon
            + in_game_action_latent_dim  # partner action, if any
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, in_game_action_latent_dim),
            torch.nn.ReLU(),
        )

    def forward(
        self,
        global_context: torch.Tensor,  # [Batch, in_game_global_context_latent_dim]
        current_pokemon: torch.Tensor,  # [Batch, in_game_pokemon_latent_dim]
        partner_action: torch.Tensor = None,  # [Batch, in_game_action_latent_dim]
    ):
        batch_size = global_context.shape[0]

        # Pad partner_action with zeros if None (1st pokemon)
        if partner_action is None:
            partner_action = torch.zeros(
                batch_size, in_game_action_latent_dim, device=global_context.device
            )

        # Concatenate inputs
        x = torch.cat([global_context, current_pokemon, partner_action], dim=-1)

        # Run concatenated inputs through MLP
        return self.encoder_mlp(x)


# Testing


def test_team_preview_model():

    static_pokemon_encoder = StaticPokemonEncoder()
    static_move_encoder = StaticMoveEncoder()
    team_preview_model = TeamPreviewModel(static_pokemon_encoder, static_move_encoder)

    batch_size = 1
    team_preview_model.eval()
    dummy_p1_pokemon_data = {
        "ability_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "item_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "type_1_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "type_2_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "continuous_data": torch.zeros((batch_size, 6, 20), dtype=torch.float32),
    }
    dummy_p1_move_data = {
        "move_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "target_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "type_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "continuous_data": torch.zeros((batch_size, 6, 4, 10), dtype=torch.float32),
    }
    dummy_p2_pokemon_data = {
        "ability_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "item_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "type_1_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "type_2_id": torch.zeros((batch_size, 6), dtype=torch.long),
        "continuous_data": torch.zeros((batch_size, 6, 20), dtype=torch.float32),
    }
    dummy_p2_move_data = {
        "move_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "target_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "type_id": torch.zeros((batch_size, 6, 4), dtype=torch.long),
        "continuous_data": torch.zeros((batch_size, 6, 4, 10), dtype=torch.float32),
    }
    selected_indices = [0, 4]

    dummy_inputs = (
        dummy_p1_pokemon_data,
        dummy_p1_move_data,
        dummy_p2_pokemon_data,
        dummy_p2_move_data,
        selected_indices,
    )

    summary(
        team_preview_model,
        input_data=dummy_inputs,
        col_names=["input_size", "output_size", "num_params"],
        row_settings=["var_names"],
        col_width=20,
    )

    onnx_data_path = "team_preview.onnx"
    torch.onnx.export(
        team_preview_model,
        dummy_inputs,
        onnx_data_path,
        input_names=[
            "p1_pokemon",
            "p1_moves",
            "p2_pokemon",
            "p2_moves",
            "selected_indices",
        ],
        output_names=["pick_probabilities"],
    )


test_team_preview_model()
