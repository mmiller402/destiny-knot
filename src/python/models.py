from torchinfo import summary
import torch

ability_embed_dim = 4
item_embed_dim = 4
type_embed_dim = 4
static_pokemon_latent_dim = 16
move_base_embed_dim = 6
move_target_embed_dim = 3
move_type_embed_dim = 3
static_move_latent_dim = 16


class StaticPokemonEncoder(torch.nn.Module):

    def __init__(
        self,
        ability_embedder: torch.nn.Embedding,
        item_embedder: torch.nn.Embedding,
        type_embedder: torch.nn.Embedding,
        output_dim: int = 16,
    ):
        super().__init__()

        # Embedders
        self.ability_embedder = ability_embedder
        self.item_embedder = item_embedder
        self.type_embedder = type_embedder

        # Feature concatenation:
        concat_dim = (
            ability_embedder.embedding_dim
            + item_embedder.embedding_dim
            + type_embedder.embedding_dim
            + 6  # Base stats scaled by 255
            + 6  # Ability: 5 stat_multiplier (atk-spd, no hp), affects_priority
            + 7  # Item: 5 stat_multiplier (atk-spd, no hp), hp_delta, is_consumable
            + 1  # Weight scaled by 1000
        )

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, output_dim),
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


class StaticMoveEncoder(torch.nn.Module):

    def __init__(
        self,
        move_base_embedder: torch.nn.Embedding,
        move_target_embedder: torch.nn.Embedding,
        move_type_embedder: torch.nn.Embedding,
        output_dim: int = 16,
    ):
        super().__init__()

        # Embedders
        self.move_base_embedder = move_base_embedder
        self.move_target_embedder = move_target_embedder
        self.move_type_embedder = move_type_embedder

        # Feature concatenation
        concat_dim = (
            move_base_embedder.embedding_dim
            + move_target_embedder.embedding_dim
            + move_type_embedder.embedding_dim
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
            torch.nn.Linear(16, output_dim),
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


class TeamPreviewPokemonEncoder(torch.nn.Module):

    def __init__(
        self,
        output_dim: int = 32,
    ):
        super().__init__()

        # Feature concatenation
        concat_dim = static_pokemon_latent_dim + static_move_latent_dim

        # Encoder multi-layer perceptron
        self.encoder_mlp = torch.nn.Sequential(
            torch.nn.Linear(concat_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, output_dim),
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
        tpp_encoder_output_dim: int = 32,
    ):
        super().__init__()

        self.static_pokemon_encoder = static_pokemon_encoder
        self.static_move_encoder = static_move_encoder
        self.tpp_encoder = TeamPreviewPokemonEncoder(tpp_encoder_output_dim)

        # Query generator
        self.query_generator = torch.nn.Sequential(
            torch.nn.Linear(tpp_encoder_output_dim * 5, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, tpp_encoder_output_dim),
            torch.nn.ReLU(),
        )

    def encode_team_keys(self, pokemon_inputs: dict, move_inputs: dict) -> torch.Tensor:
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
        p1_pokemon: dict,
        p1_moves: dict,
        p2_pokemon: dict,
        p2_moves: dict,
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


# Testing

ability_embedder = torch.nn.Embedding(300, ability_embed_dim, 0)
item_embedder = torch.nn.Embedding(300, item_embed_dim, 0)
type_embedder = torch.nn.Embedding(18, type_embed_dim, 0)
static_pokemon_encoder = StaticPokemonEncoder(
    ability_embedder, item_embedder, type_embedder
)

move_base_embedder = torch.nn.Embedding(300, move_base_embed_dim, 0)
move_target_embedder = torch.nn.Embedding(16, move_target_embed_dim, 0)
move_type_embedder = torch.nn.Embedding(18, move_type_embed_dim, 0)
static_move_encoder = StaticMoveEncoder(
    move_base_embedder, move_target_embedder, move_type_embedder
)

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
