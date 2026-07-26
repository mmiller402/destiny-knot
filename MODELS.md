### Move Encoder

**Inputs:**
- id
- target
- type
- power_scaled_by_250
- accuracy_scaled_by_100
- category.physical
- category.special
- category.status
- priority
- crit_ratio
- recoil_or_drain (negative if recoil, positive if drain)
- force_switch
- self_switch
- pp_fraction
- is_last_used

**Layers:**
- Move base embedder: move.id -> 6D vector
- Move target embedder: move.target -> 3D vector
- Move type embedder: move.type -> 3D vector
- Concatenate: embedding vectors + other inputs -> 23D vector
- Dense: 21D vector -> 32D vector (relu activation)
- Dense: 32D vector -> 32D vector (relu activation)

**Output:**
- 32D latent vector

### Pokemon Encoder

**Inputs:**
- ability.id
- item.id
- type_1_id (Discrete integer element token, 0 to 18)
- type_2_id (Discrete integer element token, 0 to 18; points to None padding if single-type)
- tera_type_id (Discrete integer element token, 0 to 18)
- move_1_in
- move_2_in
- move_3_in
- move_4_in
- base_stat.hp_scaled_by_255
- base_stat.atk_scaled_by_255
- base_stat.def_scaled_by_255
- base_stat.spa_scaled_by_255
- base_stat.spd_scaled_by_255
- base_stat.spe_scaled_by_255
- ability.stat_multiplier
- ability.stat_targeted
- ability.priority_shift
- ability.blocks_priority
- item.stat_multiplier
- item.stat_targeted
- item.hp_delta
- item.is_consumable
- current_damage_from_bug through current_damage_from_stellar (19 dynamic elements; updates live upon Terastallization)
- weight_scaled_by_1000

**Layers:**
- Ability embedder: ability.id -> 4D vector
- Item embedder: item.id -> 4D vector
- Shared base type embedder: type_1_id -> 4D latent vector A
- Shared base type embedder (weight-tied): type_2_id -> 4D latent vector B
- Base type pooling: Element-wise sum of vector A + vector B -> 4D permutation-invariant type vector
- Tera type embedder: tera_type_id -> 4D latent vector
- Static move encoder: 4xmove -> 4x16D latent vector
- Move encoder multi-head self-attention pooling: 4x16D vector -> 16D vector
- Concatenate: identity embedding vectors (4D ability + 4D item + 4D base type + 4D tera) + moves vector (16D) + other primitive inputs (32D) -> 68D vector
- Dense: 68D vector -> 64D vector (relu activation)
- Dense: 64D vector -> 32D vector (relu activation)

**Output:**
- 32D latent vector

## Team Preview Flow




### Static move encoder:

**Inputs:**
- id
- target
- type
- power_scaled_by_250
- accuracy_scaled_by_100
- category.physical
- category.special
- category.status
- priority
- crit_ratio
- recoil_or_drain (negative if recoil, positive if drain)
- force_switch
- self_switch

**Layers:**
- Move base embedder: move.id -> 6D vector
- Move target embedder: move.target -> 3D vector
- Move type embedder: move.type -> 3D vector
- Concatenate: embedding vectors + other inputs -> 21D vector
- Dense: 21D vector -> 32D vector (relu activation)
- Dense: 32D vector -> 16D vector (relu activation)

**Output:**
- 16D latent vector

### Static pokemon encoder

**Inputs:**
- ability.id
- item.id
- type_1_id (Discrete integer element token, 0 to 18)
- type_2_id (Discrete integer element token, 0 to 18; points to None padding if single-type)
- tera_type_id (Discrete integer element token, 0 to 18)
- move_1_in
- move_2_in
- move_3_in
- move_4_in
- base_stat.hp_scaled_by_255
- base_stat.atk_scaled_by_255
- base_stat.def_scaled_by_255
- base_stat.spa_scaled_by_255
- base_stat.spd_scaled_by_255
- base_stat.spe_scaled_by_255
- ability.stat_multiplier
- ability.stat_targeted
- ability.priority_shift
- ability.blocks_priority
- item.stat_multiplier
- item.stat_targeted
- item.hp_delta
- item.is_consumable
- current_damage_from_bug through current_damage_from_stellar (19 dynamic elements; updates live upon Terastallization)
- weight_scaled_by_1000

**Layers:**
- Ability embedder: ability.id -> 4D vector
- Item embedder: item.id -> 4D vector
- Shared base type embedder: type_1_id -> 4D latent vector A
- Shared base type embedder (weight-tied): type_2_id -> 4D latent vector B
- Base type pooling: Element-wise sum of vector A + vector B -> 4D permutation-invariant type vector
- Tera type embedder: tera_type_id -> 4D latent vector
- Static move encoder: 4xmove -> 4x16D latent vector
- Move encoder multi-head self-attention pooling: 4x16D vector -> 16D vector
- Concatenate: identity embedding vectors (4D ability + 4D item + 4D base type + 4D tera) + moves vector (16D) + other primitive inputs (32D) -> 68D vector
- Dense: 68D vector -> 64D vector (relu activation)
- Dense: 64D vector -> 32D vector (relu activation)

**Output:**
- 32D latent vector

### Player/Opponent Team Preview Selector

**Inputs:**
- p_pokemon_keys (6x32D latent vector matrix; computed exactly once at turn zero initialization)
- p_leads_onehot (Static 2x6D selection tensor tracking choices; padded with zeros if unselected)
- p_leads_padding_mask (Static 2D boolean mask indicating valid vs. padded choices)
- p_bench_onehot (Static 2x6D selection tensor tracking choices; padded with zeros if unselected)
- p_bench_padding_mask (Static 2D boolean mask indicating valid vs. padded choices)
- o_pokemon_keys (6x32D latent vector matrix; computed exactly once at turn zero initialization)
- o_leads_onehot (Static 2x6D selection tensor tracking choices; padded with zeros if unselected)
- o_leads_padding_mask (Static 2D boolean mask indicating valid vs. padded choices)
- o_bench_onehot (Static 2x6D selection tensor tracking choices; padded with zeros if unselected)
- o_bench_padding_mask (Static 2D boolean mask indicating valid vs. padded choices)
- gimmick.mega (binary true if gimmick active)
- gimmick.z_move (binary true if gimmick active)
- gimmick.dynamax (binary true if gimmick active)
- gimmick.tera (binary true if gimmick active)
- o_rating_scaled_by_2000

**Layers:**
- Static p_pokemon multi-head self-attention + global avg pooling: Reuse pre-computed 6x32D latent keys -> 6x32D vector -> 32D vector
- Static p_pokemon_lead extractor: Batch matrix multiplication (MatMul) of p_leads_onehot x 6x32D keys -> Locked static 2x32D latent vector matrix
- Static p_pokemon_lead multi-head self-attention pooling with padding mask: 2x32D latent vector matrix -> Apply p_leads_padding_mask to raw attention scores (subtract 1e9 from empty slots) -> Softmax -> 32D vector
- Static p_pokemon_bench extractor: Batch matrix multiplication (MatMul) of p_bench_onehot x 6x32D keys -> Locked static 2x32D latent vector matrix
- Static p_pokemon_bench multi-head self-attention pooling with padding mask: 2x32D latent vector matrix -> Apply p_bench_padding_mask to raw attention scores (subtract 1e9 from empty slots) -> Softmax -> 32D vector
- Static o_pokemon multi-head self-attention + global avg pooling: Reuse pre-computed 6x32D latent keys -> 6x32D vector -> 32D vector
- Static o_pokemon_lead extractor: Batch matrix multiplication (MatMul) of o_leads_onehot x 6x32D keys -> Locked static 2x32D latent vector matrix
- Static o_pokemon_lead multi-head self-attention pooling with padding mask: 2x32D latent vector matrix -> Apply o_leads_padding_mask to raw attention scores (subtract 1e9 from empty slots) -> Softmax -> 32D vector
- Static o_pokemon_bench extractor: Batch matrix multiplication (MatMul) of o_bench_onehot x 6x32D keys -> Locked static 2x32D latent vector matrix
- Static o_pokemon_bench multi-head self-attention pooling with padding mask: 2x32D latent vector matrix -> Apply o_bench_padding_mask to raw attention scores (subtract 1e9 from empty slots) -> Softmax -> 32D vector
- Global context concatenation: p_pokemon pool + o_pokemon pool + static inputs -> 69D vector
- Player context concatenation: global context + p_lead pool + p_bench pool -> 133D vector
- Opponent context concatenation: global context + o_lead pool + o_bench pool -> 133D vector
- p_pokemon query dense x2: 133D vector (player context) -> 64D vector -> 32D vector (relu activations)
- p_pokemon scores: 32D query vector x 6x32D pre-computed key vector -> 6D vector
- p_pokemon choices mask + softmax: softmax(((p_leads_onehot summed across selection rows + p_bench_onehot summed across selection rows) * -1e9) + p_pokemon scores) -> 6D vector
- o_pokemon query dense x2: 133D vector (opponent context) -> 64D vector -> 32D vector (relu activations)
- o_pokemon scores: 32D query vector x 6x32D pre-computed key vector -> 6D vector
- o_pokemon choices mask + softmax: softmax(((o_leads_onehot summed across selection rows + o_bench_onehot summed across selection rows) * -1e9) + o_pokemon scores) -> 6D vector

**Outputs:**
- Classification probability distribution of most probable next slot choice for player (6D vector)
- Classification probability distribution of most probable next slot choice for opponent (6D vector)


## In-Game Flow

### Dynamic Move Encoder:
**Inputs:**
- Static move inputs (16D latent vector from pre-computed static trunk)
- pp_fraction
- is_last_used

**Layers:**
- Concatenate: static latent vector (16D) + dynamic vars (2D) -> 18D vector
- Dense: 18D vector -> 32D vector (relu activation)

**Outputs:**
- 32D latent vector

### Static in-game effect encoder:
**Inputs:**
- id (Discrete integer effect token, 0 to 201; points to None padding if slot is empty)
- turns_remaining_scaled_by_5 (Stays 1.0 for indefinite effects)
- prevents_switching
- hp_delta_per_turn_scaled (Negative for damage over time, positive for healing)

**Layers:**
- Effect ID embedder: effect.id -> 6D latent vector (None padding locked to zeros)
- Concatenate: embedding vector + other inputs -> 9D vector
- Dense: 9D vector -> 8D vector (relu activation)

**Output:**
- 8D latent vector

### Base/Bench Pokemon Encoder:
**Inputs:**
- Static pokemon inputs (32D latent vector from pre-computed static trunk)
- hp_fraction
- status.brn
- status.fnt
- status.frz_turns_scaled_by_4 (Starting at 0.25 for first freeze turn, counting up)
- status.par
- status.psn
- status.slp_turns_scaled_by_3 (Starting at 1.0 for first sleep turn, counting down)
- status.tox
- first_turn
- is_terastallized
- is_mega

**Layers:**
- Concatenate: static latent vector (32D) + dynamic vars (11D) -> 43D vector
- Dense: 43D vector -> 32D vector (relu activation)

**Outputs:**
- 32D latent vector

### Active Pokemon Encoder:
**Inputs:**
- Base pokemon inputs (32D latent vector from Base/Bench Encoder)
- Up to 6 pokemon effect inputs (Capped at 6 fixed rows; padded with zeros if slots are empty)
- effect_padding_mask (6D boolean tracking array for valid vs. padded effects)
- boost.accuracy_scaled_by_6
- boost.atk_scaled_by_6
- boost.def_scaled_by_6
- boost.evasion_scaled_by_6
- boost.spa_scaled_by_6
- boost.spd_scaled_by_6
- boost.spe_scaled_by_6
- protect_counter_scaled_by_4 (Number of consecutive protects)
- must_recharge
- preparing
- is_dynamaxed

**Layers:**
- Effect encoders: 6xeffects -> 6x8D latent vector matrix
- Effect multi-head self-attention pooling: 6x8D matrix -> Apply effect_padding_mask to raw attention scores (subtract 1e9 from empty slots) -> Softmax -> Global Average Pooling -> 8D vector
- Concatenate: base pokemon latent vector (32D) + effect pooled vector (8D) + dynamic vars (12D) -> 52D vector
- Dense: 52D vector -> 32D vector (relu activation)

**Outputs:**
- 32D latent vector

### Active Side Encoder:
**Inputs:**
- gimmick.mega_used
- gimmick.z_move_used
- gimmick.dynamax_used
- gimmick.tera_used
- condition.unknown
- condition.aurora_veil_turns_active_scaled_by_8
- condition.crafty_shield_turns_active_scaled_by_8
- condition.fire_pledge_turns_active_scaled_by_8
- condition.g_max_cannonade_turns_active_scaled_by_8
- condition.g_max_steelsurge_turns_active_scaled_by_8
- condition.g_max_vine_lash_turns_active_scaled_by_8
- condition.g_max_volcalith_turns_active_scaled_by_8
- condition.g_max_wildfire_turns_active_scaled_by_8
- condition.grass_pledge_turns_active_scaled_by_8
- condition.light_screen_turns_active_scaled_by_8
- condition.lucky_chant_turns_active_scaled_by_8
- condition.mist_turns_active_scaled_by_8
- condition.reflect_turns_active_scaled_by_8
- condition.safeguard_turns_active_scaled_by_8
- condition.spikes
- condition.stealth_rock
- condition.sticky_web
- condition.tailwind_turns_active_scaled_by_8
- condition.toxic_spikes
- condition.water_pledge_turns_active_scaled_by_8

**Layers:**
- Dense: 25D vector -> 16D latent vector (relu activation)

**Outputs:**
- 16D latent vector

### Pokemon Action Encoder:
**Inputs:**
- Action type identifier (Discrete integer token: 1=Move, 2=Switch)
- Dynamic move latent vector (32D vector from Dynamic Move Encoder; zeros if switching)
- Target pokemon latent vector (32D vector from active field slots; points to None padding vector of zeros if spread/all/none move)
- Target position index (4D coordinate tracking vector indicating directionality on the board)
- Bench pokemon latent vector (32D vector from Base/Bench Encoder; zeros if attacking)

**Layers:**
- Move action feature compiler: Concatenate(Dynamic move latent vector + Target pokemon latent vector + Target position index) -> 68D vector -> Dense (68D -> 32D relu) -> 32D move key vector
- Switch action feature compiler: Concatenate(Bench pokemon latent vector + 32D Zero Padding + Target position index) -> 68D vector -> Dense (68D -> 32D relu) -> 32D switch key vector
- Dynamic bypass gate: Selects move key vector or switch key vector based on the action type identifier token

**Outputs:**
- 32D baseline action latent vector (Populates the 22 row slots of the master action matrix)

### Action Selector:
**Inputs:**
- p_side input
- o_side input
- 2 p_pokemon_bench inputs (base)
- p_pokemon_active_current inputs (inputs for pokemon you are currently choosing for)
- p_pokemon_active_other inputs (inputs for other active pokemon)
- p_pokemon_active_other action latent vector (32D vector from Pokemon Action Encoder; zeroes if this is first pokemon)
- is_second_attacker (Binary index flag: 1.0 if this slot is selecting second, 0.0 if selecting first)
- 2 o_pokemon_bench inputs (base)
- o_pokemon_active_current inputs (inputs for pokemon you are currently choosing for)
- o_pokemon_active_other inputs (inputs for other active pokemon)
- o_pokemon_active_other action latent vector (zeroes if this is first pokemon)
- weather.id
- Up to 4 field effect id's
- battle.reviving
- battle.commanding
- o_rating_scaled_by_2000
- action_registry_ids (22x32D matrix generated by the Pokemon Action Encoder; tracks 20 move permutations + 2 switch options)
- legal_action_mask (44D binary tracking layer; 1.0 for valid options, 0.0 for illegal pathways or spent gimmicks)

**Layers:**
- p_side encoder: p_side input -> 16D latent vector
- o_side encoder: o_side input -> 16D latent vector
- p_pokemon_active_current encoder: p_pokemon_active_current -> 32D latent vector
- p_pokemon_active_other encoder: p_pokemon_active_other -> 32D latent vector
- p_pokemon_active global average pooling: 32D latent vector x 32D latent vector -> 32D vector
- p_pokemon_bench encoder + global average pooling: p_pokemon_benchx2 -> 2x32D latent vector -> 32D vector
- o_pokemon_active_current encoder: o_pokemon_active_current -> 32D latent vector
- o_pokemon_active_other encoder: o_pokemon_active_other -> 32D latent vector
- o_pokemon_active global average pooling: 32D latent vector x 32D latent vector -> 32D vector
- o_pokemon_bench encoder + global average pooling: o_pokemon_benchx2 -> 2x32D latent vector -> 32D vector
- Weather embedder: weather.id -> 4D latent vector
- Field effect embedders + global average pooling: 4xeffect.id -> 4x6D latent vector -> 6D vector
- Global context concatenation: p_side vector (16D) + o_side vector (16D) + p_pokemon_active (32D) + o_pokemon_active (32D) + p_pokemon_bench (32D) + o_pokemon_bench (32D) + weather latent vector (4D) + field effect vector (6D) + other battle inputs (7D) -> 177D vector
- Player context concatenation: global context (177D) + p_pokemon_active_current (32D) + p_pokemon_active_other (32D) + p_pokemon_active_other action (32D) + is_second_attacker (1D) -> 242D vector
- p_action query dense: 242D vector -> 64D -> 32D vector (relu activations) -> 32D Strategic Query Vector (Q)
- Gimmick embedding projector: Reads the available gimmick type context -> 32D Gimmick Modifier Vector (G)
- Master double-registry matrix expansion: action_registry_ids (22x32D) + G (1x32D via broadcast addition) -> 22x32D Augmented Key Matrix
- Combination stacking: Concatenate baseline matrix layers with the Augmented Key Matrix along the row axis -> 44x32D Master Action Keys Matrix (K)
- p_action scores calculation: 32D Query Vector (Q) x 44x32D Master Action Keys Matrix (K) -> 44D raw score vector
- p_action mask/softmax: softmax(((1.0 - legal_action_mask) * -1e9) + 44D raw score vector) -> 44D vector

- Opponent context concatenation: global context (177D) + o_pokemon_active_current (32D) + o_pokemon_active_other (32D) + o_pokemon_active_other action (32D) -> 241D vector
- o_action query dense: 241D vector -> 64D -> 32D vector (relu activations) -> 32D Strategic Query Vector (Q)
- o_action scores calculation: 32D Query Vector (Q) x 44x32D Master Action Keys Matrix (K) -> 44D raw score vector
- o_action mask/softmax: softmax(((1.0 - legal_action_mask) * -1e9) + 44D raw score vector) -> 44D vector

**Outputs:**
- Joint action choice selection probability distribution for the player across normal and gimmick-augmented configurations (44D vector)
- Joint action choice selection probability distribution for the opponent across normal and gimmick-augmented configurations (44D vector)






## Input Segments:

**Pokemon Preview:**
- Base Stats
- Type(s)
- Ability*
- Item*
- Tera Type- (if applicable)
- Moves*
- Weight

**Benched Pokemon:**
- Base Stats
- Type(s)
- Ability*
- Item*
- Tera Type- (if applicable)
- Moves*
- Weight
- Gimmick (terastallized, mega, etc)
- Effects/Status

**Active Pokemon:**
- Base Stats
- Type(s)
- Ability*
- Item*
- Tera Type- (if applicable)
- Moves*
- Weight
- Stat Boosts
- Gimmick (terastallized, mega, etc)
- Effects/Status
- Turns on Field
- Protect Counter (number of times protect has been used)
- Recharging
- Preparing

**Global:**
- Weather (+ turns left)
- Field (+ turns left)
- Format 
- Reviving
- Commanding

**Side:**
- Condition (+ turns left)
- Gimmick
- Rating

*Guessed values if not known

## Output Segments:

**Lead/Back Prediction/Optimizer:**
- Pokemon Slot (probability distribution)

**Move Prediction/Optimizer:**
- Pokemon Action Index from Action Map (probability distribution)

**Switch Prediction/Optimizer:**
- Benched Pokemon Slot (probability distribution)

**Game Evaluation:**
- Game Evaluation Value from -1 (opponent winning) to +1 (player winning) (continuous value)

## Model I/O

### Player Lead/Bench Pokemon:

**Player Lead Optimizer Slot 1:**
- Inputs:
  - Player pokemon previews
  - Opponent pokemon previews
- Outputs:
  - Most optimal slot 1 lead for player

**Player Lead Optimizer Slot 2:**
- Inputs:
  - Player slot 1 lead pokemon preview
  - Remaining player pokemon previews
  - Opponent pokemon previews
- Outputs:
  - Most optimal slot 2 lead for player

**Player Bench Optimizer Slot 1:**
- Inputs:
  - Player lead pokemon previews
  - Remaining player pokemon previews
  - Opponent pokemon previews
- Outputs:
  - Most optimal slot 1 bench for player

**Player Bench Optimizer Slot 2:**
- Inputs:
  - Player lead pokemon previews
  - Player slot 1 bench pokemon preview
  - Remaining player pokemon previews
  - Opponent pokemon previews
- Outputs:
  - Most optimal slot 2 bench for player

### Opponent Lead/Bench Pokemon:

**Opponent Lead Predictor Slot 1:**
- Inputs:
  - Player pokemon previews
  - Opponent pokemon previews
- Outputs:
  - Predicted slot 1 lead for opponent

**Opponent Lead Predictor Slot 2:**
- Inputs:
  - Player pokemon previews
  - Opponent slot 1 lead pokemon preview
  - Remaining opponent pokemon previews
- Outputs:
  - Predicted slot 2 lead for opponent

**Opponent Bench Predictor Slot 1:**
- Inputs:
  - Player pokemon previews
  - Opponent lead pokemon previews
  - Remaining opponent pokemon previews
- Outputs:
  - Predicted slot 1 bench for opponent

**Opponent Bench Predictor Slot 2:**
- Inputs:
  - Player pokemon previews
  - Opponent lead pokemon previews
  - Opponent slot 2 bench pokemon preview
  - Remaining opponent pokemon previews
- Outputs:
  - Predicted slot 2 bench for opponent

### Player Move/Switch Choices:

**Player Move 1 Optimizer**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Most optimal player slot 1 pokemon action

**Player Move 2 Optimizer**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Player slot 1 pokemon action
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Most optimal player slot 2 pokemon action

**Player Force Switch Optimizer**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Most optimal player benched pokemon switch

### Opponent Move/Switch Choices:

**Opponent Move Predictor**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Predicted opponent slot 1 pokemon action
  - Predicted opponent slot 2 pokemon action

**Opponent Force Switch Predictor**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Predicted opponent benched pokemon switch

### Game State Evaluator:

**Game State Evaluator**
- Inputs:
  - Global input
  - Player side input
  - Player active pokemon
  - Player benched pokemon
  - Opponent side input
  - Opponent active pokemon
  - Opponent benched pokemon (guessed if not known)
- Outputs:
  - Game state evaluation

Team Preview Model

P Lead Slot 1 -|
            ^  |   |
            |  |-->|
Inputs --> Model Core 
       
