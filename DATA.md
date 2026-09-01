# Move
move.static.id
move.static.target_id
move.static.type_id
move.static.power_scaled_by_120
move.static.acc_scaled_by_100
move.static.crit_ratio
move.static.category_physical
move.static.category_special
move.static.category_status
move.static.priority_scaled_by_4
move.static.drain_or_recoil (positive if drain, negative if recoil)
move.static.force_switch (force opponent to switch)
move.static.self_switch
move.dynamic.pp_fraction
move.dynamic.is_last_used
move.dynamic.is_disabled

# Pokemon
pkmn.static.team_position
pkmn.static.hp
pkmn.static.atk
pkmn.static.def
pkmn.static.spa
pkmn.static.spd
pkmn.static.spe
pkmn.static.weight_scaled_by_1000
pkmn.static.ability.id
pkmn.static.ability.atk_mult
pkmn.static.ability.def_mult
pkmn.static.ability.spa_mult
pkmn.static.ability.spd_mult
pkmn.static.ability.spe_mult
pkmn.static.ability.affects_priority
pkmn.static.item.id
pkmn.static.item.atk_mult
pkmn.static.item.def_mult
pkmn.static.item.spa_mult
pkmn.static.item.spd_mult
pkmn.static.item.spe_mult
pkmn.static.item.hp_delta
pkmn.static.item.is_consumable
pkmn.dynamic.hp_fraction
pkmn.dynamic.first_turn
pkmn.dynamic.protect_counter_scaled_by_4
pkmn.dynamic.must_recharge
pkmn.dynamic.preparing
pkmn.dynamic.effect.id
pkmn.dynamic.effect.turns_remaining_scaled_by_5 (stays 1.0 for indefinite)
pkmn.dynamic.effect.prevents_switching
pkmn.dynamic.effect.hp_delta_per_turn (negative for damage, positive for healing)
pkmn.dynamic.status.hp_delta
pkmn.dynamic.status.atk_multiplier (0.5 for burn, 1 otherwise)
pkmn.dynamic.status.frz_turns_scaled_by_3 (starting at 1, counting down)
pkmn.dynamic.status.slp_turns_scaled_by_3 (starting at 1, counting down)
pkmn.dynamic.status.badly_poisoned_turns_scaled_by_4
pkmn.dynamic.status.chance_to_not_act (paralysis)
pkmn.dynamic.status.spe_multiplier (0.5 for paralysis, 1 otherwise)
pkmn.dynamic.boost.acc_scaled_by_6
pkmn.dynamic.boost.eva_scaled_by_6
pkmn.dynamic.boost.atk_scaled_by_6
pkmn.dynamic.boost.def_scaled_by_6
pkmn.dynamic.boost.spa_scaled_by_6
pkmn.dynamic.boost.spd_scaled_by_6
pkmn.dynamic.boost.spe_scaled_by_6
pkmn.move_1
pkmn.move_2
pkmn.move_3
pkmn.move_4

# Side
side.used_mega
side.aurora_veil
side.light_screen
side.reflect
side.fire_pledge
side.grass_pledge
side.water_pledge
side.lucky_chant
side.mist
side.safeguard
side.tailwind
side.condition.unknown
side.condition.spikes
side.condition.stealth_rock
side.condition.sticky_web
side.condition.toxic_spikes_1_stack
side.condition.toxic_spikes_2_stack
side.condition.turns_active_scaled_by_8
side.pkmn.active_1
side.pkmn.active_2
side.pkmn.bench_1
side.pkmn.bench_2

# Global
global.weather.id
global.weather.turns_active_scaled_by_8
global.terrain.id
global.terrain.turns_active_scaled_by_8
global.wonder_room_active
global.wonder_room_turns_active_scaled_by_8
global.trick_room_active
global.trick_room_turns_active_scaled_by_8
global.magic_room_active
global.magic_room_turns_active_scaled_by_8
global.gravity_active
global.gravity_turns_active_scaled_by_8
global.side_1
global.side_2

# Team Preview
tp.side_1.pkmn_1.static
tp.side_1.pkmn_2.static
tp.side_1.pkmn_3.static
tp.side_1.pkmn_4.static
tp.side_1.pkmn_5.static
tp.side_1.pkmn_6.static
tp.side_2.pkmn_1.static
tp.side_2.pkmn_2.static
tp.side_2.pkmn_3.static
tp.side_2.pkmn_4.static
tp.side_2.pkmn_5.static
tp.side_2.pkmn_6.static